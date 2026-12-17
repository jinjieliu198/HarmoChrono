//! Causal streaming voice isolation over a HarmoChrono ONNX graph.
//!
//! A port of `_StreamingModel` and `VoiceIsolator` in `harmochrono/runtime.py`.
//! The host computes the STFT, carries the recurrent state, and overlap-adds
//! the spectral correction onto the delayed input.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use ort::value::TensorRef;
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::dsp::Geometry;

const STATE_PREFIXES: [&str; 5] = ["conv_", "ssm_", "k_cache_", "v_cache_", "kv_valid_"];

struct Tensor {
    shape: Vec<i64>,
    data: Vec<f32>,
}

impl Tensor {
    fn zeros(shape: Vec<i64>) -> Self {
        let n = shape.iter().product::<i64>() as usize;
        Self { shape, data: vec![0.0; n] }
    }
}

/// Speech enhancement on one mono stream at the model's native rate.
pub struct VoiceIsolator {
    session: Session,
    pub geometry: Geometry,
    pub lookahead_frames: usize,
    pub block_frames: usize,
    wet: f32,
    win: Vec<f32>,
    inv_env: Vec<f32>,
    inv_freq: Vec<f64>,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    /// Non-state inputs: spectra and RoPE.
    inputs: HashMap<String, Tensor>,
    state: HashMap<String, Tensor>,
    /// State key -> output name that replaces it after each call.
    next_state: Vec<(String, String)>,
    full_state: bool,
    n_layers: usize,
    windows: Vec<usize>,
    slots: Vec<usize>,
    c_hist: Vec<f32>,
    ola: Vec<f32>,
    raw_fifo: Vec<f32>,
    x_fifo: VecDeque<Vec<f32>>,
    frame_pos: u64,
}

fn shape_of(outlet: &ort::value::Outlet) -> Result<Vec<i64>> {
    let shape = outlet.dtype().tensor_shape().ok_or_else(|| anyhow!("{} is not a tensor", outlet.name()))?;
    Ok(shape.iter().copied().collect())
}

impl VoiceIsolator {
    pub fn from_onnx(path: impl AsRef<Path>, threads: usize) -> Result<Self> {
        let env = ort::init().with_name("harmochrono").build()?;
        // ONNX Runtime registers Core ML on macOS by default, which rejects the INT8
        // MatMulInteger graphs. Stay on the CPU like the Python SDK.
        let session = Session::builder(&env)?
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| anyhow!("{e}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("{e}"))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow!("{e}"))?
            .commit_from_file(path.as_ref())
            .with_context(|| format!("loading {}", path.as_ref().display()))?;
        Self::new(session)
    }

    fn new(session: Session) -> Result<Self> {
        let ins: HashMap<String, Vec<i64>> =
            session.inputs().iter().map(|o| Ok((o.name().to_string(), shape_of(o)?))).collect::<Result<_>>()?;
        let outs: HashMap<String, Vec<i64>> =
            session.outputs().iter().map(|o| Ok((o.name().to_string(), shape_of(o)?))).collect::<Result<_>>()?;
        if ins.contains_key("m_in_ri") {
            bail!("This is a music separation model");
        }
        if ins.contains_key("e_spk") {
            bail!("This is a Voice Lock model");
        }
        let x_in = ins.get("x_in_ri").ok_or_else(|| anyhow!("Missing x_in_ri input"))?;

        let meta = session.metadata()?;
        let custom = |key: &str| meta.custom(key);
        let rate: u32 = custom("sample_rate").map_or(Ok(48_000), |v| v.parse())?;
        let geometry = Geometry::for_rate(rate).ok_or_else(|| anyhow!("Unsupported sample rate {rate}"))?;
        let lookahead_frames: usize = custom("lookahead_frames").map_or(Ok(2), |v| v.parse())?;
        drop(meta);

        let block_frames = x_in[1] as usize;
        ensure!(
            x_in == &vec![1, block_frames as i64, geometry.n_bins() as i64, 2],
            "x_in_ri {x_in:?} does not match {} Hz framing",
            geometry.sample_rate
        );
        ensure!(lookahead_frames <= 8, "Unexpected lookahead {lookahead_frames}");

        let full_state = outs.contains_key("out_conv_0") && outs.contains_key("out_k_cache_0");
        ensure!(block_frames == 1 || full_state, "Block graphs must return full state");
        let n_layers = ins.keys().filter(|k| k.starts_with("ssm_")).count();
        let n_attn = ins.keys().filter(|k| k.starts_with("k_cache_")).count();
        let windows = (0..n_attn).map(|j| ins[&format!("k_cache_{j}")][2] as usize).collect();

        let mut inputs = HashMap::new();
        let mut state = HashMap::new();
        let mut next_state = Vec::new();
        for (name, shape) in &ins {
            if STATE_PREFIXES.iter().any(|p| name.starts_with(p)) {
                if full_state || name.starts_with("ssm_") {
                    let mut out = format!("out_{name}");
                    if !outs.contains_key(&out) && name.starts_with("ssm_") {
                        out = name.replacen("ssm_", "ssm_out_", 1);
                    }
                    ensure!(outs.get(&out) == Some(shape), "Incompatible next state for {name}");
                    next_state.push((name.clone(), out));
                }
                state.insert(name.clone(), Tensor::zeros(shape.clone()));
            } else {
                inputs.insert(name.clone(), Tensor::zeros(shape.clone()));
            }
        }
        ensure!(outs.contains_key("delta_ri"), "Missing delta_ri output");

        let half = ins.get("rope_cos").ok_or_else(|| anyhow!("Missing rope_cos"))?[1] as usize;
        let inv_freq = (0..half).map(|i| 10000f64.powf(-(i as f64) / half as f64)).collect();
        let mut planner = RealFftPlanner::<f32>::new();
        let mut model = Self {
            fft: planner.plan_fft_forward(geometry.n_fft),
            ifft: planner.plan_fft_inverse(geometry.n_fft),
            session,
            geometry,
            lookahead_frames,
            block_frames,
            wet: 1.0,
            win: geometry.hann(),
            inv_env: geometry.inverse_envelope(),
            inv_freq,
            inputs,
            state,
            next_state,
            full_state,
            n_layers,
            slots: vec![0; n_attn],
            windows,
            c_hist: Vec::new(),
            ola: Vec::new(),
            raw_fifo: Vec::new(),
            x_fifo: VecDeque::new(),
            frame_pos: 0,
        };
        model.reset();
        Ok(model)
    }

    /// Wet/dry suppression level, 0 to 100. The default is 100.
    pub fn set_level(&mut self, level: f32) {
        self.wet = (level / 100.0).clamp(0.0, 1.0);
    }

    pub fn sample_rate(&self) -> u32 {
        self.geometry.sample_rate
    }

    /// STFT padding plus lookahead. Output sample `i` aligns with input `i - delay`.
    pub fn delay_samples(&self) -> usize {
        self.geometry.pad_left() + self.lookahead_frames * self.geometry.hop
    }

    /// Samples consumed and produced by one `step`.
    pub fn step_samples(&self) -> usize {
        self.block_frames * self.geometry.hop
    }

    pub fn reset(&mut self) {
        let g = self.geometry;
        self.c_hist = vec![0.0; g.pad_left()];
        self.ola = vec![0.0; g.n_fft];
        self.raw_fifo = vec![0.0; self.delay_samples() + g.hop];
        self.x_fifo.clear();
        self.frame_pos = 0;
        self.slots.iter_mut().for_each(|s| *s = 0);
        for t in self.state.values_mut() {
            t.data.fill(0.0);
        }
    }

    /// Process exactly `step_samples()` samples and return as many, delayed by `delay_samples()`.
    pub fn step(&mut self, samples: &[f32]) -> Result<Vec<f32>> {
        let (b, h, bins) = (self.block_frames, self.geometry.hop, self.geometry.n_bins());
        ensure!(samples.len() == b * h, "Expected {} samples, got {}", b * h, samples.len());
        ensure!(samples.iter().all(|x| x.is_finite()), "Non-finite input audio");
        let warmup = self.lookahead_frames.saturating_sub(self.frame_pos as usize);
        let mut aligned = vec![0.0f32; b * h];
        let mut window = vec![0.0f32; self.geometry.n_fft];
        let mut spec = self.fft.make_output_vec();
        for f in 0..b {
            let raw = &samples[f * h..(f + 1) * h];
            self.raw_fifo.copy_within(h.., 0);
            let n = self.raw_fifo.len();
            self.raw_fifo[n - h..].copy_from_slice(raw);
            aligned[f * h..(f + 1) * h].copy_from_slice(&self.raw_fifo[..h]);

            let pad = self.c_hist.len();
            for (i, w) in window.iter_mut().enumerate() {
                let x = if i < pad { self.c_hist[i] } else { raw[i - pad] };
                *w = x * self.win[i];
            }
            self.c_hist.copy_within(h.., 0);
            self.c_hist[pad - h..].copy_from_slice(raw);
            self.fft.process(&mut window, &mut spec).map_err(|e| anyhow!("{e}"))?;
            let ri: Vec<f32> = spec.iter().flat_map(|c| [c.re, c.im]).collect();
            self.x_fifo.push_back(ri.clone());
            let delayed = (self.x_fifo.len() > self.lookahead_frames).then(|| self.x_fifo.pop_front().unwrap());

            let span = f * bins * 2..(f + 1) * bins * 2;
            self.inputs.get_mut("x_in_ri").unwrap().data[span.clone()].copy_from_slice(&ri);
            let apply = &mut self.inputs.get_mut("x_apply_ri").unwrap().data[span];
            match delayed {
                Some(d) => apply.copy_from_slice(&d),
                None => apply.fill(0.0),
            }
            let half = self.inv_freq.len();
            for (k, inv) in self.inv_freq.iter().enumerate() {
                let angle = (self.frame_pos as f64 * inv) % (2.0 * std::f64::consts::PI);
                self.inputs.get_mut("rope_cos").unwrap().data[f * half + k] = angle.cos() as f32;
                self.inputs.get_mut("rope_sin").unwrap().data[f * half + k] = angle.sin() as f32;
            }
            self.frame_pos += 1;
        }

        let delta = self.infer()?;
        let mut out = aligned;
        let mut bins_c = self.ifft.make_input_vec();
        let mut frame = self.ifft.make_output_vec();
        let scale = 1.0 / self.geometry.n_fft as f32;
        for f in 0..b {
            let d = &delta[f * bins * 2..(f + 1) * bins * 2];
            for (k, c) in bins_c.iter_mut().enumerate() {
                *c = Complex32::new(d[2 * k], d[2 * k + 1]);
            }
            // numpy.fft.irfft ignores the imaginary DC and Nyquist parts.
            bins_c[0].im = 0.0;
            bins_c[bins - 1].im = 0.0;
            self.ifft.process(&mut bins_c, &mut frame).map_err(|e| anyhow!("{e}"))?;
            if f < warmup {
                // No correction yet; the SDK still clips the delayed input.
                out[f * h..(f + 1) * h].iter_mut().for_each(|y| *y = y.clamp(-1.0, 1.0));
                continue;
            }
            for (o, (x, w)) in self.ola.iter_mut().zip(frame.iter().zip(&self.win)) {
                *o += x * scale * w;
            }
            for i in 0..h {
                let y = out[f * h + i] + self.wet * self.ola[i] * self.inv_env[i];
                ensure!(y.is_finite(), "Non-finite model output. Reset before reusing the stream.");
                out[f * h + i] = y.clamp(-1.0, 1.0);
            }
            self.ola.copy_within(h.., 0);
            let n = self.ola.len();
            self.ola[n - h..].fill(0.0);
        }
        Ok(out)
    }

    fn infer(&mut self) -> Result<Vec<f32>> {
        let feeds: Vec<(String, ort::session::SessionInputValue<'_>)> = self
            .inputs
            .iter()
            .chain(self.state.iter())
            .map(|(k, t)| Ok((k.clone(), TensorRef::from_array_view((t.shape.clone(), t.data.as_slice()))?.into())))
            .collect::<Result<_>>()?;
        let result = self.session.run(feeds)?;
        let take = |name: &str| -> Result<Vec<f32>> {
            let (_, data) = result[name].try_extract_tensor::<f32>()?;
            Ok(data.to_vec())
        };
        let delta = take("delta_ri")?;
        for (key, name) in &self.next_state {
            let (_, data) = result[name.as_str()].try_extract_tensor::<f32>()?;
            self.state.get_mut(key).unwrap().data.copy_from_slice(data);
        }
        if !self.full_state {
            // 10 ms graphs return only the newest conv column and K/V entries.
            for i in 0..self.n_layers {
                let cur = take(&format!("u_cur_{i}"))?;
                let conv = self.state.get_mut(&format!("conv_{i}")).unwrap();
                let k = *conv.shape.last().unwrap() as usize;
                for (row, value) in conv.data.chunks_mut(k).zip(cur) {
                    row.copy_within(1.., 0);
                    row[k - 1] = value;
                }
            }
            for j in 0..self.slots.len() {
                let (slot, w) = (self.slots[j], self.windows[j]);
                for which in ["k", "v"] {
                    let cur = take(&format!("{which}_cur_{j}"))?;
                    let cache = self.state.get_mut(&format!("{which}_cache_{j}")).unwrap();
                    let dim = *cache.shape.last().unwrap() as usize;
                    // cache is (bands, kv_heads, w, dim); cur is (bands, kv_heads, 1, dim)
                    for (n, row) in cur.chunks(dim).enumerate() {
                        let at = (n * w + slot) * dim;
                        cache.data[at..at + dim].copy_from_slice(row);
                    }
                }
                self.state.get_mut(&format!("kv_valid_{j}")).unwrap().data[slot] = 1.0;
                self.slots[j] = (slot + 1) % w;
            }
        }
        Ok(delta)
    }

    /// Enhance a whole mono waveform at the native rate, with the delay removed.
    pub fn process(&mut self, native: &[f32]) -> Result<Vec<f32>> {
        self.reset();
        let (h, n) = (self.geometry.hop, native.len());
        let frames = n.div_ceil(h) + self.geometry.flush_frames() + self.lookahead_frames;
        let total = frames.div_ceil(self.block_frames) * self.step_samples();
        let mut padded = native.to_vec();
        padded.resize(total, 0.0);
        let mut out = Vec::with_capacity(total);
        for chunk in padded.chunks(self.step_samples()) {
            out.extend(self.step(chunk)?);
        }
        let delay = self.delay_samples();
        Ok(out[delay..delay + n].to_vec())
    }
}
