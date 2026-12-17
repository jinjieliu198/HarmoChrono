//! Framing shared with the Python SDK (`harmochrono/audio.py`).

use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub hop: usize,
}

impl Geometry {
    pub const FULLBAND: Self = Self { sample_rate: 48_000, n_fft: 2048, hop: 480 };
    pub const WIDEBAND: Self = Self { sample_rate: 16_000, n_fft: 640, hop: 160 };

    pub fn for_rate(rate: u32) -> Option<Self> {
        [Self::FULLBAND, Self::WIDEBAND].into_iter().find(|g| g.sample_rate == rate)
    }

    pub fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    pub fn pad_left(&self) -> usize {
        self.n_fft - self.hop
    }

    pub fn flush_frames(&self) -> usize {
        self.pad_left().div_ceil(self.hop)
    }

    /// Periodic Hann window.
    pub fn hann(&self) -> Vec<f32> {
        (0..self.n_fft)
            .map(|n| (0.5 - 0.5 * (2.0 * PI * n as f64 / self.n_fft as f64).cos()) as f32)
            .collect()
    }

    /// 1 / sum of squared windows over one hop, for exact overlap-add.
    pub fn inverse_envelope(&self) -> Vec<f32> {
        let w: Vec<f64> = self.hann().iter().map(|&x| x as f64).collect();
        let mut env = vec![0.0f64; self.hop];
        for start in (0..self.n_fft).step_by(self.hop) {
            for (i, x) in w[start..(start + self.hop).min(self.n_fft)].iter().enumerate() {
                env[i] += x * x;
            }
        }
        env.iter().map(|e| (1.0 / e) as f32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_reconstructs() {
        for g in [Geometry::FULLBAND, Geometry::WIDEBAND] {
            let w = g.hann();
            let inv = g.inverse_envelope();
            // Every output sample sums n_fft / hop squared windows.
            for i in 0..g.hop {
                let s: f32 = (i..g.n_fft).step_by(g.hop).map(|k| w[k] * w[k]).sum();
                assert!((s * inv[i] - 1.0).abs() < 1e-5);
            }
        }
    }
}
