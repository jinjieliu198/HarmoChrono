//! `harmo`: run HarmoChrono models from the command line.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use harmochrono_engine::{VoiceIsolator, audio, hub};

#[derive(Parser)]
#[command(version, about = "Clean speech with HarmoChrono models")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List speech presets.
    Models,
    /// Reduce noise in a WAV file at the model's sample rate.
    Clean {
        input: PathBuf,
        output: PathBuf,
        /// Preset to download from Hugging Face.
        #[arg(long, default_value = "se_base_48k")]
        model: String,
        /// Local .onnx file instead of a preset.
        #[arg(long)]
        onnx: Option<PathBuf>,
        /// Suppression level, 0 to 100.
        #[arg(long, default_value_t = 100.0)]
        level: f32,
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Models => {
            for (name, rate) in hub::SPEECH_PRESETS {
                println!("{name:16} clean      {rate} Hz mono");
            }
        }
        Cmd::Clean { input, output, model, onnx, level, threads } => {
            if !input.is_file() {
                bail!("input file not found: {}", input.display());
            }
            let path = match onnx {
                Some(path) => path,
                None => hub::speech_model(&model)?,
            };
            let mut iso = VoiceIsolator::from_onnx(&path, threads)?;
            iso.set_level(level);
            let (wav, rate) = audio::read_mono(&input)?;
            if rate != iso.sample_rate() {
                bail!("{} is {rate} Hz; this model needs {} Hz (resampling is not implemented yet)", input.display(), iso.sample_rate());
            }
            let start = Instant::now();
            let out = iso.process(&wav)?;
            let seconds = start.elapsed().as_secs_f64();
            audio::write_mono(&output, &out, rate)?;
            let duration = out.len() as f64 / rate as f64;
            println!(
                "{} -> {} ({duration:.2}s @ {rate} Hz) in {seconds:.2}s (RTF={:.3})",
                input.display(),
                output.display(),
                seconds / duration.max(1e-6)
            );
        }
    }
    Ok(())
}
