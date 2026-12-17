//! Model files from Hugging Face, sharing the Python SDK's cache.

use std::path::PathBuf;

use anyhow::{Result, bail};

pub const REPO_ID: &str = "VoVanPhuc/HarmoChrono";

/// Speech presets the engine runs today, as (name, sample rate).
pub const SPEECH_PRESETS: [(&str, u32); 6] = [
    ("base", 48_000),
    ("pro", 48_000),
    ("base_16k", 16_000),
    ("pro_16k", 16_000),
    ("se_base_48k", 48_000),
    ("se_pro_48k", 48_000),
];

/// Download (or reuse) the INT8 10 ms graph of a speech preset.
pub fn speech_model(preset: &str) -> Result<PathBuf> {
    if !SPEECH_PRESETS.iter().any(|(name, _)| *name == preset) {
        bail!("Unknown speech preset {preset}");
    }
    let api = hf_hub::api::sync::Api::new()?;
    Ok(api.model(REPO_ID.to_string()).get(&format!("{preset}/model_int8.onnx"))?)
}
