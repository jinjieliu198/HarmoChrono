# HarmoChrono Desktop

A cross-platform desktop app for HarmoChrono, built like [Zeron](https://zeron.sh): a Rust engine and a
[zgx](https://github.com/zeronsh/zgx) window with a hot-reloading Luau interface. macOS comes first, then
Linux and Windows.

| Path | What it is |
|---|---|
| `crates/engine` | Streaming runtime ported from `harmochrono/runtime.py`: STFT, recurrent state, overlap-add, delay removal. Runs the ONNX graphs with ONNX Runtime through `ort`. |
| `crates/cli` | `harmo`, the engine on the command line. |
| `scripts/parity.py` | Checks the engine against the Python SDK. |

## Status

- Voice Clean on WAV files at the model's rate: `base`, `pro`, `base_16k`, `pro_16k`, `se_base_48k`, `se_pro_48k`.
- Next: resampling and more input formats, Music Splitter, Voice Lock, then the zgx app.

## Build and check

```bash
cd desktop
cargo build --release
./target/release/harmo clean ../samples/03_baby_crying/raw.wav clean.wav --model se_base_48k
cd .. && python desktop/scripts/parity.py samples/03_baby_crying/raw.wav --variant fp32 --min-snr 70
```

Models download from Hugging Face into the same cache as the Python SDK. The pretrained weights are
CC BY-NC-SA 4.0, for non-commercial use only.
