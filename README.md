<div align="center">

<img src="media-kit/web/mark.svg" width="78" height="78" alt="">

# HarmoChrono

**Clean speech, separate vocals from music, or keep one speaker in a conversation.**

[![Live Browser Demo](https://img.shields.io/badge/Live%20Demo-WebGPU%20%2F%20WASM%20Space-10b981?logo=huggingface)](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging%20Face-HarmoChrono-f59e0b?logo=huggingface)](https://huggingface.co/VoVanPhuc/HarmoChrono)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-blue.svg)](LICENSE)
[![Weights License](https://img.shields.io/badge/Research%20Weights-CC--BY--NC--SA--4.0-orange.svg)](WEIGHTS_LICENSE.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

**[Try Studio in your browser](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU)** · **[Install the Chrome extension](chrome_extension/README.md)** · [Python quick start](#python-quick-start) · [Core ML for Apple devices](integrations/coreml/README.md) · [Benchmarks](docs/BENCHMARKS.md)

[![Play the 1:08 HarmoChrono Studio demo with Voice Clean, Voice Lock and Music Splitter.](media-kit/preview.png)](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@2207c399edbf818e5782fa1e91decdc3b2c8cbbb/media-kit/demo.mp4)

[Watch the 1:08 demo](https://cdn.jsdelivr.net/gh/vovanphuc/HarmoChrono@2207c399edbf818e5782fa1e91decdc3b2c8cbbb/media-kit/demo.mp4) · [Samples](media-kit/README.md#hugging-face-samples)

</div>

## HarmoChrono Studio

Use the [Chrome extension v1.1.0](chrome_extension/README.md) on a playing tab, or open the [browser demo](https://huggingface.co/spaces/VoVanPhuc/HarmoChrono-WebGPU) to hear **20 examples** and process your own files. Audio stays on your device. Studio downloads [v1.2 model weights](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/7e4eb9ac9a3d1306b8dbe00a8eda789929dd2e9b) on demand and runs them locally with WebGPU or WebAssembly.

| Tool | What you can do | Audio |
|---|---|---|
| **Voice Clean** | Reduce background noise on calls or isolate speech for transcription. | 48 or 16 kHz mono |
| **Music Splitter** | Solo the vocals, play the backing track, or adjust both levels for karaoke. | 48 kHz stereo |
| **Voice Lock** | Give Studio a short voice sample to keep or mute that speaker during overlapping speech. | 16 kHz mono |

In Chrome, use **Hold to hear original** for an instant comparison or replay the last five seconds. In **Files**, compare tracks and export WAVs. The browser demo also supports microphone recordings.

## Python quick start

The [Python SDK](https://pypi.org/project/harmochrono/) runs all nine presets locally without PyTorch. Upgrade to 1.2.0 or later for the new speech enhancement presets, Music Splitter and Voice Lock.

```bash
python -m pip install --upgrade "harmochrono>=1.2.0"
harmochrono clean noisy.wav clean.wav --model se_base_48k
harmochrono separate song.wav --output-dir stems/
harmochrono lock meeting.wav speaker.wav --reference voice.wav --mode keep
```

Use `harmochrono models` to list presets and `harmochrono bench --model sep_base_48k --device cpu` to measure your device.

With `ffmpeg` installed, the CLI also reads and writes video and compressed audio. `harmochrono clean interview.mp4 clean.mp4` replaces the audio and copies the picture. Add `--json` for a machine-readable result. Coding and video agents can load the [HarmoChrono skill](skills/harmochrono/SKILL.md).

For LiveKit Agents, install the [LiveKit plugin](https://pypi.org/project/livekit-plugins-harmochrono/) with `python -m pip install --upgrade "livekit-plugins-harmochrono>=1.2.0"`. It includes the SDK and supports speech enhancement and Voice Lock.

[Python examples](docs/USAGE.md#music-and-speaker-selection) · [Streaming API](docs/STREAMING.md) · [CLI and GPU examples](docs/USAGE.md) · [Pipecat](integrations/pipecat/harmochrono_filter.py) · [LiveKit Agents](integrations/livekit/livekit-plugins-harmochrono/README.md) · [Microphone example](examples/stream_microphone.py)

## Performance at a glance

| Task | Measured result | Test conditions |
|---|---|---|
| Voice isolation | **5.68 ms** median per 10 ms hop | Base 48 kHz, INT8, 4 CPU threads |
| Voice Clean | **0.651 RTF** · **7.15 ms** p95 per hop | 48 kHz, Chrome 144, RTX 3060, WebGPU FP32, 60 s |
| Music Splitter | **7.30 dB** vocals · **14.00 dB** backing | Base, median cSDR on 50 MUSDB18-HQ test songs |
| Voice Lock | **8.82 dB** English · **6.83 dB** Vietnamese | Keep mode, SI-SDR on 12 development pairs per language at 0 dB |

An RTF below 1 means processing keeps up with playback on average. Browser buffering adds latency. Check **Settings → Device → Benchmark** in the extension to test your hardware.

[Full results, latency and model comparisons](docs/BENCHMARKS.md) · [Chrome on Ubuntu](chrome_extension/README.md#chrome-on-ubuntu-runs-on-cpu)

## Architecture

![HarmoChrono Pro processes a microphone signal in five stages, from a 10 ms hop through frequency bands, temporal blocks and complex correction to 48 kHz audio.](media-kit/architecture.gif)

[Interactive diagram](media-kit/README.md#architecture) · [Inside the streaming model](docs/USAGE.md#architecture) · [Model source](harmochrono/modeling_torch.py)

## Licensing & Attribution

- [Apache 2.0](LICENSE) covers the source code, runtime and integrations.
- [CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md) covers the pretrained HarmoChrono weights. See the [model card](https://huggingface.co/VoVanPhuc/HarmoChrono/tree/7e4eb9ac9a3d1306b8dbe00a8eda789929dd2e9b) for the speaker encoder and individual artifacts.

> [!NOTE]
> 🚀 **Commercial Use Roadmap** — For the next release, we aim to retrain HarmoChrono from scratch using only commercially permissible datasets, with the goal of making the new model weights available for both personal and commercial use.

<details>
<summary>Acknowledgements and citation</summary>

HarmoChrono's streaming band-split architecture and evaluation protocol build on ideas from the broader speech enhancement and sequence-modeling community, including **BSRNN** (Yu et al.), **BS-RoFormer** (Lu et al.), **Mamba / Structured State-Space Models** (Gu & Dao), and the **Inworld Voice Isolator** / VIBE benchmark. Thanks also to the maintainers of the **DNS Challenge**, **EARS**, **LibriSpeech**, **ONNX Runtime**, **LiveKit Agents**, and **Pipecat** ecosystems.

```bibtex
@misc{harmochrono2026,
  title  = {HarmoChrono: Compact 48 kHz Causal Voice Isolation via Multi-Pole X-SSM, Sparse Pyramid Attention, and Protected INT8 Quantization},
  author = {HarmoChrono Contributors},
  year   = {2026},
  url    = {https://github.com/vovanphuc/HarmoChrono}
}
```

</details>
