---
name: harmochrono
description: Clean noisy speech, split a song into vocals and backing track, or keep or mute one speaker, in audio or video files, locally on CPU with the harmochrono CLI. Use when footage has background noise, wind, room echo or crowd under the voice; before transcribing or captioning noisy speech; when a music track needs an instrumental or karaoke version; or when one voice should be kept or removed from a recording.
---

# HarmoChrono

Local speech and music separation. Accepts audio or video and writes audio or video. Nothing leaves the machine. Models download once from Hugging Face on first use.

## Setup

```bash
python -m pip install --upgrade "harmochrono>=1.2.0"
harmochrono models --json
```

`ffmpeg` and `ffprobe` must be on PATH for video, MP3/M4A output and AAC input. WAV, FLAC and OGG work without them.

## Choose the command

| Goal | Command | Preset |
|---|---|---|
| Remove noise under a voice (vlog, interview, street, phone) | `clean` | `se_base_48k` (fast), `se_pro_48k` (best) |
| Light cleanup for transcription or calls | `clean` | `base`, `pro`, or `base_16k` for ASR |
| Instrumental, karaoke or vocal-only stem from a song | `separate` | `sep_base_48k`, `sep_pro_48k` |
| Keep one person's voice, or remove it | `lock` with `--reference` | `tse_16k` |

Add `--json` to every command. Stdout is then one JSON object with the output paths, `duration_s`, `sample_rate` and processing `seconds`. Progress and warnings go to stderr.

## Recipes

```bash
# Clean the dialogue of a clip and keep its picture (video is copied, not re-encoded)
harmochrono clean interview.mp4 interview_clean.mp4 --model se_pro_48k --json

# Clean a voiceover before transcription or captions
harmochrono clean voiceover.m4a voiceover_clean.wav --model se_base_48k --json

# Music bed without vocals, plus stems for mixing
harmochrono separate song.mp3 --output-dir stems --mix instrumental.wav --vocal-gain 0 --json

# Karaoke version of a music video
harmochrono separate clip.mp4 --output-dir stems --mix karaoke.mp4 --vocal-gain 0 --json

# Keep only the host. The reference is 2-5 s of the host alone; a video file works.
harmochrono lock podcast.mp4 host_only.mp4 --reference host_sample.wav --mode keep --json

# Remove the host and keep everyone else
harmochrono lock podcast.mp4 guests.mp4 --reference host_sample.wav --mode mute --json
```

To cut a reference from a longer file: `ffmpeg -ss 12 -t 4 -i podcast.mp4 -vn host_sample.wav`.

## What to expect

- Output length and timing match the input. The model delay is removed, so the new audio stays in sync with the picture.
- `clean` and `lock` output mono audio at the input's sample rate. Use `--force-48k` with `clean` to always write 48 kHz.
- `separate` writes float stereo WAV stems. `vocals + accompaniment` equals the input. Stems are not clipped, so lower gains before playback when the mix is loud.
- Video outputs (`.mp4`, `.mov`, `.mkv`, `.webm`) need a video input. The picture is copied, so keep the input's container: H.264 from an MP4 cannot go into WebM. Their audio is AAC, except FLAC in MKV and Opus in WebM.
- Speed on a laptop CPU is roughly half of real time: about 5 minutes for a 10-minute file. On an NVIDIA GPU, `--device cuda` is much faster.
- Lower `--level` (0-100, default 100) to keep some room tone when the cleaned voice sounds dry.
- Voice Lock can leak other voices in reverberant rooms. Do not use it to verify identity.

## License

The code is Apache-2.0. The pretrained weights are **CC BY-NC-SA 4.0: non-commercial use only**. Before using the output in paid, client or monetized work, tell the user and let them decide. See `WEIGHTS_LICENSE.md` in the repository.
