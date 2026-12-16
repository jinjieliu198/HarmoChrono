"""Video and compressed audio through ffmpeg, with a stub model."""

import json
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from harmochrono import VoiceIsolator, cli, media

ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")


class Halve:
    """Stand-in for VoiceIsolator: halves the input and keeps its rate and length."""

    task = "clean"
    default_preset = "pro"
    block_frames = 1
    is_block_mode = cuda_graph_enabled = use_cuda_iobinding = False
    active_provider = "CPUExecutionProvider"
    algorithmic_delay_ms = 0.0

    def process_file_streaming(self, src, dst, **kwargs):
        wav, rate = sf.read(str(src), dtype="float32")
        wav = wav.mean(axis=1) if wav.ndim > 1 else wav
        sf.write(str(dst), wav / 2, rate, subtype="PCM_16")
        return {"input_frames": len(wav), "input_rate": rate, "output_frames": len(wav), "output_rate": rate}


@pytest.fixture
def stub(monkeypatch):
    monkeypatch.setattr(VoiceIsolator, "from_pretrained", classmethod(lambda cls, *a, **kw: Halve()))


def make_video(path, seconds=1.0):
    tone = 0.4 * np.sin(2 * np.pi * 440 * np.arange(int(48000 * seconds)) / 48000)
    sf.write(str(path.with_suffix(".src.wav")), tone.astype("f"), 48000)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=25",
         "-i", str(path.with_suffix(".src.wav")), "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(path)],
        check=True,
    )
    return path


def rms(path, tmp_path):
    wav, _ = sf.read(str(media.decode(path, tmp_path)))
    return float(np.sqrt(np.mean(wav**2)))


def test_decode_keeps_native_audio(tmp_path):
    path = tmp_path / "a.wav"
    sf.write(str(path), np.zeros(480, "f"), 48000)
    assert media.decode(path, tmp_path) == path


@ffmpeg
def test_clean_video_keeps_picture(stub, tmp_path, capsys):
    src = make_video(tmp_path / "in.mp4")
    out = tmp_path / "out.mp4"
    assert cli.main(["clean", str(src), str(out), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["output"] == str(out) and result["duration_s"] == pytest.approx(1.0, abs=0.05)
    assert media.has_video_stream(out)
    assert rms(out, tmp_path) == pytest.approx(rms(src, tmp_path) / 2, rel=0.05)


@ffmpeg
def test_compressed_audio_output(stub, tmp_path):
    src = make_video(tmp_path / "in.mp4")
    out = tmp_path / "voice.mp3"
    assert cli.main(["clean", str(src), str(out)]) == 0
    assert not media.has_video_stream(out)
    assert sf.info(str(out)).duration == pytest.approx(1.0, abs=0.1)


@ffmpeg
def test_video_output_needs_video_input(stub, tmp_path, capsys):
    src = tmp_path / "in.wav"
    sf.write(str(src), np.zeros(4800, "f"), 48000)
    with pytest.raises(SystemExit):
        cli.main(["clean", str(src), str(tmp_path / "out.mp4")])
    assert "needs a video input" in capsys.readouterr().err


def test_models_json(capsys):
    assert cli.main(["models", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["models"]
    assert {"name": "tse_16k", "task": "lock", "sample_rate": 16000, "channels": "mono"} in rows
