"""Use ffmpeg for audio inside video files and formats libsndfile cannot handle."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import soundfile as sf

# Containers that carry a picture. Their audio is replaced and the video is copied.
VIDEO_SUFFIXES = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi"}
_NATIVE = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".caf", ".w64", ".rf64"}


def _ffmpeg(tool="ffmpeg"):
    path = shutil.which(tool)
    if path is None:
        raise ValueError(f"Install {tool} to process video and compressed audio files")
    return path


def _run(*args):
    result = subprocess.run(
        [_ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(f"ffmpeg failed: {result.stderr.strip()[-500:]}")


def is_video(path):
    return Path(path).suffix.lower() in VIDEO_SUFFIXES


def writable(path):
    """True when soundfile writes this suffix without ffmpeg."""
    return Path(path).suffix.lower() in _NATIVE


def has_video_stream(path):
    out = subprocess.run(
        [_ffmpeg("ffprobe"), "-v", "error", "-select_streams", "v", "-show_entries", "stream=index",
         "-of", "json", str(path)],
        capture_output=True,
        text=True,
    )
    return out.returncode == 0 and bool(json.loads(out.stdout or "{}").get("streams"))


def decode(path, folder):
    """Return a path soundfile can read. Extract the first audio stream when needed."""
    path = Path(path)
    if not is_video(path):
        try:
            sf.info(str(path))
            return path
        except sf.LibsndfileError:
            pass
    wav = Path(folder) / f"{path.stem}.decoded.wav"
    try:
        _run("-i", path, "-map", "0:a:0", "-vn", "-c:a", "pcm_f32le", wav)
    except ValueError as exc:
        raise ValueError(f"No readable audio stream in {path.name}") from exc
    return wav


def encode(wav, dst, video_source=None):
    """Write processed audio to any ffmpeg format. Video outputs copy the source picture."""
    dst = Path(dst)
    staging = dst.with_name(f".{dst.stem}.partial{dst.suffix}")
    if is_video(dst):
        if video_source is None or not has_video_stream(video_source):
            raise ValueError(f"{dst.name} needs a video input to copy the picture from")
        # Copy the picture and metadata. Only the audio track changes.
        args = ["-i", video_source, "-i", wav, "-map", "0:v", "-map", "1:a:0",
                "-c:v", "copy", "-map_metadata", "0"]
        args += {
            ".webm": ["-c:a", "libopus", "-b:a", "160k"],
            ".mkv": ["-c:a", "flac"],
        }.get(dst.suffix.lower(), ["-c:a", "aac", "-b:a", "256k"])
        if dst.suffix.lower() in (".mp4", ".m4v", ".mov"):
            args += ["-movflags", "+faststart"]
    else:
        args = ["-i", wav]
    try:
        try:
            _run(*args, staging)
        except ValueError as exc:
            if not is_video(dst):
                raise
            # The picture is copied, so the container must accept the source codec.
            raise ValueError(
                f"Could not copy the video of {Path(video_source).name} into {dst.suffix}. "
                f"Use the input's container ({Path(video_source).suffix})."
            ) from exc
        staging.replace(dst)
    finally:
        staging.unlink(missing_ok=True)
    return dst
