"""Compare the Rust engine with the Python SDK on one file.

    python desktop/scripts/parity.py samples/03_baby_crying/raw.wav --model se_base_48k --variant fp32

Run from the repository root after `cargo build --release` in desktop/. Both outputs are
quantized to 16-bit PCM. FP32 graphs should agree within a few LSB; INT8 graphs differ
more because the two ONNX Runtime builds use different integer kernels.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from harmochrono import VoiceIsolator

ap = argparse.ArgumentParser()
ap.add_argument("input")
ap.add_argument("--model", default="se_base_48k")
ap.add_argument("--variant", default="fp32", choices=["fp32", "int8"])
ap.add_argument("--min-snr", type=float, default=None, help="Exit 1 below this SNR in dB")
args = ap.parse_args()

iso = VoiceIsolator.from_pretrained(args.model, variant=args.variant, device="cpu")
wav, sr = sf.read(args.input, dtype="float32")
if wav.ndim > 1:
    wav = wav.mean(axis=1)
if sr != iso.sample_rate:
    sys.exit(f"Use a {iso.sample_rate} Hz file for {args.model}")
ref = np.round(np.clip(iso.process_array(wav, sr), -1, 1) * 32767) / 32767

with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "rust.wav"
    harmo = Path(__file__).parents[1] / "target/release/harmo"
    subprocess.run([str(harmo), "clean", args.input, str(out), "--onnx", str(iso.onnx_path)], check=True)
    got, _ = sf.read(out, dtype="float32")

if len(got) != len(ref):
    sys.exit(f"Length mismatch: Rust {len(got)}, SDK {len(ref)}")
err = ref - got
snr = 10 * np.log10((ref**2).sum() / max((err**2).sum(), 1e-20))
print(f"{args.model} {args.variant}: max diff {np.abs(err).max() * 32767:.1f} LSB, SNR {snr:.1f} dB")
if args.min_snr is not None and snr < args.min_snr:
    sys.exit(1)
