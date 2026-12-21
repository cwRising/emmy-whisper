"""Check the CUDA log-mel kernel against Hugging Face's WhisperFeatureExtractor and the C++ reference, and time it.

    make && pip install -e . --no-build-isolation
    python scripts/check_frontend.py --n-mels 80 --batch 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emmy_whisper import native
from emmy_whisper.common import environment
from emmy_whisper.frontend import log_mel_cuda


def clips(args):
    if args.synthetic:
        rng = np.random.default_rng(0)
        return [(0.1 * rng.standard_normal(int(16000 * s))).astype(np.float32) for s in rng.uniform(3, 30, args.limit)]
    from datasets import load_dataset

    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    return [np.asarray(r["audio"]["array"], dtype=np.float32) for r in ds.select(range(min(args.limit, len(ds))))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-mels", type=int, default=80, choices=[80, 128])
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--synthetic", action="store_true", help="random audio instead of LibriSpeech (no download)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    from transformers import WhisperFeatureExtractor

    hf = WhisperFeatureExtractor(feature_size=args.n_mels)
    audio = clips(args)
    errs_hf, errs_cpp = [], []
    for a in audio:
        gpu = log_mel_cuda(a, args.n_mels).cpu().numpy()
        ref_hf = hf(a, sampling_rate=16000, return_tensors="np").input_features[0]
        errs_hf.append(float(np.abs(gpu - ref_hf).max()))
        try:
            errs_cpp.append(float(np.abs(gpu - native.log_mel(a, args.n_mels)).max()))
        except FileNotFoundError:
            pass
    print(f"max |CUDA - HF|  over {len(audio)} clips: {max(errs_hf):.2e}")
    if errs_cpp:
        print(f"max |CUDA - C++| over {len(audio)} clips: {max(errs_cpp):.2e}")

    # Throughput: HF extractor on CPU (as used in the default pipeline) vs the CUDA kernel on a padded batch.
    batch = [audio[i % len(audio)] for i in range(args.batch)]
    t0 = time.perf_counter()
    hf(batch, sampling_rate=16000, return_tensors="np")
    hf_s = time.perf_counter() - t0
    padded = np.zeros((args.batch, 480000), dtype=np.float32)
    for i, a in enumerate(batch):
        padded[i, : min(len(a), 480000)] = a[:480000]
    x = torch.from_numpy(padded).cuda()
    for _ in range(3):
        log_mel_cuda(x, args.n_mels)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        log_mel_cuda(x, args.n_mels)
    torch.cuda.synchronize()
    gpu_s = (time.perf_counter() - t0) / 20
    print(f"batch {args.batch}: HF CPU {hf_s * 1e3:.1f} ms, CUDA {gpu_s * 1e3:.2f} ms ({hf_s / gpu_s:.0f}x)")

    out = Path(args.out or f"results/frontend_{args.n_mels}mel_b{args.batch}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "environment": environment(), "meta": {"stage": "frontend", "n_mels": args.n_mels, "batch": args.batch},
        "max_abs_err_vs_hf": max(errs_hf), "max_abs_err_vs_cpp": max(errs_cpp) if errs_cpp else None,
        "hf_cpu_ms": hf_s * 1e3, "cuda_ms": gpu_s * 1e3,
    }, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
