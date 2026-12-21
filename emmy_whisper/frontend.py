"""Whisper log-mel features on the GPU (csrc/logmel_kernel.cu), with Hugging Face's CPU extractor as fallback.

Uses the installed extension (`pip install -e . --no-build-isolation`) or, failing that, builds it once with
torch.utils.cpp_extension.load.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

CSRC = Path(__file__).resolve().parents[1] / "csrc"


@lru_cache(maxsize=1)
def cuda_ext():
    try:
        from emmy_whisper import _logmel_cuda

        return _logmel_cuda
    except ImportError:
        from torch.utils.cpp_extension import load

        return load(
            name="ew_logmel_cuda",
            sources=[str(CSRC / f) for f in ("logmel_ext.cpp", "logmel_kernel.cu", "logmel.cpp")],
            extra_include_paths=[str(CSRC)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=["-O3", "-std=c++17"],
            verbose=False,
        )


def log_mel_cuda(audio, n_mels: int = 80, device: str = "cuda") -> torch.Tensor:
    """[N] or [B, N] 16 kHz audio (NumPy or tensor) -> [n_mels, 3000] or [B, n_mels, 3000] float32 on the GPU."""
    t = torch.as_tensor(audio, dtype=torch.float32, device=device)
    return cuda_ext().log_mel(t, n_mels)


class GpuFeatureExtractor:
    """Drop-in for `processor(audio, sampling_rate=16000, return_tensors="pt").input_features`."""

    def __init__(self, n_mels: int, dtype: torch.dtype, device: str = "cuda"):
        self.n_mels, self.dtype, self.device = n_mels, dtype, device

    def __call__(self, audio) -> torch.Tensor:
        return log_mel_cuda(audio, self.n_mels, self.device).unsqueeze(0).to(self.dtype)
