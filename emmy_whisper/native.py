"""ctypes bindings to the C/C++ front end in csrc/ (build it with `make`)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

_LIB = None
N_FRAMES, N_BINS, SAMPLE_RATE = 3000, 201, 16000


def _lib():
    global _LIB
    if _LIB is None:
        path = Path(os.environ.get("EW_FRONT_LIB", Path(__file__).resolve().parents[1] / "build" / "libewfront.so"))
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run `make` in the repository root")
        lib = ctypes.CDLL(str(path))
        f32p = ctypes.POINTER(ctypes.c_float)
        lib.ew_log_mel.argtypes = [f32p, ctypes.c_size_t, ctypes.c_int, f32p]
        lib.ew_mel_filters.argtypes = [ctypes.c_int, f32p]
        _LIB = lib
    return _LIB


def _ptr(a: np.ndarray):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def log_mel(audio: np.ndarray, n_mels: int = 80) -> np.ndarray:
    """Whisper log-mel spectrogram of 16 kHz mono audio, [n_mels, 3000] float32 (C++ reference)."""
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    out = np.empty((n_mels, N_FRAMES), dtype=np.float32)
    if _lib().ew_log_mel(_ptr(audio), audio.size, n_mels, _ptr(out)) != 0:
        raise ValueError("ew_log_mel failed")
    return out


def mel_filters(n_mels: int = 80) -> np.ndarray:
    out = np.empty((n_mels, N_BINS), dtype=np.float32)
    if _lib().ew_mel_filters(n_mels, _ptr(out)) != 0:
        raise ValueError("ew_mel_filters failed")
    return out
