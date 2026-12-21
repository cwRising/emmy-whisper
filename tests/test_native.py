"""Native front end vs an independent NumPy/librosa reference. Runs on CPU: `make test`."""

import struct
import sys
import wave
from pathlib import Path

import librosa
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from emmy_whisper import native
from reference import log_mel_reference

RNG = np.random.default_rng(0)


def speechlike(seconds: float) -> np.ndarray:
    """A chirp plus harmonics plus noise: broadband enough to exercise every mel band."""
    t = np.arange(int(seconds * 16000)) / 16000
    f0 = 120 + 80 * np.sin(2 * np.pi * 0.7 * t)
    sig = sum(np.sin(2 * np.pi * h * np.cumsum(f0) / 16000) / h for h in range(1, 12))
    return (0.3 * sig / np.abs(sig).max() + 0.01 * RNG.standard_normal(t.size)).astype(np.float32)


@pytest.mark.parametrize("n_mels", [80, 128])
def test_mel_filters_match_librosa(n_mels):
    np.testing.assert_allclose(native.mel_filters(n_mels), librosa.filters.mel(sr=16000, n_fft=400, n_mels=n_mels),
                               rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("n_mels,seconds", [(80, 7.3), (128, 30.0), (80, 41.0)])  # padded, exact, trimmed
def test_log_mel_matches_reference(n_mels, seconds):
    audio = speechlike(seconds)
    got, want = native.log_mel(audio, n_mels), log_mel_reference(audio, n_mels)
    assert got.shape == (n_mels, 3000)
    np.testing.assert_allclose(got, want, atol=2e-4)


def test_silence_is_floor():
    out = native.log_mel(np.zeros(16000, dtype=np.float32))
    np.testing.assert_allclose(out, (-10 + 4) / 4)  # log10(1e-10) everywhere, max - 8 is below it


def write_wav(path, samples, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels), w.setsampwidth(width), w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(np.clip(s, -1, 1) * 32767)) for s in samples))


def test_cli_roundtrip(tmp_path):
    """C WAV reader + C++ log-mel through the CLI tool, stereo input mixed down to mono."""
    import subprocess

    audio = speechlike(5.0)
    stereo = np.repeat(audio, 2)  # identical channels -> mixdown equals the mono signal
    wav, npy = tmp_path / "a.wav", tmp_path / "a.npy"
    write_wav(wav, stereo, channels=2)
    cli = Path(__file__).resolve().parents[1] / "build" / "ew_logmel"
    subprocess.run([str(cli), str(wav), str(npy)], check=True, capture_output=True)
    quantized = np.trunc(np.clip(audio, -1, 1) * 32767) / 32768  # exactly what write_wav stores and the reader returns
    np.testing.assert_allclose(np.load(npy), log_mel_reference(quantized.astype(np.float32)), atol=2e-4)
