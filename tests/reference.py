"""An independent NumPy/librosa port of openai/whisper's log_mel_spectrogram, to test the native code against."""

import librosa
import numpy as np

N_FFT, HOP, N_SAMPLES = 400, 160, 480000


def log_mel_reference(audio: np.ndarray, n_mels: int = 80) -> np.ndarray:
    x = np.zeros(N_SAMPLES, dtype=np.float64)
    x[: min(len(audio), N_SAMPLES)] = audio[:N_SAMPLES]
    x = np.pad(x, N_FFT // 2, mode="reflect")                      # torch.stft(center=True)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic Hann
    n_frames = 1 + (len(x) - N_FFT) // HOP
    frames = np.stack([x[t * HOP: t * HOP + N_FFT] * window for t in range(n_frames)])
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2               # [3001, 201]
    power = power[:-1].T                                            # drop the last frame -> [201, 3000]
    mel = librosa.filters.mel(sr=16000, n_fft=N_FFT, n_mels=n_mels) @ power
    log_spec = np.log10(np.maximum(mel, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)
