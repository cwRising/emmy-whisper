# Changelog

## Unreleased

- One-shot GPU machine setup (`scripts/setup_gpu_box.sh`) and a Docker image with CUDA 12.8 and Python 3.12
- Issue and pull request templates; architecture notes; contributing guide
- Project logo and light/dark README banner

## 0.1.0 (2026-12-21)

- Test harness for compiling Whisper with eager, Inductor and Emmy: whole encoder, single blocks, end-to-end
  transcription, per-language FLEURS evaluation
- Native front end: C WAV reader, C++ log-mel reference, `ew_logmel` CLI, CUDA log-mel kernel with PyTorch binding
- Tests: native code against an independent NumPy/librosa port of Whisper's preprocessing; CUDA kernel code run on
  CPU against the C++ reference; both in CI
- No GPU results yet
