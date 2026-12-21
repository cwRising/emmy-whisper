// Whisper log-mel front end: a CPU reference in C++ that matches openai/whisper's log_mel_spectrogram,
// shared by the C ABI (ctypes), the CLI tool and the CUDA extension (which takes its mel filters from here).
#pragma once

#include <cstddef>
#include <vector>

namespace ew {

constexpr int kSampleRate = 16000;
constexpr int kNFFT = 400;                 // 25 ms window
constexpr int kHop = 160;                  // 10 ms hop
constexpr int kNBins = kNFFT / 2 + 1;      // 201 frequency bins
constexpr int kChunkSamples = 30 * kSampleRate;  // 480000: Whisper always sees 30 s
constexpr int kFrames = kChunkSamples / kHop;    // 3000 frames (the STFT's last frame is dropped)

// Slaney-scale, Slaney-normalized triangular filters, as librosa.filters.mel(sr=16000, n_fft=400, n_mels=n_mels).
// Row-major [n_mels][kNBins].
std::vector<float> mel_filters(int n_mels);

// Periodic Hann window of length kNFFT, as torch.hann_window(400).
std::vector<float> hann_window();

// Zero-pad or trim `audio` to 30 s, then compute the normalized log-mel spectrogram.
// Writes n_mels * kFrames floats, row-major [n_mels][kFrames], into `out`.
void log_mel_spectrogram(const float* audio, std::size_t len, int n_mels, float* out);

}  // namespace ew

extern "C" {
// C ABI for ctypes. Returns 0 on success, -1 on a bad argument.
int ew_log_mel(const float* audio, std::size_t len, int n_mels, float* out);
int ew_mel_filters(int n_mels, float* out);
int ew_frames(void);
int ew_bins(void);
}
