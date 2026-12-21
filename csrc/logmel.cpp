#include "logmel.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ew {
namespace {

constexpr double kPi = 3.14159265358979323846;

// Slaney mel scale (librosa htk=False): linear below 1 kHz, logarithmic above.
constexpr double kFSp = 200.0 / 3.0;
constexpr double kMinLogHz = 1000.0;
constexpr double kMinLogMel = kMinLogHz / kFSp;  // 15
const double kLogStep = std::log(6.4) / 27.0;

double hz_to_mel(double hz) { return hz >= kMinLogHz ? kMinLogMel + std::log(hz / kMinLogHz) / kLogStep : hz / kFSp; }
double mel_to_hz(double mel) { return mel >= kMinLogMel ? kMinLogHz * std::exp(kLogStep * (mel - kMinLogMel)) : kFSp * mel; }

// torch.stft(center=True) pads by n_fft/2 on each side in reflect mode (the edge sample is not repeated).
float reflect_at(const std::vector<float>& x, long i) {
    const long n = static_cast<long>(x.size());
    if (i < 0) i = -i;
    if (i >= n) i = 2 * (n - 1) - i;
    return x[static_cast<std::size_t>(i)];
}

}  // namespace

std::vector<float> mel_filters(int n_mels) {
    std::vector<double> fft_freqs(kNBins), mel_f(n_mels + 2);
    for (int k = 0; k < kNBins; ++k) fft_freqs[k] = static_cast<double>(k) * kSampleRate / kNFFT;
    const double lo = hz_to_mel(0.0), hi = hz_to_mel(kSampleRate / 2.0);
    for (int i = 0; i < n_mels + 2; ++i) mel_f[i] = mel_to_hz(lo + (hi - lo) * i / (n_mels + 1));

    std::vector<float> w(static_cast<std::size_t>(n_mels) * kNBins, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
        const double left = mel_f[m], center = mel_f[m + 1], right = mel_f[m + 2];
        const double enorm = 2.0 / (right - left);
        for (int k = 0; k < kNBins; ++k) {
            const double lower = (fft_freqs[k] - left) / (center - left);
            const double upper = (right - fft_freqs[k]) / (right - center);
            w[static_cast<std::size_t>(m) * kNBins + k] = static_cast<float>(std::max(0.0, std::min(lower, upper)) * enorm);
        }
    }
    return w;
}

std::vector<float> hann_window() {
    std::vector<float> w(kNFFT);
    for (int n = 0; n < kNFFT; ++n) w[n] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * n / kNFFT));
    return w;
}

void log_mel_spectrogram(const float* audio, std::size_t len, int n_mels, float* out) {
    std::vector<float> x(kChunkSamples, 0.0f);
    std::copy(audio, audio + std::min<std::size_t>(len, kChunkSamples), x.begin());

    const std::vector<float> window = hann_window();
    const std::vector<float> filters = mel_filters(n_mels);
    std::vector<double> cos_t(kNFFT), sin_t(kNFFT);
    for (int i = 0; i < kNFFT; ++i) {
        cos_t[i] = std::cos(2.0 * kPi * i / kNFFT);
        sin_t[i] = std::sin(2.0 * kPi * i / kNFFT);
    }

    std::vector<double> frame(kNFFT), power(kNBins);
    float global_max = -INFINITY;
    for (int t = 0; t < kFrames; ++t) {
        const long start = static_cast<long>(t) * kHop - kNFFT / 2;
        for (int n = 0; n < kNFFT; ++n) frame[n] = static_cast<double>(reflect_at(x, start + n)) * window[n];
        // Direct DFT: 201 bins x 400 taps per frame. A reference, not a fast path; the CUDA kernel is the fast path.
        for (int k = 0; k < kNBins; ++k) {
            double re = 0.0, im = 0.0;
            for (int n = 0; n < kNFFT; ++n) {
                const int idx = (k * n) % kNFFT;
                re += frame[n] * cos_t[idx];
                im -= frame[n] * sin_t[idx];
            }
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < n_mels; ++m) {
            double acc = 0.0;
            const float* row = &filters[static_cast<std::size_t>(m) * kNBins];
            for (int k = 0; k < kNBins; ++k) acc += row[k] * power[k];
            const float v = static_cast<float>(std::log10(std::max(acc, 1e-10)));
            out[static_cast<std::size_t>(m) * kFrames + t] = v;
            global_max = std::max(global_max, v);
        }
    }
    const float floor_v = global_max - 8.0f;  // keep 80 dB of dynamic range, then scale to roughly [-1, 1]
    for (std::size_t i = 0; i < static_cast<std::size_t>(n_mels) * kFrames; ++i)
        out[i] = (std::max(out[i], floor_v) + 4.0f) / 4.0f;
}

}  // namespace ew

extern "C" {
int ew_log_mel(const float* audio, std::size_t len, int n_mels, float* out) {
    if (!audio || !out || n_mels <= 0) return -1;
    ew::log_mel_spectrogram(audio, len, n_mels, out);
    return 0;
}

int ew_mel_filters(int n_mels, float* out) {
    if (!out || n_mels <= 0) return -1;
    const std::vector<float> w = ew::mel_filters(n_mels);
    std::copy(w.begin(), w.end(), out);
    return 0;
}

int ew_frames(void) { return ew::kFrames; }
int ew_bins(void) { return ew::kNBins; }
}
