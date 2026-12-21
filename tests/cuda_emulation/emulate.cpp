// Run the CUDA kernels' code on the host: one thread per block (every loop strides by blockDim.x), blocks in order.
#include <climits>
#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include "logmel.hpp"
#define logmel_frames_kernel logmel_frames_kernel_impl
#define logmel_normalize_kernel logmel_normalize_kernel_impl
#include "kernel_body.cpp"  // csrc/logmel_kernel.cu with its launch syntax removed (see Makefile)
int main() {
    const int B = 2, n_mels = 80, S = 480000, F = 3000;
    std::mt19937 rng(0); std::normal_distribution<float> nd(0, 1);
    std::vector<float> audio(B * S, 0.f);
    for (int b = 0; b < B; ++b) for (int i = 0; i < (b ? S : 7 * 16000); ++i)   // item 0: 7 s then silence
        audio[b * S + i] = 0.3f * std::sin(2 * 3.14159265f * (150.f + 50.f * b) * i / 16000.f) + 0.02f * nd(rng);
    std::vector<float> filters = ew::mel_filters(n_mels), out(B * n_mels * F);
    std::vector<int> item_max(B, INT_MIN);
    blockDim = dim3(1); threadIdx.x = 0;
    for (unsigned b = 0; b < B; ++b) for (unsigned t = 0; t < F; ++t) {
        blockIdx.x = t; blockIdx.y = b;
        logmel_frames_kernel_impl(audio.data(), filters.data(), out.data(), item_max.data(), n_mels);
    }
    const size_t per = n_mels * F, total = per * B; blockDim = dim3(256);
    for (unsigned blk = 0; blk < (total + 255) / 256; ++blk) for (unsigned th = 0; th < 256; ++th) {
        blockIdx.x = blk; threadIdx.x = th;
        logmel_normalize_kernel_impl(out.data(), item_max.data(), per, total);
    }
    double worst = 0;
    std::vector<float> ref(per);
    for (int b = 0; b < B; ++b) {
        ew::log_mel_spectrogram(&audio[b * S], S, n_mels, ref.data());
        for (size_t i = 0; i < per; ++i) worst = std::fmax(worst, std::fabs(ref[i] - out[b * per + i]));
    }
    std::printf("CUDA kernel code (host-emulated) vs C++ reference: max abs diff = %.3g\n", worst);
    return worst < 1e-3 ? 0 : 1;
}
