// Whisper log-mel front end on the GPU. One block per (frame, batch item):
//   1. load the 400-sample window with torch.stft-style reflect padding and apply a periodic Hann window,
//   2. 201-bin power spectrum by direct DFT against twiddles kept in shared memory,
//   3. project onto the mel filters, log10, and track the per-item maximum with an ordered-int atomicMax.
// A second kernel applies Whisper's dynamic-range floor (max - 8) and scaling. Matches csrc/logmel.cpp.
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>

namespace {

constexpr int kNFFT = 400;
constexpr int kHop = 160;
constexpr int kNBins = kNFFT / 2 + 1;
constexpr int kSamples = 480000;
constexpr int kFrames = kSamples / kHop;

// Map a float to an int whose signed order matches the float order, so atomicMax on ints maximizes floats.
__device__ __forceinline__ int float_to_ordered(float f) {
    const int i = __float_as_int(f);
    return i >= 0 ? i : i ^ 0x7fffffff;
}

__device__ __forceinline__ float ordered_to_float(int i) { return __int_as_float(i >= 0 ? i : i ^ 0x7fffffff); }

__global__ void logmel_frames_kernel(const float* __restrict__ audio,    // [B, kSamples]
                                     const float* __restrict__ filters,  // [n_mels, kNBins]
                                     float* __restrict__ out,            // [B, n_mels, kFrames]
                                     int* __restrict__ item_max,         // [B], ordered ints
                                     int n_mels) {
    __shared__ float frame[kNFFT];
    __shared__ float tw_cos[kNFFT];
    __shared__ float tw_sin[kNFFT];
    __shared__ float power[kNBins];
    __shared__ int block_max;

    const int t = blockIdx.x;
    const int b = blockIdx.y;
    const float* x = audio + static_cast<size_t>(b) * kSamples;
    if (threadIdx.x == 0) block_max = INT_MIN;

    const int start = t * kHop - kNFFT / 2;
    for (int n = threadIdx.x; n < kNFFT; n += blockDim.x) {
        int i = start + n;
        if (i < 0) i = -i;                            // reflect, edge sample not repeated
        if (i >= kSamples) i = 2 * (kSamples - 1) - i;
        float s, c;
        sincospif(2.0f * n / kNFFT, &s, &c);
        tw_cos[n] = c;
        tw_sin[n] = s;
        frame[n] = x[i] * (0.5f - 0.5f * c);          // periodic Hann: 0.5 - 0.5 cos(2 pi n / N)
    }
    __syncthreads();

    for (int k = threadIdx.x; k < kNBins; k += blockDim.x) {
        float re = 0.0f, im = 0.0f;
        int idx = 0;                                  // (k * n) mod N, advanced without a division
        for (int n = 0; n < kNFFT; ++n) {
            re = fmaf(frame[n], tw_cos[idx], re);
            im = fmaf(-frame[n], tw_sin[idx], im);
            idx += k;
            if (idx >= kNFFT) idx -= kNFFT;
        }
        power[k] = re * re + im * im;
    }
    __syncthreads();

    for (int m = threadIdx.x; m < n_mels; m += blockDim.x) {
        const float* row = filters + static_cast<size_t>(m) * kNBins;
        float acc = 0.0f;
        for (int k = 0; k < kNBins; ++k) acc = fmaf(__ldg(row + k), power[k], acc);
        const float v = log10f(fmaxf(acc, 1e-10f));
        out[(static_cast<size_t>(b) * n_mels + m) * kFrames + t] = v;
        atomicMax(&block_max, float_to_ordered(v));
    }
    __syncthreads();
    if (threadIdx.x == 0) atomicMax(item_max + b, block_max);
}

__global__ void logmel_normalize_kernel(float* __restrict__ out, const int* __restrict__ item_max, size_t per_item,
                                        size_t total) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float floor_v = ordered_to_float(item_max[i / per_item]) - 8.0f;
    out[i] = (fmaxf(out[i], floor_v) + 4.0f) * 0.25f;
}

}  // namespace

// `audio` is [batch, 480000] float32 (already padded or trimmed), `item_max` is [batch] filled with INT_MIN.
cudaError_t ew_launch_log_mel(const float* audio, const float* filters, float* out, int* item_max, int batch,
                              int n_mels, cudaStream_t stream) {
    const dim3 grid(kFrames, batch);
    logmel_frames_kernel<<<grid, 256, 0, stream>>>(audio, filters, out, item_max, n_mels);
    const size_t per_item = static_cast<size_t>(n_mels) * kFrames;
    const size_t total = per_item * batch;
    const int threads = 256;
    const unsigned blocks = static_cast<unsigned>((total + threads - 1) / threads);
    logmel_normalize_kernel<<<blocks, threads, 0, stream>>>(out, item_max, per_item, total);
    return cudaGetLastError();
}
