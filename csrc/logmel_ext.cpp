// PyTorch binding for the CUDA log-mel kernel. Mel filters come from the C++ reference (logmel.cpp) and are
// cached on each device, so the GPU and CPU paths share one definition of the filterbank.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <climits>
#include <map>
#include <mutex>
#include <utility>

#include "logmel.hpp"

cudaError_t ew_launch_log_mel(const float* audio, const float* filters, float* out, int* item_max, int batch,
                              int n_mels, cudaStream_t stream);

namespace {

torch::Tensor filters_on(const torch::Device& device, int64_t n_mels) {
    static std::mutex mu;
    static std::map<std::pair<int, int64_t>, torch::Tensor> cache;
    std::lock_guard<std::mutex> lock(mu);
    const auto key = std::make_pair(static_cast<int>(device.index()), n_mels);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    std::vector<float> w = ew::mel_filters(static_cast<int>(n_mels));
    auto cpu = torch::from_blob(w.data(), {n_mels, ew::kNBins}, torch::kFloat32).clone();
    auto dev = cpu.to(device);
    cache.emplace(key, dev);
    return dev;
}

}  // namespace

// audio: [N] or [B, N] float tensor on a CUDA device, 16 kHz mono. Returns [n_mels, 3000] or [B, n_mels, 3000].
torch::Tensor log_mel(torch::Tensor audio, int64_t n_mels) {
    TORCH_CHECK(audio.is_cuda(), "log_mel: audio must be a CUDA tensor");
    TORCH_CHECK(audio.dim() == 1 || audio.dim() == 2, "log_mel: audio must be [N] or [B, N]");
    TORCH_CHECK(n_mels > 0 && n_mels <= 512, "log_mel: n_mels out of range");
    const bool single = audio.dim() == 1;
    auto a = audio.to(torch::kFloat32);
    if (single) a = a.unsqueeze(0);
    const int64_t len = a.size(1);
    if (len > ew::kChunkSamples) a = a.narrow(1, 0, ew::kChunkSamples);
    if (len < ew::kChunkSamples) a = torch::constant_pad_nd(a, {0, ew::kChunkSamples - len}, 0);
    a = a.contiguous();

    const c10::cuda::CUDAGuard guard(a.device());
    const int64_t batch = a.size(0);
    auto filters = filters_on(a.device(), n_mels);
    auto out = torch::empty({batch, n_mels, ew::kFrames}, a.options());
    auto item_max = torch::full({batch}, INT_MIN, a.options().dtype(torch::kInt32));
    const cudaError_t err = ew_launch_log_mel(a.data_ptr<float>(), filters.data_ptr<float>(), out.data_ptr<float>(),
                                              item_max.data_ptr<int>(), static_cast<int>(batch),
                                              static_cast<int>(n_mels), at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(err == cudaSuccess, "log_mel kernel launch failed: ", cudaGetErrorString(err));
    return single ? out.squeeze(0) : out;
}

torch::Tensor mel_filters(int64_t n_mels) {
    std::vector<float> w = ew::mel_filters(static_cast<int>(n_mels));
    return torch::from_blob(w.data(), {n_mels, ew::kNBins}, torch::kFloat32).clone();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Whisper log-mel front end on CUDA";
    m.def("log_mel", &log_mel, "Whisper log-mel spectrogram on the GPU", py::arg("audio"), py::arg("n_mels") = 80);
    m.def("mel_filters", &mel_filters, "Slaney mel filterbank [n_mels, 201]", py::arg("n_mels") = 80);
}
