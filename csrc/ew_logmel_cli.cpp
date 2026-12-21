// ew_logmel: WAV file -> Whisper log-mel spectrogram saved as a .npy file (float32, shape [n_mels, 3000]).
//   ew_logmel speech.wav speech_mel.npy [--n-mels 80|128]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "logmel.hpp"
#include "wav_reader.h"

namespace {

bool write_npy(const char* path, const std::vector<float>& data, int rows, int cols) {
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                         std::to_string(cols) + "), }";
    const std::size_t total = 10 + header.size() + 1;
    header.append((64 - total % 64) % 64, ' ');  // the format pads the header to a multiple of 64 bytes
    header.push_back('\n');
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    f.write(reinterpret_cast<const char*>(magic), 8);
    const unsigned short hlen = static_cast<unsigned short>(header.size());
    f.put(static_cast<char>(hlen & 0xff)).put(static_cast<char>(hlen >> 8));
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    return static_cast<bool>(f);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s input.wav output.npy [--n-mels 80|128]\n", argv[0]);
        return 2;
    }
    int n_mels = 80;
    for (int i = 3; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], "--n-mels")) n_mels = std::atoi(argv[i + 1]);

    ew_wav wav;
    if (const int rc = ew_wav_read(argv[1], &wav); rc != EW_OK) {
        std::fprintf(stderr, "%s: %s\n", argv[1], ew_wav_strerror(rc));
        return 1;
    }
    const float* audio = wav.samples;
    std::size_t len = wav.num_samples;
    float* resampled = nullptr;
    if (wav.sample_rate != ew::kSampleRate) {
        resampled = ew_resample_linear(wav.samples, wav.num_samples, wav.sample_rate, ew::kSampleRate, &len);
        if (!resampled) {
            std::fprintf(stderr, "resample failed\n");
            return 1;
        }
        audio = resampled;
    }
    std::vector<float> mel(static_cast<std::size_t>(n_mels) * ew::kFrames);
    ew::log_mel_spectrogram(audio, len, n_mels, mel.data());
    std::free(resampled);
    std::printf("%s: %zu samples at %u Hz, %u ch -> %d x %d log-mel\n", argv[1], wav.num_samples, wav.sample_rate,
                wav.channels, n_mels, ew::kFrames);
    ew_wav_free(&wav);
    return write_npy(argv[2], mel, n_mels, ew::kFrames) ? 0 : 1;
}
