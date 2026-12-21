/* Minimal RIFF/WAVE reader: PCM 16/24/32-bit and IEEE float 32-bit, any channel count, mixed down to mono. */
#ifndef EMMY_WHISPER_WAV_READER_H
#define EMMY_WHISPER_WAV_READER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float *samples;      /* mono samples in [-1, 1], owned by the caller after a successful read */
    size_t num_samples;
    uint32_t sample_rate;
    uint16_t channels;   /* channel count in the file, before the mono mixdown */
    uint16_t bits_per_sample;
} ew_wav;

/* Error codes returned by ew_wav_read. */
enum {
    EW_OK = 0,
    EW_ERR_OPEN = -1,
    EW_ERR_FORMAT = -2,    /* not RIFF/WAVE, or a chunk is truncated */
    EW_ERR_UNSUPPORTED = -3,
    EW_ERR_NOMEM = -4,
};

int ew_wav_read(const char *path, ew_wav *out);
void ew_wav_free(ew_wav *wav);
const char *ew_wav_strerror(int code);

/* Linear-interpolation resample to `dst_rate`. Returns a malloc'd buffer of *out_len samples, NULL on failure.
 * Good enough for 44.1/48 kHz -> 16 kHz test audio; use a proper polyphase resampler for production. */
float *ew_resample_linear(const float *src, size_t len, uint32_t src_rate, uint32_t dst_rate, size_t *out_len);

#ifdef __cplusplus
}
#endif

#endif
