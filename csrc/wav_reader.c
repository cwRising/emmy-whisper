#include "wav_reader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define WAVE_FORMAT_PCM 1
#define WAVE_FORMAT_IEEE_FLOAT 3
#define WAVE_FORMAT_EXTENSIBLE 0xFFFE

static uint16_t rd16(const unsigned char *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static float sample_at(const unsigned char *p, uint16_t format, uint16_t bits) {
    if (format == WAVE_FORMAT_IEEE_FLOAT) {
        float f;
        memcpy(&f, p, sizeof f);
        return f;
    }
    switch (bits) {
    case 16: return (float)(int16_t)rd16(p) / 32768.0f;
    case 24: {
        int32_t v = (int32_t)((uint32_t)p[0] << 8 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 24) >> 8;
        return (float)v / 8388608.0f;
    }
    case 32: return (float)(int32_t)rd32(p) / 2147483648.0f;
    default: return 0.0f;
    }
}

int ew_wav_read(const char *path, ew_wav *out) {
    memset(out, 0, sizeof *out);
    FILE *f = fopen(path, "rb");
    if (!f) return EW_ERR_OPEN;

    unsigned char hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) {
        fclose(f);
        return EW_ERR_FORMAT;
    }

    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    int have_fmt = 0;
    unsigned char ch[8];
    while (fread(ch, 1, 8, f) == 8) {
        uint32_t size = rd32(ch + 4);
        if (!memcmp(ch, "fmt ", 4)) {
            unsigned char fmt[40] = {0};
            size_t want = size < sizeof fmt ? size : sizeof fmt;
            if (size < 16 || fread(fmt, 1, want, f) != want) break;
            if (size > want) fseek(f, (long)(size - want), SEEK_CUR);
            format = rd16(fmt);
            channels = rd16(fmt + 2);
            rate = rd32(fmt + 4);
            bits = rd16(fmt + 14);
            if (format == WAVE_FORMAT_EXTENSIBLE && size >= 26) format = rd16(fmt + 24); /* sub-format GUID head */
            have_fmt = 1;
        } else if (!memcmp(ch, "data", 4)) {
            if (!have_fmt) break;
            int ok_pcm = format == WAVE_FORMAT_PCM && (bits == 16 || bits == 24 || bits == 32);
            int ok_flt = format == WAVE_FORMAT_IEEE_FLOAT && bits == 32;
            if (!(ok_pcm || ok_flt) || channels == 0) {
                fclose(f);
                return EW_ERR_UNSUPPORTED;
            }
            size_t frame = (size_t)channels * (bits / 8);
            size_t frames = size / frame;
            unsigned char *raw = malloc(frames * frame);
            float *mono = malloc(frames * sizeof(float));
            if (!raw || !mono) {
                free(raw), free(mono), fclose(f);
                return EW_ERR_NOMEM;
            }
            frames = fread(raw, 1, frames * frame, f) / frame; /* tolerate a truncated last chunk */
            for (size_t i = 0; i < frames; i++) {
                float acc = 0.0f;
                for (uint16_t c = 0; c < channels; c++) acc += sample_at(raw + i * frame + c * (bits / 8), format, bits);
                mono[i] = acc / (float)channels;
            }
            free(raw);
            fclose(f);
            out->samples = mono;
            out->num_samples = frames;
            out->sample_rate = rate;
            out->channels = channels;
            out->bits_per_sample = bits;
            return EW_OK;
        } else {
            fseek(f, (long)(size + (size & 1)), SEEK_CUR); /* chunks are word aligned */
        }
    }
    fclose(f);
    return EW_ERR_FORMAT;
}

void ew_wav_free(ew_wav *wav) {
    free(wav->samples);
    memset(wav, 0, sizeof *wav);
}

const char *ew_wav_strerror(int code) {
    switch (code) {
    case EW_OK: return "ok";
    case EW_ERR_OPEN: return "cannot open file";
    case EW_ERR_FORMAT: return "not a valid RIFF/WAVE file";
    case EW_ERR_UNSUPPORTED: return "unsupported sample format (need PCM 16/24/32 or float32)";
    case EW_ERR_NOMEM: return "out of memory";
    default: return "unknown error";
    }
}

float *ew_resample_linear(const float *src, size_t len, uint32_t src_rate, uint32_t dst_rate, size_t *out_len) {
    if (!src || !len || !src_rate || !dst_rate) return NULL;
    size_t n = (size_t)((double)len * dst_rate / src_rate);
    float *dst = malloc((n ? n : 1) * sizeof(float));
    if (!dst) return NULL;
    double step = (double)src_rate / dst_rate;
    for (size_t i = 0; i < n; i++) {
        double pos = i * step;
        size_t j = (size_t)pos;
        double frac = pos - (double)j;
        float a = src[j], b = j + 1 < len ? src[j + 1] : src[j];
        dst[i] = (float)(a + (b - a) * frac);
    }
    *out_len = n;
    return dst;
}
