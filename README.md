<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <img alt="Emmy × Whisper: speech recognition through an open ML compiler" src="assets/banner-light.svg" width="640">
</picture>

**Verified in every language it claims to speak.**

[![native](https://github.com/cwRising/emmy-whisper/actions/workflows/ci.yml/badge.svg)](https://github.com/cwRising/emmy-whisper/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-kernels-76B900?logo=nvidia&logoColor=white)
![C / C++](https://img.shields.io/badge/C%20%2F%20C%2B%2B-native%20front%20end-00599C?logo=cplusplus&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-torch.compile-EE4C2C?logo=pytorch&logoColor=white)
[![Emmy](https://img.shields.io/badge/compiler-Emmy-6f42c1)](https://github.com/cloudrift-ai/emmy)
![Status](https://img.shields.io/badge/status-early%20%E2%80%94%20no%20GPU%20results%20yet-orange)

[English](README.md) · [中文](docs/README_zh.md) · [Architecture](docs/ARCHITECTURE.md) · [Plan & GPU budget](docs/PLAN.md) · [Contributing](CONTRIBUTING.md)

</div>

---

Emmy x Whisper compiles OpenAI's [Whisper](https://github.com/openai/whisper) speech recognition models with
[Emmy](https://github.com/cloudrift-ai/emmy), CloudRift's open-source PyTorch-to-CUDA compiler, and checks what that
does to accuracy and speed on consumer GPUs (RTX 4090, RTX 5090), across tens of languages, not only English.
It also moves Whisper's audio front end onto the GPU with a CUDA kernel, so the whole path from waveform to text
runs on the card.

> **Status.** The C/C++ front end is built and tested on CPU, and the CUDA kernel's code is checked against it on
> CPU in CI (results below). **No GPU results are published yet.** Every number this repository reports will come from
> a script in `scripts/`, with the GPU, driver and package versions that produced it.

## Contents

- [Why this matters](#why-this-matters)
- [Why Emmy, why Whisper](#why-emmy-why-whisper)
- [Architecture](#architecture)
- [What is verified so far](#what-is-verified-so-far)
- [Quick start](#quick-start)
- [Stages](#stages)
- [The native front end (C, C++, CUDA)](#the-native-front-end-c-c-cuda)
- [Multilingual evaluation](#multilingual-evaluation)
- [Methodology](#methodology)
- [Repository layout](#repository-layout)
- [Roadmap](#roadmap)
- [Compute](#compute)
- [Contributing](#contributing)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Why this matters

Automatic speech recognition is accessibility infrastructure. It turns lectures, phone calls, meetings and videos
into text for people who cannot hear them. The [World Health Organization](https://www.who.int/news-room/fact-sheets/detail/deafness-and-hearing-loss)
estimates that over 5% of the world's population, about 430 million people, need rehabilitation for disabling hearing
loss, and that nearly 80% of them live in low- and middle-income countries.

Two things decide whether open speech recognition actually reaches those people:

1. **What it costs to run.** Captioning only scales when inference is cheap enough to run on modest hardware, or on
   rented GPUs at a price a school, clinic or small NGO can pay. Compilers are how the same model runs faster on the
   same card.
2. **Whether it works in their language.** Optimizations are usually validated on English. Low-resource languages
   already sit at much higher error rates, and a numerical change too small to move English WER can still flip words
   in Swahili, Yoruba or Khmer. Nobody checks this by default.

This project does both: it makes Whisper run through an open compiler, and it measures, language by language, that
nothing was lost on the way.

## Why Emmy, why Whisper

**Emmy has a speech gap.** Emmy's recipes and goldens cover language models. In Emmy's own
[Voxtral Mini recipe](https://github.com/cloudrift-ai/emmy/tree/main/recipes/Voxtral-Mini-3B-2507), Emmy compiles
the text decoder while the Whisper-style audio encoder runs in vLLM, and Emmy serving takes text only. This project
brings a full speech model through Emmy, starting with the part that suits Emmy best.

**Whisper fits Emmy's design.**

| Whisper property | Why it matters for Emmy |
|---|---|
| The encoder always sees 30 s of audio: 80 or 128 mel bins x 3000 frames | Emmy's `torch.compile` backend compiles **static shapes only**; the encoder is static by construction |
| Encoder-decoder with cross-attention | Exercises patterns that decoder-only LLM work does not |
| Sizes from tiny (39M) to large-v3 (1.55B) | The whole family fits on one consumer GPU |
| Output is text | Correctness is visible: same transcript or not, and WER says how much it matters |
| 99 languages | A natural test of numerical robustness beyond English |

## Architecture

```mermaid
flowchart LR
    A["audio file<br/>(WAV / FLAC / MP3)"] --> B["C: wav_reader<br/>PCM16/24/32, float32<br/>mono mixdown"]
    B --> C{"log-mel front end"}
    C -->|CPU reference| D["C++: logmel.cpp<br/>reflect pad, Hann, DFT,<br/>Slaney mel, log10"]
    C -->|GPU| E["CUDA: logmel_kernel.cu<br/>one block per frame,<br/>shared-memory twiddles"]
    D --> F["features<br/>[n_mels, 3000]"]
    E --> F
    F --> G["Whisper encoder<br/>torch.compile(backend=emmy)"]
    G --> H["Whisper decoder<br/>eager, then static KV cache"]
    H --> I["text"]
    G -. trace .-> J["Emmy golden<br/>emmy run --golden --bench"]
```

Every arrow above has a check: the front end against an independent NumPy/librosa port of Whisper's preprocessing
and against Hugging Face's extractor; the encoder and each block against eager PyTorch and Inductor; the transcripts
against eager transcripts and reference text.

## What is verified so far

Measured in this repository's CPU environment and reproduced by CI on every push (`make all emulate test`):

| Check | Result |
|---|---|
| C++ mel filterbank vs `librosa.filters.mel`, 80 and 128 bins | equal within rtol 1e-4 |
| C++ log-mel vs independent NumPy/librosa port of `whisper.log_mel_spectrogram` (7.3 s padded, 30 s exact, 41 s trimmed; 80 and 128 bins) | max abs diff < 2e-4 |
| C WAV reader + C++ log-mel through the `ew_logmel` CLI (16-bit stereo, mixed down) | max abs diff < 2e-4 |
| CUDA kernel code executed on CPU (one thread per block) vs C++ reference, batch of 2 with padding | max abs diff 4.4e-5 |

What is **not** verified yet: anything on a GPU. That is the next step, and the reason for the compute request below.

## Quick start

CPU only, no GPU needed (front end and its tests):

```bash
git clone https://github.com/cwRising/emmy-whisper && cd emmy-whisper
pip install numpy librosa pytest
make all          # build/libewfront.so and build/ew_logmel
make test         # C/C++ vs NumPy/librosa reference
make emulate      # CUDA kernel code on CPU vs C++ reference
./build/ew_logmel speech.wav speech_mel.npy --n-mels 80
```

On a fresh GPU machine, one script checks the driver, Python and CUDA, installs what is missing, builds
everything and runs the first two checks:

```bash
bash scripts/setup_gpu_box.sh
```

Or in Docker (CUDA 12.8, Python 3.12, builds for RTX 3090/4090/5090):

```bash
docker build -t emmy-whisper -f docker/Dockerfile .
docker run --gpus all --rm -it -v "$PWD/results:/work/results" emmy-whisper bash run_all.sh
```

Step by step (Python 3.12+, CUDA toolkit):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation      # builds the CUDA front end

python scripts/check_frontend.py --n-mels 80 --batch 16
python scripts/check_encoder.py  --model openai/whisper-tiny --dtype fp16
python scripts/check_layers.py   --model openai/whisper-tiny --dtype fp16 --decode-tokens 1
python scripts/transcribe_eval.py --model openai/whisper-tiny --frontend cuda --limit 32
python scripts/fleurs_eval.py    --model openai/whisper-small --preset low --limit 50

bash run_all.sh                             # all of it, then results/SUMMARY.md
```

## Stages

| # | Stage | Script | Target | Checks |
|---|---|---|---|---|
| 0 | Front end | `check_frontend.py` | CUDA log-mel kernel | error vs Hugging Face and vs C++, throughput vs CPU extractor |
| 1 | Encoder | `check_encoder.py` | whole audio encoder | max/mean error and cosine vs eager, read against the eager fp16-vs-fp32 gap; median latency |
| 2 | Blocks | `check_layers.py` | conv front end, encoder block, decoder block at 1 and 8 tokens | same, per block; graphs traced into an Emmy golden |
| 3 | End to end | `transcribe_eval.py` | transcription with the compiled encoder | WER, transcripts identical to eager, real-time factor |
| 3b | Languages | `fleurs_eval.py` | the same, per FLEURS language | WER or CER per language, change vs eager |
| 4 | Decoder | planned | decoder with a static KV cache | see [PLAN.md](docs/PLAN.md) |
| 5 | Upstream | — | Emmy issues, fixes, a Whisper recipe or golden | — |

Each target runs on eager PyTorch, `torch.compile` with Inductor, and `torch.compile` with Emmy. A compile or
runtime failure is recorded with its traceback instead of stopping the run: each one becomes an Emmy issue with a
minimal reproducer.

## The native front end (C, C++, CUDA)

Whisper's default preprocessing (Hugging Face's `WhisperFeatureExtractor`) runs on the CPU by default. In batch
transcription on a fast GPU it can become the bottleneck, and it keeps part of the pipeline off the card. The
front end here reimplements `whisper.log_mel_spectrogram` three ways that share one definition of the filterbank:

| File | Language | Role |
|---|---|---|
| [`csrc/wav_reader.c`](csrc/wav_reader.c) | C11 | RIFF/WAVE reader: PCM 16/24/32-bit and float32, any channel count, mono mixdown, chunk-skipping, linear resampler |
| [`csrc/logmel.cpp`](csrc/logmel.cpp) | C++17 | CPU reference: torch.stft-style reflect padding, periodic Hann window, 201-bin DFT, Slaney mel filters (as librosa), log10, 80 dB floor and scaling; C ABI for ctypes |
| [`csrc/ew_logmel_cli.cpp`](csrc/ew_logmel_cli.cpp) | C++17 | `ew_logmel in.wav out.npy`: WAV to `.npy` features, no Python needed |
| [`csrc/logmel_kernel.cu`](csrc/logmel_kernel.cu) | CUDA | one block per (frame, batch item); twiddles in shared memory; per-item max by ordered-int `atomicMax`; second kernel applies the floor and scaling |
| [`csrc/logmel_ext.cpp`](csrc/logmel_ext.cpp) | C++ / PyTorch | extension binding; mel filters cached per device |
| [`tests/cuda_emulation/`](tests/cuda_emulation) | C++ | runs the CUDA kernel's code on CPU so CI checks the kernel's logic without a GPU |

## Multilingual evaluation

`scripts/fleurs_eval.py` runs Google's [FLEURS](https://huggingface.co/datasets/google/fleurs) benchmark language by
language, with CER instead of WER for scripts written without spaces. Built-in presets:

| Preset | Languages |
|---|---|
| `smoke` | English, Mandarin, Swahili |
| `low` | Swahili, Yoruba, Hausa, Amharic, Somali, Lingala, Shona, Burmese, Khmer, Lao, Nepali, Pashto |
| `all` | the above plus Hindi, Spanish, Arabic, Bengali, Portuguese, Russian, Japanese, Vietnamese, Indonesian, Turkish, Filipino, Māori |

The headline output is a per-language table of the error rate on each backend, its change against eager, and the
share of transcripts identical to eager. A compiler that is "accurate" on English but shifts Amharic CER would show
up here first.

## Methodology

- **Timing:** CUDA events, 10 warm-up calls, median of 50 to 100 timed calls, p10 and p90 kept. The first call,
  which compiles, is timed separately as compile time.
- **Accuracy:** float32 comparison of every output against eager at the same dtype. Errors are read against the gap
  between eager fp16 (or bf16) and eager fp32, which says how much error the dtype already carries.
- **Baselines:** eager PyTorch and `torch.compile` with Inductor, the same baseline Emmy's own goldens use.
- **Shapes:** static (`dynamic=False`) on every backend, since Emmy compiles one shape per program.
- **Provenance:** every result file records the GPU, compute capability, driver, CUDA, torch, transformers and
  emmy-ml versions.

## Repository layout

```
emmy-whisper/
├── csrc/                     C, C++ and CUDA front end
│   ├── wav_reader.{c,h}
│   ├── logmel.{cpp,hpp}
│   ├── ew_logmel_cli.cpp
│   ├── logmel_kernel.cu
│   └── logmel_ext.cpp
├── emmy_whisper/             Python package
│   ├── common.py             backends, timing, comparison, result records
│   ├── pipeline.py           compiled-encoder swap for generate()
│   ├── frontend.py           CUDA front end wrapper
│   └── native.py             ctypes bindings to the C/C++ library
├── scripts/                  one script per stage, summarize.py, setup_gpu_box.sh
├── tests/                    native tests and CUDA-on-CPU emulation
├── docs/                     architecture, plan and GPU budget, Chinese README
├── docker/Dockerfile         CUDA 12.8 + Python 3.12 environment
├── assets/                   logo and banners
├── results/                  JSON results and SUMMARY.md
├── Makefile  setup.py  run_all.sh  requirements.txt
├── CONTRIBUTING.md  CHANGELOG.md
└── .github/                  CI, issue and pull request templates
```

## Roadmap

- [x] Test harness: encoder, blocks, end to end, per-language
- [x] C WAV reader and C++ log-mel reference, tested against an independent port
- [x] CUDA log-mel kernel, logic checked on CPU in CI
- [ ] First GPU run: CUDA front end vs Hugging Face; encoder on Emmy for tiny and small
- [ ] Full matrix: 4 sizes x 2 dtypes x RTX 4090 and RTX 5090
- [ ] FLEURS across the `all` preset, then all 102 FLEURS languages
- [ ] Decoder with a static KV cache through Emmy
- [ ] Upstream: issues and fixes in Emmy; a Whisper recipe or golden
- [ ] Write-up in English and Chinese

## Compute

This work is GPU-bound by nature: every configuration is a matrix of model size x dtype x backend x GPU, and the
multilingual evaluation multiplies that by the number of languages and utterances. The estimate in
[docs/PLAN.md](docs/PLAN.md#gpu-budget-estimate) comes to roughly 700 GPU-hours on RTX 4090 and RTX 5090.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Issues and pull requests are welcome, especially runs on GPUs not listed here. When a backend fails, the result
JSON holds the traceback; please open an issue with it, the command you ran, and `results/gpu.txt`.
Failures that belong to Emmy are reported upstream at [cloudrift-ai/emmy](https://github.com/cloudrift-ai/emmy).

## Acknowledgements

- [Emmy](https://github.com/cloudrift-ai/emmy) by CloudRift, the compiler this project is built on
- [Whisper](https://github.com/openai/whisper) by OpenAI, and its port in Hugging Face Transformers
- [FLEURS](https://huggingface.co/datasets/google/fleurs) by Google and [LibriSpeech](https://www.openslr.org/12) for evaluation data
- [librosa](https://librosa.org) for the reference mel filterbank

## Citation

```bibtex
@software{emmy_whisper_2026,
  author = {cwRising},
  title  = {Emmy x Whisper: speech recognition through an open ML compiler},
  year   = {2026},
  url    = {https://github.com/cwRising/emmy-whisper}
}
```

## License

Apache-2.0, the same as Emmy.
