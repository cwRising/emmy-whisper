# Architecture

How the pieces fit, and why each design choice was made. For what is measured and when, see [PLAN.md](PLAN.md).

## 1. Data path

```
audio file ──► wav_reader.c ──► log-mel front end ──► Whisper encoder ──► Whisper decoder ──► text
                (C)             C++ reference          torch.compile        eager (stage 3),
                                or CUDA kernel         backend = eager |    static KV cache
                                                       inductor | emmy      (stage 4)
```

Every stage can be swapped independently, and every swap is checked against the unswapped path.

## 2. The log-mel front end

Whisper's input is a log-mel spectrogram of exactly 30 s of 16 kHz audio. `csrc/logmel.cpp` reproduces
`whisper.audio.log_mel_spectrogram` step by step:

| Step | Detail | Why it matters |
|---|---|---|
| Pad or trim | to 480,000 samples | The encoder's input shape is fixed |
| Reflect padding | 200 samples each side, edge sample not repeated | Matches `torch.stft(center=True)`; zero padding changes the first and last frames |
| Window | periodic Hann, `0.5 - 0.5 cos(2πn/400)` | `torch.hann_window` is periodic, not symmetric |
| STFT | 400-point DFT, hop 160, 3001 frames, last one dropped | Whisper drops the final frame: 3000 frames |
| Power | `|X|²` over 201 bins | |
| Mel | Slaney scale, Slaney area normalization, 80 or 128 filters | Same as `librosa.filters.mel`; large-v3 uses 128 |
| Log | `log10(max(x, 1e-10))` | |
| Dynamic range | `max(x, global_max − 8)`, then `(x + 4) / 4` | The floor is per clip, so batching needs a per-item max |

The reference uses a direct DFT in double precision: slow but transparent, so it can be read next to the
Python original.

### The CUDA kernel

`csrc/logmel_kernel.cu` launches one block per (frame, batch item), 256 threads:

1. Threads load the 400-sample window with reflect padding into shared memory, and compute twiddles
   (`sincospif`) and the Hann window into shared memory at the same time.
2. Each thread computes one or more of the 201 bins. Twiddles are indexed by `(k·n) mod 400`, advanced by
   addition instead of division. Shared memory, not constant memory, holds the twiddles: threads of a warp read
   different indices, which constant memory would serialize.
3. Threads project the power spectrum onto the mel filters (read through `__ldg`), take `log10`, and fold their
   values into a block maximum.

The per-clip maximum crosses blocks, so it uses `atomicMax` on integers. Floats are mapped to integers whose
signed order matches float order (`i ≥ 0 ? i : i ^ 0x7fffffff`), so integer max is float max. A second kernel
applies the floor and scaling once all frames are done.

A direct DFT is O(N²) per frame; an FFT would be O(N log N). At N = 400 with 3000 frames per clip the direct form
keeps every thread busy without a cuFFT dependency; replacing it with cuFFT is a measured experiment for later,
not an assumption.

### How the kernel is tested without a GPU

Every loop in the kernel strides by `blockDim.x`. Run with one thread per block, the kernel's code executes
correctly on a CPU. `tests/cuda_emulation/` compiles the kernel source with host stand-ins for the CUDA runtime
(`make emulate`) and compares it with the C++ reference. This checks the kernel's logic, indexing and reduction in
CI; it cannot check timing, occupancy or races, which only a GPU run can.

## 3. Compiling the encoder with Emmy

Emmy's `torch.compile` backend (`emmy/dynamo.py` upstream) turns each Dynamo graph into one compiled CUDA program.
Two properties shape this project:

- **Static shapes only.** A symbolic dimension raises `NotImplementedError` at compile time; every backend here
  is called with `dynamic=False`. Whisper's encoder input is always `[batch, n_mels, 3000]`, so one program per
  batch size covers it.
- **One program per shape.** Batch 1 and batch 8 are two compilations. Compile time is recorded separately from
  run time for that reason.

`emmy_whisper/pipeline.py` wraps the encoder as a plain `tensor → tensor` module (`EncoderOnly`) so all three
backends compile the same graph, and swaps it into `generate()` through `CompiledEncoder`, which returns the
`BaseModelOutput` Transformers expects.

The `trace` option writes each graph Emmy compiles into an Emmy golden file, so the same kernels can be
benchmarked and tuned with Emmy's own tools (`emmy run --golden PATH --bench`).

## 4. Reading accuracy

A compiled fp16 model is never bit-identical to eager fp16, and eager fp16 is not identical to fp32. Every
accuracy check therefore reports the eager fp16-vs-fp32 gap first; a compiled backend is judged by how its error
compares with that gap, not against zero. End to end, the question becomes: does the transcript change, and does
WER (or CER) change, per language.

## 5. The decoder (stage 4)

The decoder's KV cache grows by one position per generated token, which a static-shape compiler cannot follow
directly. The candidates, in the order they will be tried, are in [PLAN.md](PLAN.md#stage-4-decoder-with-a-static-cache).

## 6. Results and provenance

Every script writes JSON with the GPU, compute capability, driver, CUDA, torch, transformers and emmy-ml versions
(`emmy_whisper/common.py: environment()`). Failures are records too, with their traceback. `scripts/summarize.py`
turns the JSON into `results/SUMMARY.md`; nothing in the README's results comes from anywhere else.
