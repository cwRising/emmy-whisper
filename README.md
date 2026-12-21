# Emmy x Whisper

Compile OpenAI's [Whisper](https://github.com/openai/whisper) speech recognition models with
[Emmy](https://github.com/cloudrift-ai/emmy), CloudRift's open-source PyTorch-to-CUDA compiler, and measure what
it does to accuracy and speed on consumer GPUs (RTX 4090, RTX 5090).

**Status: early.** The test harness is written; no GPU results are published yet. Every number in this repository
will come from a script in `scripts/` and ship with the environment that produced it.

## Why

Emmy's recipes and goldens cover language models. Speech is the gap: in Emmy's own
[Voxtral Mini recipe](https://github.com/cloudrift-ai/emmy/tree/main/recipes/Voxtral-Mini-3B-2507), Emmy compiles
the text decoder while the Whisper-style audio encoder still runs in vLLM, and Emmy serving takes text only.
This project brings a full speech model through Emmy, starting from the part that fits Emmy best.

Whisper suits this well:

- **The encoder has static shapes.** It always takes 30 s of audio (80 or 128 mel bins x 3000 frames), and Emmy's
  `torch.compile` backend compiles static shapes only.
- **Correctness is easy to see.** Beyond tensor error, a compiled model either produces the same transcript or it
  does not, and word error rate (WER) measures how much it matters.
- **One GPU covers the whole family**, from `tiny` (39M) to `large-v3` (1.55B).

## What it measures

| Stage | Script | Target | Checks |
|---|---|---|---|
| 1 | `scripts/check_encoder.py` | whole audio encoder | max/mean error and cosine vs eager, fp16-vs-fp32 baseline, median latency |
| 2 | `scripts/check_layers.py` | conv front end, one encoder block, one decoder block at 1 and 8 tokens | same, per block |
| 3 | `scripts/transcribe_eval.py` | end-to-end transcription with the compiled encoder | WER, transcripts identical to eager, real-time factor |
| 4 | planned | decoder with a static KV cache | see [docs/PLAN.md](docs/PLAN.md) |

Each target runs on three backends: eager PyTorch, `torch.compile` with Inductor, and `torch.compile` with Emmy.
A failure to compile or run is recorded with its traceback instead of stopping the run: each one is a candidate
issue for Emmy, filed upstream with a minimal reproducer.

## Run it

Needs an NVIDIA GPU, Python 3.12+ and CUDA. Emmy is developed on V100 through RTX 5090; see its README for older cards.

```bash
git clone https://github.com/cwRising/emmy-whisper && cd emmy-whisper
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/check_encoder.py --model openai/whisper-tiny --dtype fp16
python scripts/check_layers.py  --model openai/whisper-tiny --dtype fp16 --decode-tokens 1
python scripts/transcribe_eval.py --model openai/whisper-tiny --dtype fp16 --limit 32

bash run_all.sh                     # everything for tiny and small, then results/SUMMARY.md
```

`--trace results/emmy_whisper_golden.json` also writes every graph Emmy compiles into an Emmy golden, so the
kernels can be benchmarked and tuned with Emmy's own tools: `emmy run --golden results/emmy_whisper_golden.json --bench`.

## Results

None yet. They will appear in `results/SUMMARY.md`, one table per stage, per GPU and model size.

## Deliverables

1. Accuracy and latency tables for Whisper tiny, small, medium and large-v3 on RTX 4090 and RTX 5090.
2. Issues (and, where I can, fixes) upstream in Emmy for every operator or pattern that fails.
3. An Emmy recipe or golden for Whisper once the encoder compiles cleanly.
4. A write-up in English and Chinese.

## License

Apache-2.0, the same as Emmy.
