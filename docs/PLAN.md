# Plan

## Stage 0: front end on the GPU

Check the CUDA log-mel kernel against Hugging Face's `WhisperFeatureExtractor` and the C++ reference on real speech,
at 80 and 128 mel bins, and measure its throughput against the CPU extractor at batch 1 to 64.

## Stage 1: encoder, static shapes

Compile `WhisperEncoder` whole through `torch.compile(backend="emmy", dynamic=False)` for tiny, small, medium and
large-v3, at fp16 and bf16, batch 1 and 8. Record compile success, error against eager (read against the eager
fp16-vs-fp32 gap), and latency against eager and Inductor. File every failure upstream with a minimal reproducer.

## Stage 2: blocks

Check the conv front end, an encoder block and a decoder block (1 and 8 query tokens, cross-attention over 1500
frames) on their own, the way Emmy's goldens check LLM layers. Write the traced graphs into an Emmy golden and run
`emmy run --golden ... --bench` so the numbers line up with Emmy's own kernel measurements.

## Stage 3: end to end, then every language

Transcribe LibriSpeech with the compiled encoder: WER, transcripts identical to eager, real-time factor. Then FLEURS
language by language (`scripts/fleurs_eval.py`): the `low` preset first (12 lower-resource languages), then `all`
(26), then all 102 FLEURS languages on the full test splits.

## Stage 4: decoder with a static cache

The decoder's KV cache grows every step, which Emmy's static-shape backend cannot follow as is. Options to try, in
order: a fixed-size static cache (Transformers `cache_implementation="static"`), one compiled program per decode
bucket, and Emmy's serving-twin path used for LLM decoders.

## Stage 5: upstream

Fixes for the issues found, an Emmy recipe or golden for Whisper, and a write-up in English and Chinese.

## GPU budget (estimate)

| Work | GPU | Hours |
|---|---|---|
| Stage 0: front end, two mel sizes, batch sweep | RTX 4090 + 5090 | ~10 |
| Stages 1-3: 4 sizes x 2 dtypes x 2 batch sizes x 3 backends, repeated runs | RTX 4090 | ~120 |
| Stages 1-3: same matrix | RTX 5090 | ~120 |
| Stage 3b: FLEURS, 26 languages, full test splits, 4 sizes x 3 backends | RTX 5090 | ~150 |
| Stage 3b: FLEURS, all 102 languages, small and large-v3, eager vs Emmy | RTX 4090 | ~100 |
| Stage 4: decoder experiments, debugging, Emmy rebuilds | RTX 5090 | ~150 |
| Stage 5: golden recording and tuning (`emmy run --tune`) | RTX 4090 + 5090 | ~60 |
| **Total** | | **~710** |

Hours are estimates and will be corrected after the first runs. Hours times CloudRift's current hourly rates gives the
credit request; check https://www.cloudrift.ai/pricing.
