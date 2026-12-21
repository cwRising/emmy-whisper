"""Stage 3: end-to-end transcription with the encoder compiled by each backend; compare text, WER and speed.

The decoder stays eager here (its KV cache grows each step; static-cache decoding is stage 4), so this isolates
what compiling the encoder does to real transcripts. Batch size stays 1: Emmy compiles one static shape.

    python scripts/transcribe_eval.py --model openai/whisper-small --dtype fp16 --limit 32
    python scripts/transcribe_eval.py --frontend cuda          # features from csrc/logmel_kernel.cu
    python scripts/transcribe_eval.py --audio-dir my_wavs/     # your own audio, no references -> no WER
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emmy_whisper.common import BACKENDS, DTYPES, Record, load_whisper, save
from emmy_whisper.pipeline import compiled_encoder, featurizer


def load_audio(args):
    """(16 kHz audio array, reference text or None) pairs."""
    if args.audio_dir:
        import librosa

        files = sorted(p for p in Path(args.audio_dir).iterdir() if p.suffix.lower() in {".wav", ".flac", ".mp3"})
        return [(librosa.load(f, sr=16000)[0], None) for f in files[: args.limit]]
    from datasets import load_dataset

    ds = load_dataset(args.dataset, args.config, split=args.split)
    return [(row["audio"]["array"], row[args.text_column]) for row in ds.select(range(min(args.limit, len(ds))))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/whisper-tiny")
    p.add_argument("--dtype", default="fp16", choices=DTYPES)
    p.add_argument("--backends", default=",".join(BACKENDS))
    p.add_argument("--frontend", default="hf", choices=["hf", "cuda"])
    p.add_argument("--dataset", default="hf-internal-testing/librispeech_asr_dummy")
    p.add_argument("--config", default="clean")
    p.add_argument("--split", default="validation")
    p.add_argument("--text-column", default="text")
    p.add_argument("--audio-dir", default=None)
    p.add_argument("--language", default="en")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    import jiwer

    dtype = DTYPES[args.dtype]
    model, processor = load_whisper(args.model, dtype)
    normalize = getattr(processor.tokenizer, "normalize", lambda s: s.lower().strip())
    clips = load_audio(args)
    feat = featurizer(processor, model, dtype, args.frontend)
    t0 = time.perf_counter()
    feats = [feat(a) for a, _ in clips]
    torch.cuda.synchronize()
    feature_s = time.perf_counter() - t0
    refs = [t for _, t in clips]
    audio_s = sum(len(a) for a, _ in clips) / 16000
    print(f"{len(clips)} clips, {audio_s:.1f} s of audio, features ({args.frontend}) in {feature_s:.2f} s")
    gen = dict(language=args.language, task="transcribe", max_new_tokens=args.max_new_tokens)

    records, transcripts = [], {}
    for backend in args.backends.split(","):
        torch._dynamo.reset()
        rec = Record(target=f"transcribe(encoder compiled, {args.frontend} features)", backend=backend,
                     model_id=args.model, dtype=args.dtype)
        try:
            with compiled_encoder(model, backend), torch.no_grad():
                t0 = time.perf_counter()
                model.generate(feats[0], **gen)  # compiles the encoder
                torch.cuda.synchronize()
                rec.compile_s = time.perf_counter() - t0
                t0 = time.perf_counter()
                texts = [processor.batch_decode(model.generate(f, **gen), skip_special_tokens=True)[0].strip()
                         for f in feats]
                torch.cuda.synchronize()
                wall = time.perf_counter() - t0
            rec.timing = {"wall_s": wall, "audio_s": audio_s, "realtime_factor": audio_s / wall, "feature_s": feature_s}
            transcripts[backend] = texts
            acc = {}
            if all(r is not None for r in refs):
                acc["wer"] = jiwer.wer([normalize(r) for r in refs], [normalize(t) for t in texts])
            if "eager" in transcripts and backend != "eager":
                acc["identical_to_eager"] = f"{sum(a == b for a, b in zip(transcripts['eager'], texts))}/{len(texts)}"
            rec.accuracy = acc
        except Exception:  # noqa: BLE001 - every failure is data for an issue report
            rec.status, rec.error = "run_error", traceback.format_exc(limit=20)
        records.append(rec)
        line = rec.error.strip().splitlines()[-1][:120] if rec.error else f"{rec.timing} {rec.accuracy}"
        print(f"  {backend:<9} {rec.status}: {line}")

    for r in records:
        r.extra["transcripts"] = transcripts.get(r.backend)
    tag = args.model.split("/")[-1]
    save(records, args.out or f"results/transcribe_{tag}_{args.dtype}_{args.frontend}.json",
         meta={"stage": "transcribe", "clips": len(clips), "dataset": args.audio_dir or args.dataset})


if __name__ == "__main__":
    main()
