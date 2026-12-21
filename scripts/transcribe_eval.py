"""Stage 3: end-to-end transcription with the encoder compiled by each backend; compare text, WER and speed.

The decoder stays eager here (its KV cache grows each step; static-cache decoding is stage 4), so this isolates
what compiling the encoder does to real transcripts. Batch size stays 1: Emmy compiles one static shape.

    python scripts/transcribe_eval.py --model openai/whisper-small --dtype fp16 --limit 32
    python scripts/transcribe_eval.py --audio-dir my_wavs/   # your own 16 kHz audio, no references -> no WER
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emmy_whisper.common import BACKENDS, DTYPES, Record, compile_module, load_whisper, save


class CompiledEncoder(torch.nn.Module):
    """Stands in for the Transformers encoder inside generate(): same call, the compiled function inside."""

    def __init__(self, encoder, fn):
        super().__init__()
        self.inner, self.fn = encoder, fn
        self.config, self.main_input_name = encoder.config, getattr(encoder, "main_input_name", "input_features")

    def forward(self, input_features, *args, **kwargs):
        from transformers.modeling_outputs import BaseModelOutput

        return BaseModelOutput(last_hidden_state=self.fn(input_features))


class EncoderOnly(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_features):
        return self.encoder(input_features).last_hidden_state


def load_audio(args):
    """(audio array, reference text or None) pairs at 16 kHz."""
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
    original = model.model.encoder
    normalize = getattr(processor.tokenizer, "normalize", lambda s: s.lower().strip())
    clips = load_audio(args)
    feats = [processor(a, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype) for a, _ in clips]
    refs = [t for _, t in clips]
    print(f"{len(clips)} clips, {sum(len(a) for a, _ in clips) / 16000:.1f} s of audio")

    records, transcripts = [], {}
    for backend in args.backends.split(","):
        torch._dynamo.reset()
        rec = Record(target="transcribe(encoder compiled)", backend=backend, model_id=args.model, dtype=args.dtype)
        try:
            fn = compile_module(EncoderOnly(original).eval(), backend)
            model.model.encoder = original if backend == "eager" else CompiledEncoder(original, fn)
            gen = dict(language=args.language, task="transcribe", max_new_tokens=args.max_new_tokens)
            t0 = time.perf_counter()
            with torch.no_grad():
                model.generate(feats[0], **gen)  # compiles the encoder
            torch.cuda.synchronize()
            rec.compile_s = time.perf_counter() - t0

            texts, enc_ms = [], []
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for f in feats:
                    ids = model.generate(f, **gen)
                    texts.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            audio_s = sum(len(a) for a, _ in clips) / 16000
            rec.timing = {"wall_s": wall, "audio_s": audio_s, "realtime_factor": audio_s / wall}
            transcripts[backend] = texts
            acc = {}
            if all(r is not None for r in refs):
                acc["wer"] = jiwer.wer([normalize(r) for r in refs], [normalize(t) for t in texts])
            if "eager" in transcripts and backend != "eager":
                same = sum(a == b for a, b in zip(transcripts["eager"], texts))
                acc["identical_to_eager"] = f"{same}/{len(texts)}"
            rec.accuracy = acc
        except Exception:  # noqa: BLE001
            import traceback

            rec.status, rec.error = "run_error", traceback.format_exc(limit=20)
        finally:
            model.model.encoder = original
        records.append(rec)
        line = rec.error.strip().splitlines()[-1][:120] if rec.error else f"{rec.timing} {rec.accuracy}"
        print(f"  {backend:<9} {rec.status}: {line}")

    for r in records:
        r.extra["transcripts"] = transcripts.get(r.backend)
    tag = args.model.split("/")[-1]
    save(records, args.out or f"results/transcribe_{tag}_{args.dtype}.json",
         meta={"stage": "transcribe", "clips": len(clips), "dataset": args.audio_dir or args.dataset})


if __name__ == "__main__":
    main()
