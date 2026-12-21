"""Stage 3b: does compiling the encoder change recognition quality in any language? FLEURS, language by language.

Compilers are usually validated on English. Low-resource languages already have far higher error rates, so a
numerical change too small to move English WER can still flip words there. This script measures, per language,
the WER (or CER for unsegmented scripts) of each backend and the share of transcripts identical to eager.

    python scripts/fleurs_eval.py --model openai/whisper-large-v3 --languages sw_ke,yo_ng,am_et --limit 100
    python scripts/fleurs_eval.py --preset all --limit 0          # every language in LANGS, full test splits
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emmy_whisper.common import DTYPES, environment, load_whisper
from emmy_whisper.pipeline import compiled_encoder, featurizer

# FLEURS config -> Whisper language code. Extend freely; FLEURS has 102 languages.
LANGS = {
    # widely spoken
    "en_us": "en", "cmn_hans_cn": "zh", "hi_in": "hi", "es_419": "es", "ar_eg": "ar", "bn_in": "bn",
    "pt_br": "pt", "ru_ru": "ru", "ja_jp": "ja", "vi_vn": "vi", "id_id": "id", "tr_tr": "tr",
    # lower-resource for Whisper
    "sw_ke": "sw", "yo_ng": "yo", "ha_ng": "ha", "am_et": "am", "so_so": "so", "ln_cd": "ln", "sn_zw": "sn",
    "my_mm": "my", "km_kh": "km", "lo_la": "lo", "ne_np": "ne", "ps_af": "ps", "fil_ph": "tl", "mi_nz": "mi",
}
PRESETS = {
    "smoke": ["en_us", "cmn_hans_cn", "sw_ke"],
    "low": ["sw_ke", "yo_ng", "ha_ng", "am_et", "so_so", "ln_cd", "sn_zw", "my_mm", "km_kh", "lo_la", "ne_np", "ps_af"],
    "all": list(LANGS),
}
CER_LANGS = {"cmn_hans_cn", "ja_jp", "my_mm", "km_kh", "lo_la"}  # no spaces between words


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/whisper-small")
    p.add_argument("--dtype", default="fp16", choices=DTYPES)
    p.add_argument("--backends", default="eager,emmy")
    p.add_argument("--frontend", default="hf", choices=["hf", "cuda"])
    p.add_argument("--languages", default=None, help="comma-separated FLEURS configs")
    p.add_argument("--preset", default="smoke", choices=PRESETS)
    p.add_argument("--dataset", default="google/fleurs")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=50, help="utterances per language; 0 = whole split")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    import jiwer
    from datasets import load_dataset

    dtype = DTYPES[args.dtype]
    model, processor = load_whisper(args.model, dtype)
    normalize = getattr(processor.tokenizer, "basic_normalize", None) or (lambda s: s.lower().strip())
    feat = featurizer(processor, model, dtype, args.frontend)
    langs = args.languages.split(",") if args.languages else PRESETS[args.preset]
    tag = args.model.split("/")[-1]
    out = Path(args.out or f"results/fleurs_{tag}_{args.dtype}.json")
    rows = []

    for cfg in langs:
        try:
            ds = load_dataset(args.dataset, cfg, split=args.split)
            if args.limit:
                ds = ds.select(range(min(args.limit, len(ds))))
        except Exception:  # noqa: BLE001
            rows.append({"lang": cfg, "status": "load_error", "error": traceback.format_exc(limit=3)})
            print(f"{cfg}: could not load")
            continue
        feats = [feat(r["audio"]["array"]) for r in ds]
        refs = [normalize(r["transcription"]) for r in ds]
        gen = dict(language=LANGS.get(cfg, cfg.split("_")[0]), task="transcribe", max_new_tokens=225)
        metric = jiwer.cer if cfg in CER_LANGS else jiwer.wer
        outputs = {}
        for backend in args.backends.split(","):
            torch._dynamo.reset()
            row = {"lang": cfg, "backend": backend, "n": len(ds), "metric": metric.__name__}
            try:
                with compiled_encoder(model, backend), torch.no_grad():
                    t0 = time.perf_counter()
                    hyps = [normalize(processor.batch_decode(model.generate(f, **gen), skip_special_tokens=True)[0])
                            for f in feats]
                    torch.cuda.synchronize()
                row.update(status="ok", error_rate=metric(refs, hyps), wall_s=time.perf_counter() - t0)
                outputs[backend] = hyps
                if backend != "eager" and "eager" in outputs:
                    row["identical_to_eager"] = sum(a == b for a, b in zip(outputs["eager"], hyps)) / len(hyps)
                    row["delta_vs_eager"] = row["error_rate"] - next(
                        r["error_rate"] for r in rows if r.get("lang") == cfg and r.get("backend") == "eager")
            except Exception:  # noqa: BLE001
                row.update(status="run_error", error=traceback.format_exc(limit=20))
            rows.append(row)
            print(f"{cfg:<12} {backend:<9} {row['status']:<9} "
                  f"{row.get('metric', '')}={row.get('error_rate', float('nan')):.4f} "
                  f"same_as_eager={row.get('identical_to_eager', '-')}")
        out.parent.mkdir(parents=True, exist_ok=True)  # save after every language: long runs survive interruption
        out.write_text(json.dumps({"environment": environment(), "meta": {"stage": "fleurs", "model": args.model,
                                   "dtype": args.dtype, "frontend": args.frontend}, "rows": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
