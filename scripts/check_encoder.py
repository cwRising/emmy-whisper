"""Stage 1: compile the whole Whisper audio encoder with eager, Inductor and Emmy; check accuracy and time it.

The encoder always sees 30 s of audio (80 or 128 mel bins x 3000 frames), so its shapes are static: a natural first
target for Emmy, which compiles static shapes only.

    python scripts/check_encoder.py --model openai/whisper-tiny --dtype fp16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emmy_whisper.common import BACKENDS, DTYPES, compare, compile_module, load_whisper, print_records, run_target, save


class EncoderOnly(torch.nn.Module):
    """The encoder as a plain tensor -> tensor function, so every backend sees the same graph."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_features):
        return self.encoder(input_features).last_hidden_state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/whisper-tiny")
    p.add_argument("--dtype", default="fp16", choices=DTYPES)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--backends", default=",".join(BACKENDS))
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--trace", help="also write Emmy's traced graphs to this golden, for `emmy run --golden ... --bench`")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.manual_seed(0)
    dtype = DTYPES[args.dtype]
    model, _ = load_whisper(args.model, dtype)
    enc = EncoderOnly(model.model.encoder).eval()
    n_mels = model.config.num_mel_bins
    x = torch.randn(args.batch, n_mels, 3000, device="cuda", dtype=dtype)

    with torch.no_grad():
        ref = enc(x)
        # How far eager at this dtype already sits from float32: the scale against which compiled errors are read.
        ref32 = EncoderOnly(model.model.encoder.float()).eval()(x.float())
        model.model.encoder.to(dtype)
    baseline = compare(ref, ref32)
    print(f"eager {args.dtype} vs fp32: max_err={baseline['max_abs_err']:.2e} cos={baseline['cosine']:.6f}")

    records = []
    for backend in args.backends.split(","):
        torch._dynamo.reset()
        opts = {"trace": args.trace} if (backend == "emmy" and args.trace) else None
        records.append(run_target(
            "encoder", backend, args.model, args.dtype,
            build=lambda b=backend, o=opts: compile_module(enc, b, o),
            inputs=(x,), reference=ref, warmup=args.warmup, iters=args.iters,
        ))
        print_records(records[-1:])

    name = args.model.split("/")[-1]
    out = args.out or f"results/encoder_{name}_{args.dtype}_b{args.batch}.json"
    save(records, out, meta={"stage": "encoder", "batch": args.batch, "eager_vs_fp32": baseline})


if __name__ == "__main__":
    main()
