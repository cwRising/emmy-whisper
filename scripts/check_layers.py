"""Stage 2: compile single Whisper blocks with each backend, the way Emmy's own goldens check LLM layers.

Targets, all at static shapes:
  conv_frontend   the two Conv1d + GELU layers and positional embedding in front of the encoder
  encoder_layer   one encoder block (self-attention over 1500 frames + MLP)
  decoder_layer   one decoder block at decode width (N new tokens, cross-attention over 1500 encoder frames)

    python scripts/check_layers.py --model openai/whisper-small --dtype fp16 --decode-tokens 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emmy_whisper.common import BACKENDS, DTYPES, compile_module, load_whisper, print_records, run_target, save


def first(out):
    """Transformers layers return a tensor or a tuple whose first item is the hidden state."""
    return out[0] if isinstance(out, (tuple, list)) else out


class ConvFrontend(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.conv1, self.conv2, self.embed_positions = encoder.conv1, encoder.conv2, encoder.embed_positions

    def forward(self, input_features):
        h = torch.nn.functional.gelu(self.conv1(input_features))
        h = torch.nn.functional.gelu(self.conv2(h)).permute(0, 2, 1)
        return h + self.embed_positions.weight[: h.shape[1]]


class EncoderLayer(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, h):
        return first(self.layer(h, attention_mask=None))


class DecoderLayer(torch.nn.Module):
    """One decoder block without a KV cache: N query tokens attend to themselves and to the encoder output."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, h, enc):
        return first(self.layer(h, attention_mask=None, encoder_hidden_states=enc, use_cache=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="openai/whisper-tiny")
    p.add_argument("--dtype", default="fp16", choices=DTYPES)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--decode-tokens", type=int, default=1, help="query tokens for the decoder layer")
    p.add_argument("--layer", type=int, default=0, help="which encoder/decoder block to take")
    p.add_argument("--backends", default=",".join(BACKENDS))
    p.add_argument("--targets", default="conv_frontend,encoder_layer,decoder_layer")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--trace", help="also write Emmy's traced graphs to this golden")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    torch.manual_seed(0)
    dtype = DTYPES[args.dtype]
    model, _ = load_whisper(args.model, dtype)
    cfg, enc, dec = model.config, model.model.encoder, model.model.decoder
    b, d = args.batch, cfg.d_model
    frames = cfg.max_source_positions  # 1500 after the stride-2 convolution

    targets = {
        "conv_frontend": (ConvFrontend(enc), (torch.randn(b, cfg.num_mel_bins, 3000, device="cuda", dtype=dtype),)),
        "encoder_layer": (EncoderLayer(enc.layers[args.layer]), (torch.randn(b, frames, d, device="cuda", dtype=dtype),)),
        "decoder_layer": (DecoderLayer(dec.layers[args.layer]), (
            torch.randn(b, args.decode_tokens, d, device="cuda", dtype=dtype),
            torch.randn(b, frames, d, device="cuda", dtype=dtype),
        )),
    }

    records = []
    for name in args.targets.split(","):
        module, inputs = targets[name]
        module.eval()
        with torch.no_grad():
            ref = module(*inputs)
        label = f"{name}[{args.layer}]" if name != "conv_frontend" else name
        if name == "decoder_layer":
            label += f"@{args.decode_tokens}tok"
        for backend in args.backends.split(","):
            torch._dynamo.reset()
            opts = {"trace": args.trace} if (backend == "emmy" and args.trace) else None
            records.append(run_target(
                label, backend, args.model, args.dtype,
                build=lambda m=module, bk=backend, o=opts: compile_module(m, bk, o),
                inputs=inputs, reference=ref, warmup=args.warmup, iters=args.iters,
            ))
            print_records(records[-1:])

    tag = args.model.split("/")[-1]
    out = args.out or f"results/layers_{tag}_{args.dtype}_b{b}_dec{args.decode_tokens}.json"
    save(records, out, meta={"stage": "layers", "batch": b, "layer": args.layer, "decode_tokens": args.decode_tokens})


if __name__ == "__main__":
    main()
