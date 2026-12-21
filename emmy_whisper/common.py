"""Shared helpers: model loading, backends, timing, numerical comparison and result records."""

from __future__ import annotations

import json
import platform
import statistics
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

BACKENDS = ("eager", "inductor", "emmy")
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def load_whisper(model_id: str, dtype: torch.dtype, device: str = "cuda"):
    """Load a Whisper checkpoint and its processor in eval mode."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(model_id)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return model, processor


def compile_module(module: torch.nn.Module, backend: str, emmy_options: dict | None = None):
    """Wrap a module for one backend. Emmy only compiles static shapes, so every backend uses dynamic=False."""
    if backend == "eager":
        return module
    if backend == "inductor":
        return torch.compile(module, backend="inductor", dynamic=False)
    if backend == "emmy":
        return torch.compile(module, backend="emmy", dynamic=False, options=emmy_options or {})
    raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")


@torch.no_grad()
def time_cuda(fn, *args, warmup: int = 10, iters: int = 50) -> dict:
    """Median and spread of a call's GPU time in milliseconds, measured with CUDA events."""
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return {
        "median_ms": statistics.median(times),
        "p10_ms": times[len(times) // 10],
        "p90_ms": times[(len(times) * 9) // 10],
        "iters": iters,
    }


def compare(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """Error of an output against a reference, in float32."""
    o, r = out.float().flatten(), ref.float().flatten()
    diff = (o - r).abs()
    return {
        "max_abs_err": diff.max().item(),
        "mean_abs_err": diff.mean().item(),
        "cosine": torch.nn.functional.cosine_similarity(o, r, dim=0).item(),
        "has_nan": bool(torch.isnan(o).any().item()),
    }


@dataclass
class Record:
    """One measured (or failed) target on one backend. Failures are kept: each one is a candidate Emmy issue."""

    target: str
    backend: str
    model_id: str
    dtype: str
    status: str = "ok"  # ok | compile_error | run_error
    compile_s: float | None = None
    timing: dict | None = None
    accuracy: dict | None = None
    error: str | None = None
    extra: dict = field(default_factory=dict)


def run_target(target: str, backend: str, model_id: str, dtype: str, build, inputs: tuple, reference,
               warmup: int, iters: int) -> Record:
    """Compile (on first call), check against the reference and time one target, recording any failure."""
    rec = Record(target=target, backend=backend, model_id=model_id, dtype=dtype)
    try:
        fn = build()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = fn(*inputs)  # the first call compiles
        torch.cuda.synchronize()
        rec.compile_s = time.perf_counter() - t0
    except Exception:  # noqa: BLE001 - every failure is data for an issue report
        rec.status, rec.error = "compile_error", traceback.format_exc(limit=20)
        return rec
    try:
        rec.accuracy = compare(out, reference) if reference is not None else None
        rec.timing = time_cuda(fn, *inputs, warmup=warmup, iters=iters)
    except Exception:  # noqa: BLE001
        rec.status, rec.error = "run_error", traceback.format_exc(limit=20)
    return rec


def environment() -> dict:
    """GPU, driver and package versions, saved beside every result file."""
    import importlib.metadata as md

    def version(pkg):
        try:
            return md.version(pkg)
        except md.PackageNotFoundError:
            return None

    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {
        "gpu": gpu.name if gpu else None,
        "compute_capability": f"{gpu.major}.{gpu.minor}" if gpu else None,
        "gpu_memory_gib": round(gpu.total_memory / 2**30, 1) if gpu else None,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "transformers": version("transformers"),
        "emmy-ml": version("emmy-ml"),
        "python": platform.python_version(),
    }


def save(records: list[Record], path: str | Path, meta: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"environment": environment(), "meta": meta or {}, "records": [asdict(r) for r in records]}
    path.write_text(json.dumps(payload, indent=2))
    print(f"wrote {path}")


def print_records(records: list[Record]) -> None:
    for r in records:
        if r.status != "ok":
            first = (r.error or "").strip().splitlines()[-1] if r.error else ""
            print(f"  {r.target:<28} {r.backend:<9} {r.status}: {first[:120]}")
            continue
        acc = r.accuracy or {}
        print(f"  {r.target:<28} {r.backend:<9} {r.timing['median_ms']:9.3f} ms  "
              f"max_err={acc.get('max_abs_err', float('nan')):.2e} cos={acc.get('cosine', float('nan')):.6f}")
