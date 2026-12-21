"""Run Whisper's generate() with the audio encoder swapped for a compiled one."""

from __future__ import annotations

from contextlib import contextmanager

import torch


class EncoderOnly(torch.nn.Module):
    """The encoder as a plain tensor -> tensor function, so every backend sees the same graph."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_features):
        return self.encoder(input_features).last_hidden_state


class CompiledEncoder(torch.nn.Module):
    """Stands in for the Transformers encoder inside generate(): same call, the compiled function inside."""

    def __init__(self, encoder, fn):
        super().__init__()
        self.inner, self.fn = encoder, fn
        self.config = encoder.config
        self.main_input_name = getattr(encoder, "main_input_name", "input_features")

    def forward(self, input_features, *args, **kwargs):
        from transformers.modeling_outputs import BaseModelOutput

        return BaseModelOutput(last_hidden_state=self.fn(input_features))


@contextmanager
def compiled_encoder(model, backend: str):
    """Within the block, model.generate() runs its encoder through `backend` (eager leaves the model untouched)."""
    from emmy_whisper.common import compile_module

    original = model.model.encoder
    if backend != "eager":
        model.model.encoder = CompiledEncoder(original, compile_module(EncoderOnly(original).eval(), backend))
    try:
        yield model
    finally:
        model.model.encoder = original


def featurizer(processor, model, dtype, frontend: str):
    """audio -> [1, n_mels, 3000] features on the GPU, from HF's CPU extractor or the CUDA kernel."""
    if frontend == "cuda":
        from emmy_whisper.frontend import GpuFeatureExtractor

        return GpuFeatureExtractor(model.config.num_mel_bins, dtype)
    return lambda a: processor(a, sampling_rate=16000, return_tensors="pt").input_features.to("cuda", dtype)
