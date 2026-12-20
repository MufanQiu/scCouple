"""Prediction helpers shared by downstream evaluation tasks."""
from __future__ import annotations

import math

import torch


@torch.no_grad()
def predict_at_delta(model, src: torch.Tensor, delta: float, K: int, dim: int,
                     device: torch.device, eval_batch: int = 512, context=None) -> torch.Tensor:
    preds = []
    for i in range(0, src.shape[0], eval_batch):
        src_b = src[i:i + eval_batch]
        eps = torch.randn(src_b.shape[0], K, dim, device=device)
        delta_t = torch.full((src_b.shape[0],), float(delta), device=device, dtype=src_b.dtype)
        pred_b = model(src_b, delta_t, eps,
                       **({"context": context[i:i + eval_batch]} if context is not None else {})).reshape(-1, dim)
        preds.append(pred_b)
    return torch.cat(preds, dim=0)


class ScaledNoiseGenerator(torch.nn.Module):
    """Inference-only control: run a one-step generator on ``noise_scale * epsilon``.

    Opt-in wrapper; callers that do not construct it are unchanged.  The benchmark
    generators read epsilon only through their noise route (``sigma * eps`` for the
    Waddington-DiT residual, the noise token for DriftDiT1D, both for the stochastic
    landscape), so scaling the tensor scales the noise wherever it enters.
    ``noise_scale=1`` passes epsilon through untouched (no multiplication).

    ``source_chunk`` optionally evaluates one call on consecutive chunks of at most
    that many sources and concatenates the outputs.  The generators treat rows
    independently, so chunking bounds peak memory without changing the function;
    only kernel batch shapes (and hence floating-point rounding) can differ.
    """

    def __init__(self, generator: torch.nn.Module, noise_scale: float = 1.0,
                 source_chunk: int | None = None) -> None:
        super().__init__()
        noise_scale = float(noise_scale)
        if not math.isfinite(noise_scale) or noise_scale < 0:
            raise ValueError(f"noise_scale must be finite and non-negative, got {noise_scale}")
        if source_chunk is not None and int(source_chunk) < 1:
            raise ValueError(f"source_chunk must be positive, got {source_chunk}")
        self.generator = generator
        self.noise_scale = noise_scale
        self.source_chunk = None if source_chunk is None else int(source_chunk)

    def forward(self, z: torch.Tensor, delta: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
        if self.noise_scale != 1.0:
            epsilon = epsilon * self.noise_scale
        n = self.source_chunk
        if n is None or z.shape[0] <= n:
            return self.generator(z, delta, epsilon)
        return torch.cat([self.generator(z[i:i + n], delta[i:i + n], epsilon[i:i + n])
                          for i in range(0, z.shape[0], n)], dim=0)
