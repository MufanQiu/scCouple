"""Opt-in output-displacement adapter for the unconstrained DriftDiT1D (and the stochastic-landscape Waddington-DiT).

A zero-initialized residual MLP on the generator's output displacement:

    z_hat' = z_hat + s * (W2 SiLU(W1 [(z - m) / s ; (z_hat - z) / s ; delta / delta_scale] + b1) + b2)

with m, s the scorer's train-split coordinate mean and standard deviation (buffers the trainer sets and the
checkpoint carries).  W2 and b2 start at zero, so the adapted model computes exactly the backbone's function at
initialization; W1 is drawn from a dedicated generator and the layers are built under a forked RNG, so adding the
adapter neither consumes the global random stream nor changes any backbone tensor.  The adapter reads the source
state, the backbone's per-sample displacement and the horizon, so it can move every sample (and with it each
source's fate distribution) while the backbone stays frozen.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class OutputDisplacementAdapter(nn.Module):
    def __init__(self, dim: int, hidden: int, delta_scale: float, seed: int):
        super().__init__()
        if int(hidden) < 1:
            raise ValueError("the output adapter needs at least one hidden unit")
        if not math.isfinite(float(delta_scale)) or float(delta_scale) <= 0:
            raise ValueError("delta_scale must be finite and positive")
        self.dim, self.hidden, self.delta_scale = int(dim), int(hidden), float(delta_scale)
        self.register_buffer("shift", torch.zeros(self.dim))
        self.register_buffer("scale", torch.ones(self.dim))
        with torch.random.fork_rng(devices=[]):  # nn.Linear's default init draws from the CPU generator
            self.inp = nn.Linear(2 * self.dim + 1, self.hidden)
            self.out = nn.Linear(self.hidden, self.dim)
        generator = torch.Generator(device="cpu").manual_seed(int(seed))
        bound = math.sqrt(6.0 / float(2 * self.dim + 1 + self.hidden))  # Xavier uniform
        with torch.no_grad():
            self.inp.weight.copy_(torch.empty_like(self.inp.weight).uniform_(-bound, bound, generator=generator))
            self.inp.bias.zero_()
            self.out.weight.zero_()
            self.out.bias.zero_()

    @torch.no_grad()
    def set_coordinates(self, mean, std) -> None:
        """Input and output coordinate statistics (the scorer's train-split mean and standard deviation)."""
        mean = torch.as_tensor(mean, dtype=self.shift.dtype).reshape(-1)
        std = torch.as_tensor(std, dtype=self.scale.dtype).reshape(-1)
        if mean.shape[0] != self.dim or std.shape[0] != self.dim:
            raise ValueError(f"coordinate statistics must have {self.dim} values")
        if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(std).all()) or bool((std <= 0).any()):
            raise ValueError("coordinate statistics must be finite with a positive standard deviation")
        self.shift.copy_(mean.to(self.shift.device))
        self.scale.copy_(std.to(self.scale.device))

    def forward(self, z: torch.Tensor, z_hat: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Correction added to z_hat; z (B, dim), z_hat (B, K, dim), delta (B,) -> (B, K, dim)."""
        b, k, d = z_hat.shape
        source = ((z - self.shift) / self.scale)[:, None, :].expand(b, k, d)
        displacement = (z_hat - z[:, None, :]) / self.scale
        horizon = (delta.to(z_hat.dtype) / self.delta_scale)[:, None, None].expand(b, k, 1)
        hidden = F.silu(self.inp(torch.cat([source, displacement, horizon], dim=-1)))
        return self.scale * self.out(hidden)
