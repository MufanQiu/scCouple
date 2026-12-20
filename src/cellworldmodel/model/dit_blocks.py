"""Transformer building blocks of the generator: RMSNorm, rotary position embedding, SwiGLU feed-forward,
multi-head self-attention with query/key normalization, and a DiT block with adaLN-Zero conditioning.

Reference implementation: the generator of the official implementation of Generative Modeling via Drifting
(Deng et al., arXiv:2602.04770; github.com/lambertae/drifting, commit 45ff0330, ``models/generator.py``, JAX/Flax,
MIT License, Copyright (c) 2026 Mingyang Deng, He Li, Tianhong Li, Yilun Du, Kaiming He; see THIRD_PARTY_NOTICES.md
at the repository root).  The blocks below are PyTorch versions of its ``RMSNorm``, ``apply_rope`` / ``rotate_half``,
``SwiGLUFFN``, ``Attention``, ``modulate`` and ``LightningDiTBlock``.  The released weights were trained with the
variants below, which differ from the reference in these points (the behaviour of this package is that of the trained
models):

- ``RMSNorm`` divides by sqrt(mean(x^2) + eps) instead of multiplying by its ``rsqrt``, without a float32 upcast
  (the same function; the floating-point operations are those of the training runs).
- ``RotaryPositionEmbedding`` uses the same frequencies base^(-2i/dim), the same half-split rotation and base 10000,
  but keeps the cosine and sine tables as non-saved buffers of shape (1, 1, positions, head_dim) for queries and keys
  laid out as (batch, heads, tokens, head_dim).
- ``SwiGLU`` has no biases and a hidden width of ``int(dim * mlp_ratio)`` (the reference: biases, and 2/3 of that
  width rounded up to a multiple of 32).
- ``Attention`` has no bias on the ``qkv`` projection by default, always uses RMS query/key normalization when
  ``use_qk_norm``, multiplies the logits Q K^T by 1/sqrt(head_dim) after the product (the reference scales Q
  before it), and takes the rotary tables as arguments.
- ``DiTBlock`` computes the adaLN modulation in the model's dtype.

The definitions behind them, and other permissively licensed implementations whose module layout these follow:

- RMSNorm: Zhang & Sennrich, 2019, arXiv:1910.07467 (``torch.nn.RMSNorm``, BSD-3-Clause, computes the same function
  with ``rsqrt``).
- Rotary position embedding: Su et al., RoFormer, arXiv:2104.09864; half-split ``rotate_half`` /
  ``apply_rotary_pos_emb`` as in Hugging Face transformers, ``models/llama/modeling_llama.py`` (Apache-2.0).
- SwiGLU: Shazeer, 2020, arXiv:2002.05202; gate, value and output projections as in ``timm.layers.mlp.SwiGLU``
  (pytorch-image-models, Apache-2.0).
- Attention: Vaswani et al., 2017, arXiv:1706.03762, with query/key normalization (Dehghani et al., 2023,
  arXiv:2302.05442); one fused ``qkv`` projection and an output ``proj`` as in ``timm.layers.attention.Attention``
  (Apache-2.0).  The weights are computed explicitly rather than with
  ``torch.nn.functional.scaled_dot_product_attention``, whose kernels accumulate in a different order.
- adaLN-Zero block: DiT (Peebles & Xie, 2023, arXiv:2212.09748), as ``modulate`` and ``SiTBlock`` in SiT
  (github.com/willisma/SiT, MIT).

Attribute names, parameter and buffer names and shapes, and the order in which submodules are created are part of the
interface: the released checkpoints load into these modules with ``strict=True``, and the creation order fixes how a
seeded run draws the initial weights.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root-mean-square normalization over the last dimension with a learned per-feature gain ``weight``."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        root_mean_square = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / root_mean_square * self.weight


class RotaryPositionEmbedding(nn.Module):
    """Cosine and sine tables of the rotary embedding for positions 0, 1, ..., ``max_seq_len`` - 1.

    Frequencies are base^(-2i/dim) for i = 0, ..., dim/2 - 1; each frequency is used for two features, one in each
    half of the head dimension (the half-split convention of ``rotate_half``).  The tables are buffers that are not
    saved in the state dict; a longer sequence than the table extends it.
    """

    def __init__(self, dim: int, max_seq_len: int = 64, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        exponents = torch.arange(0, dim, 2, dtype=torch.float32) / dim
        self.register_buffer("inv_freq", 1.0 / (base ** exponents), persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        positions = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        angles = torch.outer(positions, self.inv_freq)
        table = torch.cat([angles, angles], dim=-1)
        self.register_buffer("cos_cached", table.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", table.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin), each of shape (1, 1, seq_len, dim), on ``device``."""
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]
        return cos.to(device), sin.to(device)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """(x1, x2) -> (-x2, x1) for the two halves of the last dimension."""
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor,
               sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries and keys by their position's angles."""
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class SwiGLU(nn.Module):
    """W2 (SiLU(W1 x) * W3 x): ``w1`` is the gate projection, ``w3`` the value projection, ``w2`` the output."""

    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden_features, bias=False)
        self.w2 = nn.Linear(hidden_features, out_features, bias=False)
        self.w3 = nn.Linear(in_features, hidden_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w1(x))
        value = self.w3(x)
        return self.w2(gate * value)


class Attention(nn.Module):
    """Multi-head self-attention with optional per-head RMS normalization of queries and keys and optional rotary
    position embedding."""

    def __init__(self, dim: int, num_heads: int = 6, qkv_bias: bool = False,
                 use_qk_norm: bool = True):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_qk_norm = use_qk_norm
        if use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, rope_cos: Optional[torch.Tensor] = None,
                rope_sin: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch, tokens, channels = x.shape
        # (batch, tokens, 3 * channels) -> (3, batch, heads, tokens, head_dim)
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if rope_cos is not None:
            q, k = apply_rope(q, k, rope_cos, rope_sin)
        weights = (torch.matmul(q, k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        heads = torch.matmul(weights, v)
        return self.proj(heads.transpose(1, 2).reshape(batch, tokens, channels))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Per-sample affine modulation of every token: x * (1 + scale) + shift."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """Pre-norm transformer block whose norms are modulated, and whose two residual branches are gated, by six
    vectors regressed from the conditioning vector ``c`` (adaLN-Zero)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 use_qk_norm: bool = True):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, use_qk_norm=use_qk_norm)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * mlp_ratio), dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def forward(self, x: torch.Tensor, c: torch.Tensor,
                rope_cos: Optional[torch.Tensor] = None,
                rope_sin: Optional[torch.Tensor] = None) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        attended = self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope_cos, rope_sin)
        x = x + gate_msa.unsqueeze(1) * attended
        transformed = self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x + gate_mlp.unsqueeze(1) * transformed
