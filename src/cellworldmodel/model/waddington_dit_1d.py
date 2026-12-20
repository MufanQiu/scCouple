"""Waddington-DiT residual generator with explicit potential-curl decomposition.

The residual keeps the biological potential-curl-noise form:

    R_theta(z, Delta, epsilon) =
        -grad_z U_theta(z, Delta)
        + (A_theta(z, Delta) - A_theta(z, Delta)^T) z
        + sigma_theta * epsilon

but replaces the MLP feature extractor used by `PCCellDriftMLP` with the same
short-token DiT backbone as methods m9/m10 (the DiT generators; m10 adds the
drifting-field loss and the downhill regularizer). The residual is still explicit and
interpretable; DiT only parameterizes U and low-rank A from (z, Delta).

`stochastic_landscape=True` (default off) also feeds each noise sample to the
features as one extra token, so every sample k has its own landscape:

    R_theta(z, Delta, epsilon_k) =
        -grad_z U_theta(z, Delta, epsilon_k)
        + S_theta(z, Delta, epsilon_k) z
        + sigma_theta * epsilon_k

with the gradient taken with respect to z only.  Each sample still moves by a
potential gradient plus antisymmetric motion, but different samples of one
source may fall into different basins.  Representative (downhill, mean,
potential and diagnostic) queries use the zero-noise token.

`stochastic_landscape_noise_init="zero"` (default "xavier") starts the noise
projection at zero, for warm starts from a default-architecture checkpoint: the
noise token is then the constant zero vector for every sample, and the only
tensors a default checkpoint lacks are named by `fresh_parameter_names()`.
`"frozen_zero"` (the additive-noise control) also keeps the projection W_eps at
zero for good (not trained): every sample of a source shares one landscape and
the samples differ only by sigma * epsilon, a Gaussian with a shared spread, with
the same tensors and parameter count as the stochastic landscape.

`activation_checkpointing=True` (default off) recomputes each DiT block of the
feature extractor during backward instead of storing its activations
(`torch.utils.checkpoint`, non-reentrant, so `torch.autograd.grad` and the
double backward through -grad_z U work).  It changes memory and time, not the
function: the same operations run on the same inputs.

`set_additive_noise_scale(a)` is an inference-only knob (default a = 1, off):
the state-independent term becomes a * sigma * epsilon while every other use of
epsilon is untouched, so with the stochastic landscape a = 0 keeps the noise
only inside the landscape (the token of U and S).  It is a plain attribute,
not part of the state dict.

`output_adapter_hidden=H > 0` (default 0, off; stochastic landscape only) adds
the zero-initialized output-displacement adapter of the unconstrained DriftDiT1D
(model/output_adapter.py) to the transition samples:
z_hat' = z_hat + adapter(z, z_hat, Delta).  It is built last, under a forked RNG
and from its own generator, so every default tensor and the global random stream
are unchanged and the adapted model starts at exactly the backbone's function.
Representative queries (mean, potential, downhill, diagnostics) stay the
backbone's.  With every backbone parameter frozen (adapter-only training on a
frozen backbone) nothing upstream of the adapter needs a
gradient, so unless a caller asks for the input graph the backbone runs with the
evaluation graph: the same values without the second-order graph of -grad_z U.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as _checkpoint

from cellworldmodel.model.br_celldrift_bench import AlphaGate, FourierTimeEmbedding
from cellworldmodel.model.dit_blocks import (
    DiTBlock,
    RMSNorm,
    RotaryPositionEmbedding,
    SwiGLU,
)


class BoundedLowFreqFourierTimeEmbedding(nn.Module):
    """Low-frequency Fourier features on dataset-normalized Delta.

    The legacy embedding uses raw Delta times log-spaced frequencies up to 1000.
    This variant keeps phase growth bounded for long ZESTA extrapolation by first
    normalizing Delta by the training time scale and then using period-based
    frequencies.
    """

    def __init__(
        self,
        out_dim: int,
        delta_scale: float,
        periods: tuple[float, ...] = (4.0, 8.0, 16.0, 32.0, 64.0, 128.0),
        transform: str = "normalized",
    ) -> None:
        super().__init__()
        if transform not in {"normalized", "log1p"}:
            raise ValueError(f"transform={transform!r}; expected normalized/log1p")
        self.transform = transform
        self.register_buffer("delta_scale", torch.tensor(float(max(delta_scale, 1e-6))), persistent=False)
        freqs = torch.tensor([2.0 * math.pi / p for p in periods], dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(2 * len(periods), out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def _scale_delta(self, delta: torch.Tensor) -> torch.Tensor:
        scale = self.delta_scale.to(device=delta.device, dtype=delta.dtype)
        if self.transform == "log1p":
            return torch.log1p(delta) / torch.log1p(scale)
        return delta / scale

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        x = self._scale_delta(delta)
        args = x[:, None] * self.freqs.to(device=delta.device, dtype=delta.dtype)[None, :]
        fourier = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.proj(fourier)


class Time2VecDeltaEmbedding(nn.Module):
    """Time2Vec-style Delta embedding with bounded low-frequency periodic terms."""

    def __init__(
        self,
        out_dim: int,
        n_periodic: int,
        delta_scale: float,
        transform: str = "normalized",
        min_period: float = 4.0,
        max_period: float = 128.0,
        max_omega: float = math.pi,
    ) -> None:
        super().__init__()
        if transform not in {"normalized", "log1p"}:
            raise ValueError(f"transform={transform!r}; expected normalized/log1p")
        self.transform = transform
        self.max_omega = float(max_omega)
        self.register_buffer("delta_scale", torch.tensor(float(max(delta_scale, 1e-6))), persistent=False)
        periods = torch.exp(torch.linspace(math.log(min_period), math.log(max_period), n_periodic))
        omega = 2.0 * math.pi / periods
        omega = torch.clamp(omega, max=0.95 * self.max_omega)
        self.raw_omega = nn.Parameter(torch.atanh(omega / self.max_omega))
        self.phase = nn.Parameter(torch.zeros(n_periodic))
        self.linear_weight = nn.Parameter(torch.ones(1))
        self.linear_bias = nn.Parameter(torch.zeros(1))
        self.proj = nn.Sequential(
            nn.Linear(1 + n_periodic, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def _scale_delta(self, delta: torch.Tensor) -> torch.Tensor:
        scale = self.delta_scale.to(device=delta.device, dtype=delta.dtype)
        if self.transform == "log1p":
            return torch.log1p(delta) / torch.log1p(scale)
        return delta / scale

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        x = self._scale_delta(delta)
        omega = self.max_omega * torch.tanh(self.raw_omega).to(device=delta.device, dtype=delta.dtype)
        phase = self.phase.to(device=delta.device, dtype=delta.dtype)
        periodic = torch.sin(x[:, None] * omega[None, :] + phase[None, :])
        linear_weight = self.linear_weight.to(device=delta.device, dtype=delta.dtype)
        linear_bias = self.linear_bias.to(device=delta.device, dtype=delta.dtype)
        linear = x[:, None] * linear_weight + linear_bias
        return self.proj(torch.cat([linear, periodic], dim=-1))


class ConditionedMLPBlock(nn.Module):
    """Time-conditioned residual MLP without token mixing or attention.

    At the same width, ratio+7/3 matches the leading parameter count of the
    replaced DiT attention, feed-forward and six-way modulation layers.
    """

    def __init__(self, dim: int, mlp_ratio: float):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * (mlp_ratio + 7.0 / 3.0)), dim)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.adaLN_modulation(condition).chunk(3, dim=1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class WaddingtonDiT1D(nn.Module):
    """DiT feature extractor + explicit Waddington residual decomposition."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int = 256,
        depth: int = 6,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        num_register_tokens: int = 4,
        time_emb_dim: int = 256,
        curl_rank: int = 16,
        action_dim: int = 0,
        tau_init: float = 1.0,
        use_rope: bool = True,
        curl_update: str = "additive",
        curl_time_mode: str = "full",
        hybrid_delta0: float = 36.0,
        hybrid_slope: float = 0.25,
        hard_delta0: float = 30.0,
        time_embedding_mode: str = "legacy_fourier",
        time_delta_transform: str = "normalized",
        time_delta_scale: float | None = None,
        curl_time_embedding_mode: str = "same",
        curl_time_delta_transform: str = "normalized",
        curl_time_delta_scale: float | None = None,
        growth_head: bool = False,
        growth_log_mass_clip: float = 8.0,
        growth_integration_steps: int = 1,
        disable_potential: bool = False,
        disable_curl: bool = False,
        disable_noise: bool = False,
        feature_backbone: str = "dit",
        stochastic_landscape: bool = False,
        stochastic_landscape_noise_init: str = "xavier",
        activation_checkpointing: bool = False,
        output_adapter_hidden: int = 0,
        output_adapter_seed: int = 0,
    ) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        if int(output_adapter_hidden) > 0 and not bool(stochastic_landscape):
            raise ValueError("output_adapter_hidden is wired into the stochastic landscape path only")
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.curl_rank = curl_rank
        self.num_register_tokens = num_register_tokens
        self.action_dim = action_dim
        self.use_rope = use_rope
        self.disable_potential = bool(disable_potential)
        self.disable_curl = bool(disable_curl)
        self.disable_noise = bool(disable_noise)
        if feature_backbone not in {"dit", "mlp"}:
            raise ValueError("feature_backbone must be dit or mlp")
        self.feature_backbone = feature_backbone
        self.stochastic_landscape = bool(stochastic_landscape)
        if self.stochastic_landscape and feature_backbone != "dit":
            raise ValueError("stochastic_landscape needs the token backbone (feature_backbone='dit')")
        # Runtime memory option only: no parameters, buffers or random draws depend on it.
        self.activation_checkpointing = bool(activation_checkpointing)
        if self.activation_checkpointing and feature_backbone != "dit":
            raise ValueError("activation_checkpointing is implemented for the DiT feature extractor only")
        # Inference knob for the state-independent term only (see set_additive_noise_scale).
        self.additive_noise_scale = 1.0
        if self.stochastic_landscape and curl_update != "additive":
            raise ValueError("stochastic_landscape is implemented for curl_update='additive' only")
        if stochastic_landscape_noise_init not in {"xavier", "zero", "frozen_zero"}:
            raise ValueError(f"Unknown stochastic_landscape_noise_init={stochastic_landscape_noise_init!r}")
        if stochastic_landscape_noise_init != "xavier" and not self.stochastic_landscape:
            raise ValueError("stochastic_landscape_noise_init applies only with stochastic_landscape=True")
        self.stochastic_landscape_noise_init = stochastic_landscape_noise_init
        valid_curl_updates = {
            "additive",
            "cayley_direct",
            "cayley_residual",
            "hybrid_delta",
            "hard_delta_cayley_residual",
        }
        if curl_update not in valid_curl_updates:
            raise ValueError(
                f"curl_update={curl_update!r}; expected one of {sorted(valid_curl_updates)}"
            )
        self.curl_update = curl_update
        if curl_time_mode not in {"full", "state_only", "separate"}:
            raise ValueError(f"curl_time_mode={curl_time_mode!r}; expected full/state_only/separate")
        self.curl_time_mode = curl_time_mode
        self.hybrid_delta0 = float(hybrid_delta0)
        self.hybrid_slope = float(hybrid_slope)
        self.hard_delta0 = float(hard_delta0)
        if time_embedding_mode not in {"legacy_fourier", "bounded_lowfreq_fourier", "time2vec"}:
            raise ValueError(
                f"time_embedding_mode={time_embedding_mode!r}; "
                "expected legacy_fourier/bounded_lowfreq_fourier/time2vec"
            )
        self.time_embedding_mode = time_embedding_mode
        self.time_delta_transform = time_delta_transform
        inferred_delta_scale = float(tau_init) * math.log(2.0)
        self.time_delta_scale = float(time_delta_scale) if time_delta_scale is not None else inferred_delta_scale
        if curl_time_embedding_mode not in {"same", "legacy_fourier", "bounded_lowfreq_fourier", "time2vec"}:
            raise ValueError(
                f"curl_time_embedding_mode={curl_time_embedding_mode!r}; "
                "expected same/legacy_fourier/bounded_lowfreq_fourier/time2vec"
            )
        if curl_time_mode == "separate" and curl_time_embedding_mode == "same":
            raise ValueError("curl_time_mode='separate' requires curl_time_embedding_mode != 'same'")
        self.curl_time_embedding_mode = curl_time_embedding_mode
        self.curl_time_delta_transform = curl_time_delta_transform
        self.curl_time_delta_scale = (
            float(curl_time_delta_scale) if curl_time_delta_scale is not None else self.time_delta_scale
        )
        self.growth_log_mass_clip = float(growth_log_mass_clip)
        if self.growth_log_mass_clip <= 0:
            raise ValueError("growth_log_mass_clip must be positive")
        self.growth_integration_steps = int(growth_integration_steps)
        if self.growth_integration_steps < 1:
            raise ValueError("growth_integration_steps must be positive")
        self.tokenizer_mode = "waddington_single"
        self.num_state_tokens = 1

        self.src_proj = nn.Linear(dim, hidden_dim)
        self.register_tokens = (
            nn.Parameter(torch.randn(1, num_register_tokens, hidden_dim) * 0.02)
            if feature_backbone == "dit" else None
        )
        self.action_proj = nn.Linear(action_dim, hidden_dim) if action_dim > 0 else None
        self.action_cond = (
            nn.Sequential(
                nn.Linear(action_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            if action_dim > 0 else None
        )
        self.time_embed = self._make_time_embedding(
            time_embedding_mode,
            hidden_dim,
            time_emb_dim,
            self.time_delta_scale,
            time_delta_transform,
        )
        self.curl_time_embed = (
            None if curl_time_embedding_mode == "same" else self._make_time_embedding(
                curl_time_embedding_mode,
                hidden_dim,
                time_emb_dim,
                self.curl_time_delta_scale,
                curl_time_delta_transform,
            )
        )
        self.alpha_gate = AlphaGate(tau_init=tau_init)

        head_dim = hidden_dim // num_heads
        max_tokens = (1 + num_register_tokens + (1 if action_dim > 0 else 0)
                      + (1 if self.stochastic_landscape else 0))
        self.rope = RotaryPositionEmbedding(dim=head_dim, max_seq_len=max(max_tokens, 8))
        self.blocks = nn.ModuleList([
            (DiTBlock(hidden_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
             if feature_backbone == "dit" else ConditionedMLPBlock(hidden_dim, mlp_ratio))
            for _ in range(depth)
        ])
        self.final_norm = RMSNorm(hidden_dim)
        self.final_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
        )

        self.U_head = nn.Linear(hidden_dim, 1)
        self.A_head = nn.Linear(hidden_dim, 2 * dim * curl_rank)
        self.growth_head = nn.Linear(hidden_dim, 1) if growth_head else None
        self._sigma_raw = nn.Parameter(torch.zeros(dim))
        self._init_weights()
        if self.disable_noise:
            self._sigma_raw.requires_grad_(False)
        self.noise_proj = None
        if self.stochastic_landscape:
            # Built after _init_weights so every default tensor keeps its seeded initial
            # value; initialized like DriftDiT1D.noise_proj.  With the adaLN-Zero gates at
            # zero the extra token cannot reach the source feature, so at initialization
            # the model computes exactly the default function of the shared tensors.
            self.noise_proj = nn.Linear(dim, hidden_dim)
            if stochastic_landscape_noise_init in ("zero", "frozen_zero"):
                # Warm start: the token is the zero vector for every sample; the weight
                # still receives a gradient through the attention it enters.
                nn.init.zeros_(self.noise_proj.weight)
            else:
                nn.init.xavier_uniform_(self.noise_proj.weight)
            nn.init.zeros_(self.noise_proj.bias)
            if stochastic_landscape_noise_init == "frozen_zero":
                # Additive-noise control (W_eps = 0): the projection is not trained, so the
                # noise token stays the zero vector and only sigma * eps varies by sample.
                self.noise_proj.weight.requires_grad_(False)
                self.noise_proj.bias.requires_grad_(False)
        # Opt-in (used for adapter-only training on a frozen backbone): the output-displacement adapter, built last,
        # under a forked RNG and from its own generator, so every tensor above and the global stream are unchanged
        # and the adapted model starts at exactly the backbone's function (model/output_adapter.py).
        self.output_adapter = None
        if int(output_adapter_hidden) > 0:
            from cellworldmodel.model.output_adapter import OutputDisplacementAdapter
            self.output_adapter = OutputDisplacementAdapter(dim, int(output_adapter_hidden), self.time_delta_scale,
                                                            int(output_adapter_seed))

    def fresh_parameter_names(self) -> Tuple[str, ...]:
        """Tensors that exist only because of a default-off switch.

        A checkpoint of the default architecture lacks them; the shape-matched
        loader keeps their constructor values instead of counting them as missing.
        """
        names = ("noise_proj.weight", "noise_proj.bias") if self.stochastic_landscape else ()
        if self.output_adapter is not None:
            names = names + tuple(f"output_adapter.{name}" for name in self.output_adapter.state_dict())
        return names

    def _backbone_frozen(self) -> bool:
        """True when no parameter outside the output adapter requires a gradient."""
        return not any(param.requires_grad for name, param in self.named_parameters()
                       if not name.startswith("output_adapter."))

    def _make_time_embedding(
        self,
        mode: str,
        hidden_dim: int,
        time_emb_dim: int,
        delta_scale: float,
        transform: str,
    ) -> nn.Module:
        if mode == "legacy_fourier":
            return FourierTimeEmbedding(hidden_dim, n_freqs=time_emb_dim // 2)
        if mode == "bounded_lowfreq_fourier":
            return BoundedLowFreqFourierTimeEmbedding(
                hidden_dim,
                delta_scale=delta_scale,
                transform=transform,
            )
        return Time2VecDeltaEmbedding(
            hidden_dim,
            n_periodic=time_emb_dim // 2,
            delta_scale=delta_scale,
            transform=transform,
        )

    @property
    def sigma(self) -> torch.Tensor:
        if self.disable_noise:
            return torch.zeros_like(self._sigma_raw)
        return torch.nn.functional.softplus(self._sigma_raw) + 1e-4

    def set_additive_noise_scale(self, value: float) -> None:
        """Scale only the state-independent sigma * epsilon term at inference (1 = off)."""
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"additive_noise_scale must be finite and non-negative, got {value}")
        self.additive_noise_scale = value

    def _additive_noise(self, epsilon: torch.Tensor) -> torch.Tensor:
        noise = self.sigma[None, None, :] * epsilon
        if self.additive_noise_scale != 1.0:
            noise = noise * self.additive_noise_scale
        return noise

    def _init_weights(self) -> None:
        # The DiT initialization (Peebles & Xie, 2023; as initialize_weights in SiT, MIT): Xavier-uniform linear
        # layers with zero biases, zero adaLN-Zero modulations, small random output heads.  The order of these calls
        # fixes the seeded initial weights.
        def _basic(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_basic)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_modulation[-1].weight)
        nn.init.zeros_(self.final_modulation[-1].bias)
        nn.init.normal_(self.U_head.weight, std=0.02)
        nn.init.zeros_(self.U_head.bias)
        nn.init.normal_(self.A_head.weight, std=0.02)
        nn.init.zeros_(self.A_head.bias)
        if self.growth_head is not None:
            nn.init.normal_(self.growth_head.weight, std=1e-3)
            nn.init.zeros_(self.growth_head.bias)

    def _representative_noise(self, z: torch.Tensor) -> Optional[torch.Tensor]:
        """Zero-noise token for representative queries; None on the default path."""
        return z.new_zeros(z.shape) if self.stochastic_landscape else None

    def _features(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        time_embed: nn.Module | None = None,
        action: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return DiT source-token feature h(z, Delta), or h(z, Delta, noise)."""
        if (noise is not None) != self.stochastic_landscape:
            raise ValueError("a noise token is required exactly when stochastic_landscape=True")
        B = z.shape[0]
        src = self.src_proj(z)
        if self.feature_backbone == "mlp":
            c = (time_embed or self.time_embed)(delta)
            if self.action_cond is not None and action is not None:
                c = c + self.action_cond(action)
            for block in self.blocks:
                src = block(src, c)
            shift, scale = self.final_modulation(c).chunk(2, dim=1)
            return self.final_norm(src) * (1 + scale) + shift
        src = src.unsqueeze(1)
        reg = self.register_tokens.expand(B, -1, -1)
        pieces = [src, reg]
        if noise is not None:
            # Same position as DriftDiT1D's noise token: after the register tokens.
            pieces.append(self.noise_proj(noise).unsqueeze(1))
        if self.action_proj is not None and action is not None:
            pieces.append(self.action_proj(action).unsqueeze(1))
        x = torch.cat(pieces, dim=1)
        c = (time_embed or self.time_embed)(delta)
        if self.action_cond is not None and action is not None:
            c = c + self.action_cond(action)
        if self.use_rope:
            rope_cos, rope_sin = self.rope(x.shape[1], x.device)
        else:
            rope_cos = rope_sin = None
        if self.activation_checkpointing and torch.is_grad_enabled():
            # Store only each block's inputs; recompute the block when backward needs it.
            for block in self.blocks:
                x = _checkpoint(block, x, c, rope_cos, rope_sin, use_reentrant=False)
        else:
            for block in self.blocks:
                x = block(x, c, rope_cos, rope_sin)
        shift, scale = self.final_modulation(c).chunk(2, dim=1)
        h = self.final_norm(x[:, 0, :]) * (1 + scale) + shift
        return h

    def _curl_from_features(self, h: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return S z and the low-rank factors defining S=A-A^T."""
        B = z.shape[0]
        a_flat = self.A_head(h)
        p_mat = a_flat[:, : self.dim * self.curl_rank].view(B, self.dim, self.curl_rank)
        q_mat = a_flat[:, self.dim * self.curl_rank:].view(B, self.dim, self.curl_rank)
        qz = torch.einsum("bdk,bd->bk", q_mat, z)
        pz = torch.einsum("bdk,bd->bk", p_mat, z)
        s_z = torch.einsum("bdk,bk->bd", p_mat, qz) - torch.einsum("bdk,bk->bd", q_mat, pz)
        return s_z, p_mat, q_mat

    def _curl_features(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        h_full: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.curl_time_mode == "state_only":
            return self._features(
                z,
                torch.zeros_like(delta),
                self.curl_time_embed,
                action,
                noise,
            )
        if self.curl_time_mode == "separate":
            return self._features(
                z,
                delta,
                self.curl_time_embed,
                action,
                noise,
            )
        return h_full

    def _cayley_rotate(
        self,
        z: torch.Tensor,
        alpha: torch.Tensor,
        p_mat: torch.Tensor,
        q_mat: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Cayley(alpha * (P Q^T - Q P^T)) to z.

        For antisymmetric S, Cayley(alpha S) is orthogonal:
            (I - alpha S / 2)^(-1) (I + alpha S / 2)
        so the curl component preserves ||z|| up to numerical solve error.
        """
        B, D = z.shape
        s_mat = torch.bmm(p_mat, q_mat.transpose(1, 2)) - torch.bmm(q_mat, p_mat.transpose(1, 2))
        scaled = 0.5 * alpha[:, None, None] * s_mat
        eye = torch.eye(D, device=z.device, dtype=z.dtype).expand(B, D, D)
        rhs = torch.bmm(eye + scaled, z.unsqueeze(-1))
        rotated = torch.linalg.solve(eye - scaled, rhs).squeeze(-1)
        return rotated

    def _deterministic_residual(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        components = self.decompose_deterministic_residual(
            z, delta, action=action, create_graph=self.training, detach_eval=not self.training
        )
        return components["det"]

    def decompose_deterministic_residual(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        create_graph: bool | None = None,
        detach_eval: bool = False,
        preserve_source_grad: bool = False,
        noise: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Return deterministic residual components.

        This is used both by training and by diagnostics. `det` is
        `-grad_u + curl`.  With `stochastic_landscape`, `noise` (same shape as
        `z`, one row per sample) is the token the components are conditioned on;
        it defaults to the zero-noise representative.  The gradient is always
        taken with respect to `z` only.
        """
        if create_graph is None:
            create_graph = self.training
        if noise is None:
            noise = self._representative_noise(z)
        with torch.enable_grad():
            z_req = z if preserve_source_grad and z.requires_grad else z.detach().requires_grad_(True)
            h = self._features(
                z_req,
                delta,
                action=action,
                noise=noise,
            )
            h_curl = self._curl_features(
                z_req,
                delta,
                h,
                action,
                noise,
            )
            if self.disable_potential:
                grad_u = torch.zeros_like(z_req)
            else:
                potential = self.U_head(h).sum()
                grad_u = torch.autograd.grad(
                    potential,
                    z_req,
                    create_graph=create_graph,
                    retain_graph=True,
                )[0]
            if self.disable_curl:
                s_z = torch.zeros_like(z_req)
                p_mat = z_req.new_zeros((len(z_req), self.dim, self.curl_rank))
                q_mat = torch.zeros_like(p_mat)
            else:
                s_z, p_mat, q_mat = self._curl_from_features(h_curl, z_req)
            det = -grad_u + s_z
            potential_per_cell = self.U_head(h).squeeze(-1)
        out = {
            "neg_grad_u": -grad_u,
            "curl": s_z,
            "det": det,
            "potential": potential_per_cell,
            "p_mat": p_mat,
            "q_mat": q_mat,
        }
        if detach_eval:
            out = {k: v.detach() for k, v in out.items()}
        return out

    def forward(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        epsilon: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        preserve_source_grad: bool = False,
        input_grad: bool = False,
    ) -> torch.Tensor:
        """One-step transition samples `z + alpha(delta) * (residual(z, delta) + sigma * epsilon)`.

        `input_grad=True` keeps the autograd graph from the deterministic residual
        back to `z` regardless of train/eval mode: `create_graph=True`, no eval
        detach, and the source graph preserved.  An external adapter that shifts
        the state before calling this base needs it to receive d(residual)/dz;
        the parameters keep their own `requires_grad`, so a frozen base stays
        frozen.  The default (`False`) keeps the standard path unchanged.
        """
        if self.action_dim > 0 and action is None:
            raise ValueError("action is required when action_dim > 0")
        B, K, D = epsilon.shape
        assert z.shape == (B, D)
        assert D == self.dim
        if self.stochastic_landscape:
            return self._stochastic_landscape_forward(
                z, delta, epsilon, action, preserve_source_grad=preserve_source_grad, input_grad=input_grad,
            )
        alpha = self.alpha_gate(delta)
        keep_input_graph = self.training or input_grad
        comp = self.decompose_deterministic_residual(
            z, delta, action=action, create_graph=keep_input_graph, detach_eval=not keep_input_graph,
            preserve_source_grad=preserve_source_grad or input_grad,
        )
        neg_grad_u = comp["neg_grad_u"]
        noise = self._additive_noise(epsilon)
        additive = z[:, None, :] + alpha[:, None, None] * (
            (neg_grad_u + comp["curl"])[:, None, :] + noise
        )
        if self.curl_update == "additive":
            return additive

        z_curl = self._cayley_rotate(z, alpha, comp["p_mat"], comp["q_mat"])
        cayley_direct = z_curl[:, None, :] + alpha[:, None, None] * (neg_grad_u[:, None, :] + noise)
        if self.curl_update == "hybrid_delta":
            beta = torch.sigmoid(self.hybrid_slope * (self.hybrid_delta0 - delta))
            return beta[:, None, None] * additive + (1.0 - beta[:, None, None]) * cayley_direct
        if self.curl_update == "cayley_direct":
            return cayley_direct

        safe_alpha = torch.clamp(alpha, min=1e-8)
        curl_residual = (z_curl - z) / safe_alpha[:, None]
        residual = (curl_residual + neg_grad_u)[:, None, :] + noise
        out = z[:, None, :] + alpha[:, None, None] * residual
        cayley_residual = torch.where(alpha[:, None, None] == 0, z[:, None, :], out)
        if self.curl_update == "hard_delta_cayley_residual":
            use_cayley = delta > self.hard_delta0
            return torch.where(use_cayley[:, None, None], cayley_residual, additive)
        return cayley_residual

    def _stochastic_landscape_forward(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        epsilon: torch.Tensor,
        action: Optional[torch.Tensor],
        *,
        preserve_source_grad: bool,
        input_grad: bool,
    ) -> torch.Tensor:
        """Additive update with one landscape per noise sample (K folded into the batch).

        Sample k of source i gets `-grad_z U(z_i, Delta_i, eps_ik) + S(z_i, Delta_i, eps_ik) z_i`,
        the gradient taken per sample with respect to its (repeated) state only, plus the
        kept state-independent term `sigma * eps_ik`.  Same train/eval/input-grad graph
        semantics as the default path.  With the output adapter (opt-in) its correction is
        added last; a fully frozen backbone then runs with the evaluation graph unless the
        caller asks for the source or input graph (see the module docstring).
        """
        B, K, D = epsilon.shape
        alpha = self.alpha_gate(delta)
        keep_input_graph = self.training or input_grad
        if (self.output_adapter is not None and keep_input_graph and not (preserve_source_grad or input_grad)
                and self._backbone_frozen()):
            keep_input_graph = False
        # Source-major rows (i, k) -> i * K + k, matching epsilon.reshape(B * K, D).
        z_rows = z.repeat_interleave(K, dim=0)
        comp = self.decompose_deterministic_residual(
            z_rows,
            delta.repeat_interleave(K, dim=0),
            action=None if action is None else action.repeat_interleave(K, dim=0),
            create_graph=keep_input_graph,
            detach_eval=not keep_input_graph,
            preserve_source_grad=preserve_source_grad or input_grad,
            noise=epsilon.reshape(B * K, D),
        )
        det = comp["det"].view(B, K, D)
        noise = self._additive_noise(epsilon)
        z_hat = z[:, None, :] + alpha[:, None, None] * (det + noise)
        if self.output_adapter is not None:
            z_hat = z_hat + self.output_adapter(z, z_hat, delta)
        return z_hat

    def predict_mean(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        n_mc: int = 32,
        antithetic: bool = False,
    ) -> torch.Tensor:
        # With stochastic_landscape this is the zero-noise representative (no RNG is
        # consumed), not the expectation over the noise-dependent landscapes.
        del n_mc, antithetic
        if self.action_dim > 0 and action is None:
            raise ValueError("action is required when action_dim > 0")
        alpha = self.alpha_gate(delta)
        comp = self.decompose_deterministic_residual(
            z, delta, action=action, create_graph=False, detach_eval=True
        )
        if self.curl_update == "additive":
            det = comp["det"]
            return z + alpha[:, None] * det
        z_curl = self._cayley_rotate(z, alpha, comp["p_mat"], comp["q_mat"])
        cayley_direct = z_curl + alpha[:, None] * comp["neg_grad_u"]
        if self.curl_update == "hybrid_delta":
            additive = z + alpha[:, None] * comp["det"]
            beta = torch.sigmoid(self.hybrid_slope * (self.hybrid_delta0 - delta))
            return beta[:, None] * additive + (1.0 - beta[:, None]) * cayley_direct
        if self.curl_update == "cayley_direct":
            return cayley_direct
        safe_alpha = torch.clamp(alpha, min=1e-8)
        curl_residual = (z_curl - z) / safe_alpha[:, None]
        out = z + alpha[:, None] * (curl_residual + comp["neg_grad_u"])
        cayley_residual = torch.where(alpha[:, None] == 0, z, out)
        if self.curl_update == "hard_delta_cayley_residual":
            additive = z + alpha[:, None] * comp["det"]
            use_cayley = delta > self.hard_delta0
            return torch.where(use_cayley[:, None], cayley_residual, additive)
        return cayley_residual

    def compute_potential(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.action_dim > 0 and action is None:
            raise ValueError("action is required when action_dim > 0")
        h = self._features(z, delta, action=action, noise=self._representative_noise(z))
        return self.U_head(h).squeeze(-1)

    def compute_growth(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        *,
        detach_features: bool = False,
    ) -> torch.Tensor:
        """Predict one scalar growth rate per source cell.

        Growth is intentionally independent of epsilon: all K stochastic
        descendants of one source cell share the same source-cell mass.
        """
        if self.growth_head is None:
            raise RuntimeError("growth_head is disabled for this model")
        if self.action_dim > 0 and action is None:
            raise ValueError("action is required when action_dim > 0")
        h = self._features(
            z,
            delta,
            action=action,
            noise=self._representative_noise(z),
        )
        if detach_features:
            h = h.detach()
        return self.growth_head(h).squeeze(-1)

    def compute_log_mass(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        *,
        detach_features: bool = False,
    ) -> torch.Tensor:
        """Return finite-interval log mass, optionally integrated along a path."""
        if self.growth_integration_steps == 1:
            growth = self.compute_growth(
                z,
                delta,
                action=action,
                detach_features=detach_features,
            )
            log_mass = self.alpha_gate(delta) * growth
        else:
            step_delta = delta / float(self.growth_integration_steps)
            log_mass = torch.zeros_like(delta)
            for step in range(self.growth_integration_steps):
                if step == 0:
                    state = z
                else:
                    fraction = float(step) / float(self.growth_integration_steps)
                    partial_delta = delta * fraction
                    state = self.predict_mean(
                        z,
                        partial_delta,
                        action=action,
                    ).detach()
                growth = self.compute_growth(
                    state,
                    step_delta,
                    action=action,
                    detach_features=detach_features,
                )
                log_mass = log_mass + self.alpha_gate(step_delta) * growth
        return torch.clamp(
            log_mass,
            min=-self.growth_log_mass_clip,
            max=self.growth_log_mass_clip,
        )

    def predict_mass(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        *,
        detach_features: bool = False,
    ) -> torch.Tensor:
        """Return positive per-source masses for a finite transition."""
        return torch.exp(
            self.compute_log_mass(
                z,
                delta,
                action=action,
                detach_features=detach_features,
            )
        )

    def waddington_regularization(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        noise = self._representative_noise(z)
        h = self._features(
            z,
            delta,
            action=action,
            noise=noise,
        )
        h_curl = self._curl_features(
            z,
            delta,
            h,
            action,
            noise,
        )
        curl, p_mat, q_mat = self._curl_from_features(h_curl, z)
        return {
            "wdit_a_fro": p_mat.pow(2).mean() + q_mat.pow(2).mean(),
            "wdit_curl_sq": curl.pow(2).sum(dim=-1).mean(),
        }

    def growth_regularization(
        self,
        z: torch.Tensor,
        delta: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        log_mass: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Return growth-energy, log-mass variance and gauge penalties."""
        if self.growth_head is None:
            raise RuntimeError("growth_head is disabled for this model")
        growth = self.compute_growth(z, delta, action=action)
        if log_mass is None:
            log_mass = self.compute_log_mass(z, delta, action=action)
        centered_log_mass = log_mass - log_mass.mean()
        return {
            "growth_energy": growth.pow(2).mean(),
            "growth_logvar": centered_log_mass.pow(2).mean(),
            "growth_gauge": log_mass.mean().pow(2),
        }


def WaddingtonDiT1D_Tiny(dim: int, **kwargs) -> WaddingtonDiT1D:
    return WaddingtonDiT1D(
        dim=dim, hidden_dim=256, depth=6, num_heads=4,
        num_register_tokens=4, mlp_ratio=4.0, **kwargs,
    )


def WaddingtonDiT1D_Small(dim: int, **kwargs) -> WaddingtonDiT1D:
    return WaddingtonDiT1D(
        dim=dim, hidden_dim=384, depth=12, num_heads=6,
        num_register_tokens=4, mlp_ratio=4.0, **kwargs,
    )


def WaddingtonDiT1D_Base(dim: int, **kwargs) -> WaddingtonDiT1D:
    return WaddingtonDiT1D(
        dim=dim, hidden_dim=512, depth=16, num_heads=8,
        num_register_tokens=8, mlp_ratio=4.0, **kwargs,
    )


def WaddingtonDiT1D_Micro(dim: int, **kwargs) -> WaddingtonDiT1D:
    # Parameter-matched control: 575,428 parameters at dim 128 with the stochastic-landscape
    # recipe (the largest population baseline, WFR-MFM, has 626,561); head dimension 64 as in the other sizes
    return WaddingtonDiT1D(
        dim=dim, hidden_dim=64, depth=3, num_heads=1,
        num_register_tokens=4, mlp_ratio=4.0, **kwargs,
    )


WADDINGTON_DIT_1D_MODELS = {
    "micro": WaddingtonDiT1D_Micro,
    "tiny": WaddingtonDiT1D_Tiny,
    "small": WaddingtonDiT1D_Small,
    "base": WaddingtonDiT1D_Base,
}
