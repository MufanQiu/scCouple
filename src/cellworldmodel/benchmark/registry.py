"""Registries for benchmark dataset adapters and model constructors."""
from __future__ import annotations

from typing import Optional

import numpy as np

from cellworldmodel.model.br_celldrift_bench import BRCellDriftMLP
from cellworldmodel.model.drift_dit_1d import DRIFT_DIT_1D_MODELS
from cellworldmodel.model.pc_celldrift_bench import PCCellDriftMLP
from cellworldmodel.model.waddington_dit_1d import WADDINGTON_DIT_1D_MODELS


METHODS = {"m1", "m2", "m7", "m8", "m9", "m10"}


def build_adapter(dataset: str, pcs: int, seed: int):
    """Build dataset adapter. `seed` is the split seed."""
    if dataset == "paper_weinreb_scvi128":
        from cellworldmodel.benchmark.paper_bench_adapter import PaperBenchScVI128Adapter
        return PaperBenchScVI128Adapter("weinreb", seed=seed)
    if dataset == "paper_veres_scvi128":
        from cellworldmodel.benchmark.paper_bench_adapter import PaperBenchScVI128Adapter
        return PaperBenchScVI128Adapter("veres", seed=seed)
    if dataset.startswith("paper_native_"):
        # generic: paper_native_<name> reads <representation root>/<name>,
        # letting a benchmark that ships its own aligned coordinates reuse the
        # whole shared-representation protocol without a bespoke adapter.
        from cellworldmodel.benchmark.paper_bench_adapter import PaperBenchScVI128Adapter
        return PaperBenchScVI128Adapter(dataset[len("paper_native_"):], seed=seed)
    raise ValueError(f"Unknown dataset: {dataset}")


def build_model(method: str, dim: int, cfg: dict, tau_init: float):
    """Instantiate model based on method."""
    if int(cfg.get("output_adapter_hidden", 0) or 0) > 0 and method not in ("m9", "m10"):
        raise ValueError("output_adapter_hidden applies to the unconstrained DriftDiT1D only")
    common = dict(
        dim=dim,
        hidden_dim=cfg["hidden_dim"],
        n_layers=cfg["n_layers"],
        time_emb_dim=cfg["time_emb_dim"],
        tau_init=tau_init,
    )
    if method in ("m1", "m7"):
        return BRCellDriftMLP(noise_dim=cfg["noise_dim"], **common)
    if method in ("m2", "m8"):
        return PCCellDriftMLP(curl_rank=16, **common)
    if method in ("m9", "m10"):
        dit_size = cfg.get("dit_size", "tiny")
        sizes = WADDINGTON_DIT_1D_MODELS if bool(cfg.get("waddington_dit", False)) else DRIFT_DIT_1D_MODELS
        if dit_size not in sizes:
            raise ValueError(f"Unknown dit_size={dit_size!r}; expected one of {sorted(sizes)}")
        # Opt-in output-displacement adapter; absent from cfg, nothing below changes.
        adapter_kwargs = {}
        if int(cfg.get("output_adapter_hidden", 0) or 0) > 0:
            adapter_kwargs = {"output_adapter_hidden": int(cfg["output_adapter_hidden"]),
                              "output_adapter_seed": int(cfg.get("output_adapter_seed", 0))}
        if bool(cfg.get("waddington_dit", False)):
            # The adapter is also wired into the stochastic-landscape residual (opt-in, frozen-backbone probe).
            if adapter_kwargs and not bool(cfg.get("wdit_stochastic_landscape", False)):
                raise ValueError("output_adapter_hidden applies to the unconstrained DriftDiT1D or the "
                                 "stochastic-landscape Waddington-DiT only")
            if "dit_feature_backbone" in cfg:
                raise ValueError("dit_feature_backbone applies to the unconstrained DriftDiT1D only")
            if cfg.get("dit_noise_pathway", "token") != "token":
                raise ValueError("dit_noise_pathway applies to the unconstrained DriftDiT1D only")
            ctor = WADDINGTON_DIT_1D_MODELS[dit_size]
            return ctor(
                dim=dim,
                time_emb_dim=cfg["time_emb_dim"],
                tau_init=tau_init,
                curl_rank=int(cfg.get("curl_rank", 16)),
                use_rope=not bool(cfg.get("disable_rope", False)),
                curl_update=str(cfg.get("wdit_curl_update", "additive")),
                curl_time_mode=str(cfg.get("wdit_curl_time_mode", "full")),
                hybrid_delta0=float(cfg.get("wdit_hybrid_delta0", 36.0)),
                hybrid_slope=float(cfg.get("wdit_hybrid_slope", 0.25)),
                hard_delta0=float(cfg.get("wdit_hard_delta0", 30.0)),
                time_embedding_mode=str(cfg.get("wdit_time_embedding", "legacy_fourier")),
                time_delta_transform=str(cfg.get("wdit_time_delta_transform", "normalized")),
                time_delta_scale=cfg.get("wdit_time_delta_scale"),
                curl_time_embedding_mode=str(cfg.get("wdit_curl_time_embedding", "same")),
                curl_time_delta_transform=str(cfg.get("wdit_curl_time_delta_transform", "normalized")),
                curl_time_delta_scale=cfg.get("wdit_curl_time_delta_scale"),
                action_dim=int(cfg.get("action_dim", 0)),
                growth_head=str(cfg.get("growth_mode", "frozen")) == "learned",
                growth_log_mass_clip=float(cfg.get("growth_log_mass_clip", 8.0)),
                growth_integration_steps=int(cfg.get("growth_integration_steps", 1)),
                disable_potential=bool(cfg.get("wdit_disable_potential", False)),
                disable_curl=bool(cfg.get("wdit_disable_curl", False)),
                disable_noise=bool(cfg.get("wdit_disable_noise", False)),
                feature_backbone=str(cfg.get("wdit_feature_backbone", "dit")),
                stochastic_landscape=bool(cfg.get("wdit_stochastic_landscape", False)),
                stochastic_landscape_noise_init=str(cfg.get("wdit_stochastic_landscape_noise_init", "xavier")),
                activation_checkpointing=bool(cfg.get("wdit_activation_checkpointing", False)),
                **adapter_kwargs,
            )
        if bool(cfg.get("wdit_stochastic_landscape", False)) or "wdit_stochastic_landscape_noise_init" in cfg:
            raise ValueError("wdit_stochastic_landscape applies to the Waddington-DiT residual only")
        if bool(cfg.get("wdit_activation_checkpointing", False)):
            raise ValueError("wdit_activation_checkpointing applies to the Waddington-DiT residual only")
        # Opt-in generic MLP backbone (engression-style control); absent from cfg, the call is unchanged.
        if "dit_feature_backbone" in cfg:
            adapter_kwargs["feature_backbone"] = str(cfg["dit_feature_backbone"])
        ctor = DRIFT_DIT_1D_MODELS[dit_size]
        return ctor(
            dim=dim,
            time_emb_dim=cfg["time_emb_dim"],
            tau_init=tau_init,
            state_chunk_dim=cfg.get("state_chunk_dim"),
            learned_state_tokens=cfg.get("learned_state_tokens"),
            use_rope=not bool(cfg.get("disable_rope", False)),
            action_dim=int(cfg.get("action_dim", 0)),
            time_embedding_mode=str(cfg.get("dit_time_embedding", "legacy_fourier")),
            time_delta_transform=str(cfg.get("dit_time_delta_transform", "normalized")),
            time_delta_scale=cfg.get("dit_time_delta_scale"),
            mean_prediction_mode=str(cfg.get("dit_mean_prediction", "monte_carlo")),
            noise_pathway=str(cfg.get("dit_noise_pathway", "token")),
            **adapter_kwargs,
        )
    raise ValueError(f"Unknown method: {method}")


def get_target_labels(dataset: str, adapter) -> Optional[np.ndarray]:
    if dataset in ("clonidine", "trametinib"):
        return adapter.get_target_cluster_labels()
    if dataset == "veres":
        return adapter.get_target_cluster_labels(n_clusters=11)
    if dataset == "mouse":
        from sklearn.cluster import KMeans
        tgt = adapter.coords_by_t[adapter.timepoints[-1]]
        return KMeans(n_clusters=2, random_state=42, n_init=10).fit(tgt).labels_.astype(np.int64)
    return None
