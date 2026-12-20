"""Step-based DiT pretraining on the multi-dataset foundation corpus (static reconstruction or temporal dynamics)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cellworldmodel.benchmark.common_metrics import mmd2_unbiased_multi_sigma, sinkhorn_w2
from cellworldmodel.benchmark.configs import DATASET_CONFIGS
from cellworldmodel.benchmark.experiment_registry import EXPERIMENTS
from cellworldmodel.benchmark.registry import build_model
from cellworldmodel.foundation.config import FoundationConfig
from cellworldmodel.foundation.dynamics_dataset import (
    FoundationLatentTransitionDataset,
)
from cellworldmodel.foundation.expression_dataset import FoundationExpressionDataset
from cellworldmodel.foundation.latent_cache import LatentCacheDataset
from cellworldmodel.foundation.pretrain_protocols import get_pretrain_protocol
from cellworldmodel.foundation.transition_index import FoundationTransitionIdSampler, build_transition_index
from cellworldmodel.foundation.vae_eval import LoadedVAE, load_vae_checkpoint
from cellworldmodel.foundation.vae_train import batch_codes, mean_row_pearson
from cellworldmodel.model.pc_celldrift_bench import downhill_loss
from cellworldmodel.provenance.models import sha256_file
from cellworldmodel.training.benchmark_loop import build_optimizer, build_scheduler
from cellworldmodel.training.drift_loss import (
    drift_stopgrad_loss_from_raw,
    median_heuristic_temperatures,
    normalize_features,
)
from cellworldmodel.training.loss_balancer import (
    LossComponent,
    build_loss_balancer,
    select_gradnorm_params,
)
from cellworldmodel.script.wandb_utils import flatten_numeric, wandb_run_info, wandb_summary_update


@dataclass(frozen=True)
class FoundationDynamicsTrainOptions:
    catalog_dir: str | Path
    output_dir: str | Path
    objective: str
    max_steps: int
    batch_size: int
    seed: int
    vae_checkpoint: str | Path | None = None
    latent_cache_dir: str | Path | None = None
    transition_index_dir: str | Path | None = None
    experiment: str = "g2a_m10_wdit_time2vecu_lowfreqcurl_uncertainty_adamw"
    dit_size: str = "small"
    k_samples: int = 8
    lr: float = 3e-4
    static_delta: float = 1.0
    checkpoint_every_steps: int = 1000
    log_every: int = 50
    device: str | None = None
    static_initialization: str = "legacy"
    train_transition_policy: str = "all_ordered"
    transport_objective: str = "legacy"
    transport_blur: float = 0.05
    transport_max_iters: int = 20000
    transport_tolerance: float = 1e-4
    transport_energy_coordinates: str = "standardized"
    # Memory/time option only (default off): recompute the Waddington-DiT blocks in backward.  Not written into
    # train_cfg, so checkpoints and every consumer of their train_cfg are unchanged; recorded under memory_options.
    activation_checkpointing: bool = False
    # Opt-in per-source term with precomputed corpus targets (foundation/corpus_targets.py, schema psrc-corpus-v1):
    # lambda_psrc * mean per-source energy score outside the loss balancer; off by default (cfg unchanged).
    lambda_psrc: float = 0.0
    psrc_corpus_targets: str | Path | None = None
    psrc_permute: bool = False
    # Opt-in chunked runs (time limits, backfill): resumable checkpoints also carry the RNG states, the scheduler, the
    # drift feature statistics and the history, so a run stopped at stop_at_step and continued with resume_from computes
    # the uninterrupted run.  Off by default: checkpoints and summaries are unchanged.
    resumable_checkpoints: bool = False
    resume_from: str | Path | None = None
    stop_at_step: int | None = None
    # Opt-in data-parallel run (torchrun, one node; off by default): every rank draws the same global batch from the
    # sampler stream and keeps its slice of sources and targets, computes the objective on that sub-batch with its own
    # noise stream (seed derived from the run seed and the rank), and the gradients are averaged across ranks before
    # the update; global batch and update count as in the single-GPU command.  Not bitwise comparable with a
    # single-GPU run (the batch decomposition differs); recorded under parallelism, never in train_cfg.
    data_parallel: bool = False
    # Opt-in horizon cap of the training transition table (off by default): transitions with
    # delta > max_transition_delta are dropped from the training transition index, before the time scale (largest
    # delta) and tau_init (median delta) are computed, and from the held-out validation transitions; so a corpus with
    # longer time courses keeps the time scale of the capped table.  Recorded under transition_cap, never in
    # train_cfg; off: table, scale and run unchanged.
    max_transition_delta: float | None = None
    # Opt-in weights-only initialization for a continuation (off by default): before the first update, load the model
    # weights and the loss balancer's learned weights of init_from (a checkpoint of the same architecture and
    # train_cfg, the per-source keys aside, e.g. a final model.pt that has no resume state) into the freshly built
    # trainer; optimizer moments, schedule, RNG and history start anew over max_steps (unlike resume_from, which
    # refuses a changed per-source term).  With init_from the corpus per-source term may join a data-parallel or
    # horizon-capped run (refused without it).  init_drift_stats_from (a resumable checkpoint of the run that wrote
    # init_from) supplies the drift feature statistics and temperatures that the run fixed at its first update.
    # Recorded under warm_start, never in train_cfg.
    init_from: str | Path | None = None
    init_drift_stats_from: str | Path | None = None
    # Opt-in hop cap of the corpus per-source term (off by default): a batch whose transition spans more than
    # psrc_max_hops consecutive sampling times of its dataset gets no term (long chains are close to the population).
    psrc_max_hops: int | None = None
    # Opt-in self-coupling over the corpus (off by default): psrc_corpus_targets names a psrc-corpus-selfc-v1 manifest
    # built from the source model psrc_selfc_model, whose frozen copy draws psrc_selfc_k samples of each batch's
    # sources at the table's next sampling time (own generator, no trainer RNG) for the first step.
    psrc_selfc_model: str | Path | None = None
    psrc_selfc_k: int = 8


DP_NOISE_SEED_STRIDE = 1_000_003
SELFC_SEED_OFFSET = 52_610_013          # the self-coupling source model's noise stream (seed + offset + stride * rank)
SELFC_CHUNK = 256                       # sources per frozen forward of the self-coupling source model


def cap_transition_index(transitions: pd.DataFrame, max_delta: float) -> tuple[pd.DataFrame, dict]:
    """Rows with delta <= max_delta, in their order (the same frame when none is dropped), and the record of the cap."""
    deltas = transitions["delta"].to_numpy(dtype=float)
    keep = deltas <= float(max_delta)
    if not keep.any():
        raise ValueError(f"max_transition_delta={max_delta} drops every transition")
    kept = transitions if keep.all() else transitions.loc[keep]
    record = {
        "max_transition_delta": float(max_delta), "rows_before": int(len(transitions)), "rows_after": int(keep.sum()),
        "max_delta_before": float(deltas.max()), "median_delta_before": float(np.median(deltas)),
        "max_delta_after": float(deltas[keep].max()), "median_delta_after": float(np.median(deltas[keep])),
        "dropped": [{"leaf_dataset": str(r.leaf_dataset), "source_t": float(r.source_t), "target_t": float(r.target_t),
                     "delta": float(r.delta)} for r in transitions.loc[~keep].itertuples()],
    }
    return kept, record


def check_transition_cap(options) -> None:
    if options.max_transition_delta is None:
        return
    if options.objective != "temporal_dynamics":
        raise ValueError("max_transition_delta is implemented for temporal_dynamics")
    if not np.isfinite(float(options.max_transition_delta)) or float(options.max_transition_delta) <= 0:
        raise ValueError("max_transition_delta must be a finite positive horizon")
    # the continuation of a capped pretraining (opt-in init_from) may add the per-source term; the
    # refusal is unchanged without it
    if float(options.lambda_psrc or 0.0) > 0 and getattr(options, "init_from", None) is None:
        raise ValueError("max_transition_delta does not support the corpus per-source term")


def init_data_parallel(options) -> dict:
    """Process group of a torchrun launch (nccl on GPUs, gloo on CPU) and this rank's share of the global batch."""
    import os

    import torch.distributed as dist

    if options.objective != "temporal_dynamics":
        raise ValueError("data_parallel is implemented for temporal_dynamics")
    # the data-parallel continuation (opt-in init_from) may add the per-source term; unchanged without it
    if float(options.lambda_psrc or 0.0) > 0 and getattr(options, "init_from", None) is None:
        raise ValueError("data_parallel does not support the corpus per-source term")
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise ValueError("data_parallel needs a torchrun launch (RANK, WORLD_SIZE, LOCAL_RANK)")
        use_cuda = torch.cuda.is_available() and str(options.device or "cuda") != "cpu"
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    if int(options.batch_size) % world:
        raise ValueError(f"batch_size {options.batch_size} is not divisible by {world} ranks")
    return {"rank": rank, "world": world, "local_rank": int(os.environ.get("LOCAL_RANK", rank)),
            "backend": str(dist.get_backend()), "per_rank_batch": int(options.batch_size) // world,
            "noise_seed": int(options.seed) + DP_NOISE_SEED_STRIDE * (rank + 1)}


def build_foundation_dynamics_cfg(
    *,
    experiment: str,
    dit_size: str,
    batch_size: int,
    k_samples: int,
    lr: float,
    transition_index: pd.DataFrame | None = None,
) -> tuple[str, dict, float]:
    """Build benchmark-compatible model/loss config for foundation training."""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown dynamics experiment={experiment!r}; expected one of {sorted(EXPERIMENTS)}")
    spec = EXPERIMENTS[experiment]
    cfg = dict(DATASET_CONFIGS["weinreb_scvi"])
    spec.apply_to_cfg(cfg)
    cfg.update({
        "dit_size": dit_size,
        "batch_size": int(batch_size),
        "K": int(k_samples),
        "lr": float(lr),
        "grad_clip": cfg.get("grad_clip", 1.0),
    })
    tau_init = 1.0
    if transition_index is not None and not transition_index.empty:
        deltas = transition_index["delta"].to_numpy(dtype=float)
        tau_init = max(float(np.median(deltas)) / np.log(2.0), 1e-6)
        max_delta = max(float(np.max(deltas)), 1e-6)
        cfg["wdit_time_delta_scale"] = max_delta
        cfg["wdit_curl_time_delta_scale"] = max_delta
        if cfg.get("dit_time_embedding", "legacy_fourier") != "legacy_fourier":
            cfg["dit_time_delta_scale"] = max_delta
    return spec.method, cfg, tau_init


def check_activation_checkpointing(experiment: str) -> None:
    """The memory option needs a Waddington-DiT residual with the DiT feature extractor (checked before any data)."""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown dynamics experiment={experiment!r}; expected one of {sorted(EXPERIMENTS)}")
    cfg = dict(DATASET_CONFIGS["weinreb_scvi"])
    EXPERIMENTS[experiment].apply_to_cfg(cfg)
    if not bool(cfg.get("waddington_dit", False)) or str(cfg.get("wdit_feature_backbone", "dit")) != "dit":
        raise ValueError("activation_checkpointing needs a Waddington-DiT experiment with the DiT feature extractor")


def check_corpus_psrc_options(options) -> None:
    """The opt-in corpus per-source term needs a positive finite lambda, a target directory and temporal dynamics."""
    lam = float(options.lambda_psrc or 0.0)
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lambda_psrc must be finite and non-negative")
    max_hops = getattr(options, "psrc_max_hops", None)
    selfc = getattr(options, "psrc_selfc_model", None)
    if lam == 0.0:
        if options.psrc_corpus_targets is not None or options.psrc_permute or max_hops is not None or selfc is not None:
            raise ValueError("psrc_corpus_targets, psrc_permute, psrc_max_hops and psrc_selfc_model need lambda_psrc > 0")
        return
    if selfc is not None and int(getattr(options, "psrc_selfc_k", 8)) < 1:
        raise ValueError("psrc_selfc_k must be a positive integer")
    if options.psrc_corpus_targets is None:
        raise ValueError("lambda_psrc needs psrc_corpus_targets (the psrc-corpus-v1 manifest)")
    if options.objective != "temporal_dynamics":
        raise ValueError("the corpus per-source term applies to temporal_dynamics")
    if max_hops is not None and (int(max_hops) != max_hops or int(max_hops) < 1):
        raise ValueError("psrc_max_hops must be a positive integer")


def check_warm_start(options) -> None:
    """The opt-in warm start needs temporal dynamics; drift statistics come only with a warm start."""
    init_from = getattr(options, "init_from", None)
    if getattr(options, "init_drift_stats_from", None) is not None and init_from is None:
        raise ValueError("init_drift_stats_from needs init_from")
    if init_from is not None and options.objective != "temporal_dynamics":
        raise ValueError("init_from is implemented for temporal_dynamics")


PSRC_CFG_KEYS = ("lambda_psrc", "psrc_corpus_targets", "psrc_permute", "psrc_max_hops", "psrc_selfc_model",
                 "psrc_selfc_k")


def _cfg_without_psrc(train_cfg: dict) -> dict:
    return {k: v for k, v in train_cfg.items() if k not in PSRC_CFG_KEYS}


def _to_tensor(x: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)


def latent_cache_train_statistics(latent_cache: LatentCacheDataset) -> dict:
    """Per-dimension mean and population std (ddof 0) of the corpus training split.

    Rows are all latent-cache rows with foundation_split == "train" (the writer keeps one split
    per shard). Shard moments are accumulated in float64 and combined exactly (Chan et al.);
    the std is floored at 1e-6 like the benchmark scorer's statistics.
    """
    index = latent_cache.index
    train = index[index["foundation_split"].astype(str) == "train"]
    shards = sorted(train["shard_path"].astype(str).unique())
    n, mean, m2 = 0, None, None
    for shard_path in shards:
        rows = train.loc[train["shard_path"].astype(str) == shard_path, "row_in_shard"].to_numpy(dtype=np.int64)
        block = np.asarray(latent_cache._load_shard(shard_path)[np.sort(rows)], dtype=np.float64)
        k = block.shape[0]
        block_mean = block.mean(axis=0)
        block_m2 = ((block - block_mean) ** 2).sum(axis=0)
        if mean is None:
            n, mean, m2 = k, block_mean, block_m2
        else:
            delta = block_mean - mean
            total = n + k
            mean = mean + delta * (k / total)
            m2 = m2 + block_m2 + delta ** 2 * (n * k / total)
            n = total
    if not n:
        raise ValueError("the latent cache has no training rows")
    std = np.maximum(np.sqrt(m2 / n), 1e-6).astype(np.float32)
    return {"rows": int(n), "shards": shards, "mean": mean.astype(np.float32).tolist(), "std": std.tolist(),
            "rule": "foundation_split == train, population std (ddof 0) from float64 shard moments, floor 1e-6"}


class FoundationDynamicsTrainer:
    def __init__(self, cfg: FoundationConfig, options: FoundationDynamicsTrainOptions, wandb_run=None) -> None:
        if options.transport_objective not in {"legacy", "sinkhorn_divergence", "converged_proxy", "energy"}:
            raise ValueError(f"Unknown transport objective: {options.transport_objective}")
        if options.transport_energy_coordinates not in {"standardized", "raw"}:
            raise ValueError("transport_energy_coordinates must be standardized or raw")
        if options.transport_objective != "legacy" and options.objective != "temporal_dynamics":
            raise ValueError("Transport objectives require temporal_dynamics")
        if options.train_transition_policy not in {"all_ordered", "leaf_endpoints"}:
            raise ValueError("train_transition_policy must be all_ordered or leaf_endpoints")
        if options.train_transition_policy != "all_ordered" and options.objective != "temporal_dynamics":
            raise ValueError("leaf_endpoints requires temporal_dynamics")
        if options.static_initialization not in {"legacy", "match-temporal"}:
            raise ValueError("static_initialization must be legacy or match-temporal")
        if options.activation_checkpointing:
            check_activation_checkpointing(options.experiment)
        check_corpus_psrc_options(options)
        check_transition_cap(options)
        check_warm_start(options)
        if (options.resume_from is not None or options.stop_at_step is not None) and not options.resumable_checkpoints:
            raise ValueError("resume_from and stop_at_step need resumable_checkpoints")
        if options.resumable_checkpoints and options.objective != "temporal_dynamics":
            raise ValueError("resumable checkpoints are implemented for temporal_dynamics")
        if options.stop_at_step is not None and not 0 < int(options.stop_at_step) <= int(options.max_steps):
            raise ValueError("stop_at_step must be in 1 .. max_steps")
        align_static = options.static_initialization == "match-temporal"
        if align_static and (options.objective != "static_dit_reconstruction"
                             or options.transition_index_dir is None):
            raise ValueError("match-temporal requires static_dit_reconstruction and transition_index_dir")
        self.cfg = cfg
        self.options = options
        self.wandb_run = wandb_run
        self.dp = init_data_parallel(options) if options.data_parallel else None
        self.output_dir = Path(options.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(options.seed)
        torch.manual_seed(options.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(options.seed)
        self.device = torch.device(options.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if self.dp is not None and self.device.type == "cuda":
            self.device = torch.device("cuda", self.dp["local_rank"])
            torch.cuda.set_device(self.device)
        self.protocol = get_pretrain_protocol(options.objective)
        self.history: list[dict] = []

        self.loaded_vae: LoadedVAE | None = None
        self.expression_dataset: FoundationExpressionDataset | None = None
        self.latent_cache: LatentCacheDataset | None = None
        self.transition_latents: FoundationLatentTransitionDataset | None = None
        self.training_transition_sampling = None
        self.transition_cap = None
        transition_index = None
        if options.objective == "static_dit_reconstruction":
            if options.vae_checkpoint is None:
                raise ValueError("vae_checkpoint is required for static_dit_reconstruction")
            self.loaded_vae = load_vae_checkpoint(options.vae_checkpoint, self.device)
            for param in self.loaded_vae.model.parameters():
                param.requires_grad_(False)
            self.expression_dataset = FoundationExpressionDataset(options.catalog_dir)
            latent_dim = int(self.loaded_vae.config["latent_dim"])
            if align_static:
                transition_index = pd.read_parquet(Path(options.transition_index_dir) / "transition_index.parquet")
                deltas = transition_index["delta"].to_numpy(dtype=float)
                if not len(deltas) or not np.isfinite(deltas).all() or not (deltas > 0).all():
                    raise ValueError("Static initialization alignment requires finite positive training horizons")
                if "split" not in transition_index or not (transition_index["split"] == "train").all():
                    raise ValueError("Static initialization alignment requires a train-only transition index")
        elif options.objective == "temporal_dynamics":
            if options.latent_cache_dir is None or options.transition_index_dir is None:
                raise ValueError("latent_cache_dir and transition_index_dir are required for temporal_dynamics")
            latent_cache = LatentCacheDataset(options.latent_cache_dir)
            self.latent_cache = latent_cache
            transition_index = pd.read_parquet(Path(options.transition_index_dir) / "transition_index.parquet")
            if options.max_transition_delta is not None:
                transition_index, self.transition_cap = cap_transition_index(transition_index,
                                                                             options.max_transition_delta)
            self.transition_latents = FoundationLatentTransitionDataset(
                latent_cache,
                str(options.catalog_dir),
                transition_index,
                split="train",
                leaf_sampling_alpha=float(cfg.vae.leaf_sampling_alpha),
            )
            if options.train_transition_policy == "leaf_endpoints":
                self.training_transition_sampling = self.transition_latents.id_sampler.restrict_to_leaf_endpoints()
            latent_dim = int(latent_cache.latent_dim)
        else:
            raise ValueError(f"Unsupported foundation dynamics objective={options.objective!r}")

        self.method, self.train_cfg, tau_init = build_foundation_dynamics_cfg(
            experiment=options.experiment,
            dit_size=options.dit_size,
            batch_size=options.batch_size,
            k_samples=options.k_samples,
            lr=options.lr,
            transition_index=transition_index,
        )
        if options.objective == "static_dit_reconstruction":
            self.train_cfg["loss_balancer"] = "fixed"
        if options.transport_objective != "legacy":
            self.train_cfg.update({
                "transport_objective": options.transport_objective,
                "transport_blur": float(options.transport_blur),
                "transport_max_iters": int(options.transport_max_iters),
                "transport_tolerance": float(options.transport_tolerance),
            })
        # Opt-in energy transport term: source-major blocks of K samples, and the corpus training
        # statistics as its coordinates (energy distance is translation invariant: only std is used).
        self.transport_kwargs = {}
        self.energy_statistics = None
        if options.transport_objective == "energy":
            self.train_cfg["transport_energy_coordinates"] = options.transport_energy_coordinates
            coordinate_std = None
            if options.transport_energy_coordinates == "standardized":
                self.energy_statistics = latent_cache_train_statistics(self.latent_cache)
                self.energy_statistics["latent_cache_dir"] = str(options.latent_cache_dir)
                stats_path = self.output_dir / "energy_coordinate_statistics.json"
                if not self._is_writer():
                    pass                                      # data-parallel: rank 0 writes and checks the file
                elif options.resume_from is not None and stats_path.exists():
                    # a continued run recomputes the statistics; they must equal the first chunk's file
                    if json.loads(stats_path.read_text()) != json.loads(json.dumps(self.energy_statistics)):
                        raise ValueError(f"{stats_path} differs from the recomputed corpus statistics")
                else:
                    with stats_path.open("x", encoding="utf-8") as handle:
                        json.dump(self.energy_statistics, handle, indent=2)
                coordinate_std = torch.tensor(self.energy_statistics["std"], dtype=torch.float32, device=self.device)
            self.transport_kwargs = {"samples_per_source": int(options.k_samples), "coordinate_std": coordinate_std}
        if align_static:
            # Loading the auxiliary VAE consumes RNG before its weights are restored.
            # Match the temporal trainer's model-construction boundary explicitly.
            torch.manual_seed(options.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(options.seed)
        build_cfg = self.train_cfg
        if options.activation_checkpointing:
            build_cfg = dict(self.train_cfg, wdit_activation_checkpointing=True)
        self.model = build_model(self.method, latent_dim, build_cfg, tau_init=tau_init).to(self.device)
        self.memory_options = {"activation_checkpointing": True} if options.activation_checkpointing else None
        self.parallelism = None
        if self.dp is not None:
            self._broadcast_parameters(self.model.parameters())
            torch.manual_seed(self.dp["noise_seed"])
            if self.device.type == "cuda":
                torch.cuda.manual_seed(self.dp["noise_seed"])
            self.parallelism = {
                "data_parallel": True, "world_size": self.dp["world"], "per_rank_batch": self.dp["per_rank_batch"],
                "global_batch": int(options.batch_size), "backend": self.dp["backend"],
                "noise_seed_rule": f"seed + {DP_NOISE_SEED_STRIDE} * (rank + 1)",
                "batch_rule": "every rank draws the global batch from the shared sampler stream and keeps rows "
                              "rank * per_rank_batch .. (rank + 1) * per_rank_batch of sources and targets",
                "gradient_averaging": "mean over ranks of the model and loss-balancer gradients (all-reduce) before "
                                      "clipping and the update",
                "note": "the batch decomposition differs from the single-GPU objective: each rank's MMD^2 and energy "
                        "U-statistics on its sub-batch are unbiased, so their expected gradient equals the single-GPU "
                        "objective's; the drift and downhill terms are sub-batch averages; not bitwise comparable "
                        "with a single-GPU run"}
        self.initialization_alignment = None
        if align_static:
            initial_path = self.output_dir / "initial_backbone.pt"
            with initial_path.open("xb") as handle:
                torch.save({
                    "model_state_dict": {key: value.detach().cpu().clone()
                                         for key, value in self.model.state_dict().items()},
                    "config": {"objective": options.objective, "method": self.method,
                               "train_cfg": self.train_cfg, "latent_dim": latent_dim,
                               "seed": options.seed, "tau_init": float(tau_init), "step": 0},
                }, handle)
            self.initialization_alignment = {
                "mode": options.static_initialization,
                "transition_index": str(Path(options.transition_index_dir) / "transition_index.parquet"),
                "tau_init": float(tau_init),
                "initial_checkpoint": str(initial_path),
                "initial_checkpoint_sha256": sha256_file(initial_path),
                "effective_static_k": 1,
                "effective_static_noise": "zero",
                "static_delta": float(options.static_delta),
                "scope": "Aligned backbone initialization and time scales; supervision, source sampling, noise and balancing remain different recipes",
            }
        if options.objective == "temporal_dynamics":
            component_names = [
                name for name in ["mmd", "w2", "drift", "down"]
                if float(self.train_cfg.get(f"lambda_{name}", 1.0)) != 0.0
            ]
        else:
            component_names = ["recon"]
        self.loss_balancer = build_loss_balancer(self.train_cfg, component_names, seed=options.seed).to(self.device)
        self.opt = build_optimizer(self.model, self.train_cfg, extra_params=self.loss_balancer.parameters())
        self.scheduler = build_scheduler(self.opt, self.train_cfg, int(options.max_steps))
        self.gradnorm_params = (
            select_gradnorm_params(self.model) if self.loss_balancer.requires_model_params else None
        )
        self.feature_stats = None
        self.taus = (0.02, 0.05, 0.2)
        self.psrc_targets = None
        if float(options.lambda_psrc or 0.0) > 0:
            # Opt-in: precomputed corpus soft destinations; no RNG of the trainer is consumed (the permutation
            # control has its own generator), so batches and noise equal the run without the term.
            from cellworldmodel.foundation.corpus_targets import PERMUTE_SEED_OFFSET, CorpusTargets

            path = Path(options.psrc_corpus_targets).resolve()
            selfc_sha = None if options.psrc_selfc_model is None else sha256_file(Path(options.psrc_selfc_model))
            self.psrc_targets = CorpusTargets(path, self.transition_latents.id_sampler.cells, self.latent_cache,
                                              transition_index, self.device,
                                              **({"source_model_sha256": selfc_sha} if selfc_sha is not None else {}))
            self.lambda_psrc = float(options.lambda_psrc)
            self.psrc_permute = bool(options.psrc_permute)
            # data-parallel: every rank permutes the rows of its own slice with its own stream (rank 0 = one GPU)
            permute_seed = options.seed + PERMUTE_SEED_OFFSET + (DP_NOISE_SEED_STRIDE * self.dp["rank"] if self.dp else 0)
            self.psrc_rng = np.random.default_rng(permute_seed) if self.psrc_permute else None
            self.psrc_max_hops = None if options.psrc_max_hops is None else int(options.psrc_max_hops)
            std = self.transport_kwargs.get("coordinate_std")
            if std is None:
                std = torch.tensor(latent_cache_train_statistics(self.latent_cache)["std"], dtype=torch.float32,
                                   device=self.device)
            self.psrc_std = std
            self.train_cfg.update({"lambda_psrc": self.lambda_psrc,
                                   "psrc_corpus_targets": {"path": str(path), "sha256": self.psrc_targets.sha256},
                                   "psrc_permute": self.psrc_permute})
            if self.psrc_max_hops is not None:
                self.train_cfg["psrc_max_hops"] = self.psrc_max_hops
            self.psrc_selfc = None
            if options.psrc_selfc_model is not None:
                self.psrc_selfc = self._selfc_source_model(Path(options.psrc_selfc_model), latent_dim, tau_init, selfc_sha)
                self.train_cfg.update({"psrc_selfc_model": {"path": str(Path(options.psrc_selfc_model).resolve()),
                                                            "sha256": selfc_sha},
                                       "psrc_selfc_k": int(options.psrc_selfc_k)})
        self.warm_start = None
        if options.init_from is not None:
            self.warm_start = self._warm_start(Path(options.init_from), latent_dim,
                                               None if options.init_drift_stats_from is None
                                               else Path(options.init_drift_stats_from))
        self.start_step, self.elapsed_before, self.resumed, self._t0 = 0, 0.0, [], None
        if options.resume_from is not None:
            self._resume(Path(options.resume_from), latent_dim)

    def _sample_val_transition_latents(self, batch_size: int):
        val_index = build_transition_index(
            self.options.catalog_dir,
            split="val",
            pair_policy=self.cfg.dynamics.transition_pairs,
        ).transitions
        if self.options.max_transition_delta is not None and not val_index.empty:
            val_index = val_index[val_index["delta"].to_numpy(dtype=float) <= float(self.options.max_transition_delta)]
        if val_index.empty:
            return None
        sampler = FoundationTransitionIdSampler(
            self.options.catalog_dir,
            val_index,
            split="val",
            leaf_sampling_alpha=float(self.cfg.vae.leaf_sampling_alpha),
        )
        ids = sampler.sample(batch_size, self.rng)
        if self.latent_cache is not None:
            src = _to_tensor(self.latent_cache.load_ids(ids.source_ids), self.device)
            tgt = _to_tensor(self.latent_cache.load_ids(ids.target_ids), self.device)
        else:
            assert self.expression_dataset is not None
            assert self.loaded_vae is not None
            src_batch = self.expression_dataset.load_cells(ids.source_ids)
            tgt_batch = self.expression_dataset.load_cells(ids.target_ids)
            src_x = _to_tensor(src_batch.x, self.device)
            tgt_x = _to_tensor(tgt_batch.x, self.device)
            src_codes = tgt_codes = None
            if self.loaded_vae.leaf_to_id and bool(self.loaded_vae.config.get("encoder_uses_batch", bool(self.loaded_vae.leaf_to_id))):
                src_codes = batch_codes(src_batch.leaf_dataset, self.loaded_vae.leaf_to_id).to(self.device)
                tgt_codes = batch_codes(tgt_batch.leaf_dataset, self.loaded_vae.leaf_to_id).to(self.device)
            with torch.no_grad():
                src, _ = self.loaded_vae.model.encode(src_x, src_codes)
                tgt, _ = self.loaded_vae.model.encode(tgt_x, tgt_codes)
        delta = torch.full((src.shape[0],), float(ids.delta), device=self.device, dtype=src.dtype)
        return src, tgt, delta

    def evaluate_heldout_temporal(self, n_batches: int = 4) -> dict:
        rows = []
        for _ in range(int(n_batches)):
            batch = self._sample_val_transition_latents(min(int(self.options.batch_size), 512))
            if batch is None:
                break
            src, tgt, delta = batch
            with torch.no_grad():
                if self.options.objective == "temporal_dynamics":
                    eps = torch.randn(src.shape[0], int(self.options.k_samples), src.shape[1], device=self.device, dtype=src.dtype)
                    pred = self.model(src, delta, eps).reshape(-1, src.shape[1])
                else:
                    pred = self.model.predict_mean(src, delta, n_mc=1)
                rows.append({
                    "heldout_temporal_w2": float(sinkhorn_w2(pred, tgt, epsilon=float(self.train_cfg["sinkhorn_eps"]), num_iters=50).item()),
                    "heldout_temporal_mmd": float(mmd2_unbiased_multi_sigma(pred, tgt).item()),
                    "heldout_temporal_delta_pearson": mean_row_pearson(
                        (pred[:src.shape[0]] - src).detach(),
                        (tgt - src).detach(),
                    ),
                    "source_norm_mean": float(torch.linalg.norm(src, dim=1).mean().item()),
                    "pred_norm_mean": float(torch.linalg.norm(pred, dim=1).mean().item()),
                    "target_norm_mean": float(torch.linalg.norm(tgt, dim=1).mean().item()),
                })
        if not rows:
            return {}
        df = pd.DataFrame(rows)
        df.to_csv(self.output_dir / "heldout_temporal_eval.tsv", sep="\t", index=False)
        return {key: float(df[key].mean()) for key in df.columns}

    def _sample_static_expression(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert self.expression_dataset is not None
        assert self.loaded_vae is not None
        ids = self.expression_dataset.sample_cell_ids_balanced_by_leaf(
            "train",
            int(self.options.batch_size),
            self.rng,
            alpha=float(self.cfg.vae.leaf_sampling_alpha),
        )
        batch = self.expression_dataset.load_cells(ids)
        x = _to_tensor(batch.x, self.device)
        codes = None
        if self.loaded_vae.leaf_to_id:
            codes = batch_codes(batch.leaf_dataset, self.loaded_vae.leaf_to_id).to(self.device)
        return x, codes

    def static_step(self, step: int) -> dict:
        assert self.loaded_vae is not None
        x, codes = self._sample_static_expression()
        with torch.no_grad():
            z, _ = self.loaded_vae.model.encode(x, codes)
        delta = torch.full((z.shape[0],), float(self.options.static_delta), device=self.device, dtype=z.dtype)
        eps = torch.zeros(z.shape[0], 1, z.shape[1], device=self.device, dtype=z.dtype)
        z_hat = self.model(z, delta, eps).squeeze(1)
        recon = self.loaded_vae.model.decode(z_hat, codes)
        loss_recon = F.mse_loss(recon, x)
        loss, balance_info = self.loss_balancer.combine(
            [LossComponent("recon", loss_recon, 1.0)],
            step=step,
            model_params=self.gradnorm_params,
        )
        info = {
            "step": step + 1,
            "loss": float(loss.item()),
            "recon_loss": float(loss_recon.item()),
            "recon_pearson": mean_row_pearson(x.detach(), recon.detach()),
            "latent_l2": float(torch.linalg.norm((z_hat - z).detach(), dim=1).mean().item()),
            **balance_info,
        }
        self._opt_step(loss)
        return info

    def _ensure_temporal_feature_stats(self, target: torch.Tensor) -> None:
        if self.feature_stats is not None:
            return
        _, scale, mean, std = normalize_features(target)
        self.feature_stats = {"mean": mean, "std": std, "scale": scale}
        with torch.no_grad():
            phi_ref = (target - mean) / std * scale
            self.taus = median_heuristic_temperatures(phi_ref[:1024], multipliers=(0.2, 0.5, 1.5))

    def temporal_step(self, step: int) -> dict:
        assert self.transition_latents is not None
        batch = self.transition_latents.sample(int(self.options.batch_size), self.rng)
        src = _to_tensor(batch.source, self.device)
        tgt = _to_tensor(batch.target, self.device)
        stats_target = tgt
        source_ids = batch.source_ids
        if self.dp is not None:
            # every rank drew the same global batch from the shared sampler stream; it keeps its own slice
            n = self.dp["per_rank_batch"]
            part = slice(self.dp["rank"] * n, (self.dp["rank"] + 1) * n)
            src, tgt = src[part], tgt[part]
            source_ids = source_ids[part]
        selfc_samples = None
        if self.psrc_targets is not None and getattr(self, "psrc_selfc", None) is not None:
            # the frozen source model samples before the training forward holds its activations (peak memory)
            selfc_samples = self._selfc_samples(src, batch.leaf_dataset, batch.source_t, batch.target_t)
        delta = torch.full((src.shape[0],), float(batch.delta), device=self.device, dtype=src.dtype)
        eps = torch.randn(src.shape[0], int(self.options.k_samples), src.shape[1], device=self.device, dtype=src.dtype)
        z_hat = self.model(src, delta, eps)
        z_hat_flat = z_hat.reshape(-1, src.shape[1])

        loss_mmd = mmd2_unbiased_multi_sigma(z_hat_flat, tgt)
        if self.train_cfg.get("transport_objective", "legacy") == "legacy":
            loss_w2 = sinkhorn_w2(z_hat_flat, tgt, epsilon=float(self.train_cfg["sinkhorn_eps"]), num_iters=50)
        else:
            from cellworldmodel.training.transport_objective import training_transport

            loss_w2 = training_transport(z_hat_flat, tgt, self.train_cfg, **self.transport_kwargs)
        self._ensure_temporal_feature_stats(stats_target)
        loss_drift, drift_info = drift_stopgrad_loss_from_raw(
            z_gen=z_hat_flat,
            z_pos=tgt,
            z_neg=None,
            temperatures=self.taus,
            normalize_features_first=True,
            feature_stats=self.feature_stats,
            balance_sample_counts=bool(self.train_cfg.get("drift_balance_sample_counts", False)),
        )
        # Downhill term on the representative endpoint z_det = z + alpha(delta) * det of the Waddington-DiT:
        # predict_mean evaluates the deterministic residual det with create_graph=False and detach_eval=True, so no
        # gradient flows back through det; it ignores n_mc and uses the zero-noise representative, so down_n_mc has
        # no effect.  The gradient of loss_down still reaches more than the potential head: U(src) and U(z_det) are
        # computed by the same feature backbone that produces the transition samples, and the time gate alpha(delta)
        # in z_det is not detached, so its parameter is updated through U(z_det).
        z_det = self.model.predict_mean(src, delta, n_mc=int(self.train_cfg.get("down_n_mc", 32)))
        loss_down = downhill_loss(self.model, src, z_det, delta)
        components = [
            LossComponent("mmd", loss_mmd, float(self.train_cfg["lambda_mmd"])),
            LossComponent("w2", loss_w2, float(self.train_cfg["lambda_w2"])),
            LossComponent("drift", loss_drift, float(self.train_cfg["lambda_drift"])),
            LossComponent("down", loss_down, float(self.train_cfg["lambda_down"])),
        ]
        components = [component for component in components if float(component.base_weight) != 0.0]
        loss, balance_info = self.loss_balancer.combine(
            components,
            step=step,
            model_params=self.gradnorm_params,
        )
        psrc_info = {}
        if self.psrc_targets is not None:
            from cellworldmodel.foundation.corpus_targets import corpus_targets_loss

            extra = {"max_hops": self.psrc_max_hops} if self.psrc_max_hops is not None else {}
            if getattr(self, "psrc_selfc", None) is not None:
                extra["source_samples"] = selfc_samples
            loss_psrc, psrc_info = corpus_targets_loss(z_hat, source_ids, batch.leaf_dataset, batch.source_t,
                                                       batch.target_t, self.psrc_targets, self.psrc_std,
                                                       self.psrc_permute, self.psrc_rng, **extra)
            if loss_psrc is not None:
                loss = loss + self.lambda_psrc * loss_psrc
        if hasattr(self.model, "waddington_regularization"):
            lambda_a = float(self.train_cfg.get("lambda_wdit_a_fro", 0.0) or 0.0)
            lambda_curl = float(self.train_cfg.get("lambda_wdit_curl", 0.0) or 0.0)
            if lambda_a > 0.0 or lambda_curl > 0.0:
                reg_info = self.model.waddington_regularization(src, delta)
                if lambda_a > 0.0:
                    loss = loss + lambda_a * reg_info["wdit_a_fro"]
                if lambda_curl > 0.0:
                    loss = loss + lambda_curl * reg_info["wdit_curl_sq"]
        info = {
            "step": step + 1,
            "loss": float(loss.item()),
            "mmd2": float(loss_mmd.item()),
            "w2_approx": float(loss_w2.item()),
            "drift_loss": float(drift_info["loss_value"]),
            "drift_norm": float(drift_info["drift_norm"]),
            "down_loss": float(loss_down.item()),
            "delta": float(batch.delta),
            "source_t": float(batch.source_t),
            "target_t": float(batch.target_t),
            "transition_id": int(batch.transition_id),
            **balance_info,
            **psrc_info,
        }
        self._opt_step(loss)
        return info

    def _opt_step(self, loss: torch.Tensor) -> None:
        self.opt.zero_grad()
        loss.backward()
        if self.dp is not None:
            self._average_gradients()
        if self.train_cfg.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float(self.train_cfg["grad_clip"]))
        self.opt.step()
        if self.scheduler is not None:
            self.scheduler.step()

    # ---------------------------------------------------------------- data parallel (opt-in)

    def _is_writer(self) -> bool:
        return self.dp is None or self.dp["rank"] == 0

    def _barrier(self) -> None:
        if self.dp is not None:
            import torch.distributed as dist
            dist.barrier()

    def _broadcast_parameters(self, params) -> None:
        import torch.distributed as dist
        params = list(params)
        flat = torch.cat([p.detach().reshape(-1) for p in params])
        dist.broadcast(flat, src=0)
        offset = 0
        with torch.no_grad():
            for p in params:
                p.copy_(flat[offset:offset + p.numel()].view_as(p))
                offset += p.numel()

    def _average_gradients(self) -> None:
        """Mean over ranks of the model and loss-balancer gradients; a parameter without a gradient on every rank keeps
        none (as on one GPU)."""
        import torch.distributed as dist
        params = [p for p in [*self.model.parameters(), *self.loss_balancer.parameters()] if p.requires_grad]
        seen = torch.tensor([float(p.grad is not None) for p in params], device=self.device)
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
        dist.all_reduce(seen)
        dist.all_reduce(flat)
        flat /= self.dp["world"]
        offset = 0
        for p, count in zip(params, seen.tolist()):
            n = p.numel()
            if count > 0:
                g = flat[offset:offset + n].view_as(p)
                if p.grad is None:
                    p.grad = g.clone()
                else:
                    p.grad.copy_(g)
            offset += n

    def _average_info(self, info: dict) -> dict:
        """Logged values as the mean over ranks (the same keys on every rank)."""
        import torch.distributed as dist
        keys = [k for k, v in info.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
                and k not in ("step", "delta", "source_t", "target_t", "transition_id", "lr")]
        values = torch.tensor([float(info[k]) for k in keys], dtype=torch.float64, device=self.device)
        dist.all_reduce(values)
        values /= self.dp["world"]
        return {**info, **{k: float(v) for k, v in zip(keys, values.tolist())}}

    def _resume_signature(self) -> dict:
        keys = ("objective", "max_steps", "batch_size", "seed", "experiment", "dit_size", "k_samples", "lr",
                "log_every", "checkpoint_every_steps", "train_transition_policy", "transport_objective",
                "transport_blur", "transport_max_iters", "transport_tolerance", "transport_energy_coordinates",
                "lambda_psrc", "psrc_permute")
        out = {key: getattr(self.options, key) for key in keys}
        for key in ("latent_cache_dir", "transition_index_dir", "catalog_dir", "psrc_corpus_targets"):
            value = getattr(self.options, key)
            out[key] = None if value is None else str(Path(value).resolve())
        if self.dp is not None:
            out["data_parallel_world_size"] = self.dp["world"]
        if self.options.max_transition_delta is not None:
            out["max_transition_delta"] = float(self.options.max_transition_delta)
        if self.options.psrc_max_hops is not None:
            out["psrc_max_hops"] = int(self.options.psrc_max_hops)
        if self.options.psrc_selfc_model is not None:
            out["psrc_selfc_model"] = str(Path(self.options.psrc_selfc_model).resolve())
            out["psrc_selfc_k"] = int(self.options.psrc_selfc_k)
        for key in ("init_from", "init_drift_stats_from"):
            value = getattr(self.options, key)
            if value is not None:
                out[key] = str(Path(value).resolve())
        return out

    def _selfc_source_model(self, path: Path, latent_dim: int, tau_init: float, digest: str) -> dict:
        """Frozen copy of the self-coupling tables' source model and its own noise generator (opt-in)."""
        if any(not table.selfc for table in self.psrc_targets.tables.values()):
            raise ValueError("psrc_selfc_model needs a psrc-corpus-selfc-v1 manifest")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = ckpt["config"]
        if int(config["latent_dim"]) != int(latent_dim):
            raise ValueError(f"{path}: latent dimension differs")
        # building a model draws its initial weights from the global generators: keep the trainer's streams unchanged
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        model = build_model(config["method"], latent_dim, dict(config["train_cfg"]), tau_init=tau_init)
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(self.device).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        rank = self.dp["rank"] if self.dp is not None else 0
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(self.options.seed) + SELFC_SEED_OFFSET + DP_NOISE_SEED_STRIDE * rank)
        return {"model": model, "generator": generator, "k": int(self.options.psrc_selfc_k), "sha256": digest}

    @torch.no_grad()
    def _selfc_samples(self, src: torch.Tensor, leaf: str, source_t: float, target_t: float):
        """(B, K, d) samples of the frozen source model at the table's next time, or None when no term applies."""
        from cellworldmodel.foundation.corpus_targets import first_step_delta, transition_hops
        table = self.psrc_targets.tables.get(str(leaf))
        if table is None:
            return None
        if self.psrc_max_hops is not None and transition_hops(table, source_t, target_t) > self.psrc_max_hops:
            return None
        sc = self.psrc_selfc
        step_delta = first_step_delta(table, source_t)
        parts = []
        for part in torch.split(src, SELFC_CHUNK):          # chunks bound the frozen forward's activation memory
            delta = torch.full((part.shape[0],), step_delta, device=self.device, dtype=src.dtype)
            eps = torch.randn(part.shape[0], sc["k"], part.shape[1], device=self.device, dtype=src.dtype,
                              generator=sc["generator"])
            parts.append(sc["model"](part, delta, eps))
        return torch.cat(parts)

    def _warm_start(self, path: Path, latent_dim: int, stats_path: Path | None) -> dict:
        """Load the model and loss-balancer state of a checkpoint of the same architecture (opt-in warm start).

        The checkpoint's train_cfg must equal this run's apart from the per-source keys; the optimizer and the schedule
        stay freshly built (a new run of max_steps updates from the loaded weights).  With stats_path, the drift
        feature statistics and temperatures come from that resumable checkpoint of the same run (they are fixed at the
        first update of a run), so the drift term keeps the normalization the weights were trained with.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        config = ckpt["config"]
        if (config["experiment"] != self.options.experiment or config["method"] != self.method
                or int(config["latent_dim"]) != int(latent_dim) or config["objective"] != self.options.objective):
            raise ValueError(f"{path} was written by another architecture or objective")
        if _cfg_without_psrc(config["train_cfg"]) != _cfg_without_psrc(self.train_cfg):
            diff = sorted(k for k in set(config["train_cfg"]) | set(self.train_cfg)
                          if k not in PSRC_CFG_KEYS and config["train_cfg"].get(k) != self.train_cfg.get(k))
            raise ValueError(f"{path} has another train_cfg (keys {diff})")
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.loss_balancer.load_state_dict(ckpt["loss_balancer_state_dict"])
        record = {"init_from": str(path.resolve()), "init_from_sha256": sha256_file(path),
                  "init_from_step": int(config["step"]), "optimizer": "new", "scheduler": f"new over {self.options.max_steps} updates",
                  "loaded": ["model_state_dict", "loss_balancer_state_dict"]}
        if stats_path is not None:
            stats_ckpt = torch.load(stats_path, map_location="cpu", weights_only=False)
            state = stats_ckpt.get("resume_state")
            if state is None or state.get("feature_stats") is None:
                raise ValueError(f"{stats_path} is not a resumable checkpoint with drift statistics")
            sc = stats_ckpt["config"]
            if sc["train_cfg"] != config["train_cfg"] or sc["experiment"] != config["experiment"]:
                raise ValueError(f"{stats_path} was not written by the run of {path}")
            self.feature_stats = {k: v.to(self.device) if torch.is_tensor(v) else v
                                  for k, v in state["feature_stats"].items()}
            self.taus = state["taus"]
            record.update({"drift_stats_from": str(stats_path.resolve()), "drift_stats_sha256": sha256_file(stats_path),
                           "drift_stats_step": int(sc["step"]), "taus": [float(t) for t in self.taus]})
        return record

    def _resume_state(self) -> dict:
        balancer_rng = getattr(self.loss_balancer, "rng", None)
        return {
            "signature": self._resume_signature(),
            "numpy_rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "feature_stats": ({k: v.detach().cpu() if torch.is_tensor(v) else v for k, v in self.feature_stats.items()}
                              if self.feature_stats is not None else None),
            "taus": self.taus,
            "history": list(self.history),
            "balancer_rng": balancer_rng.bit_generator.state if balancer_rng is not None else None,
            "psrc_rng": (self.psrc_rng.bit_generator.state
                         if getattr(self, "psrc_rng", None) is not None else None),
            **({"psrc_selfc_generator": self.psrc_selfc["generator"].get_state()}
               if getattr(self, "psrc_selfc", None) is not None else {}),
            "elapsed_s": self.elapsed_before + (time.time() - self._t0 if self._t0 is not None else 0.0),
            "resumed": list(self.resumed),
            **({"rank_rng": self._gather_rank_rng()} if self.dp is not None else {}),
        }

    def _gather_rank_rng(self) -> list:
        import torch.distributed as dist
        mine = {"torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None}
        if getattr(self, "psrc_rng", None) is not None:
            mine["psrc_rng"] = self.psrc_rng.bit_generator.state     # data parallel + permutation: one stream per rank
        if getattr(self, "psrc_selfc", None) is not None:
            mine["psrc_selfc_generator"] = self.psrc_selfc["generator"].get_state()
        gathered = [None] * self.dp["world"]
        dist.all_gather_object(gathered, mine)
        return gathered

    def _resume(self, path: Path, latent_dim: int) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        state = ckpt.get("resume_state")
        if state is None:
            raise ValueError(f"{path} is not a resumable checkpoint")
        config = ckpt["config"]
        if (config["train_cfg"] != self.train_cfg or config["experiment"] != self.options.experiment
                or config["method"] != self.method or int(config["latent_dim"]) != int(latent_dim)):
            raise ValueError(f"{path} was written by another configuration")
        if state["signature"] != self._resume_signature():
            raise ValueError(f"{path} was written with other run options")
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.opt.load_state_dict(ckpt["optimizer_state_dict"])
        self.loss_balancer.load_state_dict(ckpt["loss_balancer_state_dict"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if state["balancer_rng"] is not None:
            self.loss_balancer.rng.bit_generator.state = state["balancer_rng"]
        if state["psrc_rng"] is not None:
            self.psrc_rng.bit_generator.state = state["psrc_rng"]
        if state.get("psrc_selfc_generator") is not None:
            self.psrc_selfc["generator"].set_state(state["psrc_selfc_generator"])
        if self.dp is not None:
            own = state["rank_rng"][self.dp["rank"]]
            torch.set_rng_state(own["torch_rng"])
            if own["cuda_rng"] is not None:
                torch.cuda.set_rng_state(own["cuda_rng"], self.device)
            if own.get("psrc_rng") is not None:
                self.psrc_rng.bit_generator.state = own["psrc_rng"]
            if own.get("psrc_selfc_generator") is not None:
                self.psrc_selfc["generator"].set_state(own["psrc_selfc_generator"])
        self.feature_stats = ({k: v.to(self.device) if torch.is_tensor(v) else v
                               for k, v in state["feature_stats"].items()}
                              if state["feature_stats"] is not None else None)
        self.taus = state["taus"]
        self.history = list(state["history"])
        self.start_step = int(config["step"])
        self.elapsed_before = float(state["elapsed_s"])
        self.resumed = list(state["resumed"]) + [{"from": str(path), "sha256": sha256_file(path),
                                                   "step": self.start_step}]

    def fit(self) -> dict:
        t0 = self._t0 = time.time()
        stop = int(self.options.stop_at_step) if self.options.stop_at_step is not None else None
        for step in range(self.start_step, int(self.options.max_steps)):
            if self.options.objective == "static_dit_reconstruction":
                info = self.static_step(step)
            else:
                info = self.temporal_step(step)
            info["lr"] = float(self.opt.param_groups[0]["lr"])
            if step == 0 or (step + 1) % int(self.options.log_every) == 0 or step + 1 == self.options.max_steps:
                if self.dp is not None:
                    info = self._average_info(info)
                self.history.append(info)
                if self.wandb_run is not None and self._is_writer():
                    self.wandb_run.log(flatten_numeric({f"train/{k}": v for k, v in info.items()}), step=step + 1)
            if self.options.checkpoint_every_steps and (step + 1) % int(self.options.checkpoint_every_steps) == 0:
                self.save_checkpoint(self.output_dir / f"checkpoint_step_{step + 1}.pt", step=step + 1)
            if stop is not None and step + 1 == stop and stop < int(self.options.max_steps):
                path = self.output_dir / f"checkpoint_step_{stop}.pt"
                if self.dp is not None or not path.exists():
                    self.save_checkpoint(path, step=stop)
                if not self._is_writer():
                    return {"stopped_at_step": stop, "rank": self.dp["rank"]}
                chunk = {"stopped_at_step": stop, "checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
                         "elapsed_s": self.elapsed_before + time.time() - t0, "resumed": self.resumed,
                         **({"parallelism": self.parallelism} if self.parallelism is not None else {}),
                         **({"transition_cap": self.transition_cap} if self.transition_cap is not None else {})}
                with (self.output_dir / f"chunk_step_{stop}.json").open("w", encoding="utf-8") as handle:
                    json.dump(chunk, handle, indent=2)
                return chunk
        if not self._is_writer():
            self._barrier()                                   # rank 0 evaluates and writes model.pt and the summary
            return {"rank": self.dp["rank"], "world_size": self.dp["world"]}
        eval_info = self.evaluate_heldout_temporal()
        summary = self.finalize(self.elapsed_before + time.time() - t0, eval_info)
        self._barrier()
        return summary

    def save_checkpoint(self, path: Path, *, step: int, resumable: bool | None = None) -> None:
        resume = (self.options.resumable_checkpoints if resumable is None else resumable)
        if self.dp is not None:
            # every rank takes part in the RNG gather of the resume state; rank 0 writes; the others wait for the file
            state = self._resume_state() if resume else None
            if self._is_writer():
                self._write_checkpoint(path, step=step, resume_state=state)
            self._barrier()
            return
        self._write_checkpoint(path, step=step, resume_state=self._resume_state() if resume else None)

    def _write_checkpoint(self, path: Path, *, step: int, resume_state: dict | None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.opt.state_dict(),
            "loss_balancer_state_dict": self.loss_balancer.state_dict(),
            "config": {
                "objective": self.options.objective,
                "experiment": self.options.experiment,
                "method": self.method,
                "train_cfg": self.train_cfg,
                "latent_dim": int(self.model.dim),
                "step": int(step),
                **({"initialization_alignment": self.initialization_alignment}
                   if self.initialization_alignment is not None else {}),
                **({"training_transition_sampling": self.training_transition_sampling}
                   if self.training_transition_sampling is not None else {}),
                **({"memory_options": self.memory_options} if self.memory_options is not None else {}),
                **({"parallelism": self.parallelism} if self.parallelism is not None else {}),
                **({"transition_cap": self.transition_cap} if self.transition_cap is not None else {}),
                **({"warm_start": self.warm_start} if getattr(self, "warm_start", None) is not None else {}),
            },
            **({"resume_state": resume_state} if resume_state is not None else {}),
        }, path)

    def finalize(self, elapsed_s: float, eval_info: dict | None = None) -> dict:
        # rank 0 alone in a data-parallel run (no collective here); the same write as save_checkpoint(resumable=False)
        self._write_checkpoint(self.output_dir / "model.pt", step=int(self.options.max_steps), resume_state=None)
        history_df = pd.DataFrame(self.history)
        history_df.to_csv(self.output_dir / "history.tsv", sep="\t", index=False)
        summary = {
            "objective": self.options.objective,
            "experiment": self.options.experiment,
            "protocol": asdict(self.protocol),
            "max_steps": int(self.options.max_steps),
            "batch_size": int(self.options.batch_size),
            "k_samples": int(self.options.k_samples),
            "seed": int(self.options.seed),
            "device": str(self.device),
            "elapsed_s": float(elapsed_s),
            "steps_per_s": float(self.options.max_steps / elapsed_s) if elapsed_s > 0 else None,
            "history": self.history,
            **({"initialization_alignment": self.initialization_alignment}
               if self.initialization_alignment is not None else {}),
            **({"training_transition_sampling": self.training_transition_sampling}
               if self.training_transition_sampling is not None else {}),
            **({"memory_options": self.memory_options} if self.memory_options is not None else {}),
            **({"parallelism": self.parallelism} if self.parallelism is not None else {}),
            **({"transition_cap": self.transition_cap} if self.transition_cap is not None else {}),
            **({"warm_start": self.warm_start} if getattr(self, "warm_start", None) is not None else {}),
            **({"resumed": self.resumed} if self.options.resumable_checkpoints else {}),
            **({"psrc_corpus_targets": {"path": self.psrc_targets.path, "sha256": self.psrc_targets.sha256,
                                        "summary": self.psrc_targets.summary}}
               if self.psrc_targets is not None else {}),
            **({"energy_coordinate_statistics": {
                "path": str(self.output_dir / "energy_coordinate_statistics.json"),
                "sha256": sha256_file(self.output_dir / "energy_coordinate_statistics.json"),
                "rows": self.energy_statistics["rows"], "rule": self.energy_statistics["rule"]}}
               if self.energy_statistics is not None else {}),
            **(eval_info or {}),
        }
        if self.wandb_run is not None:
            wandb_summary_update(self.wandb_run, summary)
            summary["wandb"] = wandb_run_info(self.wandb_run)
        with (self.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
        return summary


def train_foundation_dynamics(
    cfg: FoundationConfig,
    options: FoundationDynamicsTrainOptions,
    wandb_run=None,
) -> dict:
    return FoundationDynamicsTrainer(cfg, options, wandb_run=wandb_run).fit()
