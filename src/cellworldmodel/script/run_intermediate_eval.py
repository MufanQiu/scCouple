"""Train + evaluate at intermediate timepoints (Mouse t=1, Veres t=1..6).

Evaluation protocol:
  - Mouse: the BranchSBM paper reports t=1 (intermediate) AND t=2 (endpoint).
    An endpoint-only benchmark run tests only t=2. This script adds t=1.
  - Veres: the BranchSBM paper reports t=1..t=7 (all 7 timepoints, full 30D W1).
    An endpoint-only benchmark run tests only t=7. This script adds t=1..t=6.

Methods (--method): m1 and m7 use the barycentric-residual MLP (model/br_celldrift_bench.py), m2 and m8 the
potential-curl MLP (model/pc_celldrift_bench.py), m9 and m10 the DiT generators (model/drift_dit_1d.py, or
model/waddington_dit_1d.py with --waddington-dit). m7, m8 and m10 add the drifting-field loss; m8 and m10 also the
downhill regularizer L_down.

One-step generator extrapolates to intermediate Δ via the α(Δ) gate:
    ẑ = z + α(Δ) · R_θ(z, Δ, ε)
The model was trained only on the endpoint Δ (2 for Mouse, 7 for Veres).
Intermediate Δ ∈ (0, endpoint) are out-of-training-range inputs.

Usage:
    PYTHONPATH=src python -m cellworldmodel.script.run_intermediate_eval \\
        --method m1 --dataset mouse --seed 0

Output JSON (output/intermediate_eval/{method}_{dataset}_seed{N}/):
  {
    "endpoint": {...dual-protocol metrics at t=final...},
    "intermediate": {
      "t=1": {...metrics...},
      "t=3": {...},
      ...
    }
  }
"""
from __future__ import annotations

from cellworldmodel.provenance.writer import capture_adapter_run, fingerprint_files, write_results

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from cellworldmodel.benchmark.configs import DATASET_CONFIGS, dataset_config, dataset_pcs
from cellworldmodel.benchmark.config_overrides import apply_common_overrides
from cellworldmodel.benchmark.experiment_registry import add_experiment_arg, apply_experiment_args
from cellworldmodel.benchmark.registry import build_adapter, build_model
from cellworldmodel.training.benchmark_loop import train_method
from cellworldmodel.training.checkpointing import (
    apply_model_config_from_checkpoint,
    load_shape_matched_checkpoint,
    save_model_checkpoint,
)
from cellworldmodel.training.resume import ResumeControl, TrainingSuspended, read_status
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler
from cellworldmodel.benchmark.common_metrics import mmd2_unbiased_multi_sigma, sinkhorn_w2
from cellworldmodel.evaluation.intermediate import evaluate_intermediate
from cellworldmodel.evaluation.prediction import predict_at_delta
from cellworldmodel.script.wandb_utils import (
    add_wandb_args,
    flatten_numeric,
    maybe_init_wandb,
    wandb_run_info,
    wandb_summary_update,
)


def set_model_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _subsample_fixed(x: torch.Tensor, max_n: int, *, seed: int) -> torch.Tensor:
    if x.shape[0] <= int(max_n):
        return x
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    idx = torch.randperm(x.shape[0], generator=generator)[:int(max_n)]
    return x[idx]


CLONE_VALIDATION_METRICS = ("val_clone_logscore_t6", "val_clone_es_t6", "val_clone_logscore_t4", "val_clone_es_t4")


def _build_validation_callback(model, adapter, sampler: TimepointTransitionSampler | None,
                               device, cfg: dict, args, *, split: str = "val", clone_validation=None):
    if sampler is None:
        return None
    source_t = float(adapter.timepoints[0])
    source = _subsample_fixed(
        sampler.get_population(source_t, split=split),
        int(args.validation_source_subsample),
        seed=int(args.seed) + 9101,
    ).to(device)
    targets = {}
    for i, t in enumerate(adapter.timepoints):
        t = float(t)
        if t == source_t:
            continue
        targets[t] = _subsample_fixed(
            sampler.get_population(t, split=split),
            int(args.validation_max_target),
            seed=int(args.seed) + 9201 + i,
        ).to(device)
    # Opt-in: selecting on the energy distance also computes it (float64, no random draws) for the
    # same fixed sources and targets as val_w2_mean, from all K samples of each source with
    # same-source pairs left out (the training estimator). A random subsample of the K*n rows
    # would keep some same-source pairs, whose small distances bias near-deterministic models up.
    # The default metric keeps the historical keys only.
    validation_metric = getattr(args, "validation_metric", "val_w2_mean")
    # Clone validation (opt-in) also records the population validation energy next to the clone scores.
    with_energy = validation_metric in ("val_energy_mean", "val_energy_standardized_mean") or clone_validation is not None
    metric_std = None  # the scorer's train-standardized coordinates
    if with_energy:
        from cellworldmodel.training.transport_objective import energy_distance_loss
        if getattr(adapter, "metric_std", None) is not None:
            metric_std = torch.from_numpy(np.asarray(adapter.metric_std, dtype=np.float64).reshape(-1)).to(device)
        elif validation_metric == "val_energy_standardized_mean":
            raise ValueError("val_energy_standardized_mean needs an adapter with metric_std")

    def validate(epoch: int) -> dict:
        rows = []
        for t, target in targets.items():
            delta = float(t - source_t)
            preds = predict_at_delta(model, source, delta, cfg["K"], adapter.dim, device)
            if with_energy:
                energy = {"energy": energy_distance_loss(preds.double(), target.double(),
                                                         samples_per_source=int(cfg["K"]))}
                if metric_std is not None:
                    energy["energy_standardized"] = energy_distance_loss(
                        preds.double(), target.double(), samples_per_source=int(cfg["K"]), coordinate_std=metric_std)
            if preds.shape[0] > int(args.validation_max_preds):
                generator = torch.Generator(device=preds.device)
                generator.manual_seed(int(args.seed) + int(epoch) + int(t * 1000))
                idx = torch.randperm(preds.shape[0], device=preds.device, generator=generator)[
                    :int(args.validation_max_preds)
                ]
                preds = preds[idx]
            w2_value = sinkhorn_w2(
                preds,
                target,
                epsilon=float(cfg["sinkhorn_eps"]),
                num_iters=50,
            )
            mmd_value = mmd2_unbiased_multi_sigma(preds, target)
            rows.append({
                "target_t": float(t),
                "w2": float(w2_value.item()),
                "mmd": float(mmd_value.item()),
            })
            if with_energy:
                rows[-1].update({key: float(value.item()) for key, value in energy.items()})
        w2_values = [row["w2"] for row in rows]
        mmd_values = [row["mmd"] for row in rows]
        result = {
            "val_w2_mean": float(np.mean(w2_values)),
            "val_mmd_mean": float(np.mean(mmd_values)),
            "val_objective": float(np.mean(w2_values) + np.mean(mmd_values)),
            "val_targets": rows,
            "val_split": split,
        }
        if with_energy:
            result["val_energy_mean"] = float(np.mean([row["energy"] for row in rows]))
            if metric_std is not None:
                result["val_energy_standardized_mean"] = float(np.mean([row["energy_standardized"] for row in rows]))
        if clone_validation is not None:
            # Validation clones: fixed-seed samples under a forked RNG (training stream unchanged).
            result.update(clone_validation.evaluate(model))
        if float(cfg.get("lambda_comp", 0.0)) > 0:
            # Diagnostic only: fixed validation clouds and isolated RNG, no selection change.
            devices = [source.device.index] if source.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                times = sorted(float(t) for t in adapter.timepoints)
                diagnostic_seed = int(args.seed) + 171001
                torch.manual_seed(diagnostic_seed)
                direct = predict_at_delta(model, source, times[-1] - times[0], cfg["K"], adapter.dim, device)
                torch.manual_seed(diagnostic_seed)
                composed = predict_at_delta(model, source, times[1] - times[0], cfg["K"], adapter.dim, device)
                inherited_context = (model.context_for(source).repeat_interleave(cfg["K"], dim=0)
                                     if hasattr(model, "context_for") else None)
                for hop, (start, end) in enumerate(zip(times[1:-1], times[2:]), 1):
                    torch.manual_seed(diagnostic_seed + hop)
                    composed = predict_at_delta(model, composed, end - start, 1, adapter.dim, device,
                                                context=inherited_context)
                generator = torch.Generator(device=device).manual_seed(diagnostic_seed)
                ids = torch.randperm(len(direct), device=device, generator=generator)[:int(args.validation_max_preds)]
                direct, composed = direct[ids], composed[ids]
                target = targets[times[-1]]
                direct_w2 = sinkhorn_w2(direct, target, epsilon=float(cfg["sinkhorn_eps"]), num_iters=50)
                composed_w2 = sinkhorn_w2(composed, target, epsilon=float(cfg["sinkhorn_eps"]), num_iters=50)
                result.update(val_composition_path=times,
                              val_composition_direct_w2=float(direct_w2),
                              val_composition_composed_w2=float(composed_w2),
                              val_composition_gap_w2=float(composed_w2 - direct_w2),
                              val_composition_mmd2=float(mmd2_unbiased_multi_sigma(composed, direct)))
            print(f"[composition validation] path={times} squared_sinkhorn_gap={result['val_composition_gap_w2']:.6f}")
        return result

    return validate


def selection_start_from_schedule(cfg: dict, epochs: int) -> int:
    """First update eligible for selection: the end of the warmup_cosine warmup (build_scheduler's length)."""
    if cfg.get("lr_schedule") != "warmup_cosine":
        raise ValueError("--selection-after-warmup needs lr_schedule=warmup_cosine")
    return max(1, int(round(float(cfg.get("warmup_frac", 0.05)) * epochs)))


def _best_validation_record(history: list[dict]) -> dict | None:
    for item in reversed(history):
        if item.get("event") == "best_validation":
            return item
    return None


def _load_growth_scores_by_t(path: str | None, adapter) -> dict[float, np.ndarray] | None:
    if not path:
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    weights = payload.get("w")
    if not isinstance(weights, (list, tuple)):
        raise ValueError(f"Growth file {path} does not contain list-like 'w'")
    if len(weights) != len(adapter.timepoints):
        raise ValueError(f"Growth file has {len(weights)} timepoints, adapter has {len(adapter.timepoints)}")
    out = {}
    for t, arr in zip(adapter.timepoints, weights):
        arr = np.asarray(arr, dtype=np.float32)
        expected = adapter.coords_by_t[float(t)].shape[0]
        if arr.shape[0] != expected:
            raise ValueError(
                f"Growth weights for t={t} have length {arr.shape[0]}, expected {expected}. "
                "Use a full-length growth file such as Weinreb2020_growth-all_kegg.pt."
            )
        out[float(t)] = arr
    return out


def _apply_source_ot_args(args, cfg: dict) -> None:
    """--lambda-psrc and its options -> cfg (resolved with defaults); without --lambda-psrc cfg gains no key."""
    options = {"psrc_ot_epsilon": args.psrc_ot_epsilon, "psrc_ot_reg_m": args.psrc_ot_reg_m,
               "psrc_ot_coordinates": args.psrc_ot_coordinates, "psrc_ot_max_iters": args.psrc_ot_max_iters,
               "psrc_ot_tolerance": args.psrc_ot_tolerance}
    targets = getattr(args, "psrc_targets", None)
    if args.lambda_psrc is None:
        if args.psrc_permute or targets is not None or any(value is not None for value in options.values()):
            raise ValueError("the --psrc-* options need --lambda-psrc")
        return
    if not np.isfinite(args.lambda_psrc) or args.lambda_psrc < 0:
        raise ValueError("--lambda-psrc must be finite and non-negative")
    if targets is not None:
        # Precomputed per-source conditionals from a file; the minibatch OT options do not apply.
        if any(value is not None for value in options.values()):
            raise ValueError("--psrc-targets replaces the minibatch OT; drop the --psrc-ot-* options")
        from cellworldmodel.training.source_ot import file_sha256

        path = str(Path(targets).resolve())
        cfg["lambda_psrc"] = float(args.lambda_psrc)
        cfg["psrc_targets"] = {"path": path, "sha256": file_sha256(path)}
        cfg["psrc_permute"] = bool(args.psrc_permute)
        return
    from cellworldmodel.training.source_ot import check_source_ot_cfg

    given = {key: (list(value) if key == "psrc_ot_reg_m" else value) for key, value in options.items()
             if value is not None}
    cfg["lambda_psrc"] = float(args.lambda_psrc)
    cfg.update(check_source_ot_cfg(dict(given, psrc_permute=bool(args.psrc_permute))))


RESUME_ARGS = ("resume_state", "max_wall_minutes", "max_segment_updates")


def main():
    clock_start = time.monotonic()      # the segment's wall-clock budget (--max-wall-minutes) counts from here
    parser = argparse.ArgumentParser()
    add_experiment_arg(parser)
    parser.add_argument("--method", required=False, choices=["m1", "m2", "m7", "m8", "m9", "m10"])
    # Keep in sync with benchmark.registry.build_adapter. Fixed names are
    # validated; paper_native_<name> is open-ended by design, since it resolves
    # to whatever representation directory the caller exported.
    _FIXED_DATASETS = [
        "mouse", "veres", "weinreb_scvi", "weinreb_hvg", "veres_scvi",
        "paper_weinreb_scvi128", "paper_veres_scvi128",
        "synthetic_growth", "cellstream_sim_growth",
        "stvcr_rectangle_gene",
    ]

    def _dataset_arg(value: str) -> str:
        if value in _FIXED_DATASETS or value.startswith("paper_native_"):
            return value
        raise argparse.ArgumentTypeError(
            f"invalid dataset {value!r}; expected one of {_FIXED_DATASETS} "
            "or a paper_native_<name> export")

    parser.add_argument("--dataset", required=True, type=_dataset_arg)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--niche-mode", choices=["base", "shared", "neighborhood", "zero"], default=None)
    parser.add_argument("--niche-context-permutation-seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--pcs", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--model-config-checkpoint", type=str, default=None,
                        help="Use model-shape config from this checkpoint before applying CLI overrides.")
    parser.add_argument("--init-checkpoint", type=str, default=None,
                        help="Shape-matched checkpoint initialization before training.")
    parser.add_argument("--init-min-match-ratio", type=float, default=0.8,
                        help="Minimum fraction of model tensors that must be initialized.")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--lr-schedule", choices=["none", "warmup_cosine"], default=None)
    parser.add_argument("--warmup-frac", type=float, default=None)
    parser.add_argument("--ema-decay", type=float, default=None,
                        help="Maintain EMA during training and load EMA weights before evaluation.")
    parser.add_argument("--down-n-mc", type=int, default=None,
                        help="Number of MC noise samples for DiT predict_mean in L_down.")
    parser.add_argument("--down-antithetic", action="store_true",
                        help="Use antithetic epsilon pairs for DiT predict_mean in L_down.")
    parser.add_argument("--loss-balancer",
                        choices=["fixed", "uncertainty", "relobralo", "dwa", "gradnorm_lite", "rlw"],
                        default=None, help="Loss balancing strategy for MMD/W2/drift/down components.")
    parser.add_argument("--loss-balancer-temperature", type=float, default=None)
    parser.add_argument("--loss-balancer-lookback-prob", type=float, default=None)
    parser.add_argument("--loss-balancer-alpha", type=float, default=None)
    parser.add_argument("--loss-balancer-max-multiplier", type=float, default=None)
    parser.add_argument("--state-chunk-dim", type=int, default=None,
                        help="Split the state into chunks of this size, one state token each (m9/m10 only)")
    parser.add_argument("--learned-state-tokens", type=int, default=None,
                        help="Use dense learned tokenizer Linear(dim -> S*H) with S state tokens (m9/m10 only).")
    parser.add_argument("--disable-rope", action="store_true",
                        help="Disable RoPE in DriftDiT1D attention (m9/m10 only).")
    parser.add_argument("--dit-size", choices=["micro", "tiny", "small", "base"], default=None,
                        help="DiT backbone size for m9/m10 (micro: Waddington-DiT only). Default: cfg['dit_size'] or tiny.")
    parser.add_argument("--waddington-dit", action="store_true",
                        help="Use explicit Waddington-DiT residual for m9/m10.")
    parser.add_argument("--curl-rank", type=int, default=None,
                        help="Low-rank curl rank for Waddington residual.")
    parser.add_argument("--wdit-disable-potential", action="store_true")
    parser.add_argument("--wdit-disable-curl", action="store_true")
    parser.add_argument("--wdit-disable-noise", action="store_true")
    parser.add_argument("--wdit-feature-backbone", choices=["dit", "mlp"], default=None,
                        help="Replace the attention stack by a matched-width/depth conditioned MLP.")
    parser.add_argument("--wdit-activation-checkpointing", action="store_true",
                        help="Recompute Waddington-DiT feature blocks in backward (memory for time; same function).")
    parser.add_argument("--two-pass-backward-rows", type=int, default=None,
                        help="Opt-in memory option: evaluate the update's model calls in chunks of this many model "
                             "rows without the parameter graph, then recompute and backpropagate per chunk "
                             "(training/two_pass.py; the same function, for row-independent models).")
    parser.add_argument("--drop-loss-term", choices=["drift", "downhill"], action="append")
    parser.add_argument("--wdit-curl-update",
                        choices=["additive", "cayley_direct", "cayley_residual",
                                 "hybrid_delta", "hard_delta_cayley_residual"],
                        default=None,
                        help="Curl update mode for Waddington-DiT.")
    parser.add_argument("--wdit-curl-time-mode", choices=["full", "state_only"], default=None,
                        help="Whether W-DiT curl receives Delta or is state-only.")
    parser.add_argument("--wdit-hybrid-delta0", type=float, default=None,
                        help="Delta midpoint for hybrid additive/Cayley curl gate.")
    parser.add_argument("--wdit-hybrid-slope", type=float, default=None,
                        help="Slope for hybrid additive/Cayley curl gate.")
    parser.add_argument("--wdit-hard-delta0", type=float, default=None,
                        help="Delta threshold for hard additive-to-Cayley residual switching.")
    parser.add_argument("--wdit-time-embedding",
                        choices=["legacy_fourier", "bounded_lowfreq_fourier", "time2vec"],
                        default=None, help="Delta embedding mode for Waddington-DiT.")
    parser.add_argument("--wdit-time-delta-transform", choices=["normalized", "log1p"], default=None,
                        help="Delta scaling transform for non-legacy Waddington-DiT time embeddings.")
    parser.add_argument("--wdit-time-delta-scale", type=float, default=None,
                        help="Manual Delta scale for non-legacy Waddington-DiT time embeddings.")
    parser.add_argument("--dit-time-embedding", choices=["legacy_fourier", "bounded_lowfreq_fourier", "time2vec"],
                        default=None, help="Time embedding for an unconstrained DriftDiT1D recipe.")
    parser.add_argument("--dit-time-delta-transform", choices=["normalized", "log1p"], default=None,
                        help="Time normalization for unconstrained DiT.")
    parser.add_argument("--dit-time-delta-scale", type=float, default=None,
                        help="Positive time scale for unconstrained DiT, separate from --wdit-time-delta-scale.")
    parser.add_argument("--dit-mean-prediction", choices=["monte_carlo", "zero_noise"], default=None,
                        help="Unconstrained DiT auxiliary prediction; zero_noise is a representative, not an expectation.")
    parser.add_argument("--dit-feature-backbone", choices=["dit", "mlp"], default=None,
                        help="Opt-in, unconstrained DiT: replace the token sequence and attention stack by one vector "
                             "per sample and time-conditioned residual MLP blocks (engression-style generic control); "
                             "the time embedding, output head, potential head and losses are unchanged.")
    parser.add_argument("--wdit-curl-time-embedding",
                        choices=["same", "legacy_fourier", "bounded_lowfreq_fourier", "time2vec"],
                        default=None, help="Separate curl-branch Delta embedding mode for Waddington-DiT.")
    parser.add_argument("--wdit-curl-time-delta-transform", choices=["normalized", "log1p"], default=None,
                        help="Delta scaling transform for separate curl-branch time embedding.")
    parser.add_argument("--wdit-curl-time-delta-scale", type=float, default=None,
                        help="Manual Delta scale for separate curl-branch time embedding.")
    parser.add_argument("--lambda-wdit-a-fro", type=float, default=None,
                        help="Frobenius regularization weight for W-DiT A factors.")
    parser.add_argument("--lambda-wdit-curl", type=float, default=None,
                        help="Curl vector norm regularization weight for W-DiT.")
    parser.add_argument("--drift-pos-ratio", type=float, default=None,
                        help="If set, sample this many positives per generated negative for L_drift. "
                        "Unset preserves historical N_pos=B behavior.")
    parser.add_argument("--drift-balance-sample-counts", action="store_true",
                        help="Subtract log(N_pos)/log(N_neg) from pos/neg logits in L_drift.")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--K", type=int, default=None, dest="K")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--transport-objective", default=None,
                        choices=["legacy", "sinkhorn_divergence", "converged_proxy", "energy"],
                        help="energy: unbiased energy distance, same-source pairs excluded (opt-in).")
    parser.add_argument("--transport-energy-coordinates", default=None, choices=["standardized", "raw"],
                        help="Coordinates of the energy objective; default standardized (scorer's train-split std).")
    parser.add_argument("--transport-energy-metric", default=None,
                        help="Opt-in fixed linear metric for the energy objective: npz (schema energy-metric-v1) with "
                             "W (k, dim) applied after the coordinate standardization; needs --transport-objective "
                             "energy. Validation metrics are unchanged.")
    parser.add_argument("--transport-blur", type=float, default=None)
    parser.add_argument("--transport-max-iters", type=int, default=None)
    parser.add_argument("--transport-tolerance", type=float, default=None)
    parser.add_argument("--save-checkpoint", action="store_true",
                        help="Save final model state_dict to output-dir/checkpoint_final.pt.")
    parser.add_argument("--val-every", type=int, default=0,
                        help="Run validation every N epochs. 0 disables validation/early stopping.")
    parser.add_argument("--validation-metric", default="val_w2_mean",
                        choices=["val_w2_mean", "val_mmd_mean", "val_objective", "val_energy_mean",
                                 "val_energy_standardized_mean", *CLONE_VALIDATION_METRICS],
                        help="Early stopping and best-checkpoint metric; val_energy_mean (opt-in) is the unbiased "
                             "energy distance for the val_w2_mean sources and targets (all K samples, same-source "
                             "pairs left out) in model coordinates, val_energy_standardized_mean the same in the "
                             "scorer's train-standardized coordinates; both are logged next to W2. The val_clone_* "
                             "metrics (opt-in, need --clone-supervision) score the validation clones: six-class log "
                             "score of the clone-level fate evaluation, or the clone energy score, at day 6 or 4.")
    parser.add_argument("--clone-supervision", type=str, default=None,
                        help="Lineage supervision file (clone-supervision-v1 npz); enables clone validation and, "
                             "with --lambda-clone > 0, the clone energy-score loss (opt-in).")
    parser.add_argument("--lambda-clone", type=float, default=None,
                        help="Fixed weight of the clone energy-score loss, added outside the loss balancer.")
    parser.add_argument("--clone-batch-size", type=int, default=256,
                        help="Supervision units per update from the first source-time family.")
    parser.add_argument("--clone-source-times", type=float, nargs="+", default=[2.0],
                        help="Source times of the supervision families (the first sets --clone-batch-size).")
    parser.add_argument("--clone-extra-batch-size", type=int, default=None,
                        help="Units per update for each further family (default half of --clone-batch-size).")
    parser.add_argument("--clone-samples", type=int, default=None,
                        help="Model samples per supervision unit (default K).")
    parser.add_argument("--clone-max-descendants", type=int, default=64,
                        help="Descendants per unit; larger clones are subsampled without replacement each update.")
    parser.add_argument("--clone-validation-samples", type=int, default=64,
                        help="Samples per validation-clone source (the clone-level evaluation uses 64).")
    parser.add_argument("--selection-after-warmup", action="store_true",
                        help="Ignore validations before the end of the warmup_cosine warmup for checkpoint "
                             "selection and early stopping (opt-in).")
    parser.add_argument("--selection-constraint-metric", default=None,
                        choices=["val_energy_standardized_mean", "val_energy_mean", "val_w2_mean", "val_mmd_mean"],
                        help="Opt-in constrained selection: a validation can become the selected checkpoint only if "
                             "this logged metric is <= --selection-constraint-max.")
    parser.add_argument("--selection-constraint-max", type=float, default=None,
                        help="Upper bound of --selection-constraint-metric for selectable validations.")
    parser.add_argument("--output-adapter-hidden", type=int, default=None,
                        help="Opt-in: add a zero-initialized residual MLP with this many hidden units on the output "
                             "displacement of the unconstrained DriftDiT1D or of the stochastic-landscape "
                             "Waddington-DiT (model/output_adapter.py).")
    parser.add_argument("--train-output-adapter-only", action="store_true",
                        help="Freeze every parameter except the output adapter (needs --output-adapter-hidden).")
    parser.add_argument("--validation-source-subsample", type=int, default=512)
    parser.add_argument("--validation-max-target", type=int, default=1024)
    parser.add_argument("--validation-max-preds", type=int, default=1024)
    parser.add_argument("--early-stopping-patience", type=int, default=None,
                        help="Stop after this many epochs without validation improvement.")
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--no-restore-best-validation", action="store_true",
                        help="Keep final weights instead of restoring the validation-best state.")
    parser.add_argument("--skip-intermediate-eval", action="store_true",
                        help="Only train/save checkpoint; useful when a downstream evaluator is run separately.")
    parser.add_argument("--checkpoint-every", type=int, default=0,
                        help="Save training-curve checkpoints every N epochs under output-dir/checkpoints.")
    parser.add_argument("--checkpoint-updates", type=int, nargs="+", default=None,
                        help="Save at exact updates; finish these budgets after early stopping, keeping its selected best frozen.")
    parser.add_argument("--stop-after-update", type=int, default=None,
                        help="Opt-in: end training right after this update (and its --checkpoint-updates checkpoint); "
                             "for fixed-budget probes that score the raw state at that update.")
    parser.add_argument("--resume-state", type=str, default=None,
                        help="Opt-in exact resume (training/resume.py): load this state file if it exists and continue "
                             "the run where it stopped; the segment that finishes the run writes the results, sets "
                             "<state>.json to finished and removes the state; a finished run exits at once.")
    parser.add_argument("--max-wall-minutes", type=float, default=None,
                        help="With --resume-state: stop after the update that crosses this many minutes since the "
                             "process started, write the state and <state>.json (finished: false) and exit 0 without "
                             "the end-of-run steps (unless that update ends the run).")
    parser.add_argument("--max-segment-updates", type=int, default=None,
                        help="With --resume-state: the same stop after this many updates in this process.")
    parser.add_argument("--training-fraction", type=float, default=1.0,
                        help="Fraction of training cells per timepoint; held-out pools stay unchanged. Requires per_timepoint splits.")
    parser.add_argument("--growth-weight-path", type=str, default=None,
                        help="Optional PRESCIENT-style full-length growth score file.")
    parser.add_argument("--growth-weight-scale", type=float, default=1.0,
                        help="Scale applied in exp(scale * Delta * growth_score).")
    parser.add_argument("--growth-mode", choices=["none", "frozen", "learned"], default=None,
                        help="Mass handling: none, frozen sampler weights, or learned W-DiT growth head.")
    parser.add_argument("--lambda-mass", type=float, default=None,
                        help="Absolute total-mass loss weight. Requires validated population_mass_by_t.")
    parser.add_argument("--growth-head-warmup-epochs", type=int, default=None,
                        help="Train only the learned growth head for this many initial epochs.")
    parser.add_argument("--growth-log-mass-clip", type=float, default=None,
                        help="Clamp alpha(Delta)*growth before exponentiating to mass.")
    parser.add_argument("--growth-integration-steps", type=int, default=None,
                        help="Integrate growth over this many intermediate one-step states.")
    parser.add_argument("--lambda-growth-energy", type=float, default=None,
                        help="Fixed penalty on squared growth rate.")
    parser.add_argument("--lambda-growth-logvar", type=float, default=None,
                        help="Fixed penalty on centered finite-interval log-mass variance.")
    parser.add_argument("--lambda-growth-gauge", type=float, default=None,
                        help="Fixed zero-mean log-mass gauge penalty when absolute mass is unavailable.")
    parser.add_argument("--lambda-otpair", type=float, default=None,
                        help="Weight of the OT-coupled barycentric pairing loss (default: recipe/0).")
    parser.add_argument("--lambda-kinetic", type=float, default=None,
                        help="Weight of the kinetic (squared mean displacement) regularizer.")
    parser.add_argument("--lambda-comp", type=float, default=None,
                        help="Fixed two-hop population MMD weight; omitted or zero preserves the original training path.")
    parser.add_argument("--lambda-psrc", type=float, default=None,
                        help="Opt-in lineage-free per-source term (training/source_ot.py): lambda x mean energy score "
                             "of each minibatch source's K samples against its entropic OT conditional over the "
                             "minibatch targets; omitted, cfg and training are unchanged.")
    parser.add_argument("--psrc-ot-epsilon", type=float, default=None,
                        help="Entropic regularization on the median-normalized cost (default 0.05, as WOT).")
    parser.add_argument("--psrc-ot-reg-m", type=float, nargs=2, default=None, metavar=("LAM1", "LAM2"),
                        help="KL marginal penalties, source and target (default 1 50, as WOT).")
    parser.add_argument("--psrc-ot-coordinates", choices=["raw", "standardized"], default=None,
                        help="Coordinates of the OT cost (default raw = the model's coordinates).")
    parser.add_argument("--psrc-ot-max-iters", type=int, default=None)
    parser.add_argument("--psrc-ot-tolerance", type=float, default=None)
    parser.add_argument("--psrc-permute", action="store_true",
                        help="Control: each source gets the OT conditional of a random source of the same minibatch.")
    parser.add_argument("--psrc-targets", default=None,
                        help="Precomputed per-source conditionals (training/source_ot.py, schema psrc-targets-v1) "
                             "instead of the minibatch OT; needs --lambda-psrc.")
    parser.add_argument("--multi-delta", action="store_true",
                        help="Multi-Δ joint training on all ordered pairs of timepoints, not only the endpoint pair.")
    parser.add_argument("--md-endpoint-prob", type=float, default=None,
                        help="For --multi-delta, set probability of endpoint pair.")
    parser.add_argument("--split-policy", choices=["legacy", "per_timepoint"], default=None,
                        help="Training/eval split policy. Named experiments may set this.")
    add_wandb_args(parser)
    args = parser.parse_args()
    if args.resume_state is None and (args.max_wall_minutes is not None or args.max_segment_updates is not None):
        parser.error("--max-wall-minutes and --max-segment-updates need --resume-state")
    if args.resume_state is not None:
        args.resume_state = str(Path(args.resume_state).resolve())
        status = read_status(args.resume_state)
        if status is not None and status.get("finished"):
            print(f"{args.resume_state}: the run is already finished ({args.resume_state}.json); nothing to do")
            return

    checkpoint_inputs = {name: value for name, value in {
        "initialization_checkpoint": args.init_checkpoint,
        "model_config_checkpoint": args.model_config_checkpoint,
        "growth_weights": args.growth_weight_path,
    }.items() if value is not None}
    captured_checkpoints = fingerprint_files(checkpoint_inputs)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = dataset_config(args.dataset)
    try:
        recipe_method, recipe_epochs, recipe_save_checkpoint = apply_experiment_args(args, cfg)
    except ValueError as exc:
        parser.error(str(exc))
    args.method = recipe_method
    if args.lambda_otpair is not None:
        cfg["lambda_otpair"] = float(args.lambda_otpair)
    if args.lambda_kinetic is not None:
        cfg["lambda_kinetic"] = float(args.lambda_kinetic)
    if args.lambda_comp is not None:
        if not np.isfinite(args.lambda_comp) or args.lambda_comp < 0:
            parser.error("--lambda-comp must be finite and non-negative")
        cfg["lambda_comp"] = float(args.lambda_comp)
    try:
        _apply_source_ot_args(args, cfg)
    except ValueError as exc:
        parser.error(str(exc))
    model_config_updates = {}
    if args.model_config_checkpoint:
        model_config_updates = apply_model_config_from_checkpoint(cfg, args.model_config_checkpoint)
        print(f"Applied model config from {args.model_config_checkpoint}: {sorted(model_config_updates)}")
    epochs = args.epochs if args.epochs is not None else (
        recipe_epochs if recipe_epochs is not None else cfg["default_epochs"]
    )
    apply_common_overrides(args, cfg)
    for name in ("transport_objective", "transport_blur", "transport_max_iters", "transport_tolerance"):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    if cfg.get("transport_objective", "legacy") == "energy":
        cfg["transport_energy_coordinates"] = args.transport_energy_coordinates or "standardized"
    elif args.transport_energy_coordinates is not None:
        parser.error("--transport-energy-coordinates requires --transport-objective energy")
    if args.transport_energy_metric is not None:  # opt-in; without it cfg gains no key
        if cfg.get("transport_objective", "legacy") != "energy":
            parser.error("--transport-energy-metric requires --transport-objective energy")
        import hashlib
        metric_path = Path(args.transport_energy_metric).resolve()
        cfg["transport_energy_metric"] = str(metric_path)
        cfg["transport_energy_metric_sha256"] = hashlib.sha256(metric_path.read_bytes()).hexdigest()
    pcs = args.pcs if args.pcs is not None else dataset_pcs(args.dataset, default=128)
    # Opt-in output adapter and adapter-only training; unset, cfg is unchanged.
    if args.output_adapter_hidden is not None:
        if args.output_adapter_hidden < 1:
            parser.error("--output-adapter-hidden must be positive")
        if args.method not in ("m9", "m10") or (bool(cfg.get("waddington_dit", False))
                                                and not bool(cfg.get("wdit_stochastic_landscape", False))):
            parser.error("--output-adapter-hidden needs the unconstrained DriftDiT1D or the stochastic-landscape "
                         "Waddington-DiT (m9/m10)")
        cfg["output_adapter_hidden"] = int(args.output_adapter_hidden)
        cfg["output_adapter_seed"] = int(args.seed) + 240925
    if args.train_output_adapter_only:
        if args.output_adapter_hidden is None:
            parser.error("--train-output-adapter-only needs --output-adapter-hidden")
        cfg["trainable_scope"] = "output_adapter"
    selection_constraint = None
    if (args.selection_constraint_metric is None) != (args.selection_constraint_max is None):
        parser.error("--selection-constraint-metric and --selection-constraint-max go together")
    if args.selection_constraint_metric is not None:
        if not np.isfinite(args.selection_constraint_max) or not args.val_every:
            parser.error("--selection-constraint-max must be finite and needs --val-every")
        if args.selection_constraint_metric.startswith("val_energy") and args.clone_supervision is None \
                and args.validation_metric not in ("val_energy_mean", "val_energy_standardized_mean"):
            parser.error("an energy constraint needs the validation energy (an energy metric or --clone-supervision)")
        selection_constraint = {"metric": args.selection_constraint_metric,
                                "max": float(args.selection_constraint_max)}

    output_dir = args.output_dir or f"output/intermediate_eval/{args.method}_{args.dataset}_seed{args.seed}"
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    split_seed = args.split_seed if args.split_seed is not None else args.seed
    adapter = build_adapter(args.dataset, pcs=pcs, seed=split_seed)
    train_batch = adapter.get_transition(split="train")
    print(f"Dataset: {args.dataset} (dim={adapter.dim}, timepoints={adapter.timepoints})")
    print(f"Trained Δ (endpoint) = {train_batch.delta}")

    tau_init = float(train_batch.delta / np.log(2))
    set_model_seed(args.seed)
    model = build_model(args.method, adapter.dim, cfg, tau_init).to(device)
    init_info = None
    if args.init_checkpoint:
        init_info = load_shape_matched_checkpoint(
            model,
            args.init_checkpoint,
            min_match_ratio=float(args.init_min_match_ratio),
        )
        print(f"Loaded init checkpoint: {init_info}")
    if cfg.get("output_adapter_hidden"):
        if getattr(adapter, "metric_std", None) is None:
            raise ValueError("--output-adapter-hidden needs an adapter with metric_mean and metric_std")
        model.output_adapter.set_coordinates(np.asarray(adapter.metric_mean, dtype=np.float32),
                                             np.asarray(adapter.metric_std, dtype=np.float32))
    if args.niche_context_permutation_seed is not None and args.niche_mode != "neighborhood":
        raise ValueError("context permutation requires neighborhood mode")
    if args.niche_mode in ("shared", "neighborhood", "zero"):
        from cellworldmodel.model.full_niche import FullNicheTransition
        # Adapter initialization must not consume the base model's training RNG stream.
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(args.seed + 39001)
            model = FullNicheTransition(model, adapter, args.niche_mode,
                                       context_permutation_seed=args.niche_context_permutation_seed)
            model.eval()
            probe_source = torch.from_numpy(adapter.coords_by_t[adapter.timepoints[0]][:4]).to(device)
            probe_delta = probe_source.new_full((len(probe_source),), 1.95)
            probe_noise = torch.randn(len(probe_source), 2, adapter.dim, device=device)
            with torch.no_grad():
                if not torch.equal(model.base(probe_source, probe_delta, probe_noise),
                                   model(probe_source, probe_delta, probe_noise)):
                    raise RuntimeError("initial niche correction changed the base output")
    if args.niche_mode is not None:
        cfg["niche_mode"] = args.niche_mode
    if args.niche_context_permutation_seed is not None:
        cfg["niche_context_permutation_seed"] = args.niche_context_permutation_seed
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.method}, {n_params:,} params")
    if args.method in ("m9", "m10"):
        print("  DiT detail: "
              f"dit_size={cfg.get('dit_size', 'tiny')}, "
              f"waddington_dit={bool(cfg.get('waddington_dit', False))}, "
              f"state_chunk_dim={cfg.get('state_chunk_dim')}, "
              f"learned_state_tokens={cfg.get('learned_state_tokens')}, "
              f"use_rope={not bool(cfg.get('disable_rope', False))}, "
              f"num_state_tokens={getattr(model, 'num_state_tokens', 'na')}, "
              f"tokenizer_mode={getattr(model, 'tokenizer_mode', 'na')}, "
              f"hidden_dim={getattr(model, 'hidden_dim', 'na')}")

    sampler = None
    if cfg.get("split_policy") == "per_timepoint":
        growth_scores_by_t = _load_growth_scores_by_t(args.growth_weight_path, adapter)
        sampler = TimepointTransitionSampler(
            adapter,
            split_seed=split_seed,
            endpoint_prob=cfg.get("md_endpoint_prob"),
            split_ratios=tuple(cfg.get("split_ratios", (0.7, 0.1, 0.2))),
            growth_scores_by_t=growth_scores_by_t,
            growth_weight_scale=float(args.growth_weight_scale),
        )
        print(f"Split policy: per_timepoint ratios={cfg.get('split_ratios', (0.7, 0.1, 0.2))}")
        if growth_scores_by_t is not None:
            print(f"Growth weights: {args.growth_weight_path} scale={args.growth_weight_scale}")
    else:
        print("Split policy: legacy")

    if not 0 < args.training_fraction <= 1:
        raise ValueError("--training-fraction must be in (0, 1]")
    if args.training_fraction < 1:
        if sampler is None:
            raise ValueError("--training-fraction requires per_timepoint splits")
        if cfg.get("drift_pos_ratio") is not None:
            raise ValueError("--training-fraction does not support adapter-based drift_pos_ratio sampling")
        selection = sampler.subsample_training(args.training_fraction, benchmark=args.dataset, seed=args.seed)
        (out_path / "training_subset.json").write_text(json.dumps(selection, indent=2) + "\n")
        print("Training subset:", {t: v["selected"] for t, v in selection["timepoints"].items()})

    # Opt-in lineage supervision; without --clone-supervision nothing below runs and cfg is unchanged.
    clone_supervision = clone_validation = None
    if args.clone_supervision is None:
        if args.lambda_clone is not None or args.validation_metric in CLONE_VALIDATION_METRICS:
            parser.error("--lambda-clone and the val_clone_* metrics need --clone-supervision")
    else:
        from cellworldmodel.training.clone_supervision import CloneValidation, load_clone_supervision

        if sampler is None or not args.val_every:
            parser.error("--clone-supervision needs per_timepoint splits and --val-every")
        lambda_clone = float(args.lambda_clone or 0.0)
        if not np.isfinite(lambda_clone) or lambda_clone < 0:
            parser.error("--lambda-clone must be finite and non-negative")
        clone_supervision = load_clone_supervision(args.clone_supervision, adapter, args.clone_source_times)
        cfg.update(lambda_clone=lambda_clone,
                   clone_supervision={"path": clone_supervision.path, "sha256": clone_supervision.sha256},
                   clone_batch_size=int(args.clone_batch_size),
                   clone_source_times=[float(t) for t in args.clone_source_times],
                   clone_extra_batch_size=int(args.clone_extra_batch_size or max(1, args.clone_batch_size // 2)),
                   clone_samples=int(args.clone_samples or cfg["K"]),
                   clone_max_descendants=int(args.clone_max_descendants),
                   clone_validation_samples=int(args.clone_validation_samples),
                   clone_counts=clone_supervision.counts)
        clone_validation = CloneValidation(clone_supervision, adapter, device, samples=args.clone_validation_samples,
                                           seed=args.seed)
        print(f"Clone supervision: {clone_supervision.path} sha256={clone_supervision.sha256[:12]} "
              f"lambda_clone={lambda_clone} counts={clone_supervision.counts}")

    run_provenance = capture_adapter_run(
        adapter=adapter, sampler=sampler, operation="training",
        objective="population transition matching; active losses and selection in resolved cfg",
        resolved_config={"args": vars(args), "cfg": cfg, "n_params": int(n_params),
                         "tau_init": tau_init, "split_seed": split_seed},
        source_file=__file__, checkpoint_inputs=checkpoint_inputs,
        captured_checkpoints=captured_checkpoints)

    wandb_config = {
        "script": "run_intermediate_eval",
        "args": vars(args),
        "cfg": cfg,
        "dataset": args.dataset,
        "method": args.method,
        "split_seed": split_seed,
        "model_seed": args.seed,
        "pcs": pcs,
        "epochs": epochs,
        "n_params": int(n_params),
        "tau_init": tau_init,
        "timepoints": [float(t) for t in adapter.timepoints],
        "growth_weight_path": args.growth_weight_path,
        "growth_weight_scale": args.growth_weight_scale,
    }
    wandb_run = maybe_init_wandb(
        args,
        config=wandb_config,
        output_dir=out_path,
        default_name=f"inter-{args.method}-{args.dataset}-seed{args.seed}",
        default_group=f"inter-{args.method}-{args.dataset}",
    )

    def log_train_step(info: dict) -> None:
        if wandb_run is None:
            return
        step = int(info.get("epoch", 0))
        wandb_run.log(flatten_numeric({f"train/{k}": v for k, v in info.items()}), step=step)

    print(f"\nTraining {args.method} for {epochs} epochs (seed {args.seed}) ...")
    validation_callback = _build_validation_callback(
        model, adapter, sampler, device, cfg, args,
        **({"clone_validation": clone_validation} if clone_validation is not None else {}))

    def checkpoint_metadata(extra: dict | None = None) -> dict:
        payload = dict(
            method=args.method,
            dataset=args.dataset,
            cfg=cfg,
            epochs=epochs,
            pcs=pcs,
            n_params=int(n_params),
            split_seed=split_seed,
            model_seed=args.seed,
            tau_init=tau_init,
            init_checkpoint=args.init_checkpoint,
            init_info=init_info,
            model_config_checkpoint=args.model_config_checkpoint,
            model_config_updates=model_config_updates,
            # A checkpoint is only meaningful in the coordinates it was trained
            # in; carry them so a later evaluation can tell.
            representation_dir=str(getattr(adapter, "representation_dir", "")) or None,
            encoder_provenance=getattr(adapter, "encoder_provenance", None),
            provenance=run_provenance.model_dump(mode="json"),
        )
        if extra:
            payload.update(extra)
        return payload

    def save_curve_checkpoint(ep: int, model_obj, info: dict) -> None:
        ckpt_dir = out_path / "checkpoints"
        ckpt_file = ckpt_dir / f"checkpoint_epoch_{int(ep) + 1:05d}.pt"
        save_model_checkpoint(
            ckpt_file,
            model_obj,
            **checkpoint_metadata({
                "curve_epoch": int(ep) + 1,
                "curve_checkpoint_info": info,
            }),
        )
        print(f"Saved curve checkpoint to {ckpt_file}")

    selection_start_update = selection_start_from_schedule(cfg, epochs) if args.selection_after_warmup else 0
    if selection_start_update:
        print(f"Checkpoint selection and early stopping start at update {selection_start_update} (end of warmup)")
    resume_control = None
    if args.resume_state is not None:
        # Everything outside train_method that shapes the run: the command (without the segment options), the
        # representation environment and the input checkpoints' contents.
        resume_control = ResumeControl(
            Path(args.resume_state),
            {"args": {k: v for k, v in vars(args).items() if k not in RESUME_ARGS}, "epochs": epochs,
             "environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("CWM_")},
             "representation_dir": str(getattr(adapter, "representation_dir", "")) or None,
             "checkpoints": {name: fp.sha256 for name, fp in captured_checkpoints.items()}},
            max_wall_seconds=None if args.max_wall_minutes is None else 60.0 * float(args.max_wall_minutes),
            max_segment_updates=args.max_segment_updates, clock_start=clock_start)
    t0 = time.time()
    try:
        history = train_method(args.method, adapter, model, device, cfg, epochs=epochs,
                               seed=args.seed, log_every=args.log_every,
                               log_callback=log_train_step,
                               sampler=sampler,
                               validation_callback=validation_callback,
                               validation_every=args.val_every,
                               validation_metric=args.validation_metric,
                               early_stopping_patience=args.early_stopping_patience,
                               early_stopping_min_delta=args.early_stopping_min_delta,
                               restore_best_validation=not args.no_restore_best_validation,
                               checkpoint_callback=save_curve_checkpoint if args.checkpoint_every > 0 or args.checkpoint_updates else None,
                               checkpoint_every=args.checkpoint_every,
                               checkpoint_updates=args.checkpoint_updates,
                               **({"selection_start_update": selection_start_update} if selection_start_update else {}),
                               **({"clone_supervision": clone_supervision} if clone_supervision is not None else {}),
                               **({"selection_constraint": selection_constraint} if selection_constraint is not None else {}),
                               **({"stop_after_update": args.stop_after_update} if args.stop_after_update is not None else {}),
                               **({"resume": resume_control} if resume_control is not None else {}))
    except TrainingSuspended as exc:
        print(f"\nSegment stopped: {exc}; the run is unfinished ({resume_control.status_path})")
        if wandb_run is not None:
            wandb_run.finish()
        return
    train_time = time.time() - t0
    resume_segments = None
    if resume_control is not None:
        train_time += resume_control.train_s_before()
        resume_segments = resume_control.finished_segments()
    best_validation = _best_validation_record(history)
    print(f"Train time: {train_time:.1f}s")

    if args.skip_intermediate_eval:
        print("\nSkipping intermediate/test evaluation.")
        results = {}
    else:
        print(f"\nEvaluating at each timepoint (intermediate + endpoint) ...")
        results = evaluate_intermediate(model, adapter, device, cfg, seed=args.seed, sampler=sampler)
    if wandb_run is not None:
        final_metrics = {
            "train": {"train_time_s": float(train_time)},
            "eval": {"intermediate": results},
        }
        wandb_run.log(flatten_numeric(final_metrics), step=epochs)
        wandb_summary_update(wandb_run, final_metrics)

    ckpt_file = None
    save_checkpoint = bool(args.save_checkpoint or recipe_save_checkpoint)
    if save_checkpoint:
        ckpt_file = out_path / "checkpoint_final.pt"
        checkpoint_metadata_final = checkpoint_metadata({"best_validation": best_validation})
        save_model_checkpoint(ckpt_file, model, **checkpoint_metadata_final)
        print(f"Saved checkpoint to {ckpt_file}")
        if best_validation is not None:
            best_ckpt_file = out_path / "checkpoint_best_val.pt"
            save_model_checkpoint(best_ckpt_file, model, **checkpoint_metadata_final)
            print(f"Saved validation-best checkpoint to {best_ckpt_file}")

    out_file = out_path / "results.json"
    write_results(out_file, {
            "method": args.method, "dataset": args.dataset, "seed": args.seed,
            "cfg": cfg, "epochs": epochs, "pcs": pcs, "n_params": int(n_params),
            "checkpoint": str(ckpt_file) if ckpt_file is not None else None,
            "init_checkpoint": args.init_checkpoint,
            "init_info": init_info,
            # Which expression encoder wrote the coordinates this run trained in.
            # Runs whose representation was written by different encoders are
            # not comparable, and without this the mix-up is invisible in the
            # artifacts.
            "representation_dir": str(getattr(adapter, "representation_dir", "")) or None,
            "encoder_provenance": getattr(adapter, "encoder_provenance", None),
            "best_validation": best_validation,
            **({"selection_start_update": selection_start_update} if selection_start_update else {}),
            **({"selection_constraint": selection_constraint} if selection_constraint is not None else {}),
            **({"stop_after_update": int(args.stop_after_update)} if args.stop_after_update is not None else {}),
            **({"resume": {"state": args.resume_state, "segments": resume_segments}}
               if resume_control is not None else {}),
            **({"n_trainable_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}
               if cfg.get("trainable_scope") else {}),
            "train_history": history,
            "model_config_checkpoint": args.model_config_checkpoint,
            "model_config_updates": model_config_updates,
            "wandb": wandb_run_info(wandb_run),
            "train_time_s": float(train_time), "tau_init": tau_init,
            "intermediate_eval": results,
        }, run_provenance)
    print(f"\nSaved to {out_file}")
    if args.niche_mode is not None:
        from cellworldmodel.script.score_full_niche import score_full_niche
        score_full_niche(model, adapter, args, device, out_path, run_provenance)
    if resume_control is not None:
        resume_control.finish(resume_segments)
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
