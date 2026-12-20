#!/usr/bin/env python
"""Train OT-CFM (exact optimal-transport conditional flow matching, torchcfm) on one study's representation.

The model is a time-conditioned MLP velocity field trained on mini-batch exact-OT couplings between snapshots of the
train split (``--time-pairing adjacent``: consecutive snapshots, the setting of every reported run; ``all-forward``:
every forward pair). The checkpoint is selected on the validation split, and the test-split source cells are integrated
with RK4 to every later snapshot; the predictions are written to ``predictions.npz`` (one array per target time).

torchcfm is imported from the checkout of conditional-flow-matching at ``paths.third_party('OTCFM')``.
"""
from __future__ import annotations

from cellworldmodel.provenance.writer import capture_exported_inputs, write_results
from cellworldmodel.training.checkpointing import save_checkpoint_payload

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from experiments.common import paths

sys.path.insert(0, str(paths.third_party("OTCFM")))

from torchcfm.conditional_flow_matching import (  # noqa: E402
    ExactOptimalTransportConditionalFlowMatcher,
)
from torchcfm.models import MLP  # noqa: E402

from cellworldmodel.benchmark.paper_bench_adapter import (  # noqa: E402
    read_encoder_provenance,
)
from cellworldmodel.benchmark.common_metrics import (  # noqa: E402
    compute_dual_protocol_metrics,
    exact_w_pq,
    sinkhorn_w2,
)


def _time_ids(meta: pd.DataFrame, timepoint: float, split: str) -> np.ndarray:
    mask = (
        np.isclose(meta["time"].astype(float).to_numpy(), float(timepoint))
        & meta["split"].astype(str).eq(split).to_numpy()
    )
    return np.where(mask)[0].astype(np.int64)


def rk4_integrate(
    model: torch.nn.Module,
    source: torch.Tensor,
    *,
    start_time: float,
    end_time: float,
    steps: int,
) -> torch.Tensor:
    if end_time <= start_time:
        return source
    current = source
    dt = float(end_time - start_time) / int(steps)
    for step in range(int(steps)):
        t0 = float(start_time) + step * dt

        def velocity(t: float, state: torch.Tensor) -> torch.Tensor:
            times = torch.full(
                (state.shape[0], 1),
                t,
                device=state.device,
                dtype=state.dtype,
            )
            return model(torch.cat([state, times], dim=1))

        k1 = velocity(t0, current)
        k2 = velocity(t0 + 0.5 * dt, current + 0.5 * dt * k1)
        k3 = velocity(t0 + 0.5 * dt, current + 0.5 * dt * k2)
        k4 = velocity(t0 + dt, current + dt * k3)
        current = current + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return current


def _predict(
    model: torch.nn.Module,
    source: np.ndarray,
    *,
    target_time: float,
    max_time: float,
    solver_steps: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(source), int(batch_size)):
            batch = torch.from_numpy(
                source[start : start + int(batch_size)].astype(np.float32)
            ).to(device)
            outputs.append(
                predict_tensor(model, batch, target_time=target_time,
                               max_time=max_time, solver_steps=solver_steps)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
    return np.concatenate(outputs, axis=0)


@torch.no_grad()
def predict_tensor(model, source: torch.Tensor, *, target_time: float,
                   max_time: float, solver_steps: int) -> torch.Tensor:
    """RK4 integration of the source cells (already on the device) to the normalized target time."""
    target_norm = float(target_time) / float(max_time)
    return rk4_integrate(model, source, start_time=0., end_time=target_norm,
                         steps=max(1, int(round(solver_steps * target_norm))))


def _validation_cost(prediction: np.ndarray, target: np.ndarray, metric: str) -> float:
    prediction_t, target_t = torch.from_numpy(prediction), torch.from_numpy(target)
    if metric == "exact_ot_squared":
        # The shared exact solver promotes to float64 and keeps both full supports.
        return float(exact_w_pq(prediction_t, target_t, p=2) ** 2)
    if metric == "sinkhorn_proxy":
        return float(sinkhorn_w2(prediction_t, target_t, epsilon=0.05, num_iters=50).item())
    raise ValueError("Unknown validation metric")


def _validation_w2(
    model: torch.nn.Module,
    representation: np.ndarray,
    meta: pd.DataFrame,
    *,
    source_time: float,
    target_times: list[float],
    max_time: float,
    solver_steps: int,
    batch_size: int,
    max_cells: int,
    device: torch.device,
    seed: int,
    metric_mean: np.ndarray,
    metric_std: np.ndarray,
    validation_space: str = "standardized",
    validation_metric: str = "sinkhorn_proxy",
    cohort_record: dict | None = None,
) -> float:
    rng = np.random.default_rng(seed)
    source_ids = _time_ids(meta, source_time, "val")
    if len(source_ids) == 0:
        return float("nan")
    if len(source_ids) > max_cells:
        source_ids = np.sort(rng.choice(source_ids, size=max_cells, replace=False))
    source = representation[source_ids]
    if cohort_record is not None:
        cohort_record.update({"seed": int(seed), "source_time": float(source_time),
            "source_row_ids": source_ids.tolist(), "targets": []})
    values = []
    for target_time in target_times:
        target_ids = _time_ids(meta, target_time, "val")
        if len(target_ids) == 0:
            continue
        if len(target_ids) > max_cells:
            target_ids = np.sort(
                rng.choice(target_ids, size=max_cells, replace=False)
            )
        prediction = _predict(
            model,
            source,
            target_time=target_time - source_time,
            max_time=max_time,
            solver_steps=solver_steps,
            batch_size=batch_size,
            device=device,
        )
        target = representation[target_ids]
        if validation_space == "standardized":
            prediction = (prediction - metric_mean) / metric_std
            target = (target - metric_mean) / metric_std
        elif validation_space != "raw":
            raise ValueError("Unknown validation coordinate space")
        with torch.no_grad():
            value = _validation_cost(prediction, target, validation_metric)
            values.append(value)
        if cohort_record is not None:
            cohort_record["targets"].append({"target_time": float(target_time),
                "target_row_ids": target_ids.tolist(), "value": value})
    return float(np.mean(values)) if values else float("nan")


def run(args: argparse.Namespace) -> dict:
    selection_path = getattr(args, 'test_source_selection', None)
    reporting_statistics = getattr(args, 'reporting_metric_statistics', None)
    validation_metric = getattr(args, "validation_metric", "sinkhorn_proxy")
    save_candidates = bool(getattr(args, "save_validation_checkpoints", False))
    if validation_metric not in {"sinkhorn_proxy", "exact_ot_squared"}:
        raise ValueError("Unknown validation metric")
    candidate_dir = args.output_dir / "validation_checkpoints"
    if save_candidates and candidate_dir.exists():
        raise FileExistsError("Validation checkpoint directory must be new")
    validation_protocol = {
        "quantity": "exact_squared_transport_cost" if validation_metric == "exact_ot_squared" else "fixed_iteration_transport_proxy",
        "metric": validation_metric,
        "function": "exact_w_pq(p=2)**2" if validation_metric == "exact_ot_squared" else "sinkhorn_w2",
        "coordinates": getattr(args, "validation_space", "standardized"),
        "fixed_seed": getattr(args, "validation_seed", None),
        "legacy_metric_field": "val_w2_mean",
        "cohort": "Original source/target validation cohorts; seed+step unless validation_seed is explicit",
        "statistics": "Per-view train-only mean/std when standardized",
        "save_validation_checkpoints": save_candidates,
    }
    if validation_metric == "exact_ot_squared":
        validation_protocol.update({"solver": "POT emd2", "dtype": "float64", "num_iter_max": 10000000,
            "support": "Complete rectangular supports after the existing validation cohort selection; no additional sampling"})
    else:
        validation_protocol.update({"epsilon": 0.05, "iterations": 50,
            "interpretation": "Fixed-iteration proxy; feasible transport marginals are not established"})
    run_provenance = capture_exported_inputs(
        representations=args.representations, metadata=args.metadata,
        operation="training", objective="OT conditional flow matching; pairing and solver in resolved config",
        resolved_config={"args": vars(args), "applied_split_policy": "exported_train_holdout"}, source_file=__file__,
        extra_inputs={key: value for key, value in {
            'test_source_selection': selection_path,
            'reporting_metric_statistics': reporting_statistics}.items() if value is not None})
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    representations = np.load(args.representations)
    if args.space not in representations:
        raise KeyError(
            f"{args.space!r} not found in {args.representations}; "
            f"available={representations.files}"
        )
    z = representations[args.space].astype(np.float32)
    meta = pd.read_csv(args.metadata, sep="\t")
    if len(z) != len(meta):
        raise ValueError(f"representation/meta length mismatch: {len(z)} vs {len(meta)}")
    times = sorted(float(value) for value in meta["time"].unique())
    source_time = times[0]
    target_times = times[1:]
    max_delta = float(times[-1] - source_time)
    train_pools = {
        timepoint: _time_ids(meta, timepoint, "train")
        for timepoint in times
    }
    train_ids = np.where(meta["split"].astype(str).eq("train").to_numpy())[0]
    metric_mean = z[train_ids].mean(axis=0, keepdims=True).astype(np.float32)
    metric_std = np.maximum(
        z[train_ids].std(axis=0, keepdims=True),
        1e-6,
    ).astype(np.float32)
    if any(len(ids) == 0 for ids in train_pools.values()):
        raise ValueError("Every timepoint must have train cells")
    time_pairing = getattr(args, "time_pairing", "all-forward")
    if time_pairing == "adjacent":
        pairs = list(zip(times[:-1], times[1:]))
    elif time_pairing == "all-forward":
        pairs = [
            (source, target)
            for source_index, source in enumerate(times)
            for target in times[source_index + 1 :]
        ]
    else:
        raise ValueError(f"Unknown time pairing: {time_pairing}")
    if not pairs:
        raise ValueError("OT-CFM requires at least two timepoints")

    test_source_ids = _time_ids(meta, source_time, "test")
    prediction_identity = None
    if selection_path is not None:
        with np.load(selection_path, allow_pickle=False) as selected:
            ids = selected['view_row_ids']
            if (ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer) or not len(ids)
                    or np.any(ids[1:] <= ids[:-1]) or not np.isin(ids, test_source_ids).all()
                    or 'parent_row_id' not in meta
                    or not np.array_equal(meta.iloc[ids]['parent_row_id'].to_numpy(), selected['parent_row_ids'])
                    or not np.array_equal(meta.iloc[ids]['cell_id'].to_numpy(), selected['cell_ids'])):
                raise ValueError('Test source selection does not match the exported source identities')
            test_source_ids = ids.astype(np.int64, copy=True)
            prediction_identity = {key: selected[key].copy() for key in ('view_row_ids', 'parent_row_ids', 'cell_ids')}
    report_mean, report_std = metric_mean, metric_std
    if reporting_statistics is not None:
        with np.load(reporting_statistics, allow_pickle=False) as statistics:
            report_mean, report_std = statistics['mean'], statistics['std']
        if (report_mean.shape not in {(z.shape[1],), (1, z.shape[1])}
                or report_std.shape != report_mean.shape
                or report_mean.dtype != z.dtype or report_std.dtype != z.dtype
                or not np.isfinite(report_mean).all() or not np.isfinite(report_std).all()
                or np.any(report_std <= 0)):
            raise ValueError('Invalid common reporting statistics')

    model = MLP(dim=z.shape[1], time_varying=True, w=args.width).to(device)
    matcher = ExactOptimalTransportConditionalFlowMatcher(sigma=args.sigma)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    rng = np.random.default_rng(args.seed)
    history = []
    best_val = float("inf")
    best_state = None
    best_step = None
    candidates = []
    stale = 0
    started = time.time()
    for step in range(1, int(args.max_steps) + 1):
        source_t, target_t = pairs[int(rng.integers(len(pairs)))]
        source_ids = rng.choice(
            train_pools[source_t],
            size=args.batch_size,
            replace=args.batch_size > len(train_pools[source_t]),
        )
        target_ids = rng.choice(
            train_pools[target_t],
            size=args.batch_size,
            replace=args.batch_size > len(train_pools[target_t]),
        )
        source = torch.from_numpy(z[source_ids]).to(device)
        target = torch.from_numpy(z[target_ids]).to(device)
        local_t, xt, displacement = matcher.sample_location_and_conditional_flow(
            source,
            target,
        )
        source_norm = float(source_t - source_time) / max_delta
        target_norm = float(target_t - source_time) / max_delta
        interval = target_norm - source_norm
        absolute_t = source_norm + interval * local_t
        velocity_target = displacement / interval
        prediction = model(torch.cat([xt, absolute_t[:, None]], dim=1))
        loss = F.mse_loss(prediction, velocity_target)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            record = {
                "step": int(step),
                "train_loss": float(loss.item()),
                "source_time": float(source_t),
                "target_time": float(target_t),
            }
            if step % args.eval_every == 0 or step == args.max_steps:
                cohort_record = {} if save_candidates else None
                val_w2 = _validation_w2(
                    model,
                    z,
                    meta,
                    source_time=source_time,
                    target_times=target_times,
                    max_time=max_delta,
                    solver_steps=args.solver_steps,
                    batch_size=args.eval_batch_size,
                    max_cells=args.validation_cells,
                    device=device,
                    seed=args.seed + step if getattr(args, "validation_seed", None) is None else args.validation_seed,
                    metric_mean=metric_mean,
                    metric_std=metric_std,
                    validation_space=getattr(args, "validation_space", "standardized"),
                    validation_metric=validation_metric,
                    cohort_record=cohort_record,
                )
                record["val_w2_mean"] = val_w2
                if save_candidates:
                    candidate_path = candidate_dir / f"step_{step:08d}.pt"
                    save_checkpoint_payload(candidate_path, {
                        "model_state_dict": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
                        "dim": int(z.shape[1]), "width": int(args.width), "space": args.space,
                        "source_time": float(source_time), "max_delta": max_delta,
                        "training_step": int(step), "validation_value": val_w2,
                        "validation_protocol": validation_protocol, "validation_cohort": cohort_record,
                    }, provenance=run_provenance)
                    candidates.append({"training_step": int(step), "value": val_w2,
                        "checkpoint": str(candidate_path.relative_to(args.output_dir))})
                if np.isfinite(val_w2) and val_w2 < best_val:
                    best_val = val_w2
                    best_step = int(step)
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
            history.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
        if args.early_stopping_patience > 0 and stale >= args.early_stopping_patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    source = z[test_source_ids]
    rows = []
    predictions = {}
    for target_time in target_times:
        target_ids = _time_ids(meta, target_time, "test")
        prediction = _predict(
            model,
            source,
            target_time=target_time - source_time,
            max_time=max_delta,
            solver_steps=args.solver_steps,
            batch_size=args.eval_batch_size,
            device=device,
        )
        prediction_for_metrics = (prediction - report_mean) / report_std
        target_for_metrics = (z[target_ids] - report_mean) / report_std
        metrics = compute_dual_protocol_metrics(
            torch.from_numpy(prediction_for_metrics),
            torch.from_numpy(target_for_metrics),
            seed=args.seed + int(target_time * 1000),
        )
        rows.append(
            {
                "method": "OT-CFM",
                "seed": int(args.seed),
                "source_time": float(source_time),
                "target_time": float(target_time),
                "n_source": int(len(source)),
                "n_target": int(len(target_ids)),
                **metrics,
            }
        )
        predictions[str(target_time)] = prediction

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint_payload(args.output_dir / "model.pt",
        {
            "model_state_dict": model.state_dict(),
            "dim": int(z.shape[1]),
            "width": int(args.width),
            "space": args.space,
            "source_time": float(source_time),
            "max_delta": max_delta,
            "training_step": best_step if best_step is not None else int(history[-1]["step"]),
            "training_steps_completed": int(history[-1]["step"]),
            "validation_protocol": validation_protocol,
        },
        provenance=run_provenance,
    )
    pd.DataFrame(history).to_csv(
        args.output_dir / "history.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame(rows).to_csv(
        args.output_dir / "metrics.tsv",
        sep="\t",
        index=False,
    )
    np.savez_compressed(args.output_dir / "predictions.npz", **predictions)
    if prediction_identity is not None:
        np.savez_compressed(args.output_dir / 'prediction_sources.npz', **prediction_identity)
    payload = {
        "n_params": sum(p.numel() for p in model.parameters()),
        # The representation these numbers belong to; a method tabulated against
        # them must have been trained on the same one.
        "representation_dir": str(args.representations.parent),
        "encoder_provenance": read_encoder_provenance(args.representations.parent)["encoder"],
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "official_repo_commit": "7c653857de4c25b979a740ef8b6a5d5ddb09b6c1",
        "time_pairing": time_pairing,
        "training_time_pairs": pairs,
        "steps_completed": int(history[-1]["step"]),
        "best_val_w2": best_val,
        "best_validation_step": best_step,
        "validation_protocol": validation_protocol,
        "validation_candidates": candidates,
        "elapsed_s": float(time.time() - started),
        "rows": rows,
    }
    if selection_path is not None or reporting_statistics is not None:
        payload['reporting_protocol'] = {
            'test_source_selection': str(selection_path) if selection_path is not None else None,
            'n_test_sources': len(test_source_ids),
            'statistics': str(reporting_statistics) if reporting_statistics is not None else 'view train-only',
            'validation_statistics_unchanged': 'Per-view train-only statistics remain used for standardized validation',
            'scope': 'These two reporting options affect final prediction cohort and coordinates only; validation_metric independently selects the model-selection objective',
            'auxiliary_sinkhorn': 'ours_sinkhorn_w2_full is the original fixed100-iteration proxy, not verified feasible transport; exact W2 fields use the separate POT solver'}
    write_results(args.output_dir / "summary.json", payload, run_provenance)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representations", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--space", default="scvi128")
    parser.add_argument("--max-steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--validation-cells", type=int, default=512)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--solver-steps", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time-pairing", choices=["all-forward", "adjacent"], default="all-forward",
                        help="training intervals: adjacent uses consecutive snapshots, all-forward every forward pair")
    parser.add_argument("--validation-seed", type=int, default=None,
                        help="fixed validation cohort; omitted, each evaluation draws its cohort with seed + step")
    parser.add_argument("--validation-space", choices=["raw", "standardized"], default="standardized",
                        help="coordinate space for validation model selection; training inputs stay raw")
    parser.add_argument("--validation-metric", choices=["sinkhorn_proxy", "exact_ot_squared"], default="sinkhorn_proxy",
                        help="Sinkhorn proxy (50 fixed iterations) or exact squared OT on the complete validation cohorts")
    parser.add_argument("--save-validation-checkpoints", action="store_true",
                        help="save every validation candidate with its exact training step and source/target row identities")
    parser.add_argument("--device", default="cuda")
    parser.add_argument('--test-source-selection', type=Path, default=None,
                        help='Explicit exported test-source row and cell identities; omitted uses all test sources')
    parser.add_argument('--reporting-metric-statistics', type=Path, default=None,
                        help='Common mean/std for final metrics only; omitted preserves per-view reporting')
    run(parser.parse_args())


if __name__ == "__main__":
    main()
