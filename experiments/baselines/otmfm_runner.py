#!/usr/bin/env python
"""Train OT-MFM (metric flow matching with OT couplings, Kapusniak et al. 2024) on one study's representation.

Two phases on mini-batch exact-OT couplings between consecutive snapshots of the train split: a geodesic-path network
under the LAND metric, then a velocity network on the interpolants of the frozen path network. The velocity network is
selected on the validation split, and the test-split source cells are integrated with RK4 to every later snapshot; the
predictions are written to ``predictions.npz`` (one array per target time).

Third-party code: ``mfm`` from the checkout of metric-flow-matching at ``paths.third_party('metric-flow-matching')`` and
``torchcfm`` from the checkout of conditional-flow-matching at ``paths.third_party('OTCFM')``.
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
sys.path.insert(0, str(paths.third_party("metric-flow-matching")))

from torchcfm.optimal_transport import OTPlanSampler  # noqa: E402

from mfm.flow_matchers.models.mfm import MetricFlowMatcher  # noqa: E402
from mfm.geo_metrics.land import land_metric_tensor  # noqa: E402
from mfm.networks.flow_networks.mlp import VelocityNet  # noqa: E402
from mfm.networks.geopath_networks.mlp import GeoPathMLP  # noqa: E402

from cellworldmodel.benchmark.paper_bench_adapter import (  # noqa: E402
    read_encoder_provenance,
)
from cellworldmodel.benchmark.common_metrics import (  # noqa: E402
    compute_dual_protocol_metrics,
    sinkhorn_w2,
)


def _time_ids(meta: pd.DataFrame, timepoint: float, split: str) -> np.ndarray:
    mask = (
        np.isclose(meta["time"].astype(float).to_numpy(), float(timepoint))
        & meta["split"].astype(str).eq(split).to_numpy()
    )
    return np.where(mask)[0].astype(np.int64)


def _integrate(
    model: torch.nn.Module,
    source: torch.Tensor,
    *,
    end_time: float,
    steps: int,
) -> torch.Tensor:
    if end_time <= 0:
        return source
    current = source
    dt = float(end_time) / int(steps)
    for step in range(int(steps)):
        t0 = step * dt

        def velocity(t: float, state: torch.Tensor) -> torch.Tensor:
            times = torch.full(
                (state.shape[0], 1),
                t,
                device=state.device,
                dtype=state.dtype,
            )
            return model(times, state)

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
    target_norm: float,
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
                predict_tensor(model, batch, target_norm=target_norm, solver_steps=solver_steps)
                .cpu()
                .numpy()
                .astype(np.float32)
            )
    return np.concatenate(outputs, axis=0)


@torch.no_grad()
def predict_tensor(model, source: torch.Tensor, *, target_norm: float,
                   solver_steps: int) -> torch.Tensor:
    """RK4 integration of the velocity network to the normalized target time; the path network is not used."""
    return _integrate(model, source, end_time=target_norm,
                      steps=max(1, int(round(solver_steps * target_norm))))


def _sample_pair(
    *,
    z: np.ndarray,
    pools: dict[float, np.ndarray],
    pair: tuple[float, float],
    source_time: float,
    max_delta: float,
    batch_size: int,
    rng: np.random.Generator,
    device: torch.device,
    ot_sampler: OTPlanSampler,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    source_t, target_t = pair
    source_ids = rng.choice(
        pools[source_t],
        size=batch_size,
        replace=batch_size > len(pools[source_t]),
    )
    target_ids = rng.choice(
        pools[target_t],
        size=batch_size,
        replace=batch_size > len(pools[target_t]),
    )
    x0 = torch.from_numpy(z[source_ids]).to(device)
    x1 = torch.from_numpy(z[target_ids]).to(device)
    x0, x1 = ot_sampler.sample_plan(x0, x1, replace=True)
    t0 = float(source_t - source_time) / max_delta
    t1 = float(target_t - source_time) / max_delta
    return x0, x1, t0, t1


def _validation_w2(
    flow_net: torch.nn.Module,
    z: np.ndarray,
    meta: pd.DataFrame,
    *,
    times: list[float],
    max_delta: float,
    solver_steps: int,
    eval_batch_size: int,
    validation_cells: int,
    device: torch.device,
    seed: int,
    metric_mean: np.ndarray,
    metric_std: np.ndarray,
    validation_space: str = "standardized",
) -> float:
    rng = np.random.default_rng(seed)
    source_ids = _time_ids(meta, times[0], "val")
    if len(source_ids) > validation_cells:
        source_ids = np.sort(
            rng.choice(source_ids, size=validation_cells, replace=False)
        )
    source = z[source_ids]
    values = []
    for target_time in times[1:]:
        target_ids = _time_ids(meta, target_time, "val")
        if len(target_ids) > validation_cells:
            target_ids = np.sort(
                rng.choice(target_ids, size=validation_cells, replace=False)
            )
        prediction = _predict(
            flow_net,
            source,
            target_norm=float(target_time - times[0]) / max_delta,
            solver_steps=solver_steps,
            batch_size=eval_batch_size,
            device=device,
        )
        target = z[target_ids]
        if validation_space == "standardized":
            prediction = (prediction - metric_mean) / metric_std
            target = (target - metric_mean) / metric_std
        elif validation_space != "raw":
            raise ValueError("Unknown validation coordinate space")
        with torch.no_grad():
            values.append(
                float(
                    sinkhorn_w2(
                        torch.from_numpy(prediction),
                        torch.from_numpy(target),
                        epsilon=0.05,
                        num_iters=50,
                    ).item()
                )
            )
    return float(np.mean(values))


def run(args: argparse.Namespace) -> dict:
    run_provenance = capture_exported_inputs(
        representations=args.representations, metadata=args.metadata,
        operation="training", objective="OT metric flow matching; metric and solver in resolved config",
        resolved_config={"args": vars(args), "applied_split_policy": "exported_train_holdout"}, source_file=__file__)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    representations = np.load(args.representations)
    z = representations[args.space].astype(np.float32)
    meta = pd.read_csv(args.metadata, sep="\t")
    if len(z) != len(meta):
        raise ValueError(f"representation/meta length mismatch: {len(z)} vs {len(meta)}")
    times = sorted(float(value) for value in meta["time"].unique())
    max_delta = float(times[-1] - times[0])
    pairs = list(zip(times[:-1], times[1:]))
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
    rng = np.random.default_rng(args.seed)
    ot_sampler = OTPlanSampler(method="exact")

    geopath_net = GeoPathMLP(
        input_dim=z.shape[1],
        hidden_dims=[args.geopath_width] * args.geopath_depth,
        time_geopath=False,
        activation="selu",
        batch_norm=False,
    ).to(device)
    matcher = MetricFlowMatcher(
        geopath_net=geopath_net,
        sigma=args.sigma,
        alpha=1.0,
    )
    geopath_optimizer = torch.optim.Adam(
        geopath_net.parameters(),
        lr=args.geopath_lr,
    )
    history = []
    reference_loss = None
    started = time.time()
    for step in range(1, int(args.geopath_steps) + 1):
        pair = pairs[int(rng.integers(len(pairs)))]
        x0, x1, t0, t1 = _sample_pair(
            z=z,
            pools=train_pools,
            pair=pair,
            source_time=times[0],
            max_delta=max_delta,
            batch_size=args.batch_size,
            rng=rng,
            device=device,
            ot_sampler=ot_sampler,
        )
        _, xt, ut = matcher.sample_location_and_conditional_flow(
            x0,
            x1,
            t0,
            t1,
            training_geopath_net=True,
        )
        samples = torch.cat([x0, x1], dim=0)
        inverse_metric = (
            land_metric_tensor(xt, samples, args.gamma, args.rho)
            ** args.alpha_metric
        )
        loss = torch.mean(torch.sum(ut.square() * inverse_metric, dim=-1))
        if reference_loss is None:
            reference_loss = max(float(loss.detach().item()), 1e-8)
        normalized_loss = loss / reference_loss
        geopath_optimizer.zero_grad()
        normalized_loss.backward()
        torch.nn.utils.clip_grad_norm_(geopath_net.parameters(), args.grad_clip)
        geopath_optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.geopath_steps:
            record = {
                "phase": "geopath",
                "step": int(step),
                "loss": float(loss.item()),
                "normalized_loss": float(normalized_loss.item()),
                "source_time": float(pair[0]),
                "target_time": float(pair[1]),
            }
            history.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)

    for parameter in geopath_net.parameters():
        parameter.requires_grad_(False)
    geopath_net.eval()
    flow_net = VelocityNet(
        dim=z.shape[1],
        hidden_dims=[args.flow_width] * args.flow_depth,
        activation="selu",
        batch_norm=False,
    ).to(device)
    flow_optimizer = torch.optim.AdamW(
        flow_net.parameters(),
        lr=args.flow_lr,
        weight_decay=args.weight_decay,
    )
    best_val = float("inf")
    best_state = None
    stale = 0
    for step in range(1, int(args.flow_steps) + 1):
        pair = pairs[int(rng.integers(len(pairs)))]
        x0, x1, t0, t1 = _sample_pair(
            z=z,
            pools=train_pools,
            pair=pair,
            source_time=times[0],
            max_delta=max_delta,
            batch_size=args.batch_size,
            rng=rng,
            device=device,
            ot_sampler=ot_sampler,
        )
        t, xt, ut = matcher.sample_location_and_conditional_flow(x0, x1, t0, t1)
        prediction = flow_net(t[:, None], xt)
        loss = F.mse_loss(prediction, ut)
        flow_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow_net.parameters(), args.grad_clip)
        flow_optimizer.step()
        if step == 1 or step % args.log_every == 0 or step == args.flow_steps:
            record = {
                "phase": "flow",
                "step": int(step),
                "loss": float(loss.item()),
                "source_time": float(pair[0]),
                "target_time": float(pair[1]),
            }
            if step % args.eval_every == 0 or step == args.flow_steps:
                val_w2 = _validation_w2(
                    flow_net,
                    z,
                    meta,
                    times=times,
                    max_delta=max_delta,
                    solver_steps=args.solver_steps,
                    eval_batch_size=args.eval_batch_size,
                    validation_cells=args.validation_cells,
                    device=device,
                    seed=args.seed + step if getattr(args, "validation_seed", None) is None else args.validation_seed,
                    metric_mean=metric_mean,
                    metric_std=metric_std,
                    validation_space=getattr(args, "validation_space", "standardized"),
                )
                record["val_w2_mean"] = val_w2
                if val_w2 < best_val:
                    best_val = val_w2
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in flow_net.state_dict().items()
                    }
                    stale = 0
                else:
                    stale += 1
            history.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)
        if args.early_stopping_patience > 0 and stale >= args.early_stopping_patience:
            break

    if best_state is not None:
        flow_net.load_state_dict(best_state)
    source_ids = _time_ids(meta, times[0], "test")
    source = z[source_ids]
    rows = []
    predictions = {}
    for target_time in times[1:]:
        target_ids = _time_ids(meta, target_time, "test")
        prediction = _predict(
            flow_net,
            source,
            target_norm=float(target_time - times[0]) / max_delta,
            solver_steps=args.solver_steps,
            batch_size=args.eval_batch_size,
            device=device,
        )
        prediction_for_metrics = (prediction - metric_mean) / metric_std
        target_for_metrics = (z[target_ids] - metric_mean) / metric_std
        metrics = compute_dual_protocol_metrics(
            torch.from_numpy(prediction_for_metrics),
            torch.from_numpy(target_for_metrics),
            seed=args.seed + int(target_time * 1000),
        )
        rows.append(
            {
                "method": "OT-MFM",
                "seed": int(args.seed),
                "source_time": float(times[0]),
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
            "geopath_state_dict": geopath_net.state_dict(),
            "flow_state_dict": flow_net.state_dict(),
            "dim": int(z.shape[1]),
            "space": args.space,
            "times": times,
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
    payload = {
        "n_params": sum(p.numel() for network in (geopath_net, flow_net) for p in network.parameters()),
        # The representation these numbers belong to; a method tabulated against
        # them must have been trained on the same one.
        "representation_dir": str(args.representations.parent),
        "encoder_provenance": read_encoder_provenance(args.representations.parent)["encoder"],
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "official_repo_commit": "e44e03ec6207d2b111c1d51a03dcc53a98f87b95",
        "otcfm_dependency_commit": "7c653857de4c25b979a740ef8b6a5d5ddb09b6c1",
        "best_val_w2": best_val,
        "validation_protocol": {"quantity": "squared_transport_cost", "function": "sinkhorn_w2",
            "coordinates": getattr(args, "validation_space", "standardized"), "epsilon": 0.05, "iterations": 50,
            "fixed_seed": getattr(args, "validation_seed", None), "legacy_metric_field": "val_w2_mean"},
        "elapsed_s": float(time.time() - started),
        "rows": rows,
    }
    write_results(args.output_dir / "summary.json", payload, run_provenance)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--representations", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--space", default="scvi128")
    parser.add_argument("--geopath-steps", type=int, default=2_000)
    parser.add_argument("--flow-steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--validation-cells", type=int, default=512)
    parser.add_argument("--geopath-width", type=int, default=256)
    parser.add_argument("--geopath-depth", type=int, default=3)
    parser.add_argument("--flow-width", type=int, default=256)
    parser.add_argument("--flow-depth", type=int, default=3)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=0.2)
    parser.add_argument("--rho", type=float, default=0.001)
    parser.add_argument("--alpha-metric", type=float, default=1.0)
    parser.add_argument("--geopath-lr", type=float, default=1e-3)
    parser.add_argument("--flow-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--solver-steps", type=int, default=40)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-seed", type=int, default=None,
                        help="fixed validation cohort; omitted, each evaluation draws its cohort with seed + step")
    parser.add_argument("--validation-space", choices=["raw", "standardized"], default="standardized",
                        help="coordinate space for Sinkhorn squared-cost model selection; training inputs stay raw")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
