#!/usr/bin/env python3
"""Our reimplementation of WFR-MFM (Wasserstein-Fisher-Rao mean flow matching) on one study's representation.

The unbalanced optimal-transport semi-couplings (WFR OET) and the traveling Dirac paths come unmodified from the
predecessor method WFR-FM (``utils.py`` of its checkout at ``paths.third_party('WFR-FM')``, pinned to UPSTREAM_COMMIT;
the run stops if the checkout is at another commit). The mean-field targets follow arXiv:2601.20606, equation 15 and
Algorithm 2. This is not the authors' WFR-MFM code and does not reproduce their reported table.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from experiments.common import paths

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = paths.third_party("WFR-FM")
UPSTREAM_COMMIT = "11c7ae99746ab023f4065f4bfea74484ce651d87"
sys.path.insert(0, str(UPSTREAM / "src"))
from utils import compute_uot_plans, compute_xt_ut_gt  # noqa: E402

from cellworldmodel.benchmark.common_metrics import sinkhorn_w2  # noqa: E402
from cellworldmodel.benchmark.paper_bench_adapter import read_encoder_provenance  # noqa: E402
from cellworldmodel.provenance.writer import capture_exported_inputs, write_results  # noqa: E402
from cellworldmodel.training.checkpointing import save_checkpoint_payload  # noqa: E402

LABEL = "our reimplementation of WFR-MFM"


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


class MeanFields(nn.Module):
    def __init__(self, dim, width=256, depth=5):
        super().__init__()

        def mlp(output):
            layers = [nn.Linear(dim + 2, width), nn.LeakyReLU()]
            for _ in range(depth - 1):
                layers.extend([nn.Linear(width, width), nn.LeakyReLU()])
            layers.append(nn.Linear(width, output))
            return nn.Sequential(*layers)

        self.velocity = mlp(dim)
        self.growth = mlp(1)

    def forward(self, x, t, terminal):
        inputs = torch.cat([x, t, terminal], dim=-1)
        return torch.cat([self.velocity(inputs), self.growth(inputs)], dim=-1)


def mean_flow_loss(model, x, t, terminal, velocity, growth, mass, growth_weight):
    # Total derivative along the conditional instantaneous velocity; T is fixed.
    prediction, derivative = torch.func.jvp(
        model, (x, t, terminal), (velocity, torch.ones_like(t), torch.zeros_like(terminal))
    )
    target = (torch.cat([velocity, growth], dim=-1) + (terminal - t) * derivative).detach()
    error = (prediction - target).square()
    velocity_loss = (error[:, :-1].sum(dim=-1, keepdim=True) * mass).mean()
    growth_loss = (error[:, -1:] * mass).mean()
    return velocity_loss + growth_weight * growth_loss, velocity_loss, growth_loss


def time_ids(meta, timepoint, split):
    return np.flatnonzero(np.isclose(meta["time"].to_numpy(dtype=float), timepoint)
                          & meta["split"].eq(split).to_numpy()).astype(np.int64)


def validation_cohort(meta, times, cells=512, seed=20260906):
    rng = np.random.default_rng(seed)
    cohort = {}
    for t in times:
        ids = time_ids(meta, t, "val")
        if not len(ids):
            raise ValueError(f"Empty validation pool at {t}")
        if len(ids) > cells:
            ids = np.sort(rng.choice(ids, cells, replace=False))
        cohort[t] = ids
    return cohort


def prepare_plans(z, meta, times, args, rng, device):
    pools = {t: time_ids(meta, t, "train") for t in times}
    for t, ids in pools.items():
        if not len(ids):
            raise ValueError(f"Empty training pool at {t}")
        if args.max_train_cells and len(ids) > args.max_train_cells:
            pools[t] = np.sort(rng.choice(ids, args.max_train_cells, replace=False))
    pairs, plan_records = [], []
    for a, start in enumerate(times[:-1]):
        for end in times[a + 1:]:
            ids0, ids1 = pools[start], pools[end]
            groups = int(np.ceil(max(len(ids0), len(ids1)) / args.ot_batch_size))
            splits0 = np.array_split(rng.permutation(ids0), groups)
            splits1 = np.array_split(rng.permutation(ids1), groups)
            blocks = []
            for block_id, (s0, s1) in enumerate(zip(splits0, splits1)):
                if min(len(s0), len(s1)) == 0:
                    raise ValueError("An OET block is empty; increase ot-batch-size")
                x0, x1 = z[s0], z[s1]
                # Bound the predecessor's dense cost allocation to one block.
                # Its one-block mini-batch path retains the same POT OET solver.
                g0, g1, _ = compute_uot_plans(
                    [x0, x1], [start, end], delta=args.delta, use_mini_batch_uot=True,
                    chunk_size=max(len(x0), len(x1)) + 1,
                )
                p0, p1 = g0[0].astype(np.float32), g1[0].astype(np.float32)
                if not (np.isfinite(p0).all() and np.isfinite(p1).all() and p0.sum() > 0):
                    raise FloatingPointError("Invalid OET semi-coupling")
                blocks.append({
                    "source": torch.from_numpy(x0).to(device),
                    "target": torch.from_numpy(x1).to(device),
                    "gamma0": torch.from_numpy(p0).to(device),
                    "gamma1": torch.from_numpy(p1).to(device),
                    "rows": torch.from_numpy(p0.sum(axis=1)).to(device),
                })
                plan_records.append({"start": start, "end": end, "block": block_id,
                    "source_ids": s0.tolist(), "target_ids": s1.tolist(),
                    "gamma0_sha256": hashlib.sha256(p0.tobytes()).hexdigest(),
                    "gamma1_sha256": hashlib.sha256(p1.tobytes()).hexdigest(),
                    "source_mass": float(p0.sum()), "target_mass": float(p1.sum())})
            weights = np.array([len(b["source"]) for b in blocks], dtype=float)
            pairs.append((start, end, blocks, weights / weights.sum()))
            print(json.dumps({"phase": "oet_ready", "start": start, "end": end,
                              "blocks": groups}), flush=True)
    return pairs, plan_records


def sample_path(pair, times, args, rng):
    start, end, blocks, probabilities = pair
    block = blocks[int(rng.choice(len(blocks), p=probabilities))]
    source_idx = torch.multinomial(block["rows"], args.batch_size, replacement=True)
    target_idx = torch.multinomial(block["gamma0"][source_idx], 1).squeeze(1)
    x0, x1 = block["source"][source_idx], block["target"][target_idx]
    mass0 = block["gamma0"][source_idx, target_idx, None]
    mass1 = block["gamma1"][source_idx, target_idx, None]
    raw = torch.rand(len(x0), 2, device=x0.device)
    low, high = raw.min(dim=1, keepdim=True).values, raw.max(dim=1, keepdim=True).values
    different = torch.rand(len(x0), 1, device=x0.device) < args.p_diff
    local_t = torch.where(different, low, raw[:, :1])
    local_T = torch.where(different, high, local_t)
    span = times[-1] - times[0]
    interval = (end - start) / span
    xt, growth, velocity, relative_mass, keep = compute_xt_ut_gt(
        local_t, interval, x0, x1, mass0, mass1, args.delta
    )
    if not len(xt):
        raise FloatingPointError("All sampled paths exceeded the WFR traveling cutoff")
    t = (start - times[0]) / span + interval * local_t[keep]
    terminal = (start - times[0]) / span + interval * local_T[keep]
    xt = xt + args.sigma * torch.randn_like(xt)
    values = (xt, t, terminal, velocity, growth, relative_mass)
    if not all(torch.isfinite(v).all() for v in values):
        raise FloatingPointError("Nonfinite traveling Gaussian target")
    return values, int((~keep).sum())


@torch.no_grad()
def predict(model, source, terminal, device, batch_size=512):
    model.eval()
    predictions, log_weights = [], []
    for offset in range(0, len(source), batch_size):
        x = torch.from_numpy(source[offset:offset + batch_size]).to(device)
        t = torch.zeros(len(x), 1, device=device)
        T = torch.full_like(t, terminal)
        output = model(x, t, T)
        predictions.append((x + terminal * output[:, :-1]).cpu().numpy())
        log_weights.append((terminal * output[:, -1]).cpu().numpy())
    return np.concatenate(predictions).astype(np.float32), np.concatenate(log_weights).astype(np.float32)


def validation(model, z, times, cohort, device):
    source = z[cohort[times[0]]]
    values = []
    for t in times[1:]:
        prediction, _ = predict(model, source, (t - times[0]) / (times[-1] - times[0]), device)
        if not np.isfinite(prediction).all():
            raise FloatingPointError("Nonfinite validation prediction")
        # The same coordinates, supports and CPU arithmetic as the validation of the other snapshot baselines.
        with torch.no_grad():
            values.append(float(sinkhorn_w2(torch.from_numpy(prediction),
                torch.from_numpy(z[cohort[t]]), epsilon=0.05, num_iters=50).item()))
    return float(np.mean(values)), values


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    if git_head(UPSTREAM) != UPSTREAM_COMMIT:
        raise ValueError("Unexpected WFR-FM predecessor commit")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU requested but unavailable")
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if min(args.width, args.depth, args.max_steps, args.batch_size, args.ot_batch_size,
           args.eval_every, args.validation_cells) < 1 or not 0 <= args.p_diff <= 1:
        raise ValueError("Invalid training configuration")
    provenance = capture_exported_inputs(representations=args.representations,
        metadata=args.metadata, operation="training", objective=LABEL,
        resolved_config={"args": vars(args), "applied_split_policy": "exported_train_holdout"},
        source_file=__file__, extra_inputs={"upstream_utils": UPSTREAM / "src/utils.py",
                                         "upstream_models": UPSTREAM / "src/models.py"})
    with np.load(args.representations, allow_pickle=False) as archive:
        z = archive["scvi128"].astype(np.float32)
    meta = pd.read_csv(args.metadata, sep="\t")
    if z.ndim != 2 or z.shape[1] != 128 or len(z) != len(meta) or not np.isfinite(z).all():
        raise ValueError("Expected finite corrected 128-d representations and aligned metadata")
    times = sorted(float(t) for t in meta["time"].unique())
    cohort = validation_cohort(meta, times, args.validation_cells, args.validation_seed)
    args.output_dir.mkdir(parents=True)
    resolved = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    protocol = {"label": LABEL, "upstream_commit": UPSTREAM_COMMIT,
        "outer_commit": git_head(ROOT), "core_commit": git_head(ROOT / "src/cellworldmodel"),
        "script_sha256": file_sha(__file__), "args": resolved,
        "training_pairs": "all forward observed-time pairs, matching accepted OT-CFM adaptation",
        "oet": "unmodified predecessor POT mm_unbalanced, reg_m=[1,1], bounded random blocks",
        "loss": "E[relative_mass * (sum_d velocity_error^2 + lambda * growth_error^2)]",
        "relative_mass": "upstream traveling mass divided by raw semi-coupling gamma0 exactly once",
        "inference": "one model call per source per target; equal-weight coordinate cloud; growth saved separately",
        "validation": {"seed": args.validation_seed, "cells_cap": args.validation_cells,
            "coordinates": "raw", "metric": "original sinkhorn_w2(epsilon=0.05,num_iters=50)",
            "cohort": {str(t): ids.tolist() for t, ids in cohort.items()}},
        "runtime": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__,
                    "numpy": np.__version__, "device": str(device),
                    "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID")}}
    (args.output_dir / "run.json").write_text(json.dumps(protocol, indent=2) + "\n")
    (args.output_dir / "command.json").write_text(json.dumps([sys.executable, *sys.argv], indent=2) + "\n")
    started = time.monotonic()
    rng = np.random.default_rng(args.seed)
    pairs, plan_records = prepare_plans(z, meta, times, args, rng, device)
    (args.output_dir / "coupling_inputs.json").write_text(json.dumps(plan_records) + "\n")
    model = MeanFields(z.shape[1], args.width, args.depth).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    best, best_step, best_state, stale = float("inf"), None, None, 0
    dropped = 0
    history = []
    with (args.output_dir / "history.jsonl").open("x") as stream:
        for step in range(1, args.max_steps + 1):
            model.train()
            values, excluded = sample_path(pairs[int(rng.integers(len(pairs)))], times, args, rng)
            dropped += excluded
            optimizer.zero_grad(set_to_none=True)
            loss, vloss, gloss = mean_flow_loss(model, *values, args.growth_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at update {step}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step == 1 or step % 100 == 0 or step % args.eval_every == 0 or step == args.max_steps:
                row = {"step": step, "loss": float(loss.detach()), "velocity_loss": float(vloss.detach()),
                       "growth_loss": float(gloss.detach()), "gradient_norm": float(norm),
                       "elapsed_s": time.monotonic() - started}
                if step % args.eval_every == 0 or step == args.max_steps:
                    score, targets = validation(model, z, times, cohort, device)
                    if not np.isfinite(score):
                        raise FloatingPointError(f"Nonfinite validation at update {step}")
                    row.update(val_w2_mean=score, val_by_target=targets)
                    if score < best:
                        best, best_step, stale = score, step, 0
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    else:
                        stale += 1
                history.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(json.dumps(row, allow_nan=False), flush=True)
            if args.early_stopping_patience and stale >= args.early_stopping_patience:
                break
    if best_state is None:
        raise RuntimeError("No finite validation-selected model")
    model.load_state_dict(best_state)
    source_ids = time_ids(meta, times[0], "test")
    predictions, masses = {}, {}
    for t in times[1:]:
        coordinates, log_weights = predict(model, z[source_ids],
            (t - times[0]) / (times[-1] - times[0]), device)
        if not np.isfinite(coordinates).all() or not np.isfinite(log_weights).all():
            raise FloatingPointError("Nonfinite final prediction")
        predictions[str(t)] = coordinates
        masses[str(t)] = log_weights
    np.savez_compressed(args.output_dir / "predictions.npz", **predictions)
    np.savez_compressed(args.output_dir / "log_weights.npz", **masses)
    np.savez_compressed(args.output_dir / "prediction_sources.npz", view_row_ids=source_ids,
                        cell_ids=meta.iloc[source_ids]["cell_id"].to_numpy(dtype=str))
    save_checkpoint_payload(args.output_dir / "model.pt", {
        "model_state_dict": best_state, "dim": z.shape[1], "width": args.width,
        "depth": args.depth, "training_step": best_step, "label": LABEL,
    }, provenance=provenance)
    payload = {**protocol, "representation_dir": str(args.representations.parent),
        "encoder_provenance": read_encoder_provenance(args.representations.parent)["encoder"],
        "steps_completed": step, "best_validation_step": best_step, "best_val_w2": best,
        "n_params": sum(p.numel() for p in model.parameters()), "dropped_paths": dropped,
        "elapsed_s": time.monotonic() - started, "prediction_shape": list(coordinates.shape),
        "predictions_sha256": file_sha(args.output_dir / "predictions.npz"),
        "log_weights_sha256": file_sha(args.output_dir / "log_weights.npz")}
    write_results(args.output_dir / "summary.json", payload, provenance)
    print(json.dumps({"completed": LABEL, "best_step": best_step, "elapsed_s": payload["elapsed_s"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representations", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--ot-batch-size", type=int, default=1024)
    parser.add_argument("--max-train-cells", type=int, default=0, help="Engineering dry runs only; 0 uses all train cells")
    parser.add_argument("--delta", type=float, default=15.0)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--p-diff", type=float, default=0.6)
    parser.add_argument("--growth-weight", type=float, default=50.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--validation-cells", type=int, default=512)
    parser.add_argument("--validation-seed", type=int, default=20260906)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
