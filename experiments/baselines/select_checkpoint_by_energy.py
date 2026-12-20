#!/usr/bin/env python
"""The accepted PI-SDE / PRESCIENT checkpoint selection (select_sde_checkpoint.py) with its criterion replaceable, then
the accepted test export; the secondary energy-based selection of the SDE baselines.

Runs in the baseline's environment (sde_baseline_common's predict functions are the only inference code).  For each
candidate checkpoint, seeded exactly as the accepted script (torch / numpy / cuda seed = the validation seed), the predict
function draws the same 512 validation sources of the first time and the same validation targets of every other time;
the criterion is
  energy    the mean over target times of the unbiased energy distance between prediction and target in coordinates
            standardized by the representation's metric_standardization (the scorer's coordinates)
  sinkhorn  the accepted criterion (sinkhorn_w2, epsilon 0.05, 50 iterations, raw coordinates): a code check that must
            reproduce the accepted selection.json candidate values
The lowest criterion wins (the earliest step on an exact tie); the selected checkpoint's test export uses all test
sources with the test seed 0, as the accepted script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


# energy_distance_unbiased and its helper, copied verbatim from cellworldmodel.benchmark.common_metrics (the scorer's
# function), so that the selection does not depend on the version of the core package in the baseline's environment.
def _mean_pairwise_distance(X: np.ndarray, Y: np.ndarray, *, exclude_diagonal: bool, block: int) -> float:
    """Mean Euclidean distance over all (i, j) pairs, or over i != j when X is Y."""
    total = 0.0
    y_sq = np.einsum("ij,ij->i", Y, Y)
    for start in range(0, X.shape[0], block):
        xb = X[start:start + block]
        d2 = np.einsum("ij,ij->i", xb, xb)[:, None] + y_sq[None, :] - 2.0 * (xb @ Y.T)
        np.maximum(d2, 0.0, out=d2)
        if exclude_diagonal:
            rows = np.arange(xb.shape[0])
            d2[rows, start + rows] = 0.0
        total += float(np.sqrt(d2).sum())
    pairs = X.shape[0] * (Y.shape[0] - 1) if exclude_diagonal else X.shape[0] * Y.shape[0]
    return total / pairs


def energy_distance_unbiased(X, Y, block: int = 1024) -> float:
    """Unbiased (U-statistic) squared energy distance, float64 (see the core's docstring)."""
    x = (X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)).astype(np.float64)
    y = (Y.detach().cpu().numpy() if isinstance(Y, torch.Tensor) else np.asarray(Y)).astype(np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError(f"expected (n, d) and (m, d) arrays, got {x.shape} and {y.shape}")
    if x.shape[0] < 2 or y.shape[0] < 2:
        raise ValueError("energy distance needs at least two points on each side")
    cross = _mean_pairwise_distance(x, y, exclude_diagonal=False, block=block)
    within_x = _mean_pairwise_distance(x, x, exclude_diagonal=True, block=block)
    within_y = _mean_pairwise_distance(y, y, exclude_diagonal=True, block=block)
    return 2.0 * cross - within_x - within_y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--framework', choices=['pisde', 'prescient'], required=True)
    ap.add_argument('--runtime-root', type=Path, required=True, help='the runtime root of the run (unused)')
    for key in ('config', 'validation-data', 'test-data', 'representation-dir', 'output-dir'):
        ap.add_argument('--' + key, type=Path, required=True)
    ap.add_argument('--checkpoint-steps', nargs='+', type=int, required=True)
    ap.add_argument('--criterion', choices=['energy', 'sinkhorn'], default='energy')
    ap.add_argument('--validation-cells', type=int, default=512)
    ap.add_argument('--validation-seed', type=int, default=20260906)
    ap.add_argument('--test-seed', type=int, default=0)
    ap.add_argument('--batch-size', type=int, default=512)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    started = time.time()
    from experiments.baselines.sde_baseline_common import _predict_pisde, _predict_prescient
    from cellworldmodel.benchmark.common_metrics import sinkhorn_w2          # the accepted criterion
    predict = _predict_pisde if args.framework == 'pisde' else _predict_prescient
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with np.load(args.representation_dir / 'metric_standardization.npz') as stats:
        mean = torch.from_numpy(stats['mean'].astype(np.float32).reshape(1, -1))
        std = torch.from_numpy(stats['std'].astype(np.float32).reshape(1, -1))
    scores = []
    for step in args.checkpoint_steps:
        checkpoint = args.config.parent / f'train.epoch_{step:06d}.pt'
        torch.manual_seed(args.validation_seed)
        np.random.seed(args.validation_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.validation_seed)
        rows, _ = predict(args.config, args.validation_data, eval_n=args.validation_cells, ns=args.batch_size,
                          seed=args.validation_seed, device=device, checkpoint_path=checkpoint)
        targets = []
        for _, target_time, prediction, target in rows:
            if not torch.isfinite(prediction).all():
                raise ValueError(f'nonfinite validation prediction at step {step}')
            with torch.no_grad():
                if args.criterion == 'sinkhorn':
                    value = float(sinkhorn_w2(prediction, target, epsilon=0.05, num_iters=50).item())
                else:
                    value = float(energy_distance_unbiased((prediction - mean) / std, (target - mean) / std))
            targets.append({'time': float(target_time), 'value': value})
        score = float(np.mean([t['value'] for t in targets]))
        scores.append({'step': step, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
                       'criterion_mean': score, 'targets': targets})
        print(json.dumps({'step': step, 'criterion_mean': score}), flush=True)
    selected = min(scores, key=lambda r: r['criterion_mean'])
    torch.manual_seed(args.test_seed)
    np.random.seed(args.test_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.test_seed)
    n = len(torch.load(args.test_data, map_location='cpu', weights_only=False)['xp'][0])
    _, predictions = predict(args.config, args.test_data, eval_n=n, ns=args.batch_size, seed=args.test_seed,
                             device=device, checkpoint_path=Path(selected['checkpoint']))
    if any(len(v) != n or not np.isfinite(v).all() for v in predictions.values()):
        raise ValueError('test prediction rows or finiteness differ from the fixed source population')
    np.savez_compressed(args.output_dir / 'predictions.npz', **predictions)
    record = {'framework': args.framework, 'criterion': args.criterion, 'selection_rule': 'minimum criterion_mean; '
              'earliest step wins an exact tie', 'selected': {k: selected[k] for k in ('step', 'checkpoint', 'criterion_mean')},
              'candidates': scores, 'config': str(args.config), 'config_sha256': sha(args.config),
              'validation_data': str(args.validation_data), 'validation_sha256': sha(args.validation_data),
              'test_data': str(args.test_data), 'test_sha256': sha(args.test_data), 'n_test_sources': n,
              'validation_cells': args.validation_cells, 'validation_seed': args.validation_seed,
              'test_seed': args.test_seed, 'device': str(device),
              'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None, 'script_sha256': sha(__file__),
              'predictions_sha256': sha(args.output_dir / 'predictions.npz'), 'seconds': time.time() - started,
              'slurm_job': os.environ.get('SLURM_JOB_ID')}
    (args.output_dir / 'selection.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps({k: record[k] for k in ('framework', 'criterion', 'selected')}), flush=True)


if __name__ == '__main__':
    main()
