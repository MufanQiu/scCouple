#!/usr/bin/env python
"""Held-out-time export of one trained baseline run.

Runs in the baseline's own environment (cwd = the runtime root, its python and PYTHONPATH, as the training command ran)
and calls the runner's own prediction function on the run's selected state; nothing is trained or selected here.  The
rows are the source time's test cells of the held-out view, in view order; the output holds one key, str(t_heldout), in
raw (unstandardized) coordinates, like every predictions.npz the scorers read.

  otcfm      otcfm_runner._predict: RK4 from 0 to (t - t_source) / max_delta with round(solver_steps * fraction)
             steps; torchcfm MLP(dim, time_varying=True, w=width) loaded from model.pt["model_state_dict"] (the runner
             saves the validation-selected state); max_delta and the source time from model.pt
  otmfm      otmfm_runner._predict with VelocityNet(dim, [flow_width] * flow_depth, selu, no batch norm) and
             model.pt["flow_state_dict"] (validation-selected state); fraction (t - times[0]) / (times[-1] - times[0])
  wfrmfm     wfrmfm_runner.predict(model, source, terminal fraction) with MeanFields(dim, width, depth) and
             model.pt["model_state_dict"] (validation-selected state); coordinates only, as in its predictions.npz
  pisde      sde_baseline_common._predict_pisde / _predict_prescient on a two-time test file (xp = [the source time's
  prescient  test rows, the held-out time's test rows], y = [t_source, t_heldout]) with the checkpoint chosen by the
             accepted validation selection (evaluation/selection.json), seeded as select_sde_checkpoint.py seeds its
             test export (torch / numpy / cuda seed = the test seed 0, batch 512); the held-out rows only feed the
             function's unused target sample

--check also re-exports the observed target times from the same state and compares them with the run's own
predictions.npz (evaluation/predictions.npz for PI-SDE / PRESCIENT); the result goes into the export record.

Held-out folds: --t-source may be a later observed time than the earliest (the previous observed time of the held-out
one).  ODE runners then integrate from tau_source = (t_source - t0) / (t_last - t0) instead of 0 with the same step
density: otcfm rk4_integrate(start_time=tau_source, steps = max(1, round(solver_steps x (tau_h - tau_source)))), otmfm
the runner's RK4 (_integrate) with a start time (rk4_from below, the same arithmetic), wfrmfm the mean-flow map
x + (tau_h - tau_source) u(x, tau_source, tau_h); PI-SDE / PRESCIENT take y = [t_source, t_heldout] as before.  With
t_source = t0 every path is the earliest-time one.  --extrapolate allows a held-out time after the view's last time.
The --check re-export always starts from the earliest time's test cells (the run's own predictions do).

--fate64 instead writes K samples per fate source (fixed test and validation source rows) at each target time.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_runner(path: Path):
    """The runner module from its own file (the path the run was trained with), so its module-level setup and sys.path
    edits are the training ones."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def view_rows(view: Path, t: float, split: str = 'test'):
    """The view's raw coordinates, metadata and the rows of one time and split (none for t = nan)."""
    import pandas as pd
    z = np.load(view / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(view / 'metadata.tsv', sep='\t')
    ids = np.flatnonzero(np.isclose(meta['time'].astype(float).to_numpy(), t)
                         & (meta['split'].astype(str).to_numpy() == split))
    return z, meta, ids


def ode_model(framework, runner, payload, args_rec, device):
    if framework == 'otcfm':
        from torchcfm.models import MLP
        model = MLP(dim=int(payload['dim']), time_varying=True, w=int(payload['width']))
        model.load_state_dict(payload['model_state_dict'])
    elif framework == 'otmfm':
        from mfm.networks.flow_networks.mlp import VelocityNet
        model = VelocityNet(dim=int(payload['dim']), hidden_dims=[int(args_rec['flow_width'])] * int(args_rec['flow_depth']),
                            activation='selu', batch_norm=False)
        model.load_state_dict(payload['flow_state_dict'])
    elif framework == 'wfrmfm':
        model = runner.MeanFields(int(payload['dim']), width=int(payload['width']), depth=int(payload['depth']))
        model.load_state_dict(payload['model_state_dict'])
    else:
        raise ValueError(framework)
    return model.to(device).eval()


def rk4_from(model, source, start, end, steps):
    """otmfm_runner._integrate (RK4 with model(times, state)) started at `start` instead of 0."""
    if end <= start:
        return source
    current = source
    dt = float(end - start) / int(steps)
    for step in range(int(steps)):
        t0 = float(start) + step * dt

        def velocity(t, state):
            return model(torch.full((state.shape[0], 1), t, device=state.device, dtype=state.dtype), state)

        k1 = velocity(t0, current)
        k2 = velocity(t0 + 0.5 * dt, current + 0.5 * dt * k1)
        k3 = velocity(t0 + 0.5 * dt, current + 0.5 * dt * k2)
        k4 = velocity(t0 + dt, current + dt * k3)
        current = current + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return current


def ode_predict(framework, runner, model, source, t, times, payload, args_rec, device, t_from=None):
    """The runner's prediction of time t from sources at time times[0] (t_from None or times[0]: the runner's own
    function) or at a later observed time t_from (a held-out fold: the same integrator started at tau_from)."""
    span = float(times[-1] - times[0])
    if t_from is None or t_from == times[0]:
        if framework == 'otcfm':
            return runner._predict(model, source, target_time=t - float(payload['source_time']),
                                   max_time=float(payload['max_delta']), solver_steps=int(args_rec['solver_steps']),
                                   batch_size=int(args_rec['eval_batch_size']), device=device)
        if framework == 'otmfm':
            return runner._predict(model, source, target_norm=float(t - times[0]) / span,
                                   solver_steps=int(args_rec['solver_steps']), batch_size=int(args_rec['eval_batch_size']),
                                   device=device)
        coordinates, _ = runner.predict(model, source, (t - times[0]) / span, device)
        return coordinates
    a, b = float(t_from - times[0]) / span, float(t - times[0]) / span
    steps = max(1, int(round(int(args_rec.get('solver_steps', 1)) * (b - a))))
    batch = int(args_rec.get('eval_batch_size', 512))
    out = []
    for i in range(0, len(source), batch):
        x = torch.from_numpy(source[i:i + batch].astype(np.float32)).to(device)
        if framework == 'otcfm':
            if float(payload['max_delta']) != span:
                raise SystemExit('model.pt time scale differs from the view')
            y = runner.rk4_integrate(model, x, start_time=a, end_time=b, steps=steps)
        elif framework == 'otmfm':
            y = rk4_from(model, x, a, b, steps)
        else:
            tt = torch.full((len(x), 1), a, device=device)
            T = torch.full_like(tt, b)
            y = x + (b - a) * model(x, tt, T)[:, :-1]
        out.append(y.detach().cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def export_ode(framework, run_dir, runner_path, view, t_source, t_heldout, check, device, extrapolate=False):
    runner = load_runner(runner_path)
    payload = torch.load(run_dir / 'model.pt', map_location='cpu', weights_only=False)
    args_rec = json.loads((run_dir / 'summary.json').read_text())['args']
    z, meta, ids = view_rows(view, t_source)
    times = sorted(float(v) for v in meta['time'].astype(float).unique())
    if t_source not in times or not t_source < t_heldout or (t_heldout >= times[-1] and not extrapolate):
        raise SystemExit(f'source {t_source} / held-out time {t_heldout} do not fit the view times {times}')
    if framework == 'otcfm' and (float(payload['source_time']) != times[0]
                                 or float(payload['max_delta']) != times[-1] - times[0]):
        raise SystemExit('model.pt time scale differs from the view')
    model = ode_model(framework, runner, payload, args_rec, device)
    source = z[ids]
    with torch.no_grad():
        pred = ode_predict(framework, runner, model, source, t_heldout, times, payload, args_rec, device, t_from=t_source)
        record = {'framework': framework, 'n_source': int(len(ids)), 'device': str(device), 'runner': str(runner_path),
                  'runner_sha256': sha(runner_path), 'source_time': t_source,
                  'integration': ('the runner\'s own prediction from the earliest time' if t_source == times[0] else
                                  f'from tau {(t_source - times[0]) / (times[-1] - times[0]):.6f} to '
                                  f'{(t_heldout - times[0]) / (times[-1] - times[0]):.6f}')}
        if check:
            _, _, ids0 = view_rows(view, times[0])
            stored = np.load(run_dir / 'predictions.npz')
            record['check_observed_max_abs_diff'] = {
                key: float(np.abs(ode_predict(framework, runner, model, z[ids0], float(key), times, payload, args_rec,
                                              device) - stored[key]).max()) for key in stored.files}
    return pred.astype(np.float32), record


def export_sde(framework, run_dir, runtime_root, view, t_source, t_heldout, targets, out, check_test, device,
               test_seed=0, batch=512, evaluation='evaluation'):
    from experiments.baselines.sde_baseline_common import _predict_pisde, _predict_prescient
    predict = _predict_pisde if framework == 'pisde' else _predict_prescient
    selection = json.loads((run_dir / evaluation / 'selection.json').read_text())
    checkpoint = Path(selection['selected']['checkpoint'])
    configs = list(run_dir.rglob('config.pt'))
    if len(configs) != 1:
        raise SystemExit(f'{run_dir}: expected one config.pt, found {len(configs)}')
    z, meta, src = view_rows(view, t_source)
    with np.load(targets) as archive:
        held = archive['test'].astype(np.float32)
    test_file = out.parent / 'test_heldout.pt'
    torch.save({'xp': [torch.from_numpy(z[src].copy()), torch.from_numpy(held)],
                'y': [float(t_source), float(t_heldout)]}, test_file)

    def seeded(test_pt, n):
        torch.manual_seed(test_seed)
        np.random.seed(test_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(test_seed)
        _, preds = predict(configs[0], test_pt, eval_n=n, ns=batch, seed=test_seed, device=device,
                           checkpoint_path=checkpoint)
        return preds

    pred = seeded(test_file, len(src))[str(float(t_heldout))]
    record = {'framework': framework, 'n_source': int(len(src)), 'device': str(device), 'config': str(configs[0]),
              'selected_checkpoint': str(checkpoint), 'selected_step': selection['selected']['step'],
              'test_file': str(test_file), 'test_file_sha256': sha(test_file), 'test_seed': test_seed, 'batch': batch}
    if check_test is not None:
        stored = np.load(run_dir / evaluation / 'predictions.npz')
        n = len(torch.load(check_test, map_location='cpu', weights_only=False)['xp'][0])
        again = seeded(check_test, n)
        record['check_test_file'] = str(check_test)
        record['check_observed_max_abs_diff'] = {k: float(np.abs(again[k] - stored[k]).max()) for k in stored.files}
    return pred.astype(np.float32), record


def export_fate64(framework, run_dir, runner_path, runtime_root, view, rows_npz, times, k, device, test_seed=0,
                  batch=512):
    """K samples per source for fixed source rows (the per-source objective's test and validation fate sources) at each
    target time, from the view's representation, in the layout of its fate64 export (source-major, K consecutive rows
    per source).  ODE runners are deterministic: one integration per source, repeated K times.  PI-SDE / PRESCIENT: the
    accepted test-export function on a file whose source list repeats every source K times."""
    with np.load(rows_npz) as r:
        groups = {g: r[f'{g}_rows'].astype(np.int64) for g in ('test', 'val')}
    z, meta, _ = view_rows(view, float('nan'))
    times_all = sorted(float(v) for v in meta['time'].astype(float).unique())
    t0 = times_all[0]
    tvec = meta['time'].astype(float).to_numpy()
    if any(not np.isclose(tvec[ids], t0).all() for ids in groups.values()):
        raise SystemExit('a fate source is not at the source time')
    out = {f'{g}_rows': ids for g, ids in groups.items()}
    record = {'framework': framework, 'k': k, 'times': list(times), 'n_sources': {g: int(len(i)) for g, i in groups.items()}}
    if framework in ('otcfm', 'otmfm', 'wfrmfm'):
        runner = load_runner(runner_path)
        payload = torch.load(run_dir / 'model.pt', map_location='cpu', weights_only=False)
        args_rec = json.loads((run_dir / 'summary.json').read_text())['args']
        model = ode_model(framework, runner, payload, args_rec, device)
        with torch.no_grad():
            for g, ids in groups.items():
                for t in times:
                    pred = ode_predict(framework, runner, model, z[ids], float(t), times_all, payload, args_rec, device)
                    out[f'{g}_t{int(t)}'] = np.repeat(pred.astype(np.float32), k, axis=0)
        record['sampling'] = 'deterministic ODE: one integration per source repeated K times'
    else:
        from experiments.baselines.sde_baseline_common import _predict_pisde, _predict_prescient
        predict = _predict_pisde if framework == 'pisde' else _predict_prescient
        selection = json.loads((run_dir / 'evaluation' / 'selection.json').read_text())
        checkpoint = Path(selection['selected']['checkpoint'])
        configs = list(run_dir.rglob('config.pt'))
        if len(configs) != 1:
            raise SystemExit(f'{run_dir}: expected one config.pt, found {len(configs)}')
        for offset, (g, ids) in enumerate(groups.items()):
            src = np.repeat(z[ids], k, axis=0)
            dummy = [torch.from_numpy(z[np.flatnonzero(np.isclose(tvec, t))[:8]].copy()) for t in times]
            test_file = run_dir / 'fate64' / f'sources_{g}.pt'
            test_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'xp': [torch.from_numpy(src.copy()), *dummy], 'y': [float(t0), *map(float, times)]}, test_file)
            torch.manual_seed(test_seed + offset)
            np.random.seed(test_seed + offset)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(test_seed + offset)
            _, preds = predict(configs[0], test_file, eval_n=len(src), ns=batch, seed=test_seed + offset, device=device,
                               checkpoint_path=checkpoint)
            for t in times:
                out[f'{g}_t{int(t)}'] = preds[str(float(t))].astype(np.float32)
        record.update(sampling='SDE: K independent paths per source (sources repeated K times)',
                      selected_checkpoint=str(checkpoint), selected_step=selection['selected']['step'],
                      seeds={g: test_seed + i for i, g in enumerate(groups)})
    for key, value in out.items():
        if key.endswith('_rows'):
            continue
        if value.shape != (len(groups[key.split('_')[0]]) * k, z.shape[1]) or not np.isfinite(value).all():
            raise FloatingPointError(f'invalid fate64 export {key} {value.shape}')
    return out, record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--framework', choices=['otcfm', 'otmfm', 'wfrmfm', 'pisde', 'prescient'], required=True)
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--runner', type=Path, help='otcfm / otmfm / wfrmfm: the runner script the run was trained with')
    ap.add_argument('--runtime-root', type=Path, help='pisde / prescient: the runtime root of the run (unused)')
    ap.add_argument('--view', type=Path, required=True, help='the held-out view directory of the benchmark')
    ap.add_argument('--t-source', type=float, required=True)
    ap.add_argument('--t-heldout', type=float, required=True)
    ap.add_argument('--out', type=Path, required=True, help='<dir>/predictions.npz')
    ap.add_argument('--targets', type=Path, help='pisde / prescient: npz with the held-out test rows (key test)')
    ap.add_argument('--check', action='store_true', help='also re-export the observed target times and compare')
    ap.add_argument('--check-test', type=Path, help='pisde / prescient --check: the view split data test.pt')
    ap.add_argument('--evaluation', default='evaluation', help='pisde / prescient: the selection directory of the run '
                                                               '(evaluation-partial for a rescue row)')
    ap.add_argument('--extrapolate', action='store_true', help='the held-out time follows the view\'s last time')
    ap.add_argument('--fate64', type=Path, help='fate mode: npz with test_rows / val_rows (the fate source rows)')
    ap.add_argument('--times', type=float, nargs='*', default=[4.0, 6.0])
    ap.add_argument('--k', type=int, default=64)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    started = time.time()
    device = torch.device(args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise SystemExit(f'{args.out} exists')
    if args.fate64 is not None:
        arrays, record = export_fate64(args.framework, args.run_dir, args.runner, args.runtime_root, args.view,
                                       args.fate64, args.times, args.k, device)
        np.savez_compressed(args.out, **arrays)
        record.update({'run_dir': str(args.run_dir), 'view': str(args.view), 'rows': str(args.fate64),
                       'rows_sha256': sha(args.fate64), 'predictions': str(args.out), 'sha256': sha(args.out),
                       'script_sha256': sha(__file__), 'seconds': time.time() - started,
                       'slurm_job': os.environ.get('SLURM_JOB_ID'), 'host': os.uname().nodename,
                       'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None})
        (args.out.parent / 'export.json').write_text(json.dumps(record, indent=1) + '\n')
        print(json.dumps(record), flush=True)
        return
    if args.framework in ('pisde', 'prescient'):
        pred, record = export_sde(args.framework, args.run_dir, args.runtime_root, args.view, args.t_source,
                                  args.t_heldout, args.targets, args.out, args.check_test if args.check else None,
                                  device, evaluation=args.evaluation)
        record['evaluation'] = args.evaluation
    else:
        pred, record = export_ode(args.framework, args.run_dir, args.runner, args.view, args.t_source,
                                  args.t_heldout, args.check, device, extrapolate=args.extrapolate)
    if not np.isfinite(pred).all():
        raise FloatingPointError(f'{args.run_dir}: nonfinite held-out prediction')
    np.savez_compressed(args.out, **{str(float(args.t_heldout)): pred})
    record.update({'run_dir': str(args.run_dir), 'view': str(args.view), 't_source': args.t_source,
                   't_heldout': args.t_heldout, 'shape': list(pred.shape), 'predictions': str(args.out),
                   'predictions_sha256': sha(args.out), 'script_sha256': sha(__file__), 'seconds': time.time() - started,
                   'slurm_job': os.environ.get('SLURM_JOB_ID'), 'host': os.uname().nodename,
                   'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None})
    (args.out.parent / 'export.json').write_text(json.dumps(record, indent=1) + '\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
