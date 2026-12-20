#!/usr/bin/env python3
"""Held-out time points of the forecasting experiment: the views of a study with every cell of one observed time
removed, and the export of a fine-tuned generator's predictions of that time.

Every row of the held-out time is removed from training (all splits); the generator is fine-tuned on the remaining
times and asked to predict the held-out time from the previous observed time (the last observed time of each study is
the extrapolation fold). The pipeline (``experiments.forecasting.pipeline``) imports this module as a library: it
points ``S2X_REPS`` at the representation root of the shared space and calls ``build_view`` for each fold and
``export_holdout`` after each fine-tune; the joint scoring of the folds is done there.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from experiments.common import paths
from experiments.forecasting.finetune import recipes as T1

# Default locations of an earlier study (the pipeline replaces S2X_REPS and passes the view root of each fold).
ROOT = T1.BASE / 'perf1002_pretrain-v1'
ADD = ROOT / 'a3x' / 'addons'
WS = paths.work('earlier_runs', 'shared_space_pretraining')
S2X_REPS = WS / 'reps' / 'n2nx128'                   # parent representation root of the views (set by the pipeline)
VIEWS = ADD / 'views' / 'n2nx128-holdout'
REP = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}
K = 8
# the last observed time of each study is its extrapolation fold
EXTRAPOLATION = {('weinreb', 6.0), ('veres', 7.0), ('zesta', 24.0)}
VIEW_FILES = ('representations.npz', 'metadata.tsv', 'metric_standardization.npz', 'parent_row_ids.npz')


def now():
    """UTC time to the second, as an ISO 8601 string with an explicit offset."""
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


sha = T1.sha
read_json = T1.read_json


def write_json(path, value):
    """Write JSON through a temporary file and a rename (values JSON cannot hold are written as strings)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    tmp.replace(path)


# ------------------------------------------------------------------------------------------------ views


def train_statistics(z, meta):
    """Train-split mean and standard deviation (floored at 1e-6), as the output adapter and the unified evaluator
    compute them."""
    train = np.flatnonzero(meta['split'].astype(str).to_numpy() == 'train')
    mean = z[train].mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mean, std


def build_view(bench, holdout, root=None, extrapolation=False):
    """The held-out view of one study: every parent row whose time is not the held-out time (all splits, parent order)
    with both latent keys of the parent (the frozen encoder's output; nothing is fitted on cells), the view's own metric
    standardization, the parent row ids, and the parent manifest plus a derived_view block.  root: the fold's view root
    (default: the views of an earlier study); extrapolation: the held-out time may be the last observed one."""
    import pandas as pd
    parent = (S2X_REPS / REP[bench]).resolve()
    view = (VIEWS if root is None else Path(root)) / REP[bench]
    if view.exists():
        raise SystemExit(f'{view} exists; a view is written once')
    meta = pd.read_csv(parent / 'metadata.tsv', sep='\t')
    with np.load(parent / 'representations.npz') as archive:
        arrays = {key: archive[key] for key in archive.files}
    if sorted(arrays) != ['latent', 'scvi128'] or any(len(a) != len(meta) for a in arrays.values()):
        raise ValueError(f'{parent}: unexpected arrays {sorted(arrays)}')
    times = meta['time'].astype(float).to_numpy()
    held = np.isclose(times, holdout)
    if not held.any() or holdout == times.min() or (holdout == times.max() and not extrapolation):
        raise ValueError(f'{holdout} must be an interior observed time of {bench} (or an extrapolation fold)')
    source_t = float(max(t for t in np.unique(times) if t < holdout))     # the previous observed time
    keep = np.flatnonzero(~held)
    view.mkdir(parents=True)
    np.savez(view / 'representations.npz', **{key: a[keep] for key, a in arrays.items()})
    view_meta = meta.iloc[keep].reset_index(drop=True)
    view_meta.to_csv(view / 'metadata.tsv', sep='\t', index=False)
    np.savez_compressed(view / 'parent_row_ids.npz', parent_row_ids=keep)
    mean, std = train_statistics(arrays['scvi128'][keep].astype(np.float32), view_meta)
    np.savez(view / 'metric_standardization.npz', mean=mean[0], std=std[0])
    manifest = read_json(parent / 'split_manifest.json')
    if 'produced_files' in manifest:
        raise ValueError(f'{parent}: a manifest with produced_files needs them rewritten (not implemented)')
    manifest['derived_view'] = {
        'purpose': ('held-out time-point task: every row of the held-out time removed (train, val, test)'
                    if root is None else
                    f'held-out time-point fold {bench}:{holdout:g} '
                    f'({"extrapolation" if extrapolation else "interpolation"}): every row of the held-out time '
                    f'removed (train, val, test)'),
        'holdout_time': holdout, 'parent_dir': str(parent),
        'parent_sha256': {name: sha(parent / name) for name in ('representations.npz', 'metadata.tsv',
                                                                'split_manifest.json')},
        'rows': int(len(keep)), 'parent_rows': int(len(meta)),
        'script': str(Path(__file__).resolve()), 'script_sha256': sha(__file__)}
    (view / 'split_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # checks: no held-out row, the other (time, split) counts are the parent's, the earliest-time test rows unchanged
    view_times = view_meta['time'].astype(float).to_numpy()
    assert not np.isclose(view_times, holdout).any()
    parent_counts = pd.crosstab(meta['time'], meta['split']).drop(index=meta['time'][held].iloc[0])
    view_counts = pd.crosstab(view_meta['time'], view_meta['split'])
    assert parent_counts.equals(view_counts), (parent_counts, view_counts)
    t0 = float(times.min())
    src_parent = np.flatnonzero(np.isclose(times, t0) & (meta['split'].astype(str).to_numpy() == 'test'))
    src_view = np.flatnonzero(np.isclose(view_times, t0) & (view_meta['split'].astype(str).to_numpy() == 'test'))
    assert np.array_equal(keep[src_view], src_parent)
    prev_parent = np.flatnonzero(np.isclose(times, source_t) & (meta['split'].astype(str).to_numpy() == 'test'))
    prev_view = np.flatnonzero(np.isclose(view_times, source_t) & (view_meta['split'].astype(str).to_numpy() == 'test'))
    assert np.array_equal(keep[prev_view], prev_parent)
    held_test = np.flatnonzero(held & (meta['split'].astype(str).to_numpy() == 'test'))
    full_mean, full_std = train_statistics(arrays['scvi128'].astype(np.float32), meta)
    return {
        'holdout_time': holdout, 'parent': str(parent), 'parent_sha256': manifest['derived_view']['parent_sha256'],
        'view_dir': str(view), 'view_sha256': {p.name: sha(p) for p in sorted(view.iterdir())},
        'source_time': source_t, 'extrapolation': bool(extrapolation),
        'counts': {'view': {str(k): v for k, v in view_counts.to_dict(orient='index').items()},
                   'heldout_all_splits': int(held.sum()), 'heldout_test': int(len(held_test)),
                   'sources_earliest_time_test': int(len(src_parent)),
                   'sources_source_time_test': int(len(prev_parent))},
        'checks': {'view_has_no_holdout_row': True, 'other_counts_equal_parent': True,
                   'earliest_test_rows_equal_parent': True, 'source_time_test_rows_equal_parent': True,
                   'train_statistics_max_abs_change_vs_full': {
                       'mean': float(np.abs(mean - full_mean).max()), 'std': float(np.abs(std - full_std).max())}}}


# ------------------------------------------------------------------------------------------------ export


def scorer():
    """The unified evaluator module (selected_checkpoint, load_our_model, predict)."""
    from experiments.forecasting import unified_evaluator as module
    return module


def holdout_sources(meta, entry):
    """(source time, view rows of the source time's test cells in view order): the entry's source_time (folds: the
    previous observed time), else the earliest time of the view."""
    times = meta['time'].astype(float).to_numpy()
    t_s = float(entry['source_time']) if entry.get('source_time') is not None else float(times.min())
    if not np.isclose(times, t_s).any():
        raise ValueError(f'source time {t_s} is not a time of the view')
    return t_s, np.flatnonzero(np.isclose(times, t_s) & (meta['split'].astype(str).to_numpy() == 'test'))


def export_holdout(entry, run_dir=None, out=None, max_sources=None, device=None):
    """Export of one fine-tuned run on a held-out task: the source time's test cells of the view (the parent's same
    rows; for a fold the previous observed time, otherwise the earliest time) moved to the held-out time, K = 8
    samples each, through the unified evaluator's predict (generator seeded with the seed), in the evaluator's
    layout: predictions.npz with the key str(held-out time), K consecutive rows per source, raw latent
    coordinates."""
    import pandas as pd
    import torch
    ET = scorer()
    run_dir = Path(run_dir or entry['run_dir'])
    out = Path(out or entry['export_dir'])
    view = Path(entry['rep_root']) / REP[entry['bench']]
    z = np.load(view / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(view / 'metadata.tsv', sep='\t')
    parent_rows = np.load(view / 'parent_row_ids.npz')['parent_row_ids']
    t0, t_h = float(meta['time'].astype(float).min()), float(entry['holdout_time'])
    t_s, sources = holdout_sources(meta, entry)
    if max_sources is not None:                                  # quick checks only
        sources = sources[:max_sources]
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    checkpoint = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, z.shape[1], device, checkpoint_path=checkpoint)
    preds = ET.predict(model, z[sources], t_h - t_s, K, device, int(entry['seed']))
    if preds.shape != (len(sources) * K, z.shape[1]) or not np.isfinite(preds).all():
        raise FloatingPointError(f'bad held-out predictions {preds.shape}')
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / 'predictions.npz', **{str(t_h): preds})
    fold = {'fold': entry['fold'], 'fold_kind': entry['fold_kind'],
            'view_sha256': {n: sha(view / n) for n in VIEW_FILES}} if entry['kind'] == 'fold' else {}
    write_json(out / 'summary.json', {
        'utc': now(), 'task': (f'held-out time-point fold {entry["fold"]} ({entry["fold_kind"]})' if entry['kind'] == 'fold' else
                               'held-out time-point prediction from the earliest time'), **fold,
        'bench': entry['bench'], 'seed': entry['seed'],
        'source_time': t_s, 'holdout_time': t_h, 'delta': t_h - t_s, 'k_samples': K, 'n_sources': int(len(sources)),
        'layout': ('predictions.npz key str(holdout_time); rows = K consecutive samples per source, sources in '
                   'representation-row order (the ' + ('previous observed' if t_s != t0 or entry['kind'] == 'fold'
                                                      else 'earliest') +
                   ' time\'s test cells); raw latent coordinates of the representation, not standardized'),
        'source_parent_rows': parent_rows[sources].tolist(), 'source_view_rows': sources.tolist(),
        'parent_representation_dir': str((S2X_REPS / REP[entry['bench']]).resolve()), 'view_dir': str(view),
        'run_dir': str(run_dir), 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint),
        'encoder_provenance': results.get('encoder_provenance'), 'device': str(device),
        **({'smoke_max_sources': max_sources} if max_sources is not None else {})})
    return {'path': str(out / 'predictions.npz'), 'sha256': sha(out / 'predictions.npz')}
