#!/usr/bin/env python3
"""scDiffEq as a baseline for fate prediction on LARRY in vitro, under our protocol.

scDiffEq: Vinyard, Rasmussen, Li, Klein, Getz, Pinello, Nat. Mach. Intell. 7:1969-1984 (2025).  The scDiffEq models are
trained and sampled by ``experiments.baselines.scdiffeq_runner`` in scDiffEq's own environment (GPU); this driver runs
in the project environment (CPU) and prepares their inputs, selects the checkpoints and scores the samples with the
same scorers as the other rows of the fate table.  The primary checkpoint rule (the authors' monitor) and the primary
endpoint (day 6) were fixed before any sample was scored.  This driver evaluates scDiffEq in the adapted encoder space
(the encoder adapted to each study) of the self-coupling study; the shared-space rows of the fate table use the same
runner with the fate pipeline's inputs (``experiments.fate.pipeline``), which reads PRESCIENT_GROWTH,
PRESCIENT_GROWTH_SHA and REF859 from this module.

  prep        the scDiffEq inputs: the training pool (training-split cells outside the exclusion clones = atlas_main,
              raw coordinates in the adapted space, days 2 / 4 / 6, KEGG log growth per day on the day-2 cells) and the
              source cells that are sampled (fate test / validation sources, the population sources, the validation
              day-2 cells of the secondary checkpoint rule, the 859 cells of scDiffEq's own metric)
  select      the checkpoint of every seed: primary = the authors' monitor (lowest epoch_validation_loss), secondary =
              validation energy distance at day 6 among the saved candidates
  classify    labels of every sampled cell (the 20-nearest-neighbour classifier of the fate rows) and the class
              fractions
  collect     task 2: calibrated IG of the scDiffEq rows and of the comparison rows; gate GT-rows (IG)
  score       task 2: the fate-table row (calibrated IG with 95% clone bootstrap, assignment value with 1,000
              permutations, Neu-vs-Mo AUROC and Pearson r over the 168 sources, resolution DSC) and the paired
              differences
  population  task 2: day-6 (and day-4) population energy distance with the population-table scorer
  t3          task 3: scDiffEq's own metric (10-class dominant-fate top-1 accuracy) on the 859 cells
  report      readings and tables (OUT/results.json, OUT/results.md)
  released    descriptive: the authors' released LARRY fate-prediction runs, scored with their rule and with ours
  figure      a four-panel summary figure

Outputs under $SCDIFFEQ_ROOT (default work/scdiffeq); the outputs of the other steps are read only.  CPU only, at most
--threads threads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import ci, git_head, now, npz, read_json, sha

WORK = paths.repo()
ROOT = Path(os.environ.get('SCDIFFEQ_ROOT', str(paths.work('scdiffeq'))))
OUT = ROOT / 'out'
INPUTS = ROOT / 'inputs'
RUNS = ROOT / 'runs'
SEEDS = (0, 1, 2)
ENDS = (6.0, 4.0)
K = 64
N_PERM = 1000
PERM_SEED = 20261009                     # the per-cell scoring step's permutations (default_rng([PERM_SEED, T]))

WOTFREE = paths.work('self_coupling_core')          # the self-coupling core module's workspace (its ROOT)
ASSIGN = paths.work('per_cell_scoring')
FIGPREP = paths.work('figure_numbers')
REF859 = paths.repo('configs', 'baselines', 'larry_fate_prediction_reference.json')
PRESCIENT_GROWTH = paths.third_party('prescient-analysis', 'artifacts', 'data', 'data', 'Weinreb2020_fate',
                                     'Weinreb2020_growth-all_kegg.pt')
PRESCIENT_GROWTH_SHA = '38d2c5e09c5a70a491628db1266d3ff5c19f04dfd789e089150052ed5a354ec4'
S2XA_SHA = '18e108c9709bfa868f4ae9cfc3be70321e885fb3e60e3d03427694a4cec8403b'    # adapted-space representation file
ATLAS_COUNTS = {2.0: 19079, 4.0: 32962, 6.0: 36349}                             # atlas_main cells per day


def log(msg):
    print(f'[scdiffeq {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value, exist_ok=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not exist_ok and path.exists():
        raise SystemExit(f'{path} exists')
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def env():
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'threads': os.environ.get('OMP_NUM_THREADS'), 'runtime': str(WORK), 'runtime_head': git_head(WORK),
           'core_head': git_head(WORK / 'src' / 'cellworldmodel'), 'script_sha256': sha(Path(__file__).resolve())}
    for mod in ('scipy', 'sklearn', 'torch'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # noqa: BLE001
            out[mod] = None
    return out


def limit_threads(n):
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=n)


def ci_nan(boot):
    """Percentile interval over the finite resamples (Pearson r is undefined in a resample where a row's scores are all
    equal); returns the interval and the number of undefined resamples."""
    b = np.asarray(boot, dtype=np.float64)
    fin = np.isfinite(b)
    if not fin.any():
        return [float('nan'), float('nan')], int((~fin).sum())
    return [float(np.quantile(b[fin], 0.025)), float(np.quantile(b[fin], 0.975))], int((~fin).sum())


# ------------------------------------------------------------------------------------------------ reused modules

_M = {}


def WF():
    """The self-coupling core module in the adapted space s2xa (read only: only its readers, contexts and the scorer are
    called).  The space is selected through CWM_WOTFREE_SPACE before the import."""
    if 'wf' not in _M:
        space = os.environ.setdefault('CWM_WOTFREE_SPACE', 's2xa')
        if space != 's2xa' or 'CWM_WOTFREE_ROOT' in os.environ:
            raise SystemExit('the self-coupling core module must read its own workspace of the adapted space')
        from experiments.self_coupling import core as self_coupling_core
        _M['wf'] = self_coupling_core
    return _M['wf']


def AV1():
    """The per-cell scoring module (its readers, permutation and decomposition code; its outputs are read only)."""
    if 'av' not in _M:
        if 'ASSIGN_ROOT' in os.environ:
            raise SystemExit('ASSIGN_ROOT must be unset: the per-cell scoring outputs are read from its workspace')
        from experiments.fate import per_cell_scoring
        _M['av'] = per_cell_scoring
    return _M['av']


def FP1():
    """The figure-number module (its population-table scorer; its outputs are read only)."""
    if 'fp' not in _M:
        if 'FIGPREP_ROOT' in os.environ:
            raise SystemExit('FIGPREP_ROOT must be unset: the figure-number outputs are read from its workspace')
        from experiments.analyses import figure_numbers
        _M['fp'] = figure_numbers
    return _M['fp']


def cf():
    return WF().M()['cf']


def ef():
    return WF().M()['ef']


def evalset():
    with np.load(WF().P2.CF_EVALSET) as ev:
        return {k: ev[k] for k in ev.files}


# ------------------------------------------------------------------------------------------------ prep


def growth_day2(ctx_t, split):
    """KEGG log growth rate per day of the training-split day-2 cells: PRESCIENT's Weinreb2020_growth-all_kegg.pt
    (the file scDiffEq's larry_kegg_growth_weights loads; w[0] = every day-2 cell in the GEO order) through the mapping
    that the WOT row uses (the fate diagnostics' Context.growth); the two must agree."""
    import torch
    W = WF()
    diag = W.M()['diag']
    ctx = diag.Context()
    g = ctx.growth()
    if sha(PRESCIENT_GROWTH) != PRESCIENT_GROWTH_SHA:
        raise SystemExit('PRESCIENT growth file changed')
    w = torch.load(PRESCIENT_GROWTH, map_location='cpu', weights_only=False)['w'][0]
    w = np.asarray(w, dtype=np.float64)
    d2 = np.where(np.isclose(ctx_t, 2.0))[0]
    if len(d2) != len(w):
        raise SystemExit(f'{len(d2)} day-2 rows vs {len(w)} PRESCIENT day-2 weights')
    tr = d2[split[d2] == 'train']
    rank = {r: i for i, r in enumerate(d2)}
    direct = w[[rank[r] for r in tr]]
    diff = float(np.abs(direct - g[tr]).max())
    return g, {'max_abs_diff_prescient_file_vs_wot_mapping_train_day2': diff, 'n_train_day2': int(len(tr))}


def stage_prep():
    """inputs/train-cells.npz, inputs/sources.npz and inputs/inputs.json, with gates GT-pool and GT-growth."""
    W = WF()
    X = W.rep_array()
    meta = W.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    rep_path = W.SPACE_CFG['s2xa']['rep_dir'] / 'representations.npz'
    rep_sha = sha(rep_path)
    ev = evalset()
    clone = ev['clone_of']
    excl = (clone >= 0) & np.isin(clone, ev['exclusion_clones'])
    pool = np.where((split == 'train') & ~excl)[0]
    atlas = np.sort(ev['atlas_main'])
    gates = {'GT_space': {'s2xa_sha256': rep_sha, 'equals_eval_v3_R1_array': rep_sha == S2XA_SHA},
             'GT_pool': {'equals_atlas_main': bool(np.array_equal(pool, atlas)),
                         'counts_by_day': {str(d): int(np.isclose(t[pool], d).sum()) for d in (2.0, 4.0, 6.0)},
                         'expected_counts_by_day': {str(k): v for k, v in ATLAS_COUNTS.items()},
                         'excluded_train_cells_by_day': {str(d): int((np.isclose(t, d) & (split == 'train') & excl).sum())
                                                         for d in (2.0, 4.0, 6.0)},
                         'n_exclusion_clones': int(len(ev['exclusion_clones']))}}
    gates['GT_pool']['pass'] = bool(gates['GT_pool']['equals_atlas_main'] and all(
        gates['GT_pool']['counts_by_day'][str(k)] == v for k, v in ATLAS_COUNTS.items()))
    g, grec = growth_day2(t, split)
    d2pool = pool[np.isclose(t[pool], 2.0)]
    wvec = np.ones(len(pool), dtype=np.float64)            # the authors' annotate_adata_with_growth_weights: 1 elsewhere
    on2 = np.isclose(t[pool], 2.0)
    wvec[on2] = g[pool[on2]]
    grec['finite_on_pool_day2'] = bool(np.isfinite(g[d2pool]).all())
    grec['pass'] = bool(grec['finite_on_pool_day2'] and grec['max_abs_diff_prescient_file_vs_wot_mapping_train_day2'] <= 1e-6)
    gates['GT_growth'] = grec
    if not (gates['GT_space']['equals_eval_v3_R1_array'] and gates['GT_pool']['pass'] and grec['pass']):
        raise SystemExit(f'prep gates failed: {gates}')
    test_rows, val_rows = W.fate_sources()
    pop_rows = np.where(np.isclose(t, 2.0) & (split == 'test'))[0]
    valsrc_rows = np.where(np.isclose(t, 2.0) & (split == 'val'))[0]
    ref = read_json(REF859)
    t3_rows = np.array(ref['subsets']['unique_test.all_fates']['index'], dtype=np.int64)
    if not (len(t3_rows) == 859 and np.allclose(t[t3_rows], 2.0)):
        raise SystemExit('the 859 cells are not 859 day-2 rows')
    INPUTS.mkdir(parents=True, exist_ok=True)
    train_path = INPUTS / 'train-cells.npz'
    np.savez(train_path, rows=pool.astype(np.int64), coords=X[pool].astype(np.float32), time=t[pool].astype(np.float32),
             W=wvec.astype(np.float32))
    src_path = INPUTS / 'sources.npz'
    sets = {'fate_test': np.asarray(test_rows, dtype=np.int64), 'fate_val': np.asarray(val_rows, dtype=np.int64),
            'pop': pop_rows.astype(np.int64), 'valsrc': valsrc_rows.astype(np.int64), 't3': t3_rows}
    arrays = {}
    for k, rows in sets.items():
        arrays[f'{k}_rows'] = rows
        arrays[f'{k}_coords'] = X[rows].astype(np.float32)
    np.savez(src_path, **arrays)
    rec = {'utc': now(), 'space': 's2xa', 'representation': str(rep_path), 'representation_sha256': rep_sha,
           'train_cells': {'path': str(train_path), 'sha256': sha(train_path), 'n': int(len(pool)),
                           'n_by_day': gates['GT_pool']['counts_by_day'],
                           'weights': 'W = KEGG log growth rate per day on day-2 cells, 1 on day-4 / day-6 cells (the '
                                      'authors\' annotate_adata_with_growth_weights; only the day-2 values enter the loss)',
                           'W_day2_summary': {'mean': float(wvec[on2].mean()), 'sd': float(wvec[on2].std()),
                                              'min': float(wvec[on2].min()), 'max': float(wvec[on2].max())}},
           'sources': {'path': str(src_path), 'sha256': sha(src_path), 'n': {k: int(len(v)) for k, v in sets.items()},
                       't3_in_fate_test': int(np.isin(t3_rows, sets['fate_test']).sum()),
                       't3_split_counts': {s: int((split[t3_rows] == s).sum()) for s in ('train', 'val', 'test')}},
           'gates': gates, 'environment': env()}
    write_json(INPUTS / 'inputs.json', rec)
    log(f'prep: pool {len(pool)} {gates["GT_pool"]["counts_by_day"]}; sources {rec["sources"]["n"]}; '
        f'859 in test sources {rec["sources"]["t3_in_fate_test"]}; growth diff '
        f'{grec["max_abs_diff_prescient_file_vs_wot_mapping_train_day2"]:.2e}')



# ------------------------------------------------------------------------------------------------ select

CANDS = ('best', 'top2', 'top3', 'last', 'swa')


def run_record(seed):
    d = RUNS / f'seed{seed}'
    rec = read_json(d / 'train.json')
    for name, c in rec['candidates'].items():
        if sha(c['path']) != c['sha256']:
            raise SystemExit(f'seed {seed} {name}: checkpoint changed')
    for name in rec['candidates']:
        srec = read_json(d / f'samples-{name}.json')
        if sha(d / f'samples-{name}.npz') != srec['samples_sha256']:
            raise SystemExit(f'seed {seed} {name}: samples changed')
        if srec['sources_sha256'] != sha(INPUTS / 'sources.npz'):
            raise SystemExit(f'seed {seed} {name}: sampled from other sources')
    return d, rec


def val_targets():
    """Validation-split day-6 (and day-4) cells outside the exclusion clones (the secondary rule's targets)."""
    W = WF()
    meta = W.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    ev = evalset()
    clone = ev['clone_of']
    excl = (clone >= 0) & np.isin(clone, ev['exclusion_clones'])
    return {T: np.where(np.isclose(t, T) & (split == 'val') & ~excl)[0] for T in (4.0, 6.0)}


def stage_select():
    """Checkpoint of every seed: primary = lowest epoch_validation_loss (verified against metrics.csv), secondary = lowest
    validation energy distance at day 6 among the five candidates (ties: earlier epoch)."""
    import pandas as pd
    from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
    W = WF()
    X = W.rep_array()
    mu, sd = W.train_std()
    tg = val_targets()
    tgt = {T: ((X[r] - mu) / sd).astype(np.float32) for T, r in tg.items()}
    out = {'utc': now(), 'n_val_targets': {str(T): int(len(r)) for T, r in tg.items()},
           'seeds': {}}
    for s in SEEDS:
        d, rec = run_record(s)
        m = pd.read_csv(rec['metrics_csv'])
        vl = m[['epoch', 'epoch_validation_loss']].dropna()
        min_row = vl.loc[vl['epoch_validation_loss'].idxmin()]
        best = rec['candidates']['best']
        gate = abs(float(min_row['epoch_validation_loss']) - best['epoch_validation_loss']) <= 1e-6
        cands = {}
        present = [n for n in CANDS if n in rec['candidates']]
        for name in present:
            z = npz(d / f'samples-{name}.npz')
            e = {}
            for T in (6.0, 4.0):
                pred = ((z[f'valsrc_t{int(T)}'] - mu) / sd).astype(np.float32)
                e[str(T)] = float(energy_distance_unbiased(pred, tgt[T]))
            cands[name] = {'epoch': rec['candidates'][name]['epoch'],
                           'epoch_validation_loss': rec['candidates'][name].get('epoch_validation_loss'),
                           'val_energy': e}
        sec = sorted(present, key=lambda n: (cands[n]['val_energy']['6.0'], cands[n]['epoch']))[0]
        tl = m[['epoch', 'epoch_train_loss']].dropna() if 'epoch_train_loss' in m else None
        curve = []
        for lo in range(0, int(vl['epoch'].max()) + 1, 50):
            w = vl[(vl['epoch'] >= lo) & (vl['epoch'] < lo + 50)]['epoch_validation_loss']
            row_ = {'epochs': [lo, lo + 49], 'val_median': float(w.median()) if len(w) else None,
                    'val_min': float(w.min()) if len(w) else None}
            if tl is not None:
                w2 = tl[(tl['epoch'] >= lo) & (tl['epoch'] < lo + 50)]['epoch_train_loss']
                row_['train_median'] = float(w2.median()) if len(w2) else None
            curve.append(row_)
        out['seeds'][str(s)] = {'primary': 'best', 'secondary': sec, 'descriptive': 'swa', 'candidates': cands,
                                'loss_curve_50': curve,
                                'metrics_min_epoch': int(min_row['epoch']),
                                'metrics_min_validation_loss': float(min_row['epoch_validation_loss']),
                                'GT_best': bool(gate), 'n_epochs_logged': int(vl['epoch'].nunique()),
                                'train_seconds': rec['seconds_total']}
        log(f'select seed {s}: best epoch {cands["best"]["epoch"]} (val loss {best["epoch_validation_loss"]:.4f}, '
            f'metrics min {float(min_row["epoch_validation_loss"]):.4f} at {int(min_row["epoch"])}); secondary {sec}; '
            f'val ED d6 ' + ', '.join(f'{n} {cands[n]["val_energy"]["6.0"]:.4f}' for n in present))
    out['secondary_differs'] = any(v['secondary'] != 'best' for v in out['seeds'].values())
    out['GT_best'] = all(v['GT_best'] for v in out['seeds'].values())
    out['environment'] = env()
    write_json(OUT / 'select.json', out)
    if not out['GT_best']:
        raise SystemExit('GT-best failed: the best checkpoint is not the metrics minimum')


# ------------------------------------------------------------------------------------------------ classify


class S2xaClassifier:
    """The fate rows' classifier in the adapted space (the self-coupling study's Classifier): KNeighborsClassifier(20)
    on the atlas_main cells' fine annotations in train-split z-scored coordinates."""

    def __init__(self, threads):
        from sklearn.neighbors import KNeighborsClassifier
        W = WF()
        c_f = cf()
        meta = W.metadata()
        names = meta['cell_type'].astype(str).to_numpy()
        z = W.rep_array()
        self.mu, self.sd = W.train_std()
        rows = evalset()['atlas_main']
        zs = ((z - self.mu) / self.sd).astype(np.float32)
        self.model = KNeighborsClassifier(n_neighbors=c_f.N_CLASSIFIER, n_jobs=threads).fit(zs[rows], names[rows])
        self.index = {name: i for i, name in enumerate(c_f.CELLTYPES)}

    def labels(self, raw):
        standardized = ((raw - self.mu) / self.sd).astype(np.float32)
        out = np.empty(len(standardized), dtype=np.int8)
        for i in range(0, len(standardized), 200_000):
            out[i:i + 200_000] = [self.index[n] for n in self.model.predict(standardized[i:i + 200_000])]
        return out


ROW_RULE = {'scDiffEq': 'primary', 'scDiffEq-valED': 'secondary', 'scDiffEq-swa': 'descriptive'}
LABELS = OUT / 'labels'
FATE = OUT / 'fate'


def row_candidate(row, seed):
    return read_json(OUT / 'select.json')['seeds'][str(seed)][ROW_RULE[row]]


def stage_classify(threads):
    sel = read_json(OUT / 'select.json')
    W = WF()
    test_rows, val_rows = W.fate_sources()
    rows = ['scDiffEq', 'scDiffEq-swa'] + (['scDiffEq-valED'] if sel['secondary_differs'] else [])
    clf = None
    LABELS.mkdir(parents=True, exist_ok=True)
    FATE.mkdir(parents=True, exist_ok=True)
    done = {}
    for row in rows:
        for s in SEEDS:
            cand = row_candidate(row, s)
            key = f'{cand}-s{s}'
            target = LABELS / f'{key}.npz'
            if not target.exists():
                clf = clf or S2xaClassifier(threads)
                d, _ = run_record(s)
                z = npz(d / f'samples-{cand}.npz')
                if not (np.array_equal(z['fate_test_rows'], test_rows) and np.array_equal(z['fate_val_rows'], val_rows)):
                    raise SystemExit(f'{key}: source rows differ from the fate sources')
                arrays = {}
                for kk, n in (('test_t4', len(test_rows)), ('test_t6', len(test_rows)), ('val_t4', len(val_rows)),
                              ('val_t6', len(val_rows))):
                    arrays[kk] = clf.labels(z[f'fate_{kk}']).reshape(n, K)
                arrays['t3_t6'] = clf.labels(z['t3_t6']).reshape(len(z['t3_rows']), K)
                np.savez_compressed(target, **arrays)
                fr = {kk: W.P2.counts6(arrays[kk].astype(np.int64), K) / K for kk in ('test_t4', 'test_t6', 'val_t4',
                                                                                      'val_t6')}
                np.savez_compressed(FATE / f'{key}-fate.npz', **fr)
                write_json(target.with_suffix('.json'), {
                    'utc': now(), 'candidate': cand, 'seed': s, 'labels_sha256': sha(target),
                    'fate_sha256': sha(FATE / f'{key}-fate.npz'), 'samples_sha256': sha(d / f'samples-{cand}.npz'),
                    'classifier': {'space': 's2xa', 'k': 20, 'atlas': 'atlas_main (88,390)', 'standardization': 'train split'},
                    'branch_share_test_t6': float(((W.P2.counts6(arrays['test_t6'].astype(np.int64), K) > 0).sum(1) >= 2).mean()),
                    'environment': env()})
                log(f'classified {key}')
            done[f'{row}|{s}'] = key
    write_json(OUT / 'classify.json', {'utc': now(), 'rows': done})


def scdiffeq_arrays(row, seed):
    key = f'{row_candidate(row, seed)}-s{seed}'
    rec = read_json(LABELS / f'{key}.json')
    if sha(FATE / f'{key}-fate.npz') != rec['fate_sha256']:
        raise SystemExit(f'{key}: fate arrays changed')
    return npz(FATE / f'{key}-fate.npz')


def x_round2_arrays(seed):
    """Round 2 of the model trained on scDiffEq's training pool (the self-coupling study's s2xaX view): its 64-sample
    labels of the same fate sources, six-class fractions."""
    W = WF()
    path = WOTFREE / 's2xaX' / 'labels' / f'D1-r2-s{seed}.npz'
    if sha(path) != read_json(path.with_suffix('.json'))['labels_sha256']:
        raise SystemExit(f'{path} changed')
    lab = npz(path)
    test_rows, val_rows = W.fate_sources()
    if lab['test_t6'].shape != (len(test_rows), K) or lab['val_t6'].shape != (len(val_rows), K):
        raise SystemExit('s2xaX labels: unexpected shape')
    return {k: W.P2.counts6(lab[k].astype(np.int64), K) / K for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


# ------------------------------------------------------------------------------------------------ task 2: collect / score

SDQ_ROWS = ('scDiffEq', 'scDiffEq-valED', 'scDiffEq-swa')
PRIMARY = 'scDiffEq'
COMPARE = ('D1-r2', 'WOT', 'L-e', 'PRESCIENT')
COMPARE2 = ('OT-CFM', 'PI-SDE', 'D1-r2-X')
LABEL = {'scDiffEq': 'scDiffEq (primary checkpoint: lowest validation loss)',
         'scDiffEq-valED': 'scDiffEq (secondary checkpoint: validation energy distance)',
         'scDiffEq-swa': 'scDiffEq (swa checkpoint, descriptive)', 'D1-r2': 'the model, round 2', 'WOT': 'WOT (default)',
         'L-e': 'the model, round 0', 'PRESCIENT': 'PRESCIENT', 'OT-CFM': 'OT-CFM', 'PI-SDE': 'PI-SDE',
         'D1-r2-X': 'the model, round 2 (same training pool as scDiffEq)'}


def active_rows():
    sel = read_json(OUT / 'select.json')
    return tuple(r for r in SDQ_ROWS if r != 'scDiffEq-valED' or sel['secondary_differs'])


def row_list(name, T):
    """[(seed, weinreb_calibrated result, arrays)] of a row at endpoint T."""
    Dm = WF().D()
    if name in SDQ_ROWS:
        out = []
        for s in SEEDS:
            a = scdiffeq_arrays(name, s)
            out.append((s, Dm.weinreb_calibrated(a, name, T, 'first'), a))
        return out
    if name == 'D1-r2-X':
        return [(s, Dm.weinreb_calibrated(x_round2_arrays(s), name, T, 'first'), x_round2_arrays(s)) for s in SEEDS]
    return [(s, Dm.weinreb_calibrated(a, name, T, 'first'), a) for s, a in AV1().row_arrays(name)]


def stage_collect():
    c_f = cf()
    Dm = WF().D()
    assign_col = read_json(ASSIGN / 'out' / 'collect.json')
    r24 = read_json(WOTFREE / 's2xaX' / 'out' / 'r24a-table.json')
    out = {'utc': now(), 'rows': {}}
    gate = {}
    for T in ENDS:
        day = f'day{int(T)}'
        c = Dm.weinreb_context('first', T)
        for name in active_rows() + COMPARE + COMPARE2:
            per = row_list(name, T)
            s_cal = np.mean([r['s_cal'] for _, r, _ in per], 0)
            s_raw = np.mean([r['s_raw'] for _, r, _ in per], 0)
            out['rows'].setdefault(name, {})[day] = {
                'calibrated_ig': c_f.paired_clone_test(c['g'] - s_cal, c['weights']),
                'uncalibrated_ig': c_f.paired_clone_test(c['g'] - s_raw, c['weights']),
                'per_seed_calibrated': [float((c['g'] - r['s_cal']).mean()) for _, r, _ in per],
                'tb': [r['tb'] for _, r, _ in per]}
            if name in COMPARE + ('OT-CFM', 'PI-SDE'):
                ref = assign_col['endpoints'][day]['rows'][name]['calibrated_ig']
                mine = out['rows'][name][day]['calibrated_ig']
                gate[f'{name}|{day}'] = max(abs(mine['estimate'] - ref['estimate']),
                                            *(abs(a - b) for a, b in zip(mine['ci95'], ref['ci95'])))
            v = out['rows'][name][day]['calibrated_ig']
            log(f'collect {day} {name}: calibrated IG {v["estimate"]:+.4f} [{v["ci95"][0]:+.4f}, {v["ci95"][1]:+.4f}]')
    for day in ('day6', 'day4'):
        ref = r24['cells'][day]['rows']['s2xaX:D1-r2']['cal']
        mine = out['rows']['D1-r2-X'][day]['calibrated_ig']
        gate[f'D1-r2-X|{day}|r24a'] = max(abs(mine['estimate'] - ref['estimate']),
                                          *(abs(a - b) for a, b in zip(mine['ci95'], ref['ci95'])))
    out['GT_rows_ig'] = {'max_abs_diff': gate, 'pass': all(v <= 1e-12 for v in gate.values()),
                         'note': 'per-cell scoring collect.json for D1-r2, WOT, L-e, PRESCIENT, OT-CFM, PI-SDE; '
                                 'self-coupling r24a-table.json (s2xaX:D1-r2, cal) for D1-r2-X'}
    out['environment'] = env()
    write_json(OUT / 'collect.json', out)
    if not out['GT_rows_ig']['pass']:
        raise SystemExit(f'GT-rows (IG) failed: {gate}')


def three_seed(lo, hi, per_seed):
    return AV1().reading(lo, hi, per_seed)


def stage_score(n_boot_dsc=None):
    A = AV1()
    c_f, E = cf(), ef()
    Dm = WF().D()
    n_boot_dsc = n_boot_dsc or E.N_BOOT_DECOMP
    ref_av = read_json(ASSIGN / 'out' / 'assign.json')
    ref_au = read_json(ASSIGN / 'out' / 'auroc.json')
    ref_dsc = read_json(ASSIGN / 'out' / 'resolution.json')
    out = {'utc': now(), 'n_permutations': N_PERM, 'endpoints': {}, 'gates': {}}
    gate = {}
    gated = COMPARE + ('OT-CFM', 'PI-SDE')
    for T in ENDS:
        tag, day = f't{int(T)}', f'day{int(T)}'
        c = Dm.weinreb_context('first', T)
        q, g, per, n, W, sel = c['q'], c['g'], c['per'], c['n'], c['weights'], c['sel']
        rows = {name: row_list(name, T) for name in active_rows() + COMPARE + COMPARE2}
        res = {name: {} for name in rows}
        scal = {name: {s: rr['s_cal'] for s, rr, _ in r} for name, r in rows.items()}
        smean = {name: np.mean(list(v.values()), 0) for name, v in scal.items()}
        for name in rows:
            res[name]['calibrated_ig'] = c_f.paired_clone_test(g - smean[name], W)
            res[name]['per_seed_ig'] = {str(s): float((g - v).mean()) for s, v in scal[name].items()}
        rng = np.random.default_rng([PERM_SEED, int(T)])
        perms = [rng.permutation(len(q)) for _ in range(N_PERM)]
        dmean, dseed = {}, {}
        for name, r in rows.items():
            plist = [rr['pcal'] for _, rr, _ in r]
            av, d = A.perm_detail(q, plist, g, per, perms)
            av['interval'] = c_f.paired_clone_test(d, W)
            dmean[name] = d
            dseed[name] = {}
            for s, rr, _ in r:
                avs, ds = A.perm_detail(q, [rr['pcal']], g, per, perms)
                dseed[name][s] = ds
                av.setdefault('per_seed', {})[str(s)] = avs['assignment_value']
            res[name]['assignment'] = av
            if name in gated:
                ref = ref_av['endpoints'][day]['rows'][name]
                gate[f'AV|{name}|{day}'] = max(abs(av['assignment_value'] - ref['assignment_value']),
                                               *(abs(x - y) for x, y in zip(av['interval']['ci95'], ref['interval']['ci95'])))
        K_ = c_f.K
        prior_p = (c['prior_hat'] * (K_ + c_f.PSEUDO * c['prior_hat'].shape[1]) - c_f.PSEUDO) / K_
        dec = {}
        for name, r in rows.items():
            items = [{'phat': rr['phat'], 'p': a[f'test_{tag}'][sel['src_index']]} for _, rr, a in r]
            dec[name] = A.decomposition_paired(items, sel, prior_p, n_boot_dsc)
            res[name]['dsc'] = {'estimate': dec[name]['log|dsc'][0], 'ci95': ci(dec[name]['log|dsc'][1]),
                                'mcb': dec[name]['log|mcb'][0], 'score': dec[name]['log|score'][0]}
            if name in gated:
                ref = ref_dsc['endpoints'][day]['rows'][name]['log|dsc']
                gate[f'DSC|{name}|{day}'] = max(abs(res[name]['dsc']['estimate'] - ref['estimate']),
                                                *(abs(x - y) for x, y in zip(res[name]['dsc']['ci95'], ref['ci95'])))
            log(f'score {day} {name}: IG {res[name]["calibrated_ig"]["estimate"]:+.4f} AV '
                f'{res[name]["assignment"]["assignment_value"]:+.4f} DSC {res[name]["dsc"]["estimate"]:.4f}')
        auc_boot = {}
        if T == 6.0:
            with np.load(c_f.OUT / 'evalset.npz') as ev:
                truth_all = ev['clone_neu_fraction'][ev['source_clone'][sel['src_index']]]
            fin = np.isfinite(truth_all)
            truth = truth_all[fin]
            label = (truth > 0.5).astype(int)
            bw = W[:, c['pos'][fin]]
            for name, r in rows.items():
                S = [A.neumo_scores(a['test_t6'])[sel['src_index']][fin] for _, _, a in r]
                r_seed = [float(c_f.weighted_pearson(x, truth, np.ones(len(x)))[0]) for x in S]
                a_seed = [c_f.auroc(label, x) for x in S]
                rb = np.mean([c_f.weighted_pearson(x, truth, bw) for x in S], 0)
                ab = np.mean([[c_f.auroc(label, x, bw[b]) for b in range(bw.shape[0])] for x in S], 0)
                auc_boot[name] = (rb, ab)
                r_ci, r_nan = ci_nan(rb)
                res[name]['neu_mo'] = {'auroc': float(np.mean(a_seed)), 'auroc_ci95': ci(ab), 'r': float(np.mean(r_seed)),
                                       'r_ci95': r_ci, 'r_undefined_resamples': r_nan,
                                       'n_sources': int(fin.sum()), 'n_neu_biased': int(label.sum()),
                                       'per_seed_auroc': {str(s): v for (s, _, _), v in zip(r, a_seed)},
                                       'per_seed_r': {str(s): v for (s, _, _), v in zip(r, r_seed)}}
                if name in gated:
                    ref = ref_au['rows'][name]
                    gate[f'AUROC|{name}'] = max(abs(res[name]['neu_mo']['auroc'] - ref['auroc']),
                                                abs(res[name]['neu_mo']['r'] - ref['r']),
                                                *(abs(x - y) for x, y in zip(res[name]['neu_mo']['auroc_ci95'], ref['auroc_ci95'])))
        comps = {}
        for X in active_rows():
            for Y in COMPARE + COMPARE2:
                pairs = A.pair_seeds([s for s, _, _ in rows[X]], [s for s, _, _ in rows[Y]])
                multi = pairs != [(None, None)]
                cell = {}
                t = c_f.paired_clone_test(smean[Y] - smean[X], W)
                ps = [float((scal[Y][b] - scal[X][a]).mean()) for a, b in pairs]
                cell['calibrated_ig'] = {'difference': t['estimate'], 'ci95': t['ci95'], 'per_seed': ps,
                                         'reading': three_seed(*t['ci95'], ps if multi else None)}
                t = c_f.paired_clone_test(dmean[X] - dmean[Y], W)
                ps = [float((dseed[X][a] - dseed[Y][b]).mean()) for a, b in pairs]
                cell['assignment_value'] = {'difference': t['estimate'], 'ci95': t['ci95'], 'per_seed': ps,
                                            'reading': three_seed(*t['ci95'], ps if multi else None)}
                dd = dec[X]['log|dsc'][1] - dec[Y]['log|dsc'][1]
                lo, hi = ci(dd)
                cell['dsc'] = {'difference': dec[X]['log|dsc'][0] - dec[Y]['log|dsc'][0], 'ci95': [lo, hi],
                               'reading': three_seed(lo, hi, None)}
                if T == 6.0:
                    for key, k in (('auroc', 1), ('r', 0)):
                        db = auc_boot[X][k] - auc_boot[Y][k]
                        (lo, hi), n_undef = ci_nan(db)
                        px = res[X]['neu_mo'][f'per_seed_{key}']
                        py = res[Y]['neu_mo'][f'per_seed_{key}']
                        ps = [float(px[str(a)] - py[str(b)]) for a, b in pairs]
                        cell[key] = {'difference': res[X]['neu_mo'][key] - res[Y]['neu_mo'][key], 'ci95': [lo, hi],
                                     'undefined_resamples': n_undef,
                                     'per_seed': ps, 'reading': three_seed(lo, hi, ps if multi else None)}
                comps[f'{X} - {Y}'] = cell
        out['endpoints'][day] = {'n_clones': int(n), 'n_sources': int(len(q)), 'rows': res, 'comparisons': comps}
    out['gates']['GT_rows'] = {'max_abs_diff': gate, 'pass': all(v <= 1e-12 for v in gate.values())}
    out['environment'] = env()
    write_json(OUT / 'score.json', out)
    log(f'score written; GT-rows pass {out["gates"]["GT_rows"]["pass"]}')
    if not out['gates']['GT_rows']['pass']:
        raise SystemExit(f'GT-rows failed: {gate}')


# ------------------------------------------------------------------------------------------------ task 2: population


def stage_population():
    """The population-table scorer with the scDiffEq clouds added; gate GT-pop: the population table's rows (t1.json of
    the figure-number step) reproduced."""
    fp = FP1()
    ctx = fp.table1_context(fp.T1_REP / 'representations.npz', fp.T1_REP / 'metadata.tsv')
    ET = ctx['ET']
    ref = read_json(FIGPREP / 'out' / 't1.json')
    sel = read_json(OUT / 'select.json')
    arms = {**fp.T1_REPRO, **fp.T1_NEW}
    src_rows = npz(INPUTS / 'sources.npz')['pop_rows']
    if not np.array_equal(src_rows, ctx['source_ids']):
        raise SystemExit('population sources differ from the scorer\'s sources')
    clouds = {}
    for row in active_rows():
        for s in SEEDS:
            cand = sel['seeds'][str(s)][ROW_RULE[row]]
            d, _ = run_record(s)
            z = npz(d / f'samples-{cand}.npz')
            clouds[(row, s)] = {T: z[f'pop_t{int(T)}'] for T in ctx['target_times']}
    rows, gate = {}, {}
    n_cut = {}
    for t in ctx['target_times']:
        target = ctx['targets'][t]
        sizes = [fp.load_cloud(f(s), t).shape[0] for f in arms.values() for s in SEEDS]
        sizes += [c[t].shape[0] for c in clouds.values()]
        n_cut[str(t)] = int(min(sizes + [target.shape[0]]))
        target_cut = ET.subsample(target, n_cut[str(t)], f'target|{t}')
        for arm, f in arms.items():
            for s in SEEDS:
                cloud = ctx['std'](fp.load_cloud(f(s), t))
                cut = ET.subsample(cloud, n_cut[str(t)], f'{arm}|{s}|{t}')
                m = fp.pop_metrics(cut, target_cut, s)
                rows[f'{arm}|{s}|{t}'] = m
                r0 = ref['rows'][f'{arm}|{s}|{t}']
                gate[f'{arm}|{s}|{t}'] = {k: abs(m[k] - r0[k]) for k in ('energy', 'mmd', 'variance_ratio')}
        for (row, s), c in clouds.items():
            cloud = ctx['std'](c[t].astype(np.float32))
            cut = ET.subsample(cloud, n_cut[str(t)], f'{row}|{s}|{t}')
            m = fp.pop_metrics(cut, target_cut, s)
            m['n_pred_available'] = int(cloud.shape[0])
            rows[f'{row}|{s}|{t}'] = m
            log(f'population {row} s{s} t{t}: E {m["energy"]:.5f} MMD {m["mmd"]:.6f} VR {m["variance_ratio"]:.3f}')
    gpass = all(v['energy'] <= 1e-9 and v['mmd'] <= 1e-6 and v['variance_ratio'] <= 1e-9 for v in gate.values())
    summary = {}
    names = list(arms) + list(active_rows())
    for a in names:
        for t in ctx['target_times']:
            vals = {k: [rows[f'{a}|{s}|{t}'][k] for s in SEEDS] for k in ('energy', 'mmd', 'variance_ratio')}
            summary[f'{a}|{t}'] = {k: {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)), 'per_seed': v}
                                   for k, v in vals.items()}
    pairs = {}
    for a in active_rows():
        for b in ('D1-r2', 'L-e', 'prescient-ev3', 'pisde', 'otcfm'):
            for t in ctx['target_times']:
                for k in ('energy', 'mmd'):
                    dvec = np.array(summary[f'{a}|{t}'][k]['per_seed']) - np.array(summary[f'{b}|{t}'][k]['per_seed'])
                    tt = fp.tint(dvec)
                    tt['reading'] = fp.seed_rule(tt)
                    pairs[f'{a} - {b}|{t}|{k}'] = tt
    out = {'utc': now(), 'n_cut': n_cut, 'rows': rows,
           'summary': summary, 'pairs': pairs,
           'GT_pop': {'max_abs_diff': {k: max(v[k] for v in gate.values()) for k in ('energy', 'mmd', 'variance_ratio')},
                      'rows_compared': len(gate), 'pass': bool(gpass)},
           'labels': {**fp.T1_LABEL, **{r: LABEL[r] for r in active_rows()}}, 'environment': env()}
    write_json(OUT / 'population.json', out)
    log(f'population written; GT-pop pass {gpass}')
    if not gpass:
        raise SystemExit('GT-pop failed')



# ------------------------------------------------------------------------------------------------ task 3

FATES10 = ('Baso', 'Ccr7_DC', 'Eos', 'Erythroid', 'Lymphoid', 'Mast', 'Meg', 'Monocyte', 'Neutrophil', 'pDC')
T3_BOOT, T3_SEED = 2000, 20261011


def short_hash(items):
    return hashlib.sha256(','.join(items).encode()).hexdigest()[:16]


def fobs_labels():
    """F_obs rebuilt from our clone matrix and annotations (as for the fate-prediction reference): for every barcoded
    day-2 cell whose clone has a non-undifferentiated day-4 / day-6 cell, the first maximum of the ten fates; gates
    against the official F_obs fingerprints and the 859 index list."""
    from scipy.io import mmread
    W = WF()
    c_f = cf()
    meta = W.metadata()
    t = meta['time'].astype(float).to_numpy()
    names = meta['cell_type'].astype(str).to_numpy()
    M = mmread(str(c_f.MTX)).tocsr()
    per_row = np.diff(M.indptr)
    if M.shape[0] != len(meta) or per_row.max() > 1:
        raise SystemExit('clone matrix shape / multiplicity')
    clone = np.full(len(meta), -1, dtype=np.int64)
    clone[np.repeat(np.arange(len(meta)), per_row)] = M.indices
    fine = np.array([c_f.CELLTYPES.index(x) for x in names], dtype=np.int64)
    cols = [c_f.CELLTYPES.index(f) for f in FATES10]
    bc = clone >= 0
    late = np.isin(t, [4.0, 6.0]) & bc
    C = np.zeros((M.shape[1], len(c_f.CELLTYPES)), dtype=np.int64)
    np.add.at(C, (clone[late], fine[late]), 1)
    fate46 = C[:, cols]
    d2 = np.where(np.isclose(t, 2.0) & bc)[0]
    rows = d2[fate46[clone[d2]].sum(1) > 0]
    lab = fate46[clone[rows]].argmax(1)
    ref = read_json(REF859)
    gates = {'F_obs_index': short_hash(map(str, sorted(rows.tolist()))) == ref['F_obs']['index_hash'],
             'F_obs_labels': short_hash(f'{r}:{FATES10[l]}' for r, l in sorted(zip(rows.tolist(), lab.tolist())))
             == ref['F_obs']['label_hash']}
    label = dict(zip(rows.tolist(), lab.tolist()))
    t3 = np.array(ref['subsets']['unique_test.all_fates']['index'], dtype=np.int64)
    gates['t3_in_F_obs'] = bool(all(r in label for r in t3.tolist()))
    counts = dict(zip(FATES10, np.bincount([label[r] for r in t3.tolist()], minlength=10).tolist()))
    gates['t3_label_counts'] = counts == ref['subsets']['unique_test.all_fates']['label_counts']
    return t3, np.array([label[r] for r in t3.tolist()]), clone[t3], gates, cols


def pred_from_counts(counts11, cols):
    """The authors' rule: drop Undifferentiated; first maximum of the ten fates; -1 (Undifferentiated, never correct) when
    no mass is left."""
    c10 = counts11[:, cols]
    pred = c10.argmax(1)
    pred[c10.sum(1) <= 0] = -1
    return pred


def counts11_of(labels, n_classes):
    out = np.zeros((labels.shape[0], n_classes), dtype=np.float64)
    for k in range(n_classes):
        out[:, k] = (labels == k).sum(1)
    return out


def wot_fine_t6():
    """WOT (default) day-6 mass per fine class for the 5,650 test day-2 sources: the self-coupling study's diagnostic
    chain (P2.wot_chain on the test context, raw adapted-space coordinates, KEGG growth, the WOT draws) with fine
    instead of coarse annotations; gate: folding the fine classes reproduces wot-diag.npz test_t6 (exported sources) to
    1e-12."""
    W = WF()
    mods = W.M()
    diag = mods['diag']
    c_f = cf()
    params = diag.PARAMETERS['wot']
    ctx = diag.Context()
    g = ctx.growth()
    X = W.rep_array().astype(np.float64)
    src = np.asarray(ctx.test_rows)
    d4 = np.sort(np.random.default_rng(W.WOT_DRAW_SEEDS[0]).choice(ctx.pool4, W.WOT_DRAWS, replace=False))
    d6 = np.sort(np.random.default_rng(W.WOT_DRAW_SEEDS[1]).choice(ctx.pool6, W.WOT_DRAWS, replace=False))
    chain = W.P2.wot_chain(X, src, d4, d6, g, params)
    nf = len(c_f.CELLTYPES)
    onehot = np.zeros((len(d6), nf))
    onehot[np.arange(len(d6)), ctx.fine[d6]] = 1.0
    f6 = chain['cond_26'] @ onehot
    f6 = f6 / f6.sum(1, keepdims=True)
    fold = np.stack([f6[:, c_f.FINE_TO_COARSE == k].sum(1) for k in range(len(c_f.CLASSES))], 1)
    base = W.fixed_arrays('WOT')['test_t6']
    diff = float(np.abs(fold[ctx.source_pos] - base).max())
    return src, f6, diff


def boot_acc(correct, w):
    """correct: (n,) per-cell values; w: (B, n) cell weights of the clone resamples -> (B,) weighted means."""
    return (w * correct[None, :]).sum(1) / w.sum(1)


def stage_t3():
    W = WF()
    t3, lab, clone_t3, gates, cols = fobs_labels()
    test_rows, val_rows = W.fate_sources()
    pos_test = {r: i for i, r in enumerate(np.asarray(test_rows).tolist())}
    ov = np.array([i for i, r in enumerate(t3.tolist()) if r in pos_test])
    ov_test_pos = np.array([pos_test[t3[i]] for i in ov])
    nf = len(cf().CELLTYPES)
    sel = read_json(OUT / 'select.json')
    preds = {}                                         # name -> {seed: pred over the 859 (or the overlap)}
    for row in active_rows():
        preds[row] = {}
        for s in SEEDS:
            key = f'{sel["seeds"][str(s)][ROW_RULE[row]]}-s{s}'
            labz = npz(LABELS / f'{key}.npz')
            preds[row][s] = pred_from_counts(counts11_of(labz['t3_t6'].astype(np.int64), nf), cols)
    for row in ('D1-r2', 'L-e'):
        preds[row] = {}
        for s in SEEDS:
            path = WOTFREE / 's2xa' / 'labels' / f'{row}-s{s}.npz'
            if sha(path) != read_json(path.with_suffix('.json'))['labels_sha256']:
                raise SystemExit(f'{path} changed')
            lt = npz(path)['test_t6'].astype(np.int64)[ov_test_pos]
            pr = np.full(len(t3), -2)
            pr[ov] = pred_from_counts(counts11_of(lt, nf), cols)
            preds[row][s] = pr
    src, f6, wdiff = wot_fine_t6()
    gates['GT_wot_fine'] = {'max_abs_diff': wdiff, 'pass': wdiff <= 1e-12}
    pos_src = {r: i for i, r in enumerate(src.tolist())}
    pw = np.full(len(t3), -2)
    pw[ov] = pred_from_counts(f6[[pos_src[t3[i]] for i in ov]], cols)
    preds['WOT'] = {None: pw}
    neu, mono = FATES10.index('Neutrophil'), FATES10.index('Monocyte')
    maj159 = int(np.bincount(lab[ov], minlength=10).argmax())
    preds['const-Neutrophil'] = {None: np.full(len(t3), neu)}
    preds['const-Monocyte'] = {None: np.full(len(t3), mono)}
    preds['const-majority-159'] = {None: np.full(len(t3), maj159)}
    # clone resamples (the same for every row)
    def resample_weights(clones):
        u, inv = np.unique(clones, return_inverse=True)
        rng = np.random.default_rng(T3_SEED)
        draws = rng.integers(0, len(u), size=(T3_BOOT, len(u)))
        wc = np.zeros((T3_BOOT, len(u)))
        np.add.at(wc, (np.repeat(np.arange(T3_BOOT), len(u)), draws.ravel()), 1.0)
        return wc[:, inv], len(u)
    out = {'utc': now(), 'gates': gates, 'n_859': int(len(t3)), 'n_overlap': int(len(ov)),
           'overlap_note': '859 cells inside our 939 exported day-2 test sources', 'majority_159': FATES10[maj159],
           'label_counts_overlap': dict(zip(FATES10, np.bincount(lab[ov], minlength=10).tolist())), 'sets': {}}
    sets = {'overlap': ov, 'all859': np.arange(len(t3))}
    for set_name, idx in sets.items():
        w, n_cl = resample_weights(clone_t3[idx])
        names = [n for n in preds if set_name == 'overlap' or n in active_rows() + ('const-Neutrophil', 'const-Monocyte')]
        corr = {}
        res = {}
        for name in names:
            per = {s: (p[idx] == lab[idx]).astype(np.float64) for s, p in preds[name].items()}
            if any((p[idx] == -2).any() for p in preds[name].values()):
                raise SystemExit(f'{name}: no prediction for some {set_name} cells')
            mean_c = np.mean(list(per.values()), 0)
            corr[name] = per
            b = boot_acc(mean_c, w)
            res[name] = {'accuracy': float(mean_c.mean()), 'ci95': ci(b),
                         'per_seed': {str(s): float(v.mean()) for s, v in per.items()},
                         'undifferentiated_predictions': {str(s): int((p[idx] == -1).sum()) for s, p in preds[name].items()}}
        comps = {}
        lhs = [r for r in active_rows()] + (['D1-r2'] if set_name == 'overlap' else [])
        for X in lhs:
            for Y in names:
                if Y == X or (X == 'D1-r2' and Y != 'WOT') or (X in active_rows() and Y in active_rows()):
                    continue
                sx, sy = list(corr[X]), list(corr[Y])
                pairs = AV1().pair_seeds(sx, sy)
                multi = pairs != [(None, None)]
                d = np.mean(list(corr[X].values()), 0) - np.mean(list(corr[Y].values()), 0)
                lo, hi = ci(boot_acc(d, w))
                ps = [float((corr[X][a] - corr[Y][b]).mean()) for a, b in pairs]
                comps[f'{X} - {Y}'] = {'difference': float(d.mean()), 'ci95': [lo, hi], 'per_seed': ps,
                                       'reading': three_seed(lo, hi, ps if multi else None)}
        out['sets'][set_name] = {'n_cells': int(len(idx)), 'n_clones': int(n_cl), 'rows': res, 'comparisons': comps}
        log(f't3 {set_name} (n={len(idx)}): ' + ', '.join(f'{k} {v["accuracy"]:.3f}' for k, v in res.items()))
    conf = {}
    for s in SEEDS:
        p = preds[PRIMARY][s]
        m = np.zeros((10, 11), dtype=int)
        for a, b in zip(lab, p):
            m[a, b if b >= 0 else 10] += 1
        conf[str(s)] = {'rows_labels': list(FATES10), 'cols_predicted': list(FATES10) + ['Undifferentiated'],
                        'counts': m.tolist()}
    out['confusion_all859_primary'] = conf
    mean859 = out['sets']['all859']['rows'][PRIMARY]['accuracy']
    out['reading_R3_repro'] = ('reproduces' if 0.496 <= mean859 <= 0.600 else 'below' if mean859 < 0.496 else 'above')
    out['environment'] = env()
    write_json(OUT / 't3.json', out)
    if not (gates['F_obs_index'] and gates['F_obs_labels'] and gates['t3_in_F_obs'] and gates['t3_label_counts']
            and gates['GT_wot_fine']['pass']):
        raise SystemExit(f't3 gates failed: {gates}')




# ------------------------------------------------------------------------------------------------ released (post hoc)

RELEASED = ROOT / 'released'
RELEASED_COMMIT = '0c630b3d2c8e71df2ce65f02b4f70c52b0948711'


def stage_released():
    """Post hoc, descriptive (not part of the scored comparison): the authors' released LARRY fate-prediction runs
    (scdiffeq-analyses v0.1.0rc0 manuscript/models/LARRY.fate_prediction: the Supplementary Fig. 8 sweep, 13
    velocity-ratio targets x 5 seeds; per-checkpoint accuracy.csv, hparams.yaml; metrics.csv of the five Rv 2.5 runs),
    downloaded from the repository at the cited commit into $SCDIFFEQ_ROOT/released (files/<version>__...hparams.yaml,
    files/<version>__<...>__<checkpoint>__...accuracy.csv, metrics-v<n>.csv).  Test accuracy (unique_test.all_fates,
    the 859 cells) of each run's checkpoint under: the authors' rule (highest unique_train.all_fates accuracy, ties:
    last name), our primary rule (lowest epoch_validation_loss; Rv 2.5 runs only, from metrics.csv), the swa checkpoint
    (on_train_end) and the mean over the kept epoch checkpoints."""
    import re
    import statistics as st
    import pandas as pd
    files = RELEASED / 'files'
    acc, hp = {}, {}
    for f in sorted(files.iterdir()):
        v = f.name.split('__')[0]
        if f.name.endswith('hparams.yaml'):
            txt = f.read_text()
            m = re.search(r'velocity_ratio_params:\s*\n\s*enforce:\s*([\d.]+)\s*\n\s*method:\s*\w+\s*\n\s*target:\s*([\d.e+-]+)', txt)
            hp[v] = {'enforce': float(m.group(1)), 'target': float(m.group(2))}
        elif f.name.endswith('accuracy.csv'):
            d = dict(line.split(',') for line in f.read_text().splitlines()[1:])
            acc.setdefault(v, {})[f.name.split('__')[2]] = {k: float(x) for k, x in d.items()}
    groups = {}
    for v in sorted(acc, key=lambda x: int(x.split('_')[1])):
        groups.setdefault(f'{hp[v]["target"]}|{hp[v]["enforce"]}', []).append(v)
    out = {'utc': now(), 'source': f'scDiffEq/scdiffeq-analyses@{RELEASED_COMMIT} manuscript/models/LARRY.fate_prediction',
           'note': 'post hoc, descriptive', 'groups': {}}
    for key, vs in groups.items():
        rows = []
        for v in vs:
            cks = acc[v]
            tb = max(cks.items(), key=lambda kv: (kv[1]['unique_train.all_fates'], kv[0]))
            kept = [c for c in cks if c.startswith('epoch_')]
            row = {'version': v, 'authors_rule_ckpt': tb[0], 'authors_rule_test': tb[1]['unique_test.all_fates'],
                   'swa_test': next((cks[c]['unique_test.all_fates'] for c in cks if c.startswith('on_train_end')), None),
                   'kept_mean_test': st.mean(cks[c]['unique_test.all_fates'] for c in kept) if kept else None}
            mpath = RELEASED / f'metrics-v{v.split("_")[1]}.csv'
            if mpath.exists():
                m = pd.read_csv(mpath)
                vl = m[['epoch', 'epoch_validation_loss']].dropna()
                e = int(vl.loc[vl['epoch_validation_loss'].idxmin(), 'epoch'])
                hit = [c for c in kept if c.startswith(f'epoch_{e}.')]
                row.update({'min_val_epoch': e, 'min_val_ckpt': hit[0] if hit else None,
                            'min_val_test': cks[hit[0]]['unique_test.all_fates'] if hit else None,
                            'metrics_sha256': sha(mpath)})
            rows.append(row)
        summ = {}
        for k in ('authors_rule_test', 'swa_test', 'kept_mean_test', 'min_val_test'):
            vals = [r[k] for r in rows if r.get(k) is not None]
            if vals:
                summ[k] = {'mean': st.mean(vals), 'sd': st.stdev(vals) if len(vals) > 1 else None, 'n': len(vals)}
        out['groups'][key] = {'summary': summ, 'rows': rows}
    write_json(OUT / 'released.json', out)
    g = out['groups']['2.5|100.0']['summary']
    log('released Rv 2.5: ' + ', '.join(f'{k} {v["mean"]:.4f} +/- {v["sd"]:.4f}' for k, v in g.items()))


# ------------------------------------------------------------------------------------------------ report


def f3(x, sign=True):
    return 'n/a' if x is None else (f'{x:+.3f}' if sign else f'{x:.3f}')


def iv(c, sign=True):
    return f'[{f3(c[0], sign)}, {f3(c[1], sign)}]'


def stage_report():
    """results.json (the readings) and results.md (tables) from select / score / population / t3."""
    sel = read_json(OUT / 'select.json')
    sc = read_json(OUT / 'score.json')
    pop = read_json(OUT / 'population.json')
    t3 = read_json(OUT / 't3.json')
    col = read_json(OUT / 'collect.json')
    rows_all = active_rows() + COMPARE + COMPARE2
    res = {'utc': now(), 'readings': {}, 'gates': {
        'GT_best': sel['GT_best'], 'GT_rows_ig': col['GT_rows_ig']['pass'], 'GT_rows': sc['gates']['GT_rows']['pass'],
        'GT_pop': pop['GT_pop']['pass'], 'GT_t3': t3['gates']}}
    d6 = sc['endpoints']['day6']
    r2 = {}
    for Y in COMPARE + COMPARE2:
        cmp_ = d6['comparisons'][f'{PRIMARY} - {Y}']
        r2[Y] = {m: cmp_[m]['reading'] for m in ('calibrated_ig', 'assignment_value', 'auroc', 'r', 'dsc')}
    res['readings']['R2_day6'] = r2
    res['readings']['R2_day4'] = {Y: {m: sc['endpoints']['day4']['comparisons'][f'{PRIMARY} - {Y}'][m]['reading']
                                      for m in ('calibrated_ig', 'assignment_value', 'dsc')} for Y in COMPARE + COMPARE2}
    ig = d6['rows'][PRIMARY]['calibrated_ig']
    res['readings']['scDiffEq_vs_prior_day6'] = 'above the prior' if ig['ci95'][0] > 0 else 'not above the prior'
    res['readings']['R3_overlap'] = {k: v['reading'] for k, v in t3['sets']['overlap']['comparisons'].items()}
    res['readings']['R3_all859'] = {k: v['reading'] for k, v in t3['sets']['all859']['comparisons'].items()}
    res['readings']['R3_repro'] = t3['reading_R3_repro']
    write_json(OUT / 'results.json', res)
    L = ['# scDiffEq results (generated by experiments.baselines.scdiffeq report)', '']
    L += ['## Task 2: our protocol, day 6 (230 test clones, 250 sources)', '',
          '| row | calibrated IG [95%] | per seed | assignment value [95%] (p) | Neu/Mo AUROC [95%] | Pearson r [95%] | DSC [95%] | day-6 energy distance (mean +/- SD) |',
          '|---|---:|---|---:|---:|---:|---:|---:|']
    pop_key = {'D1-r2': 'D1-r2', 'L-e': 'L-e', 'PRESCIENT': 'prescient-ev3', 'PI-SDE': 'pisde', 'OT-CFM': 'otcfm'}
    for name in rows_all:
        r = d6['rows'][name]
        av = r['assignment']
        nm = r.get('neu_mo', {})
        pk = name if name in active_rows() else pop_key.get(name)
        e = pop['summary'].get(f'{pk}|6.0', {}).get('energy') if pk else None
        es = f'{e["mean"]:.3f} +/- {e["sd"]:.3f}' if e else 'n/a'
        L.append(f'| {LABEL[name]} | {f3(r["calibrated_ig"]["estimate"])} {iv(r["calibrated_ig"]["ci95"])} | '
                 + ' / '.join(f3(v) for v in r['per_seed_ig'].values()) + f' | {f3(av["assignment_value"])} '
                 f'{iv(av["interval"]["ci95"])} (p {av["p_informative"]:.3f}) | {f3(nm.get("auroc"), False)} '
                 f'{iv(nm.get("auroc_ci95", [None, None]), False)} | {f3(nm.get("r"))} {iv(nm.get("r_ci95", [None, None]))}'
                 + (f' ({nm["r_undefined_resamples"]} undefined)' if nm.get('r_undefined_resamples') else '') + ' | '
                 f'{f3(r["dsc"]["estimate"], False)} {iv(r["dsc"]["ci95"], False)} | {es} |')
    L += ['', '| contrast (day 6) | calibrated IG diff [95%] (per seed) reading | AV diff | AUROC diff | r diff | DSC diff |',
          '|---|---|---|---|---|---|']
    for X in active_rows():
        for Y in COMPARE + COMPARE2:
            c = d6['comparisons'][f'{X} - {Y}']
            cell = lambda m: f'{f3(c[m]["difference"])} {iv(c[m]["ci95"])} {c[m]["reading"]}'      # noqa: E731
            ps = ' / '.join(f3(v) for v in c['calibrated_ig']['per_seed'])
            L.append(f'| {X} - {Y} | {f3(c["calibrated_ig"]["difference"])} {iv(c["calibrated_ig"]["ci95"])} ({ps}) '
                     f'{c["calibrated_ig"]["reading"]} | {cell("assignment_value")} | {cell("auroc")} | {cell("r")} | {cell("dsc")} |')
    d4 = sc['endpoints']['day4']
    L += ['', '## Task 2: day 4 (secondary endpoint)', '',
          '| row | calibrated IG [95%] | assignment value [95%] | DSC [95%] | day-4 energy distance |', '|---|---:|---:|---:|---:|']
    for name in rows_all:
        r = d4['rows'][name]
        pk = name if name in active_rows() else pop_key.get(name)
        e = pop['summary'].get(f'{pk}|4.0', {}).get('energy') if pk else None
        es = f'{e["mean"]:.3f} +/- {e["sd"]:.3f}' if e else 'n/a'
        L.append(f'| {LABEL[name]} | {f3(r["calibrated_ig"]["estimate"])} {iv(r["calibrated_ig"]["ci95"])} | '
                 f'{f3(r["assignment"]["assignment_value"])} {iv(r["assignment"]["interval"]["ci95"])} | '
                 f'{f3(r["dsc"]["estimate"], False)} {iv(r["dsc"]["ci95"], False)} | {es} |')
    L += ['', '| contrast (day 4) | calibrated IG diff | AV diff | DSC diff |', '|---|---|---|---|']
    for X in active_rows():
        for Y in COMPARE + COMPARE2:
            c = d4['comparisons'][f'{X} - {Y}']
            L.append(f'| {X} - {Y} | ' + ' | '.join(f'{f3(c[m]["difference"])} {iv(c[m]["ci95"])} {c[m]["reading"]}'
                                                   for m in ('calibrated_ig', 'assignment_value', 'dsc')) + ' |')
    L += ['', '## Task 2: checkpoints (select.json)', '', '| seed | candidate | epoch | epoch_validation_loss | val ED day 6 | val ED day 4 |',
          '|---|---|---:|---:|---:|---:|']
    for s, v in sel['seeds'].items():
        for n_, c in v['candidates'].items():
            tag = ' (primary)' if n_ == v['primary'] else ''
            tag += ' (secondary)' if n_ == v['secondary'] else ''
            vl = c['epoch_validation_loss']
            L.append(f'| {s} | {n_}{tag} | {c["epoch"]} | {"n/a" if vl is None else f"{vl:.4f}"} | '
                     f'{c["val_energy"]["6.0"]:.4f} | {c["val_energy"]["4.0"]:.4f} |')
    L += ['', '## Task 3: 10-class dominant-fate top-1 accuracy', '']
    for set_name, title in (('overlap', 'the 859 cells inside our test sources'), ('all859', 'all 859 cells')):
        st = t3['sets'][set_name]
        L += [f'### {title} (n = {st["n_cells"]}, {st["n_clones"]} clones)', '', '| row | accuracy [95%] | per seed |',
              '|---|---:|---|']
        for k, v in st['rows'].items():
            L.append(f'| {LABEL.get(k, k)} | {v["accuracy"]:.3f} {iv(v["ci95"], False)} | '
                     + ' / '.join(f'{x:.3f}' for x in v['per_seed'].values()) + ' |')
        L += ['', '| contrast | difference [95%] (per seed) | reading |', '|---|---|---|']
        for k, v in st['comparisons'].items():
            L.append(f'| {k} | {f3(v["difference"])} {iv(v["ci95"])} (' + ' / '.join(f3(x) for x in v['per_seed'])
                     + f') | {v["reading"]} |')
        L.append('')
    L.append(f'Reproduction reading (all 859, published base model 0.548 +/- 0.026): {t3["reading_R3_repro"]}')
    (OUT / 'results.md').write_text('\n'.join(L) + '\n')
    log('report written')



# ------------------------------------------------------------------------------------------------ figure


def stage_figure():
    """One four-panel summary figure: A day-6 IG, B day-6 population energy distance, C 10-class accuracy on the 159
    cells, D scDiffEq validation loss per seed (references in gray; every row named on the axis)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sc = read_json(OUT / 'score.json')
    pop = read_json(OUT / 'population.json')
    t3 = read_json(OUT / 't3.json')
    sel = read_json(OUT / 'select.json')
    blue, orange, aqua, gray, ink = '#2a78d6', '#eb6834', '#1baf7a', '#8a8984', '#0b0b0b'
    colour = {'scDiffEq': blue, 'scDiffEq-swa': blue, 'D1-r2': orange, 'D1-r2-X': orange, 'L-e': orange, 'WOT': aqua}
    name = {'scDiffEq': 'scDiffEq', 'scDiffEq-swa': 'scDiffEq (swa ckpt)', 'D1-r2': 'the model, round 2',
            'D1-r2-X': 'round 2, same pool', 'L-e': 'the model, round 0', 'WOT': 'WOT (default)', 'PRESCIENT': 'PRESCIENT',
            'PI-SDE': 'PI-SDE', 'OT-CFM': 'OT-CFM', 'const-Neutrophil': 'constant: Neutrophil',
            'const-Monocyte': 'constant: Monocyte'}
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': '#b5b4ae', 'axes.labelcolor': ink, 'xtick.color': '#52514e',
                         'ytick.color': ink, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), constrained_layout=True)

    def dots(ax, rows, get, xlabel, zero=None):
        for i, r in enumerate(rows):
            est, lo, hi = get(r)
            c = colour.get(r, gray)
            ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle='round', zorder=2)
            ax.plot(est, i, 'o', ms=7, color=c, mec='#fcfcfb', mew=2, zorder=3)
        ax.set_yticks(range(len(rows)), [name[r] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        if zero is not None:
            ax.axvline(zero, color='#b5b4ae', lw=1, ls='--', zorder=1)
        ax.grid(axis='x', color='#ecebe7', lw=0.8)
        ax.set_axisbelow(True)

    d6 = sc['endpoints']['day6']['rows']
    rows_a = ['scDiffEq', 'scDiffEq-swa', 'D1-r2', 'D1-r2-X', 'WOT', 'L-e', 'PRESCIENT', 'PI-SDE', 'OT-CFM']
    dots(axes[0, 0], rows_a, lambda r: (d6[r]['calibrated_ig']['estimate'], *d6[r]['calibrated_ig']['ci95']),
         'information gain at day 6 (nats per relative; 95% clone bootstrap)', zero=0.0)
    axes[0, 0].set_title('A  Fate prediction, our protocol (250 sources, 230 test clones)', loc='left', fontsize=9)
    key = {'scDiffEq': 'scDiffEq', 'scDiffEq-swa': 'scDiffEq-swa', 'D1-r2': 'D1-r2', 'L-e': 'L-e',
           'PRESCIENT': 'prescient-ev3', 'PI-SDE': 'pisde', 'OT-CFM': 'otcfm'}
    rows_b = ['scDiffEq', 'scDiffEq-swa', 'D1-r2', 'L-e', 'PRESCIENT', 'PI-SDE', 'OT-CFM']

    def eb(r):
        e = pop['summary'][f'{key[r]}|6.0']['energy']
        return e['mean'], max(e['mean'] - e['sd'], 1e-3), e['mean'] + e['sd']
    dots(axes[0, 1], rows_b, eb, 'energy distance at day 6 (mean +/- SD, 3 seeds; log scale)')
    axes[0, 1].set_xscale('log')
    axes[0, 1].set_title('B  Population fit (population-table scorer)', loc='left', fontsize=9)
    ov = t3['sets']['overlap']['rows']
    rows_c = ['scDiffEq', 'scDiffEq-swa', 'D1-r2', 'L-e', 'WOT']
    dots(axes[1, 0], rows_c, lambda r: (ov[r]['accuracy'], *ov[r]['ci95']),
         '10-class dominant-fate top-1 accuracy (95% clone bootstrap)')
    for cname, ls in (('const-Neutrophil', '--'), ('const-Monocyte', ':')):
        axes[1, 0].axvline(ov[cname]['accuracy'], color=gray, lw=1.2, ls=ls)
        axes[1, 0].text(ov[cname]['accuracy'], -0.45, name[cname] + ' ', color='#52514e', fontsize=7,
                        rotation=90, va='top', ha='right' if cname == 'const-Monocyte' else 'left')
    axes[1, 0].set_title(f'C  scDiffEq\'s own metric, {t3["n_overlap"]} of its 859 cells (our test sources)',
                         loc='left', fontsize=9)
    axes[1, 0].set_ylim(len(rows_c) - 0.5, -1.6)
    ax = axes[1, 1]
    for s, ls in zip(SEEDS, ('-', '--', ':')):
        cur = sel['seeds'][str(s)]['loss_curve_50']
        x = [(r['epochs'][0] + r['epochs'][1]) / 2 for r in cur]
        y = [r['val_median'] for r in cur]
        ax.plot(x, y, ls, color=blue, lw=2, label=f'seed {s}')
        b = sel['seeds'][str(s)]['candidates']['best']
        ax.plot(b['epoch'], b['epoch_validation_loss'], 'o', ms=7, color=blue, mec='#fcfcfb', mew=2)
    ax.axvline(600, color='#b5b4ae', lw=1, ls='--')
    ax.text(600, ax.get_ylim()[1], ' learning rate x 0.1', color='#52514e', fontsize=7, va='top')
    ax.set_xlabel('epoch')
    ax.set_ylabel('validation Sinkhorn loss (50-epoch median)')
    ax.legend(frameon=False, fontsize=7)
    ax.grid(color='#ecebe7', lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title('D  scDiffEq validation loss (dots: selected epochs)', loc='left', fontsize=9)
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'fig-scdiffeq-v1.{ext}', dpi=200)
    log('figure written')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['prep', 'select', 'classify', 'collect', 'score', 'population', 't3', 'report',
                                       'released', 'figure'])
    ap.add_argument('--threads', type=int, default=int(os.environ.get('NTHREADS', '2')))
    args = ap.parse_args()
    with limit_threads(args.threads):
        if args.stage == 'prep':
            stage_prep()
        elif args.stage == 'select':
            stage_select()
        elif args.stage == 'classify':
            stage_classify(args.threads)
        elif args.stage == 'collect':
            stage_collect()
        elif args.stage == 'score':
            stage_score()
        elif args.stage == 'population':
            stage_population()
        elif args.stage == 't3':
            stage_t3()
        elif args.stage == 'report':
            stage_report()
        elif args.stage == 'released':
            stage_released()
        elif args.stage == 'figure':
            stage_figure()


if __name__ == '__main__':
    main()
