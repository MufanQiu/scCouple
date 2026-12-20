"""Shared paths and helpers of the population forecast maps (Veres, ZESTA, LARRY) and the CellTag-multi maps
(exploratory; reads the forecasting and fate workspaces, writes only below the explore root).

Population forecasts are read exactly as the joint scorer of the forecasting step read them: the links in
<forecasting workspace>/joint/inputs/<bench>/<arm>/seed<s> (sources.json records the sha256 of every predictions.npz),
raw model coordinates, standardised with the scorer's rule (forecasting.unified_evaluator): mean and std of all
training-split cells of the benchmark, std floored at 1e-6, float32.

Outputs go to <explore root>/pass2/{inputs,out,tables}; the explore root defaults to
paths.work('main_chain_exports', 'record', 'explore') (overridden by the environment variable CFMAIN_EXPLORE).
"""
import hashlib
import json
import os
import re
import time
import zlib
from pathlib import Path

import numpy as np
import sklearn

from experiments.common import paths
from experiments.common.io import read_json

# brute-force neighbour searches work in chunks of this many MiB (sklearn default 1024): keeps the jobs within a few GiB
sklearn.set_config(working_memory=256)

D = paths.work('forecasting')                         # workspace of the population forecasting step
F = paths.work('fate')                                # workspace of the per-cell fate pipeline
HERE = Path(__file__).resolve().parent
P2 = Path(os.environ.get('CFMAIN_EXPLORE', str(paths.work('main_chain_exports', 'record', 'explore')))) / 'pass2'
P1 = P2.parent / 'pass1'
INP, OUT, TAB = P2 / 'inputs', P2 / 'out', P2 / 'tables'
REPS = D / 'space' / 'tier1ws' / 'reps' / 'n2nxe128'     # states of veres, zestaspatial and weinreb (training view)
JOINT = D / 'joint'

# Rows of the population figure (the registered long-horizon methods) with the joint scorer's arm names.
ARMS = (('Chreode pretrained', 'PT-SL-s2xe+'), ('Chreode from scratch', 'E-S-s2xe'), ('OT-CFM', 'otcfm'),
        ('OT-MFM', 'otmfm'), ('WFR-MFM', 'wfrmfm_reimplementation'), ('PI-SDE', 'pisde'), ('PRESCIENT', 'prescient'))
CHREODE = ('Chreode pretrained', 'Chreode from scratch')
SEEDS = (0, 1, 2)
NB = 60                                                     # density grid bins per axis (as map analysis C of pass 1)


def arm_key(bench, key):
    """The joint scorer's arm name of a row of ARMS on a benchmark (the row's own key on every benchmark)."""
    return key


def log(tag, msg):
    print(f'[{tag} {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value):
    Path(path).write_text(json.dumps(clean(value), indent=1) + '\n')


def env_info():
    import sklearn
    import pandas as pd
    return {'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__,
            'threads': os.environ.get('OMP_NUM_THREADS'), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
            'host': os.uname().nodename, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}


def tv(p, q):
    return 0.5 * np.abs(np.asarray(p, float) - np.asarray(q, float)).sum(-1)


def scorer_stats(Z, split):
    """The forecasting evaluator's standardisation: mean and std of all training-split rows, std floored at 1e-6,
    float32."""
    tr = np.where(split == 'train')[0]
    mu = Z[tr].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(Z[tr].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mu, sd


def scorer_cut(x, n, tag):
    """The forecasting evaluator's subsample: a fixed CRC32-seeded subsample of n rows (the scorer's common-size cut)."""
    if x.shape[0] <= n:
        return x
    rng = np.random.default_rng(zlib.crc32(f'table1-cut|{tag}'.encode()))
    return x[np.sort(rng.choice(x.shape[0], n, replace=False))]


def matched(n_total, n, tag):
    """Row indices of a fixed random subsample of n of n_total rows (all rows if n_total <= n); used to compare
    clouds of different sizes at one size (the model draws 8 samples per source cell, the baselines one)."""
    if n_total <= n:
        return np.arange(n_total)
    rng = np.random.default_rng(zlib.crc32(f'pass2-matched|{tag}'.encode()))
    return np.sort(rng.choice(n_total, n, replace=False))


def joint_sources(bench):
    return read_json(JOINT / 'inputs' / bench / 'sources.json')


def load_forecast(bench, key, seed, checked=None):
    """Raw forecasts {time_key: array} of one arm and seed, from the file the joint scorer read; sha256 checked against
    the scorer's sources.json."""
    k = arm_key(bench, key)
    rec = joint_sources(bench)['arms'][k]['seeds'][str(seed)]
    path = Path(rec['target']) / 'predictions.npz'
    got = sha(path)
    if got != rec['file_sha256']:
        raise SystemExit(f'{path}: sha256 {got} differs from the scorer record {rec["file_sha256"]}')
    if checked is not None:
        checked[f'{k}|seed{seed}'] = {'path': str(path), 'sha256': got, 'equals_scorer_record': True}
    with np.load(path) as z:
        return {name: z[name].astype(np.float32) for name in z.files}


def load_reference(bench):
    """The scorer's 'real_cells' row: training-split cells at each target time (record.json rule)."""
    d = JOINT / 'reference' / bench
    rec = read_json(d / 'record.json')
    if sha(d / 'predictions.npz') != rec['file_sha256']:
        raise SystemExit(f'{d}: reference file changed')
    with np.load(d / 'predictions.npz') as z:
        return {name: z[name].astype(np.float32) for name in z.files}, rec


def scorer_log_ratios(bench):
    """Variance ratios printed by the joint scorer: {(arm, seed, time): (n, ratio)} from D/joint/joint/<bench>.log."""
    out = {}
    pat = re.compile(r'^(\S+) seed(\d) t=([0-9.]+): n=(\d+) W2=\S+ MMD=\S+ var_ratio=([0-9.]+)$')
    for line in (JOINT / 'joint' / f'{bench}.log').read_text().splitlines():
        m = pat.match(line.strip())
        if m:
            out[(m.group(1), int(m.group(2)), float(m.group(3)))] = (int(m.group(4)), m.group(5))
    return out


def scorer_gate(bench, Zs_target, forecasts_std, ratios):
    """Recompute the scorer's variance ratio (common-size cuts, same CRC32 tags) for every arm, seed and time from the
    standardised forecasts read here and the standardised test targets; compare with the printed two decimals."""
    rows, worst = [], 0.0
    for (arm, seed, t), (n_log, r_log) in sorted(ratios.items()):
        if (arm, seed, t) not in forecasts_std:
            continue
        tgt = scorer_cut(Zs_target[t], n_log, f'target|{t}')
        cut = scorer_cut(forecasts_std[(arm, seed, t)], n_log, f'{arm}|{seed}|{t}')
        r = float(cut.var(axis=0).sum() / float(tgt.var(axis=0).sum()))
        same_n = cut.shape[0] == n_log
        exact = f'{r:.2f}' == r_log
        worst = max(worst, abs(r - float(r_log)))
        rows.append({'arm': arm, 'seed': seed, 'time': t, 'n': n_log, 'n_mine': int(cut.shape[0]), 'ratio_log': r_log,
                     'ratio_mine': r, 'same_two_decimals': bool(exact), 'ok': bool(same_n and exact)})
    return {'n_compared': len(rows), 'n_ok': int(sum(r['ok'] for r in rows)), 'max_abs_diff': worst,
            'pass': bool(rows) and all(r['ok'] for r in rows), 'rows': rows}


def grid_density(xy, rng2d):
    h, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=NB, range=rng2d)
    return h / h.sum()


def extent(xy, pad=0.0):
    lo, hi = xy.min(0), xy.max(0)
    span = hi - lo
    lo, hi = lo - pad * span, hi + pad * span
    return [[lo[0], hi[0]], [lo[1], hi[1]]]


def tkey(t):
    """Key of a time in the predictions files ('1.0', '5.25', '10.0')."""
    return str(float(t))
