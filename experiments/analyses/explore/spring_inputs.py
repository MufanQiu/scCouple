"""Shared inputs and helpers of the SPRING map analyses of the main chain (LARRY in vitro, exploratory).

Placement rule (the same as the fate figure code's placement step): every generated sample is z-scored with the 20-NN
classifier's statistics (mean and std of the full training split, std floored at 1e-6, float32), then placed on its
single nearest reference cell of the same day (sklearn NearestNeighbors(n_neighbors=1)); the reference cells are the
classifier's reference set: train-split cells outside the exclusion clones, minus the technical-duplicate partners
(84,219 cells). The sample is drawn at the SPRING coordinate of that cell.

Outputs of this group go to <explore root>/pass1/{inputs,out,tables}; the explore root defaults to
paths.work('main_chain_exports', 'record', 'explore') (overridden by the environment variable CFMAIN_EXPLORE). The
inputs directory holds copies of the main-chain CPU exports (record/exports) made before the scripts run.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from experiments.common import paths
from experiments.common.io import read_json

F = paths.work('fate')                                  # workspace of the per-cell fate pipeline
HERE = Path(__file__).resolve().parent
P1 = Path(os.environ.get('CFMAIN_EXPLORE', str(paths.work('main_chain_exports', 'record', 'explore')))) / 'pass1'
CF = paths.work('self_coupling_rounds', 'W', 'L1')     # the main LARRY self-coupling chain (lambda* = 1)
INP, OUT, TAB = P1 / 'inputs', P1 / 'out', P1 / 'tables'
ORTHOLOG = paths.data('processed', 'larry', 'counts.h5ad')
REP_FULL = F / 'W' / 'reps' / 'weinrebs2xe'
VIEW = F / 'W' / 'reps' / 'weinrebs2xex'
META_SHA = 'f1346bd1e4c5dd33acdb0bc68c8e5f3bbbc1eff9c731f89390e12c8b16b682d4'
K = 64
N_REF = 84219

CELLTYPES = ('Undifferentiated', 'Baso', 'Ccr7_DC', 'Eos', 'Erythroid', 'Monocyte', 'Neutrophil', 'Mast', 'Meg',
             'Lymphoid', 'pDC')
CLASSES = ('Undifferentiated', 'Neutrophil', 'Monocyte', 'Baso/Mast/Eos', 'Meg/Erythroid', 'Lymphoid/DC')
COLLAPSE = {'Undifferentiated': 0, 'Neutrophil': 1, 'Monocyte': 2, 'Baso': 3, 'Mast': 3, 'Eos': 3, 'Meg': 4,
            'Erythroid': 4, 'Lymphoid': 5, 'Ccr7_DC': 5, 'pDC': 5}
FINE_TO_COARSE = np.array([COLLAPSE[n] for n in CELLTYPES], dtype=np.int64)
CLASS_COLORS = ('#7f7f7f', '#1f77b4', '#d62728', '#9467bd', '#ff7f0e', '#2ca02c')
STRATA = ('both Neu and Mo', 'Neu only', 'Mo only', 'neither')

# fate64 sample files (seed formatted in); their sha256 is checked against the label and fate records
FATE64 = {
    'round 0': str(F / 'W' / 'exports' / 'L-e-s{s}' / 'fate64.npz'),
    'round 2': str(CF / 'exports' / 'D1-r2-s{s}' / 'fate64.npz'),
    'PRESCIENT': str(F / 'bl' / 'p2' / 'baselines' / 's2xe' / 'prescient' / 'weinreb' / 'seed{s}' / 'fate64' / 'fate64.npz'),
    'PI-SDE': str(F / 'bl' / 'p2' / 'baselines' / 's2xe' / 'pisde' / 'weinreb' / 'seed{s}' / 'fate64' / 'fate64.npz'),
    'OT-CFM': str(F / 'bl' / 'p2' / 'baselines' / 's2xe' / 'otcfm-adj' / 'weinreb' / 'seed{s}' / 'fate64' / 'fate64.npz'),
}
SHA_RECORD = {   # where each seed's fate64 sha256 is recorded
    'round 0': (str(F / 'W' / 'labels' / 'L-e-s{s}.json'), ('export_sha256', 'fate64')),
    'round 2': (str(CF / 'labels' / 'D1-r2-s{s}.json'), ('export_sha256', 'fate64')),
    'PRESCIENT': (str(F / 'bl' / 'fate' / 'prescient-s{s}-fate.json'), ('fate64_sha256',)),
    'PI-SDE': (str(F / 'bl' / 'fate' / 'pisde-s{s}-fate.json'), ('fate64_sha256',)),
    'OT-CFM': (str(F / 'bl' / 'fate' / 'otcfm-s{s}-fate.json'), ('fate64_sha256',)),
}
# per-sample fine labels (rows of the model) and per-source class fractions (baselines), as saved by the fate pipeline
LABELS = {'round 0': str(F / 'W' / 'labels' / 'L-e-s{s}.npz'),
          'round 2': str(CF / 'labels' / 'D1-r2-s{s}.npz')}
FRACTIONS = {'PRESCIENT': str(F / 'bl' / 'fate' / 'prescient-s{s}-fate.npz'),
             'PI-SDE': str(F / 'bl' / 'fate' / 'pisde-s{s}-fate.npz'),
             'OT-CFM': str(F / 'bl' / 'fate' / 'otcfm-s{s}-fate.npz'),
             'scDiffEq': str(F / 'bl' / 'scdiffeq' / 'fate' / 'best-s{s}-fate.npz')}
POINTS_NAME = {'round 2': 'D1-r2', 'PRESCIENT': 'PRESCIENT', 'PI-SDE': 'PI-SDE', 'OT-CFM': 'OT-CFM',
               'scDiffEq': 'scDiffEq', 'WOT': 'WOT'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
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
    Path(path).write_text(json.dumps(clean(value), indent=1) + '\n')


def recorded_sha(method, s):
    path, keys = SHA_RECORD[method]
    v = read_json(path.format(s=s))
    for k in keys:
        v = v[k]
    return v


def load_fate64(method, s, check_sha=True):
    path = FATE64[method].format(s=s)
    if check_sha:
        got, want = sha(path), recorded_sha(method, s)
        if got != want:
            raise SystemExit(f'{path}: sha256 {got} differs from the record {want}')
    with np.load(path) as z:
        r, a4, a6 = z['test_rows'], z['test_t4'], z['test_t6']
    n = len(r)
    return r, a4.reshape(n, K, -1), a6.reshape(n, K, -1)


def coarse_counts_from_labels(fine_labels):
    """(n, 64) fine labels -> (n, 6) coarse counts."""
    c = FINE_TO_COARSE[fine_labels.astype(np.int64)]
    return np.stack([(c == k).sum(1) for k in range(len(CLASSES))], 1)


def composition(method, s, day):
    """(939, 6) class fractions of the 64 samples of each test source, from the saved classifications."""
    if method in LABELS:
        with np.load(LABELS[method].format(s=s)) as z:
            lab = z[f'test_t{day}']
        return coarse_counts_from_labels(lab) / K
    with np.load(FRACTIONS[method].format(s=s)) as z:
        return z[f'test_t{day}'].astype(np.float64)


def stratum_of(neu, mo):
    """Stratum of a clone from its day-6 relatives' neutrophil and monocyte counts."""
    if neu >= 1 and mo >= 1:
        return STRATA[0]
    if neu >= 1:
        return STRATA[1]
    if mo >= 1:
        return STRATA[2]
    return STRATA[3]


def scored_table():
    """The 939 test sources (weinreb-sources.csv) joined with truth-weinreb.csv and fig3a-cells.csv, with the stratum
    of every day-6 scored source."""
    import pandas as pd
    src = pd.read_csv(INP / 'weinreb-sources.csv')
    tru = pd.read_csv(INP / 'truth-weinreb.csv')
    cel = pd.read_csv(INP / 'fig3a-cells.csv')
    if not (np.array_equal(src['metadata_row'], tru['metadata_row']) and np.array_equal(src['metadata_row'], cel['row'])):
        raise SystemExit('row order differs between the exports')
    df = tru.copy()
    for c in ('spring_x', 'spring_y', 'cd34_norm', 'cd34_detected', 'cd34_smooth', 'cd34_smooth_high'):
        df[c] = cel[c].to_numpy()
    df['n_rel_d6'] = sum(df[f'count_day6_{c}'] for c in CLASSES)
    df['stratum'] = [stratum_of(a, b) if s else '' for a, b, s in
                     zip(df['count_day6_Neutrophil'], df['count_day6_Monocyte'], df['scored_day6'])]
    return df


def tv(p, q):
    return 0.5 * np.abs(np.asarray(p, float) - np.asarray(q, float)).sum(-1)
