"""Shared paths and helpers of the landscape analyses (exploratory inference from the saved checkpoints of the main
chain; nothing is trained).

Inputs are read only: the fate workspace (states, metadata, pool masks, round-0 run and exports), the main LARRY
self-coupling chain (round-2 run, export and labels), the count-splitting encoder checkpoint and its target pack, and
the LARRY counts file (SPRING coordinates, gene columns). The model code comes from the package (the core
`cellworldmodel` and the evaluator of the forecasting step), the same code the runs used.

Rules shared with the fate pipeline (cited where used):
- 20-NN rule: the fate pipeline's Classifier with its reference set (the training split without the exclusion clones
  and the duplicate partners, 84,219 cells; fine annotations; z-scores of the full space's training split).
- Placement: the fate figure code's placement step (nearest reference cell of the same day in the same z-scores,
  drawn at that cell's SPRING position), as in the SPRING maps.
- Decoder: the count-splitting codec (build_model, enc_input, encode_csr, proportions = softmax of the null-batch
  decoder logits).

Outputs go to <explore root>/pass3/{inputs,out,tables}; the explore root defaults to
paths.work('main_chain_exports', 'record', 'explore') (overridden by the environment variable CFMAIN_EXPLORE).
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import read_json

F = paths.work('fate')                                  # workspace of the per-cell fate pipeline
ORTHOLOG = paths.data('processed', 'larry', 'counts.h5ad')
REP_FULL = F / 'W' / 'reps' / 'weinrebs2xe'
VIEW = F / 'W' / 'reps' / 'weinrebs2xex'
META_SHA = 'f1346bd1e4c5dd33acdb0bc68c8e5f3bbbc1eff9c731f89390e12c8b16b682d4'
CODEC_CKPT = paths.work('encoder/shared', 'codec', 'ckpt', 's2xe.pt')            # the count-splitting encoder
CODEC_SHA = '48667e6b8a1729ef18711c507812a29b7d86c353ed7624276277f3eb1aa74877'
CODEC_ROOT = paths.work('encoder/base_codec')                                      # its data packs
W_PACK = CODEC_ROOT / 'data' / 'targets' / 'W.npz'
N_REF = 84219
K = 64
DELTA = 4.0                       # day 2 -> day 6
SRC_TIME = 2.0

HERE = Path(__file__).resolve().parent
P3 = Path(os.environ.get('CFMAIN_EXPLORE', str(paths.work('main_chain_exports', 'record', 'explore')))) / 'pass3'
CF = paths.work('self_coupling_rounds', 'W', 'L1')     # the main LARRY self-coupling chain (lambda* = 1)
INP, OUT, TAB = P3 / 'inputs', P3 / 'out', P3 / 'tables'
P1_INP = P3.parent / 'pass1' / 'inputs'   # copies of the main-chain exports made for the SPRING maps

ROUNDS = {
    'round 2': {'tag': 'D1-r2-s0', 'lambda': 1.0,
                'run': CF / 'runs' / 'D1-r2' / 'seed0',
                'export': CF / 'exports' / 'D1-r2-s0',
                'labels': CF / 'labels' / 'D1-r2-s0.npz'},
    'round 0': {'tag': 'L-e-s0', 'lambda': None,
                'run': F / 'W' / 'runs' / 'L-e' / 'seed0',
                'export': F / 'W' / 'exports' / 'L-e-s0',
                'labels': F / 'W' / 'labels' / 'L-e-s0.npz'},
}

CELLTYPES = ('Undifferentiated', 'Baso', 'Ccr7_DC', 'Eos', 'Erythroid', 'Monocyte', 'Neutrophil', 'Mast', 'Meg',
             'Lymphoid', 'pDC')
CLASSES = ('Undifferentiated', 'Neutrophil', 'Monocyte', 'Baso/Mast/Eos', 'Meg/Erythroid', 'Lymphoid/DC')
COLLAPSE = {'Undifferentiated': 0, 'Neutrophil': 1, 'Monocyte': 2, 'Baso': 3, 'Mast': 3, 'Eos': 3, 'Meg': 4,
            'Erythroid': 4, 'Lymphoid': 5, 'Ccr7_DC': 5, 'pDC': 5}
FINE_TO_COARSE = np.array([COLLAPSE[n] for n in CELLTYPES], dtype=np.int64)
CLASS_COLORS = ('#7f7f7f', '#1f77b4', '#d62728', '#9467bd', '#ff7f0e', '#2ca02c')

MARKERS = (('neutrophil', ('Elane', 'Mpo', 'Ltf', 'Camp', 'Lcn2', 'S100a8', 'Gfi1')),
           ('monocyte', ('Csf1r', 'Irf8', 'Ly6c2', 'Ccr2', 'Cx3cr1', 'Fcgr1')),
           ('basophil and mast', ('Prss34', 'Cpa3', 'Mcpt8')),
           ('megakaryocyte and erythroid', ('Pf4', 'Itga2b', 'Gata1', 'Hba-a1')),
           ('progenitor', ('Cd34', 'Kit', 'Flt3')))
MARKER_LIST = tuple(g for _, gs in MARKERS for g in gs)
MARKER_GROUP = {g: grp for grp, gs in MARKERS for g in gs}

# the three bipotent progenitors of fig3c-sources-all.json (rules.bipotent, ranks 1-3)
BIPOTENT = ({'rank': 1, 'source_pos': 89, 'row': 15537, 'clone': 4141},
            {'rank': 2, 'source_pos': 906, 'row': 69116, 'clone': 2224},
            {'rank': 3, 'source_pos': 254, 'row': 19858, 'clone': 1219})


def log(msg):
    print(f'[p3 {time.strftime("%H:%M:%S")}] {msg}', flush=True)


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
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=1) + '\n')
    os.replace(tmp, path)


def save_npz(path, **arrays):
    """np.savez_compressed to a temporary name, then rename (a requeued job never leaves half-written files)."""
    path = Path(path)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def env_info():
    out = {'python': sys.version.split()[0], 'executable': sys.executable, 'host': os.uname().nodename,
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'threads': os.environ.get('OMP_NUM_THREADS'),
           'numpy': np.__version__}
    for mod in ('torch', 'sklearn', 'pandas', 'scipy', 'h5py'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                   # noqa: BLE001
            out[mod] = None
    return out


def metadata():
    import pandas as pd
    path = REP_FULL / 'metadata.tsv'
    if sha(path) != META_SHA:
        raise SystemExit('Weinreb metadata differs from its record')
    return pd.read_csv(path, sep='\t')


def full_rep():
    """Raw model coordinates of every Weinreb cell (the array the exports read: the self-coupling core's rep_array reads
    the full space for the training view)."""
    build = read_json(REP_FULL / 'build.json')
    path = REP_FULL / 'representations.npz'
    if sha(path) != build['representations_sha256'] or build['metadata_sha256'] != META_SHA:
        raise SystemExit(f'{path} differs from its build record')
    with np.load(path) as z:
        return z['scvi128'].astype(np.float32)


def standardization(z, split):
    """The fate pipeline's standardization: train rows, std floored at 1e-6, float32."""
    train = np.where(split == 'train')[0]
    mu = z[train].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mu, sd


def view_checks(Z, meta):
    """The training view (VIEW, the representation the fate models were trained on) against the full array the
    exports read."""
    import pandas as pd
    build = read_json(VIEW / 'build.json')
    out = {'view_representations_sha256_ok': sha(VIEW / 'representations.npz') == build['representations_sha256'],
           'view_metadata_sha256_ok': sha(VIEW / 'metadata.tsv') == build['metadata_sha256'],
           'view_kept_rows_sha256_ok': sha(VIEW / 'kept_rows.npy') == build['kept_rows_sha256'],
           'view_standardization_sha256_ok': sha(VIEW / 'metric_standardization.npz') == build['metric_standardization_sha256']}
    kept = np.load(VIEW / 'kept_rows.npy')
    with np.load(VIEW / 'representations.npz') as z:
        Zv = z['scvi128'].astype(np.float32)
    vmeta = pd.read_csv(VIEW / 'metadata.tsv', sep='\t')
    out['n_view_rows'] = int(len(kept))
    out['view_coords_equal_full_at_kept_rows_max_abs'] = float(np.abs(Zv - Z[kept]).max())
    out['view_cell_id_equal_kept_rows'] = bool(np.array_equal(vmeta['cell_id'].to_numpy(), kept))
    out['view_metadata_equal_full_at_kept_rows'] = bool(all(
        np.array_equal(vmeta[c].astype(str).to_numpy(), meta[c].astype(str).to_numpy()[kept])
        for c in ('time', 'cell_type', 'split')))
    split_f = meta['split'].astype(str).to_numpy()
    split_v = vmeta['split'].astype(str).to_numpy()
    mu_f, sd_f = standardization(Z, split_f)
    mu_v, sd_v = standardization(Zv, split_v)
    with np.load(REP_FULL / 'metric_standardization.npz') as z:
        out['full_metric_standardization_vs_full_train_split_max_abs'] = max(
            float(np.abs(z['mean'] - mu_f[0]).max()), float(np.abs(z['std'] - sd_f[0]).max()))
    with np.load(VIEW / 'metric_standardization.npz') as z:
        out['view_metric_standardization_vs_view_train_split_max_abs'] = max(
            float(np.abs(z['mean'] - mu_v[0]).max()), float(np.abs(z['std'] - sd_v[0]).max()))
    out['view_train_cells'] = int((split_v == 'train').sum())
    return out


def spring_and_gate(meta):
    """Published SPRING coordinates (obs of the LARRY counts file, the benchmark row order), with the order check of
    spring_placement: cell type and time point equal to the metadata row by row."""
    import h5py

    def col(g):
        if isinstance(g, h5py.Group):
            cats = np.array([c.decode() if isinstance(c, bytes) else c for c in g['categories'][:]])
            return cats[g['codes'][:]]
        v = g[:]
        return np.array([x.decode() if isinstance(x, bytes) else x for x in v])
    with h5py.File(ORTHOLOG, 'r') as f:
        sp = np.stack([f['obs']['SPRING-x'][:], f['obs']['SPRING-y'][:]], 1).astype(np.float64)
        ctype = col(f['obs']['cell_type'])
        tp = col(f['obs']['timepoint']).astype(float)
    ok = (len(sp) == len(meta) and np.array_equal(ctype, meta['cell_type'].astype(str).to_numpy())
          and np.allclose(tp, meta['time'].astype(float).to_numpy()))
    if not ok:
        raise SystemExit('SPRING row order differs from the metadata')
    return sp


def reference_rows(meta):
    """The classifier's reference set: train-split cells outside the exclusion clones, minus the duplicate partners
    (84,219), equal to the training rows of the fate pipeline's training view (as spring_placement)."""
    view = read_json(F / 'out' / 'view.json')
    if sha(F / 'out' / 'pool-masks.npz') != view['pool_masks_sha256']:
        raise SystemExit('pool masks differ from their record')
    with np.load(F / 'out' / 'pool-masks.npz') as z:
        in_x, partner = z['in_x'], z['partner']
    split = meta['split'].astype(str).to_numpy()
    ref = np.where((split == 'train') & ~in_x & ~partner)[0]
    kept = np.load(VIEW / 'kept_rows.npy')
    if len(ref) != N_REF or not np.array_equal(ref, kept[split[kept] == 'train']):
        raise SystemExit('reference set differs from the view training rows')
    return ref


class Classifier:
    """The fate pipeline's 20-NN rule (its Classifier with the deduplicated reference set): KNeighborsClassifier(20) on
    the fine annotations of the 84,219 reference cells in train-split z-scores of the full space."""

    def __init__(self, Z, meta, ref, threads):
        from sklearn.neighbors import KNeighborsClassifier
        split = meta['split'].astype(str).to_numpy()
        names = meta['cell_type'].astype(str).to_numpy()
        self.mu, self.sd = standardization(Z, split)
        zs = ((Z - self.mu) / self.sd).astype(np.float32)
        self.model = KNeighborsClassifier(n_neighbors=20, n_jobs=threads).fit(zs[ref], names[ref])
        self.index = {name: i for i, name in enumerate(CELLTYPES)}
        self.classes = [str(c) for c in self.model.classes_]

    def standardize(self, raw):
        return ((raw - self.mu) / self.sd).astype(np.float32)

    def labels(self, raw):
        standardized = self.standardize(raw)
        out = np.empty(len(standardized), dtype=np.int8)
        for i in range(0, len(standardized), 200_000):
            predicted = self.model.predict(standardized[i:i + 200_000])
            out[i:i + 200_000] = [self.index[name] for name in predicted]
        return out

    def proba(self, raw):
        """20-NN vote shares, columns in CELLTYPES order."""
        p = self.model.predict_proba(self.standardize(raw))
        out = np.zeros((len(p), len(CELLTYPES)))
        for j, c in enumerate(self.classes):
            out[:, self.index[c]] = p[:, j]
        return out


def nearest(model_rows, query_std):
    """(rows, distances) of the nearest reference cell; model_rows = (rows, fitted NearestNeighbors)."""
    rows, model = model_rows
    dist, idx = model.kneighbors(query_std)
    return rows[idx[:, 0]], dist[:, 0]


def fit_nearest(zs, rows):
    from sklearn.neighbors import NearestNeighbors
    return rows, NearestNeighbors(n_neighbors=1).fit(zs[rows])


def coarse_of_labels(fine):
    return FINE_TO_COARSE[np.asarray(fine).astype(np.int64)]
