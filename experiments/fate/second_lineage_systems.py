"""Clone-level fate task on further lineage-traced systems: count files, data access, scoring helpers and label-free
couplings.

Systems (``TIMES``): CellTag-multi mouse fibroblast to induced endoderm progenitor reprogramming (Jindal et al. 2024,
GSE216521; day-3 sources, day-12 and day-21 targets, fates dead-end / reprogramming / transition) and Watermelon PC9
(Oren et al. 2021, GSE150949; day-0 sources, day-14 targets, fates high / med / low).  Watermelon has no primary
endpoint and is not scored: its ``Task`` gives the cells, splits and day-14 labels that the encoder's target pack and
depth test read (``experiments.fate.ot_fate_baseline.System``).

  build           the count files of each system from the published files, in ``OUT``/data/<dataset>/: counts.npz
                  (cells x genes, scipy CSR, float32), obs.tsv (one row per cell in matrix order: cell id, sample, day,
                  replicate, total counts, detected genes, percent mitochondrial counts, clone, fate, the authors'
                  annotation and the quality-control flag qc_pass: >= 200 detected genes and <= 25% mitochondrial
                  counts), genes.tsv (symbol and id per column) and build.json (input digests, quality control, clone
                  inventory).  Clones and fates are the authors': the CellTag-multi clone table, the Watermelon lineage
                  barcodes and day-14 reporter bins.  Run it through
                  ``python -m experiments.data.fetch_second_lineage_systems``, which downloads the inputs and checks
                  every written file against the files the study used
  Task            cells, clones, fates and clone-level splits of one dataset (QC-pass cells, metadata order) read from
                  the representation directory ``REP_ROOT``/<dataset> (metadata.tsv, representations.npz); evaluation
                  sources, reference pools, the cell-type atlas and the OT target pools
  wot             chained entropic unbalanced OT with uniform masses (fate = coupling mass on the annotated classes of
                  the final target cells); exact_ot: repeated balanced one-to-one assignments
  model_labels    atlas labels of the exported generator samples (cached under ``OUT``/labels)
  fair_brier_counts, brier_dist, bias_draws, counts_of
                  scoring helpers (unbiased Brier score of K samples, plug-in bias of the smoothed log score)

The module is a library.  The stages that encoded the cells, split the clones, trained and exported the generator and
scored the rows are not part of this repository; ``OUT`` (environment variable CWM_SECOND_SYSTEM_OUT) holds their
outputs.  ``reused`` returns the lineage-supervised reference module with its fate metrics and coupling instances.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
OUT = Path(os.environ.get('CWM_SECOND_SYSTEM_OUT', paths.work('fate', 'second_lineage_systems')))
WEINREB_H5AD = paths.data('processed', 'larry', 'counts.h5ad')
REP_ROOT = OUT / 'representations'
SEED = 20260925
THREADS = int(os.environ.get('CWM_SECOND_SYSTEM_THREADS', '8'))
QC_MIN_GENES, QC_MAX_MT = 200, 25.0

# input of the build stage: the folder of the experiments.data.fetch_geo preset celltag_multi
CELLTAG = paths.work('downloads', 'celltag_multi')
CELLTAG_TABLE = CELLTAG / 'b4.rna&atac.r1&2_master_rev1_annotated.csv'
CELLTAG_FATES = ('dead-end', 'reprogramming', 'transition')


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, value, replace=True):
    path = Path(path)
    if path.exists() and not replace:
        raise SystemExit(f'{path} exists')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=1, sort_keys=False) + '\n')
    tmp.replace(path)


def env():
    import platform
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__,
           'threads': THREADS, 'utc': now()}
    for name in ('scipy', 'sklearn', 'pandas', 'torch', 'ot'):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # noqa: BLE001 - versions are only written down
            out[name] = None
    try:
        out['runtime_head'] = subprocess.check_output(['git', '-C', str(WORK), 'rev-parse', 'HEAD'], text=True).strip()
        out['core_head'] = subprocess.check_output(['git', '-C', str(WORK / 'src/cellworldmodel'), 'rev-parse', 'HEAD'],
                                                   text=True).strip()
    except Exception:  # noqa: BLE001
        pass
    return out


def ds_dir(ds):
    return OUT / 'data' / ds


# ----------------------------------------------------------------------------------------------- build
# The count files of the two systems from the published files.  experiments.data.fetch_second_lineage_systems
# downloads the inputs into CELLTAG and WATERMELON, runs build() and checks every written file.


def read_10x_h5(path):
    """A 10x filtered feature-barcode matrix (.h5) -> (cells x genes CSR float32, barcodes, gene symbols, gene ids)."""
    import h5py
    import scipy.sparse as sp
    with h5py.File(path, 'r') as f:
        g = f['matrix']
        shape = tuple(int(x) for x in g['shape'][:])            # genes x cells
        m = sp.csc_matrix((g['data'][:], g['indices'][:], g['indptr'][:]), shape=shape)
        barcodes = [b.decode() for b in g['barcodes'][:]]
        names = [b.decode() for b in g['features/name'][:]]
        ids = [b.decode() for b in g['features/id'][:]]
    return m.T.tocsr().astype(np.float32), barcodes, names, ids


def qc_columns(x, names, mt_prefix):
    """Per cell: total counts, detected genes and percent counts on the genes whose upper-case symbol starts with
    mt_prefix; and the number of those genes."""
    mt = np.array([n.upper().startswith(mt_prefix) for n in names])
    total = np.asarray(x.sum(1)).ravel()
    n_genes = np.diff(x.indptr)
    mt_counts = np.asarray(x[:, np.where(mt)[0]].sum(1)).ravel()
    pct = np.divide(100.0 * mt_counts, total, out=np.zeros_like(total, dtype=np.float64), where=total > 0)
    return total, n_genes, pct, int(mt.sum())


def save_dataset(ds, x, obs, genes, gene_ids, record):
    """Write counts.npz, obs.tsv, genes.tsv and build.json (with the SHA-256 of the first three) of a dataset."""
    import scipy.sparse as sp
    d = ds_dir(ds)
    d.mkdir(parents=True, exist_ok=True)
    sp.save_npz(d / 'counts.npz', x.tocsr(), compressed=True)
    obs.to_csv(d / 'obs.tsv', sep='\t', index=False)
    with open(d / 'genes.tsv', 'w') as f:
        for n, i in zip(genes, gene_ids):
            f.write(f'{n}\t{i}\n')
    record['files'] = {name: sha(d / name) for name in ('counts.npz', 'obs.tsv', 'genes.tsv')}
    write_json(d / 'build.json', record)


def linked_counts(obs, early, late_times, clone_col='clone', fate_col='fate'):
    """RNA clones with >= 1 early cell and descendants at each late time (per replicate and total)."""
    out = {}
    keep = obs[obs['qc_pass'] & (obs[clone_col] != '')]
    for T in late_times:
        e = keep[np.isclose(keep['time'], early)].groupby(clone_col).size()
        lt = keep[np.isclose(keep['time'], T) & (keep[fate_col] != '')].groupby(clone_col).size()
        both = e.index.intersection(lt.index)
        row = {'clones_with_early': int(len(e)), 'clones_with_late_annotated': int(len(lt)),
               'linked_m1': int(len(both)), 'linked_m2': int((lt.loc[both] >= 2).sum()),
               'early_sources_m2': int(e.loc[both[lt.loc[both].to_numpy() >= 2]].sum()),
               'late_descendants_m2': int(lt.loc[both[lt.loc[both].to_numpy() >= 2]].sum()),
               'median_descendants_m2': float(np.median(lt.loc[both[lt.loc[both].to_numpy() >= 2]]))
               if len(both) else None}
        rep = {}
        for r, sub in keep.groupby('replicate'):
            e2 = sub[np.isclose(sub['time'], early)].groupby(clone_col).size()
            l2 = sub[np.isclose(sub['time'], T) & (sub[fate_col] != '')].groupby(clone_col).size()
            b2 = e2.index.intersection(l2.index)
            rep[str(r)] = {'linked_m1': int(len(b2)), 'linked_m2': int((l2.loc[b2] >= 2).sum())}
        row['per_replicate'] = rep
        out[f'{early:g}->{T:g}'] = row
    return out


def build_celltag():
    """CellTag-multi: the 21 RNA libraries (sorted by file name, each cell named <sample>-<barcode>), clone and author
    cell type from the clone table (RNA rows), fate = the cell type of day-12 and day-21 cells."""
    import pandas as pd
    import scipy.sparse as sp
    table = pd.read_csv(CELLTAG_TABLE, index_col=0)
    rna = table[table['assay'] == 'RNA'].copy()
    if rna['cell.bc'].duplicated().any():
        raise SystemExit('duplicate RNA cell barcodes in the clone table')
    files = sorted(CELLTAG.glob('GSM*_B4D*-RNA-*_filtered_feature_bc_matrix.h5'))
    if len(files) != 21:
        raise SystemExit(f'expected 21 RNA h5 files, found {len(files)}')
    mats, frames, genes, gene_ids = [], [], None, None
    for path in files:
        sample = path.name.split('_', 1)[1].replace('_filtered_feature_bc_matrix.h5', '')
        x, barcodes, names, ids = read_10x_h5(path)
        if genes is None:
            genes, gene_ids = names, ids
        elif ids != gene_ids:
            raise SystemExit(f'{path.name}: gene order differs')
        day = float(sample.split('-')[0].replace('B4D', ''))
        rep = sample.split('-')[2]
        total, n_genes, pct, n_mt = qc_columns(x, names, 'MT-')
        frames.append(pd.DataFrame({'cell_id': [f'{sample}-{b}' for b in barcodes], 'sample': sample, 'time': day,
                                    'replicate': rep, 'n_counts': total, 'n_genes': n_genes, 'pct_mt': pct}))
        mats.append(x)
    obs = pd.concat(frames, ignore_index=True)
    x = sp.vstack(mats).tocsr()
    lookup = rna.set_index('cell.bc')
    in_table = obs['cell_id'].isin(lookup.index).to_numpy()
    obs['clone'] = ''
    obs.loc[in_table, 'clone'] = lookup.loc[obs.loc[in_table, 'cell_id'], 'clone_id'].astype(str).to_numpy()
    obs['author_cell_type'] = ''
    obs.loc[in_table, 'author_cell_type'] = lookup.loc[obs.loc[in_table, 'cell_id'], 'cell_type'].astype(str).to_numpy()
    obs['fate'] = np.where(obs['author_cell_type'].isin(CELLTAG_FATES), obs['author_cell_type'], '')
    obs['qc_pass'] = (obs['n_genes'] >= QC_MIN_GENES) & (obs['pct_mt'] <= QC_MAX_MT)
    day_check = {}
    for d in ('D3', 'D12', 'D21'):
        sub = rna[rna['day'] == d]
        hit = obs[obs['cell_id'].isin(sub['cell.bc'])]
        day_check[d] = {'table_rna_cells': int(len(sub)), 'found_in_h5': int(len(hit)),
                        'time_agrees': bool((hit['time'] == float(d[1:])).all())}
    missing = int((~rna['cell.bc'].isin(obs['cell_id'])).sum())
    record = {'utc': now(), 'dataset': 'celltagiep', 'environment': env(),
              'inputs': {p.name: sha(p) for p in files + [CELLTAG_TABLE]},
              'n_cells': int(len(obs)), 'n_genes': int(len(genes)), 'mito_prefix': 'MT- (case-insensitive: mouse mt-)',
              'cells_per_sample': obs.groupby('sample').size().to_dict(),
              'cells_per_time': obs.groupby('time').size().to_dict(),
              'qc': {'rule': f'n_genes >= {QC_MIN_GENES} and pct_mt <= {QC_MAX_MT}', 'pass': int(obs['qc_pass'].sum()),
                     'fail': int((~obs['qc_pass']).sum()),
                     'table_cells_failing': int((~obs['qc_pass'] & in_table).sum())},
              'table': {'rna_rows': int(len(rna)), 'rna_rows_missing_from_h5': missing, 'per_day': day_check,
                        'author_cell_type_by_time': obs[in_table].groupby(['time', 'author_cell_type']).size()
                        .rename(lambda k: f'{k[0]:g}|{k[1]}' if isinstance(k, tuple) else k).to_dict()},
              'fate_source': "the authors' per-cell `cell_type` of D12 / D21 RNA cells in the clone table "
                             '(dead-end, reprogramming, transition); D3 cells are all "early"',
              'clone_key': 'clone_id of the clone table (replicate-prefixed r1_ / r2_)'}
    record['inventory'] = linked_counts(obs, 3.0, (12.0, 21.0))
    fate_by_time = obs[obs['qc_pass'] & (obs['fate'] != '')].groupby(['time', 'fate']).size()
    record['fate_counts_qc'] = {f'{t:g}|{f}': int(v) for (t, f), v in fate_by_time.items()}
    save_dataset('celltagiep', x, obs, genes, gene_ids, record)
    return record


WATERMELON = paths.work('downloads', 'watermelon')        # experiments.data.fetch_geo preset watermelon
WATERMELON_FATE_OF = {'14_high': 'high', '14_med': 'med', '14_low': 'low'}
WATERMELON_FATES = ('high', 'med', 'low')


def read_dense_csv_genes_by_cells(path):
    """Gene-by-cell dense CSV (quoted names) -> cells x genes CSR, parsed line by line."""
    import scipy.sparse as sp
    indptr, indices, data, genes = [0], [], [], []
    with gzip.open(path, 'rt') as f:
        cells = [h.strip().strip('"') for h in f.readline().rstrip('\n').split(',')[1:]]
        for line in f:
            name, rest = line.split(',', 1)
            v = np.fromstring(rest, sep=',', dtype=np.float32)
            if len(v) != len(cells):
                raise SystemExit(f'row {name}: {len(v)} values for {len(cells)} cells')
            nz = np.flatnonzero(v)
            indices.append(nz.astype(np.int32))
            data.append(v[nz])
            indptr.append(indptr[-1] + len(nz))
            genes.append(name.strip('"'))
    m = sp.csr_matrix((np.concatenate(data), np.concatenate(indices), np.array(indptr, dtype=np.int64)),
                      shape=(len(genes), len(cells)))
    return m.T.tocsr(), cells, genes


def build_watermelon():
    """Watermelon: the count matrix in metadata order, clone = lineage barcode, fate = the day-14 reporter bin of the
    sample (WATERMELON_FATE_OF)."""
    import pandas as pd
    meta = pd.read_csv(WATERMELON / 'GSE150949_metaData_with_lineage.txt.gz', sep='\t', dtype={'lineage_barcode': str})
    x, cells, genes = read_dense_csv_genes_by_cells(WATERMELON / 'GSE150949_pc9_count_matrix.csv.gz')
    if list(meta.index.astype(str)) != cells:
        raise SystemExit('metadata rows and matrix columns differ')
    total, n_genes, pct, n_mt = qc_columns(x, genes, 'MT-')
    lineage = meta['lineage_barcode'].fillna('').astype(str).to_numpy()
    sample = meta['sample_name'].astype(str).to_numpy()
    rep = np.array([s.split('_')[1] if '_' in s else 'rep0' for s in sample])
    stype = meta['sample_type'].astype(str).to_numpy()
    obs = pd.DataFrame({'cell_id': [f'{s}-{c}' for s, c in zip(sample, cells)], 'sample': sample,
                        'time': meta['time_point'].astype(float).to_numpy(), 'replicate': rep, 'n_counts': total,
                        'n_genes': n_genes, 'pct_mt': pct, 'clone': lineage, 'sample_type': stype,
                        'fate': [WATERMELON_FATE_OF.get(v, '') for v in stype]})
    if obs['cell_id'].duplicated().any():
        raise SystemExit('duplicate cell ids')
    obs['qc_pass'] = (obs['n_genes'] >= QC_MIN_GENES) & (obs['pct_mt'] <= QC_MAX_MT)
    record = {'utc': now(), 'dataset': 'watermelon', 'environment': env(),
              'inputs': {p.name: sha(p) for p in sorted(WATERMELON.glob('GSE150949_*'))},
              'n_cells': int(len(obs)), 'n_genes': int(len(genes)),
              'cells_per_sample': obs.groupby('sample').size().to_dict(),
              'qc': {'rule': f'n_genes >= {QC_MIN_GENES} and pct_mt <= {QC_MAX_MT}', 'pass': int(obs['qc_pass'].sum()),
                     'fail': int((~obs['qc_pass']).sum())},
              'fate_source': 'D14 FACS bin of the watermelon mCherry (proliferation) reporter from sample_type: '
                             '14_high / 14_med / 14_low; the bins were sequenced in chosen amounts, so compositions '
                             'are over the sequenced cells (the same distortion for every clone and for the prior)',
              'clone_key': 'lineage_barcode (one founding pool, clones shared across the two replicate experiments)',
              'fate_of': WATERMELON_FATE_OF}
    record['inventory'] = linked_counts(obs, 0.0, (14.0,))
    record['inventory'].update(linked_counts(obs, 3.0, (14.0,)))
    fate_by_time = obs[obs['qc_pass'] & (obs['fate'] != '')].groupby(['time', 'fate']).size()
    record['fate_counts_qc'] = {f'{t:g}|{f}': int(v) for (t, f), v in fate_by_time.items()}
    save_dataset('watermelon', x, obs, genes, genes, record)
    return record


def build(which):
    """Build the datasets in ``which`` (names of TIMES) under OUT/data/; one JSON line per dataset."""
    builders = {'celltagiep': build_celltag, 'watermelon': build_watermelon}
    for ds in which:
        started = time.time()
        rec = builders[ds]()
        print(json.dumps({'built': ds, 'seconds': round(time.time() - started), 'n_cells': rec['n_cells'],
                          'inventory': rec['inventory']}), flush=True)


# ----------------------------------------------------------------------------------------------- task and scoring

TIMES = {'celltagiep': {'early': 3.0, 'targets': (12.0, 21.0), 'primary': 21.0, 'classes': CELLTAG_FATES},
         # no primary endpoint: not scored; Task loads the cells for the encoder's target pack and depth test
         'watermelon': {'early': 0.0, 'targets': (14.0,), 'classes': WATERMELON_FATES}}
SEEDS = (0, 1, 2)
K_EXPORT = 1024


def run_dir(ds, seed):
    return OUT / 'runs' / ds / f'E-A4-s{seed}'


N_BOOT, N_PERM, N_PLUGIN, N_NULL = 5000, 1000, 400, 200
K_SCORE = 64
KNN_PRIOR, KNN_ATLAS = 50, 20
OT_MAX_SOURCES, WOT_POOL, EXACT_REPEATS = 6000, 12000, 64
OT_PARAMS = {'epsilon': 0.05, 'lambda1': 1.0, 'lambda2': 50.0, 'numItermax': 5000, 'stopThr': 1e-9}
REFERENCE_ROWS = ('global-prior', 'prior-clone-weighted', 'kNN-prior', 'kNN-prior-pcaz', 'LR-same', 'LR-same-pcaz')


def reused():
    """The lineage-supervised reference module (SoftLR, C grid) with its fate metrics instance (smoothing, clone
    statistics) and its coupling instance (WOT step)."""
    fe = importlib.import_module('experiments.fate.lineage_supervised_reference')
    return fe, fe.cf, fe.diag


class Task:
    """Cells, clones, fates and splits of one dataset (QC-pass cells, metadata order)."""

    def __init__(self, ds):
        import pandas as pd
        self.ds = ds
        self.spec = TIMES[ds]
        self.classes = list(self.spec['classes'])
        self.C = len(self.classes)
        rep = REP_ROOT / ds
        self.meta = pd.read_csv(rep / 'metadata.tsv', sep='\t', keep_default_na=False, dtype={'clone': str})
        reps = np.load(rep / 'representations.npz')
        self.z = reps['scvi128'].astype(np.float32)
        self.zs = reps['scvi128_z'].astype(np.float64)
        self.pz = reps['pca_z'].astype(np.float64)
        self.t = self.meta['time'].to_numpy(dtype=float)
        self.split = self.meta['split'].astype(str).to_numpy()
        self.clone = self.meta['clone'].astype(str).to_numpy()
        self.clone_split = self.meta['clone_split'].astype(str).to_numpy()
        fate = self.meta['fate'].astype(str).to_numpy()
        index = {c: i for i, c in enumerate(self.classes)}
        self.fate = np.array([index.get(f, -1) for f in fate], dtype=np.int64)
        self.early = np.isclose(self.t, self.spec['early'])
        uniq = np.unique(self.clone[self.clone != ''])
        self.clone_ids = uniq
        self.clone_pos = np.full(len(self.meta), -1, dtype=np.int64)
        has = self.clone != ''
        self.clone_pos[has] = np.searchsorted(uniq, self.clone[has])
        self.comp = {}
        for T in self.spec['targets']:
            m = np.isclose(self.t, T) & (self.fate >= 0) & has
            c = np.zeros((len(uniq), self.C))
            np.add.at(c, (self.clone_pos[m], self.fate[m]), 1.0)
            self.comp[T] = c
        cs = {}
        for c, s in zip(self.clone[has], self.clone_split[has]):
            cs[c] = s
        self.split_of_clone = np.array([cs[c] for c in uniq])
        early_n = np.bincount(self.clone_pos[self.early & has], minlength=len(uniq))
        self.early_n = early_n
        # evaluation sources: every early cell of a linked test clone (subsets per target time and m)
        linked = early_n > 0
        any_late = np.zeros(len(uniq), dtype=bool)
        for T in self.spec['targets']:
            any_late |= self.comp[T].sum(1) > 0
        self.test_clones = np.where(linked & any_late & (self.split_of_clone == 'test'))[0]
        self.eval_rows = np.where(self.early & has & np.isin(self.clone_pos, self.test_clones))[0]

    def selection(self, T, m):
        """Evaluation sources (positions in eval_rows), their unit index, and the truth per source."""
        n_desc = self.comp[T].sum(1)
        pos = self.clone_pos[self.eval_rows]
        keep = n_desc[pos] >= m
        src = np.where(keep)[0]
        units, unit_of = np.unique(pos[src], return_inverse=True)
        q = self.comp[T][units] / self.comp[T][units].sum(1, keepdims=True)
        return {'src': src, 'unit_of': unit_of, 'units': units, 'n_units': len(units), 'q_unit': q, 'q': q[unit_of],
                'T': T, 'm': m}

    def reference(self, T, which='train', m=1):
        """Early cells of clones in `which` with >= m annotated cells at T, and their clone compositions."""
        n_desc = self.comp[T].sum(1)
        pos = self.clone_pos
        ok = self.early & (pos >= 0)
        ok[ok] = (self.split_of_clone[pos[ok]] == which) & (n_desc[pos[ok]] >= m)
        rows = np.where(ok)[0]
        Q = self.comp[T][pos[rows]] / self.comp[T][pos[rows]].sum(1, keepdims=True)
        return rows, Q, pos[rows]

    def atlas_rows(self):
        m = np.zeros(len(self.meta), dtype=bool)
        for T in self.spec['targets']:
            m |= np.isclose(self.t, T)
        m &= (self.fate >= 0) & (self.clone_split == 'train')
        return np.where(m)[0]

    def atlas(self, threads=THREADS):
        from sklearn.neighbors import KNeighborsClassifier
        rows = self.atlas_rows()
        return KNeighborsClassifier(n_neighbors=KNN_ATLAS, n_jobs=threads).fit(self.zs[rows].astype(np.float32),
                                                                                self.fate[rows]), rows

    def ot_sources(self):
        test_early = np.where(self.early & (self.split == 'test'))[0]
        if len(test_early) <= OT_MAX_SOURCES:
            return test_early
        must = self.eval_rows
        rest = np.setdiff1d(test_early, must)
        pick = np.random.default_rng(SEED).choice(rest, OT_MAX_SOURCES - len(must), replace=False)
        return np.sort(np.concatenate([must, pick]))

    def pool(self, T):
        return np.where(np.isclose(self.t, T) & (self.split == 'train'))[0]


def onehot(labels, n):
    out = np.zeros((len(labels), n))
    out[np.arange(len(labels)), labels] = 1.0
    return out


_EXACT = {}


def _exact_repeat(r):
    import ot
    X, pools, n = _EXACT['X'], _EXACT['pools'], _EXACT['n']
    rng = np.random.default_rng(SEED + 1000 + r)
    draws = [np.sort(rng.choice(p, n, replace=False)) for p in pools]
    u = np.full(n, 1.0 / n)
    prev = X[_EXACT['sources']]
    assign = np.arange(n)
    out, ok = [], True
    for d in draws:
        plan_, log = ot.emd(u, u, ot.dist(prev, X[d]), numItermax=20_000_000, log=True)
        s = plan_.argmax(1)
        ok &= bool(np.array_equal(np.sort(s), np.arange(n)) and log.get('warning') is None)
        assign = s[assign]
        out.append(d[assign])
        prev = X[d]
    return r, out, ok


def exact_ot(X, sources, pools, workers):
    import multiprocessing
    _EXACT.update(X=X, sources=sources, pools=pools, n=len(sources))
    rows = [np.zeros((len(sources), EXACT_REPEATS), dtype=np.int64) for _ in pools]
    oks = []
    with multiprocessing.get_context('fork').Pool(workers) as p:
        for r, out, ok in p.imap_unordered(_exact_repeat, range(EXACT_REPEATS)):
            for j, cells in enumerate(out):
                rows[j][:, r] = cells
            oks.append(ok)
    return rows, bool(all(oks))


def wot(X, sources, pools, targets, labels_of, C, sinkhorn):
    """Chained entropic unbalanced OT with uniform masses (Weinreb formula: D = rownorm(pi_1) pi_2 ...); returns the
    fate distribution per target time (sources x C), normalized per source."""
    import ot
    out, info = [], []
    prev_rows = sources
    trans = None
    for T, pool in zip(targets, pools):
        draw = np.sort(np.random.default_rng(SEED + int(T)).choice(pool, min(WOT_POOL, len(pool)), replace=False))
        a = np.full(len(prev_rows), 1.0 / len(prev_rows))
        b = np.full(len(draw), 1.0 / len(draw))
        pi, inf = sinkhorn(a, b, ot.dist(X[prev_rows], X[draw]), OT_PARAMS)
        if not (pi.sum(1) > 0).all():
            raise SystemExit('a WOT coupling row lost all mass')
        trans = pi / pi.sum(1, keepdims=True) if trans is None else trans @ pi
        mass = trans @ onehot(labels_of[draw], C)
        out.append(mass / mass.sum(1, keepdims=True))
        inf['draw_sha256'] = hashlib.sha256(draw.tobytes()).hexdigest()
        inf['n_draw'] = int(len(draw))
        info.append(inf)
        prev_rows = draw
    return out, info


def model_seeds(ds):
    return [s for s in SEEDS if (OUT / 'predictions' / ds / f'E-A4-s{s}' / 'summary.json').exists()]


def standardizer(ds):
    st = np.load(REP_ROOT / ds / 'metric_standardization.npz')
    return st['mean'].astype(np.float64), st['std'].astype(np.float64)


def model_labels(task, clf, seeds):
    """Atlas labels of the exported samples, (n_eval, K) int8 per seed and target time (cached)."""
    mu, sd = standardizer(task.ds)
    out = {}
    for s in seeds:
        path = OUT / 'labels' / task.ds / f'E-A4-s{s}.npz'
        if path.exists():
            z = np.load(path)
            out[s] = {T: z[f't{int(T)}'] for T in task.spec['targets']}
            continue
        d = OUT / 'predictions' / task.ds / f'E-A4-s{s}'
        summ = read_json(d / 'summary.json')
        arrays = {}
        for T in task.spec['targets']:
            f = d / f't{int(T)}.npy'
            if sha(f) != summ['files'][f.name]:
                raise SystemExit(f'{f} changed after export')
            pred = np.load(f)
            n, k, dim = pred.shape
            lab = clf.predict(((pred.reshape(-1, dim) - mu) / sd).astype(np.float32)).reshape(n, k)
            arrays[f't{int(T)}'] = lab.astype(np.int8)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        out[s] = {T: arrays[f't{int(T)}'] for T in task.spec['targets']}
    return out


def counts_of(labels, C):
    labels = np.asarray(labels, dtype=np.int64)
    return np.stack([(labels == c).sum(1) for c in range(C)], 1).astype(np.float64)


def fair_brier_counts(n, q):
    k = n.sum(1, keepdims=True)
    return (n * (n - 1)).sum(1) / (k[:, 0] * (k[:, 0] - 1)) - 2 * (q * n / k).sum(1) + 1


def brier_dist(p, q):
    return (p ** 2).sum(1) - 2 * (q * p).sum(1) + 1


def bias_draws(p, q, k, k_smooth, rng, draws=N_PLUGIN, cf=None):
    """Per source: E*[CE(q, smooth(n*/k, k_smooth))] - CE(q, smooth(p, k_smooth)), n* ~ Multinomial(k, p)."""
    base = cf.cross_entropy(q, cf.smooth_probs(p, k_smooth))
    out = np.zeros(len(p))
    for i in range(len(p)):
        sims = rng.multinomial(k, p[i], size=draws).astype(np.float64) / k
        out[i] = cf.cross_entropy(q[i][None], cf.smooth_probs(sims, k_smooth)).mean() - base[i]
    return out
