#!/usr/bin/env python3
"""CoSpar runs with the official package (cospar 0.5.0 from PyPI), in CoSpar's own Python environment.

CoSpar: Wang, Herriges, Hurley, Kotton and Klein, Nat. Biotechnol. 40:1066 (2022).  This module only runs the package and
saves its maps, plus the scores that need CoSpar's own LARRY data (outputs t1*) and the uni-fate clone truth in our cells
(outputs t3-truth*); every score of CoSpar in our protocol is computed by ``experiments/baselines/cospar_scoring.py`` in
the project environment.  CPU only.

  s2xa   state-only CoSpar (cs.tmap.infer_Tmap_from_state_info_alone) on one cell set written by
         ``cospar_scoring.py prep`` (or by the fate pipeline for the shared space): the day-2 sources, the 12,000 day-4
         and 12,000 day-6 draws of the WOT run, the raw coordinates of the space as X and as X_pca, uniform growth
         (package default).  Every parameter is the package default except initial_time_points=['2'],
         later_time_point and OT_cost.  Saves the class sums of the row-normalized transition map and of the OT
         initialization (the "plain OT" map) per source over the six coarse classes, the row sums, and the transition
         map itself (sparse).  With --tutorial: the full-data tutorial's Part III setting (days 2 and 4 merged).
  repro  reproduction on CoSpar's hematopoiesis data (cs.datasets.hematopoiesis, LARRY, 49,116 clonally labelled
         cells), the full-data tutorial's Part III settings (time points 2 and 4 merged into '24', initialize_method
         'OT', smooth_array [20, 15, 10], max_iter_N [1, 3], sparsity_threshold 0.2, use_full_Smatrix True) with OT_cost
         'GED' (Euclidean) or 'SPD' (shortest path); saves the Neu / Mo class sums of the CoSpar map and of the OT map
         per initial cell, and the cell order.  Scored by the 'repro-score' stage.
  repro-score  scores of the reproduction: the truth of CoSpar's Fig. 4 (the stored NeuMon_fate_bias, and rebuilt with
         the Weinreb method), Pearson R on the NeuMon_mask cells of days 2 and 4 with non-neutral truth (CoSpar's
         assess_fate_prediction_by_correlation), the split-half ceiling -> out/t1.json.
  repro-ceiling-posthoc  post hoc, descriptive: a state-neighbour smoothed clonal fate as a second ceiling.
  truth-ours   CoSpar's uni-fate clone truth rebuilt in our LARRY cells (the 939 day-2 test sources), after aligning
         CoSpar's cells to ours -> out/t3-truth.npz and out/t3-truth.json.
  t3-own-posthoc  post hoc, descriptive: the reproduction maps (CoSpar's own setting) scored on the cells of
         out/t3-truth.npz.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, sha

ROOT = Path(os.environ.get('COSPAR_ROOT', str(paths.work('cospar'))))
CLASSES = ('Undifferentiated', 'Neutrophil', 'Monocyte', 'Baso/Mast/Eos', 'Meg/Erythroid', 'Lymphoid/DC')
LARRY = ROOT / 'data' / 'cospar_data' / 'LARRY_adata_preprocessed.h5ad'
LARRY_URL = 'https://kleintools.hms.harvard.edu/tools/downloads/cospar/LARRY_adata_preprocessed.h5ad'


def log(msg):
    print(f'[cospar-run {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n')
    os.replace(tmp, path)


def env():
    import cospar
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'utc': now(), 'cospar': cospar.__version__,
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'threads': os.environ.get('OMP_NUM_THREADS'),
           'script_sha256': sha(Path(__file__).resolve())}
    for mod in ('numpy', 'scipy', 'scanpy', 'anndata', 'sklearn', 'pandas'):
        out[mod] = __import__(mod).__version__
    return out


def class_sums(T, labels, n_classes):
    """Per row of T (rows = initial cells, columns = later cells): sum over the columns of each class, and the row sum."""
    import scipy.sparse as ssp
    T = ssp.csr_matrix(T)
    onehot = ssp.csr_matrix((np.ones(len(labels)), (np.arange(len(labels)), labels)), shape=(len(labels), n_classes))
    return np.asarray((T @ onehot).todense()), np.asarray(T.sum(1)).ravel()


# ------------------------------------------------------------------------------------------------ CoSpar's bias and truth

TEN_FATES = ('Baso', 'Ccr7_DC', 'Eos', 'Erythroid', 'Lymphoid', 'Mast', 'Meg', 'Monocyte', 'Neutrophil', 'pDC')
TUTORIAL_FATES = TEN_FATES + ('Neu_Mon',)          # docs 20211010_map_inference.ipynb, Weinreb-method example
CONSTRUCTIONS = {                                   # rows (initial days), columns (later days), filled (t1, t2) blocks
    'A': {'rows': (2, 4), 'cols': (4, 6), 'pairs': ((2, 4), (4, 6))},           # later_time_point=None (neighbours)
    'B': {'rows': (2, 4), 'cols': (6,), 'pairs': ((2, 6), (4, 6))},              # later_time_point='6'
    'C': {'rows': (2, 4), 'cols': (4, 6), 'pairs': ((2, 4), (2, 6), (4, 6))},    # T^w(2,4), T^w(2,6), T^w(4,6)
}
RESOL = 1e-10


def cospar_bias(p_neu, p_mo, thresh):
    """CoSpar fate_bias (tool/_map.py with tool/_utils.compute_state_potential, method 'norm-sum', pseudo_count 0) on the
    fate probabilities of the row-normalized map: each fate column divided by (1e-10 + its sum over the initial cells),
    then by the global maximum; c0 = 1e-10 x max; Q = (P_A + c0) / (P_A + P_B + 2 c0) where P_A + P_B + 2 c0 > thresh,
    else 0.5."""
    F = np.stack([np.asarray(p_neu, dtype=np.float64), np.asarray(p_mo, dtype=np.float64)], 1)
    F = F / (RESOL + F.sum(0, keepdims=True))
    F = F / F.max()
    c0 = RESOL * F.max()
    f1, f2 = F[:, 0] + c0, F[:, 1] + c0
    tot = f1 + f2
    q = np.full(len(F), 0.5)
    ok = tot > thresh
    q[ok] = f1[ok] / tot[ok]
    return q


def bias_from_classsums(cs_neu, cs_mo, rowsum, thresh):
    """Bias of a transport map from its per-row class sums: CoSpar row-normalizes (1 / (1e-10 + row sum)) first."""
    d = RESOL + np.asarray(rowsum, dtype=np.float64)
    return cospar_bias(np.asarray(cs_neu) / d, np.asarray(cs_mo) / d, thresh)


def unifate(clone, state, cells_t2, fates, n_clones):
    """Clones whose later cells (cells_t2) in the selected fates cover exactly one fate (CoSpar's Weinreb method:
    compute_state_potential with fate_count=True on the clone-by-cell matrix, fate_entropy == 1)."""
    fi = {f: k for k, f in enumerate(fates)}
    sel = cells_t2[np.isin(state[cells_t2], fates)]
    if len(sel) == 0:
        return np.zeros(n_clones, dtype=bool)
    pairs = np.unique(np.stack([clone[sel], np.array([fi[x] for x in state[sel]])], 1), axis=0)
    return np.bincount(pairs[:, 0], minlength=n_clones) == 1


def weinreb_bias(clone, time, state, construction, fates, thresh, col_mask=None, rows=None):
    """CoSpar's Weinreb-method transition map T^w_ij = number of shared uni-fate clones (one barcode per cell: 0 / 1) on
    the construction's blocks, then cospar_bias toward Neutrophil vs Monocyte over its rows.  col_mask restricts the later
    cells (split halves).  Returns (row cell indices, Q, P_neu, P_mo)."""
    C = CONSTRUCTIONS[construction]
    n_clones = int(clone.max()) + 1
    bar = clone >= 0
    if rows is None:
        rows = np.where(bar & np.isin(time, C['rows']))[0]
    cm = bar & np.isin(time, C['cols'])
    if col_mask is not None:
        cm &= col_mask
    tot, neu, mo = (np.zeros(len(rows)) for _ in range(3))
    for t1, t2 in C['pairs']:
        c2 = np.where(cm & (time == t2))[0]
        uni = unifate(clone, state, c2, fates, n_clones)
        ct = np.bincount(clone[c2], minlength=n_clones).astype(np.float64)
        cn = np.bincount(clone[c2][state[c2] == 'Neutrophil'], minlength=n_clones).astype(np.float64)
        cmo = np.bincount(clone[c2][state[c2] == 'Monocyte'], minlength=n_clones).astype(np.float64)
        r = np.where(time[rows] == t1)[0]
        k = clone[rows[r]]
        w = uni[k].astype(np.float64)
        tot[r] += ct[k] * w
        neu[r] += cn[k] * w
        mo[r] += cmo[k] * w
    p_neu, p_mo = neu / (RESOL + tot), mo / (RESOL + tot)
    return rows, cospar_bias(p_neu, p_mo, thresh), p_neu, p_mo


def split_masks(clone, time, cols_days, rng):
    """One split-half draw: every clone's later cells (cols_days) permuted, the first floor(m/2) form half A."""
    later = np.where((clone >= 0) & np.isin(time, cols_days))[0]
    order = later[np.lexsort((rng.random(len(later)), clone[later]))]
    a = np.zeros(len(clone), dtype=bool)
    b = np.zeros(len(clone), dtype=bool)
    starts = np.flatnonzero(np.r_[True, np.diff(clone[order]) != 0])
    ends = np.r_[starts[1:], len(order)]
    for s0, e0 in zip(starts, ends):
        m = e0 - s0
        a[order[s0:s0 + m // 2]] = True
        b[order[s0 + m // 2:e0]] = True
    return a, b


def pearson(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float('nan')
    return float(np.corrcoef(x, y)[0, 1])


def split_half_ceiling(clone, time, state, construction, fates, thresh, cells, n_splits=200, seed=20261009):
    """Mean over splits of Pearson(Q_A, Q_B) on the scored cells that are non-neutral in both halves."""
    C = CONSTRUCTIONS[construction]
    rows_all = np.where((clone >= 0) & np.isin(time, C['rows']))[0]
    pos = np.searchsorted(rows_all, cells)
    if not np.array_equal(rows_all[pos], cells):
        raise SystemExit('ceiling cells are not rows of the construction')
    vals, ns = [], []
    for s in range(n_splits):
        a, b = split_masks(clone, time, C['cols'], np.random.default_rng([seed, s]))
        _, qa, _, _ = weinreb_bias(clone, time, state, construction, fates, thresh, col_mask=a)
        _, qb, _, _ = weinreb_bias(clone, time, state, construction, fates, thresh, col_mask=b)
        qa, qb = qa[pos], qb[pos]
        ok = (qa != 0.5) & (qb != 0.5)
        vals.append(pearson(qa[ok], qb[ok]))
        ns.append(int(ok.sum()))
    v = np.array(vals)
    return {'ceiling': float(np.nanmean(v)), 'sd_over_splits': float(np.nanstd(v)), 'q025_q975': [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))],
            'n_cells_both_nonneutral_median': float(np.median(ns)), 'n_splits': n_splits}


def boot_r(q_pred, q_true, n_boot=2000, seed=20261009, groups=None):
    """95% bootstrap interval of Pearson R: resample cells (or, with groups, whole clones)."""
    rng = np.random.default_rng(seed)
    n = len(q_true)
    out = []
    if groups is None:
        for _ in range(n_boot):
            i = rng.integers(0, n, n)
            out.append(pearson(q_pred[i], q_true[i]))
    else:
        u, inv = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inv == k) for k in range(len(u))]
        for _ in range(n_boot):
            pick = rng.integers(0, len(u), len(u))
            i = np.concatenate([members[k] for k in pick])
            out.append(pearson(q_pred[i], q_true[i]))
    out = np.array(out)
    return [float(np.nanquantile(out, 0.025)), float(np.nanquantile(out, 0.975))]


# ------------------------------------------------------------------------------------------------ CoSpar on our cell sets


def run_s2xa(cells, cost, later, out, tutorial=False):
    import anndata as ad
    import cospar as cs
    import pandas as pd
    import scipy.sparse as ssp
    out = Path(out)
    if (out / 'run.json').exists():
        raise SystemExit(f'{out} has a finished run')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with np.load(cells) as z:
        rows, tcode, X, coarse = z['rows'], z['time'], z['coords'].astype(np.float32), z['coarse']
        n_src = int(z['n_src'])
    tinfo = np.array([str(int(v)) for v in tcode], dtype='<U8')
    if tutorial:                               # post hoc: the full-data tutorial's Part III (days 2 and 4 merged)
        if later != 6:
            raise SystemExit('the tutorial setting maps to day 6 only')
        tinfo[np.isin(tcode, (2, 4))] = '24'
    cs.settings.data_path = str(out / 'cospar_data')
    cs.settings.figure_path = str(out / 'cospar_fig')
    cs.settings.verbosity = 2
    adata = ad.AnnData(X=X.copy())
    adata.obs_names = [str(r) for r in rows]
    adata.var_names = [f's2xa_{k}' for k in range(X.shape[1])]
    adata.obs['state_info'] = pd.Categorical([CLASSES[c] for c in coarse])
    adata = cs.pp.initialize_adata_object(adata, time_info=tinfo, X_pca=X.copy(), X_emb=X[:, :2].copy(),
                                          X_clone=ssp.csr_matrix((len(rows), 1)),
                                          data_des=f'cospar-v1-{out.name}')
    cs.hf.update_time_ordering(adata, updated_ordering=['24', '6'] if tutorial else ['2', '4', '6'])
    log(f'{out.name}: {adata.shape[0]} cells ({n_src} sources), OT_cost {cost}, later time point {later}, tutorial {tutorial}')
    if tutorial:
        res = cs.tmap.infer_Tmap_from_state_info_alone(adata, initial_time_points=['24'], later_time_point='6',
                                                       initialize_method='OT', OT_cost=cost, smooth_array=[20, 15, 10],
                                                       max_iter_N=[1, 3], sparsity_threshold=0.2, use_full_Smatrix=True)
    else:
        res = cs.tmap.infer_Tmap_from_state_info_alone(adata, initial_time_points=['2'], later_time_point=str(later),
                                                       OT_cost=cost)
    names = np.asarray(res.obs_names)
    t1, t2 = np.asarray(res.uns['Tmap_cell_id_t1']), np.asarray(res.uns['Tmap_cell_id_t2'])
    if tutorial:                               # rows are the day-2 and day-4 cells; keep the day-2 sources
        keep = np.isin(names[t1].astype(np.int64), rows[:n_src])
        t1 = t1[keep]
        res.uns['transition_map'] = ssp.csr_matrix(res.uns['transition_map'])[np.flatnonzero(keep)]
        res.uns['OT_transition_map'] = ssp.csr_matrix(res.uns['OT_transition_map'])[np.flatnonzero(keep)]
    src_rows, tgt_rows = names[t1].astype(np.int64), names[t2].astype(np.int64)
    if not np.array_equal(src_rows, rows[:n_src]):
        raise SystemExit('the map rows are not the sources in input order')
    expect = rows[tcode == later]
    if not np.array_equal(tgt_rows, expect):
        raise SystemExit('the map columns are not the later cells in input order')
    pos = {r: k for k, r in enumerate(rows)}
    lab = coarse[[pos[r] for r in tgt_rows]]
    T = ssp.csr_matrix(res.uns['transition_map'])
    OT = ssp.csr_matrix(res.uns['OT_transition_map'])
    cT, rT = class_sums(T, lab, len(CLASSES))
    cO, rO = class_sums(OT, lab, len(CLASSES))
    np.savez_compressed(out / 'classsums.npz', src_rows=src_rows, tgt_rows=tgt_rows, cospar=cT, cospar_rowsum=rT,
                        ot=cO, ot_rowsum=rO)
    ssp.save_npz(out / 'transition_map.npz', T.astype(np.float32))
    params = {'initial_time_points': ['24'] if tutorial else ['2'], 'later_time_point': str(later), 'OT_cost': cost,
              'tutorial_part_III': bool(tutorial),
              'other_parameters': 'package defaults of infer_Tmap_from_state_info_alone (OT_epsilon 0.02, OT_dis_KNN 5, '
                                  'sparsity_threshold 0.2, CoSpar_KNN 20, smooth_array [15, 10, 5], max_iter_N [1, 5], '
                                  'epsilon_converge [0.05, 0.05], trunca_threshold [0.001, 0.01], use_full_Smatrix True, '
                                  'normalization_mode 1); uniform growth (no cell_growth_rate)'}
    rec = {'utc': now(), 'cells': str(cells), 'cells_sha256': sha(cells), 'parameters': params,
           'n_sources': n_src, 'n_targets': int(len(tgt_rows)), 'n_cells': int(len(rows)),
           'cospar_rows_zero': int((rT <= 0).sum()), 'ot_rows_zero': int((rO <= 0).sum()),
           'cospar_nnz': int(T.nnz), 'seconds': time.time() - started,
           'classsums_sha256': sha(out / 'classsums.npz'), 'transition_map_sha256': sha(out / 'transition_map.npz'),
           'environment': env()}
    write_json(out / 'run.json', rec)
    log(f'{out.name}: done in {rec["seconds"]:.0f}s; zero rows CoSpar {rec["cospar_rows_zero"]}, OT {rec["ot_rows_zero"]}')


# ------------------------------------------------------------------------------------------------ reproduction maps


def larry():
    import cospar as cs
    if not LARRY.exists():
        # the server of the pinned package's loader refused the download; the same file from the URL the loader used
        # up to CoSpar commit 61ee3a2647 (2024-06-12), through the loader's own download function
        ok = cs.datasets._check_datafile_present_and_download(LARRY, LARRY_URL)
        if not ok:
            raise SystemExit('LARRY download failed')
    cs.settings.data_path = str(LARRY.parent)
    return cs.datasets.hematopoiesis()


def run_repro(cost, out, smoke=0):
    import cospar as cs
    out = Path(out)
    if (out / 'run.json').exists():
        raise SystemExit(f'{out} has a finished run')
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    adata_orig = larry()
    if smoke:                                  # code-path check only: a random subset of cells, never a result
        keep = np.sort(np.random.default_rng(0).choice(adata_orig.shape[0], smoke, replace=False))
        adata_orig = adata_orig[keep].copy()
    cs.settings.data_path = str(out / 'cospar_data')
    cs.settings.figure_path = str(out / 'cospar_fig')
    cs.settings.verbosity = 2
    Path(cs.settings.data_path).mkdir(parents=True, exist_ok=True)
    adata_orig.uns['data_des'] = [f'LARRY-{out.name}']
    order = np.asarray(adata_orig.obs_names).astype(str)
    # the tutorial (docs 20210121_all_hematopoietic_data_v3.ipynb, Parts II and III) merges days 2 and 4 into '24'
    time_info = np.array(adata_orig.obs['time_info']).astype('<U8')      # '<U1' would truncate '24' to '2'
    orig_time = time_info.copy()
    time_info[time_info == '2'] = '24'
    time_info[time_info == '4'] = '24'
    adata_orig.obs['time_info'] = time_info
    adata_orig = cs.pp.initialize_adata_object(adata_orig)
    cs.hf.update_time_ordering(adata_orig, updated_ordering=['24', '6'])
    log(f'repro {cost}: {adata_orig.shape}')
    res = cs.tmap.infer_Tmap_from_state_info_alone(adata_orig, initial_time_points=['24'], later_time_point='6',
                                                   initialize_method='OT', OT_cost=cost, smooth_array=[20, 15, 10],
                                                   max_iter_N=[1, 3], sparsity_threshold=0.2, use_full_Smatrix=True)
    names = np.asarray(res.obs_names).astype(str)
    t1, t2 = np.asarray(res.uns['Tmap_cell_id_t1']), np.asarray(res.uns['Tmap_cell_id_t2'])
    state = np.asarray(res.obs['state_info']).astype(str)
    lab = np.array([{'Neutrophil': 0, 'Monocyte': 1}.get(s, 2) for s in state[t2]])
    sums = {}
    for key in ('transition_map', 'OT_transition_map'):
        c, r = class_sums(res.uns[key], lab, 3)
        sums[key] = (c[:, :2], r)
    pos = {n: k for k, n in enumerate(order)}
    np.savez_compressed(out / 'classsums.npz', init_index=np.array([pos[n] for n in names[t1]]),
                        later_index=np.array([pos[n] for n in names[t2]]),
                        cospar=sums['transition_map'][0], cospar_rowsum=sums['transition_map'][1],
                        ot=sums['OT_transition_map'][0], ot_rowsum=sums['OT_transition_map'][1],
                        orig_time_init=orig_time[[pos[n] for n in names[t1]]])
    rec = {'utc': now(), 'data': str(LARRY), 'data_sha256': sha(LARRY), 'data_url': LARRY_URL, 'smoke': smoke,
           'parameters': {'initial_time_points': ['24'], 'later_time_point': '6', 'initialize_method': 'OT',
                          'OT_cost': cost, 'smooth_array': [20, 15, 10], 'max_iter_N': [1, 3], 'sparsity_threshold': 0.2,
                          'use_full_Smatrix': True, 'others': 'package defaults (OT_epsilon 0.02, OT_dis_KNN 5, '
                                                              'CoSpar_KNN 20, uniform growth)'},
           'n_init': int(len(t1)), 'n_later': int(len(t2)), 'seconds': time.time() - started,
           'classsums_sha256': sha(out / 'classsums.npz'), 'environment': env()}
    write_json(out / 'run.json', rec)
    log(f'repro {cost}: done in {rec["seconds"]:.0f}s')


# ------------------------------------------------------------------------------------------------ reproduction scores


def larry_arrays():
    import anndata as ad
    a = ad.read_h5ad(LARRY, backed='r')
    Xc = a.obsm['X_clone'][:].tocsr()
    nnz = np.diff(Xc.indptr)
    if nnz.max() > 1:
        raise SystemExit('a LARRY cell carries more than one clone')
    clone = np.full(Xc.shape[0], -1, dtype=np.int64)
    clone[nnz > 0] = Xc.indices[Xc.indptr[:-1][nnz > 0]]
    out = {'clone': clone, 'time': a.obs['time_info'].astype(str).astype(float).to_numpy(),
           'state': a.obs['state_info'].astype(str).to_numpy(), 'truth': a.obs['NeuMon_fate_bias'].to_numpy(),
           'mask': a.obs['NeuMon_mask'].to_numpy().astype(bool), 'emb': np.asarray(a.obsm['X_emb'][:])}
    a.file.close()
    return out


def package_truth(construction, fates, thresh):
    """Check GT-truth-impl: CoSpar's own Weinreb map and fate_bias (constructions A and B only)."""
    import cospar as cs
    adata = larry()
    cs.settings.data_path = str(ROOT / 'out' / 't1-pkg')
    cs.settings.figure_path = str(ROOT / 'out' / 't1-pkg-fig')
    cs.settings.verbosity = 0
    later = None if construction == 'A' else '6'
    res = cs.tmap.infer_Tmap_from_clonal_info_alone(adata, method='weinreb', later_time_point=later,
                                                    selected_fates=list(fates))
    res.uns['transition_map'] = res.uns['clonal_transition_map']
    cs.hf.check_available_map(res)
    cs.tl.fate_bias(res, selected_fates=['Neutrophil', 'Monocyte'], source='transition_map', pseudo_count=0,
                    sum_fate_prob_thresh=thresh)
    t1 = np.asarray(res.uns['Tmap_cell_id_t1'])
    names = np.asarray(res.obs_names).astype(int)
    q = np.asarray(res.obs['fate_bias_transition_map_Neutrophil*Monocyte'])[t1]
    return names[t1], q


def stage_repro_score():
    t0 = time.time()
    L = larry_arrays()
    clone, tday, state, truth, mask = L['clone'], L['time'], L['state'], L['truth'], L['mask']
    scored = np.where(mask & np.isin(tday, (2.0, 4.0)) & (np.abs(truth - 0.5) > 0))[0]
    out = {'utc': now(), 'data_sha256': sha(LARRY), 'n_cells': int(len(clone)),
           'scored_cells': {'n': int(len(scored)), 'day2': int((tday[scored] == 2).sum()), 'day4': int((tday[scored] == 4).sum())}}
    # truth rebuild: candidate constructions against the stored NeuMon_fate_bias (masked day-2 / day-4 cells)
    masked = np.where(mask & np.isin(tday, (2.0, 4.0)))[0]
    grid = {}
    for cons in CONSTRUCTIONS:
        for fl_name, fl in (('ten', TEN_FATES), ('tutorial', TUTORIAL_FATES)):
            for th in (0.0, 0.05, 0.1):
                rows, q, _, _ = weinreb_bias(clone, tday, state, cons, fl, th)
                full = np.full(len(clone), np.nan)
                full[rows] = q
                agree = np.abs(full[masked] - truth[masked]) < 1e-6
                agree_s = np.abs(full[scored] - truth[scored]) < 1e-6
                grid[f'{cons}|{fl_name}|{th}'] = {'agree_masked': float(np.nanmean(agree)), 'agree_scored': float(agree_s.mean()),
                                                 'nonneutral_masked': int((np.abs(full[masked] - 0.5) > 0).sum())}
    order = sorted(grid, key=lambda k: (-grid[k]['agree_masked'], 'ABC'.index(k[0]), float(k.split('|')[2]),
                                        k.split('|')[1] != 'ten'))
    best = order[0]
    out['truth_rebuild'] = {'grid': grid, 'selected': best, 'rule': 'highest agreement on masked day-2/4 cells; ties: '
                            'A < B < C, smaller threshold, ten-fate list'}
    log(f'truth rebuild: selected {best} agreement {grid[best]}')
    # check GT-truth-impl: the re-implementation equals the package on constructions A and B (tutorial fates, 0.05)
    impl = {}
    for cons in ('A', 'B'):
        names, qpkg = package_truth(cons, TUTORIAL_FATES, 0.05)
        rows, q, _, _ = weinreb_bias(clone, tday, state, cons, TUTORIAL_FATES, 0.05)
        full = np.full(len(clone), np.nan)
        full[rows] = q
        impl[cons] = {'n_rows': int(len(names)), 'max_abs_diff': float(np.nanmax(np.abs(full[names] - qpkg))),
                      'rows_equal': bool(np.array_equal(np.sort(names), rows))}
        log(f'GT-truth-impl {cons}: {impl[cons]}')
    out['GT_truth_impl'] = {'rows': impl, 'pass': all(v['max_abs_diff'] <= 1e-9 and v['rows_equal'] for v in impl.values())}
    # predictions: CoSpar and plain OT, GED and SPD
    preds, arrays = {}, {'scored': scored, 'truth': truth[scored]}
    for cost in ('GED', 'SPD'):
        run = ROOT / 'runs' / f'repro-{cost}'
        if not (run / 'run.json').exists():
            preds[cost] = 'not finished'
            continue
        z = dict(np.load(run / 'classsums.npz'))
        init = z['init_index']
        pos = np.full(len(clone), -1)
        pos[init] = np.arange(len(init))
        if (pos[scored] < 0).any():
            raise SystemExit('a scored cell is not an initial cell of the map')
        for kind in ('cospar', 'ot'):
            for th in (0.05, 0.0, 0.1):
                q = bias_from_classsums(z[kind][:, 0], z[kind][:, 1], z[f'{kind}_rowsum'], th)[pos[scored]]
                key = f'{kind}-{cost}|{th}'
                arrays[key] = q
                rec = {'R': pearson(q, truth[scored]), 'n': int(len(scored)),
                       'n_pred_neutral': int((q == 0.5).sum())}
                if th == 0.05:
                    rec['R_ci95_cells'] = boot_r(q, truth[scored])
                    rec['R_ci95_clones'] = boot_r(q, truth[scored], groups=clone[scored])
                    for d in (2.0, 4.0):
                        sel = tday[scored] == d
                        rec[f'R_day{int(d)}'] = pearson(q[sel], truth[scored][sel])
                preds[key] = rec
                log(f'reproduction {key}: R {rec["R"]:.4f}')
    out['predictions'] = preds
    g = preds.get('cospar-GED|0.05')
    out['GT_repro'] = {'target': 0.69, 'tolerance': 0.03, 'R': None if not isinstance(g, dict) else g['R'],
                       'pass': None if not isinstance(g, dict) else bool(abs(g['R'] - 0.69) <= 0.03)}
    # split-half ceiling on the scored cells (stored-truth cells), selected construction
    cons, fl_name, th = best.split('|')
    fl = TEN_FATES if fl_name == 'ten' else TUTORIAL_FATES
    out['ceiling'] = {'selected_construction': split_half_ceiling(clone, tday, state, cons, fl, float(th), scored),
                      'paper': 0.72}
    log(f'reproduction ceiling: {out["ceiling"]["selected_construction"]["ceiling"]:.4f}')
    out['seconds'] = time.time() - t0
    out['environment'] = env()
    np.savez_compressed(ROOT / 'out' / 't1-arrays.npz', **arrays)
    write_json(ROOT / 'out' / 't1.json', out)


def stage_repro_ceiling_posthoc():
    """Post hoc, descriptive (the split-half ceiling fixed before scoring came out at 1.00 on CoSpar's data, not the
    paper's 0.72): what the dashed line of CoSpar's Fig. 4g ("Smoothed clonal fate") measures.  Candidate: a
    state-neighbour predictor of the clonal truth - each scored cell's bias predicted by the mean stored truth of its
    k nearest scored cells in CoSpar's 40-PC space, excluding cells of its own clone (no clonal information of the cell
    itself); R with the truth for k in (5, 10, 20, 50).  Enters no reading."""
    import anndata as ad
    from sklearn.neighbors import NearestNeighbors
    L = larry_arrays()
    a = ad.read_h5ad(LARRY, backed='r')
    pcs = np.asarray(a.obsm['X_pca'][:])
    a.file.close()
    clone, tday, truth, mask = L['clone'], L['time'], L['truth'], L['mask']
    scored = np.where(mask & np.isin(tday, (2.0, 4.0)) & (np.abs(truth - 0.5) > 0))[0]
    X = pcs[scored]
    nn = NearestNeighbors(n_neighbors=200).fit(X)
    _, idx = nn.kneighbors(X)
    out = {'utc': now(), 'n': int(len(scored)), 'rows': {}}
    for k in (5, 10, 20, 50):
        pred = np.empty(len(scored))
        for i in range(len(scored)):
            cand = [j for j in idx[i] if j != i and clone[scored[j]] != clone[scored[i]]][:k]
            pred[i] = truth[scored][cand].mean()
        out['rows'][f'k{k}'] = {'R': pearson(pred, truth[scored]), 'R_ci95_cells': boot_r(pred, truth[scored])}
        log(f'post hoc smoothed clonal fate k={k}: R {out["rows"][f"k{k}"]["R"]:.4f}')
    out['environment'] = env()
    write_json(ROOT / 'out' / 't1-ceiling-posthoc.json', out)


# ------------------------------------------------------------------------------------------------ CoSpar's truth in our data


OUR_META = paths.work('self_coupling_core', 's2xa', 'reps', 'weinrebs2xa', 'metadata.tsv')
OUR_MTX = paths.data('external', 'larry_geo', 'GSM4185642_stateFate_inVitro_clone_matrix.mtx.gz')
OUR_EVALSET = paths.work('fate', 'clone_fate_metrics', 'evalset.npz')
ORTHOLOG = paths.data('processed', 'larry', 'counts.h5ad')


def our_arrays():
    import pandas as pd
    from scipy.io import mmread
    meta = pd.read_csv(OUR_META, sep='\t')
    M = mmread(str(OUR_MTX)).tocsr()
    nnz = np.diff(M.indptr)
    if nnz.max() > 1:
        raise SystemExit('a cell carries more than one clone barcode')
    clone = np.full(M.shape[0], -1, dtype=np.int64)
    clone[np.repeat(np.arange(M.shape[0]), nnz)] = M.indices
    return clone, meta['time'].to_numpy(dtype=float), meta['cell_type'].astype(str).to_numpy()


def align_larry(L, clone, tday):
    """CoSpar cell k -> our row: order-preserving alignment of (time, clone) over our barcoded cells, then check
    GT-align: CoSpar's SPRING coordinates equal the SPRING-x / SPRING-y of our LARRY counts file."""
    import h5py
    bar = np.where(clone >= 0)[0]
    match = np.full(len(L['clone']), -1)
    i = j = 0
    while i < len(match) and j < len(bar):
        r = bar[j]
        if L['clone'][i] == clone[r] and L['time'][i] == tday[r]:
            match[i] = r
            i += 1
        j += 1
    if (match < 0).any():
        raise SystemExit('alignment incomplete')
    with h5py.File(ORTHOLOG, 'r') as f:
        sx, sy = f['obs']['SPRING-x'][:].astype(float), f['obs']['SPRING-y'][:].astype(float)
    d = np.abs(L['emb'][:, 0] - sx[match]) + np.abs(L['emb'][:, 1] - sy[match])
    return match, {'n': int(len(match)), 'spring_max_abs_diff': float(d.max()), 'pass': bool(d.max() <= 0.0011)}


def stage_truth_ours():
    t0 = time.time()
    t1 = json.loads((ROOT / 'out' / 't1.json').read_text())
    cons, fl_name, th = t1['truth_rebuild']['selected'].split('|')
    th = float(th)
    L = larry_arrays()
    clone, tday, ctype = our_arrays()
    missing = [f for f in TEN_FATES if f not in set(ctype)]
    if missing:
        raise SystemExit(f'fates missing from our annotation: {missing}')
    match, gate = align_larry(L, clone, tday)
    if not gate['pass']:
        raise SystemExit(f'GT-align failed: {gate}')
    mask_ours = np.zeros(len(clone), dtype=bool)
    mask_ours[match[L['mask']]] = True
    stored = np.full(len(clone), np.nan)
    stored[match] = L['truth']
    rows, q, p_neu, p_mo = weinreb_bias(clone, tday, ctype, cons, TEN_FATES, th)
    qfull = np.full(len(clone), np.nan)
    qfull[rows] = q
    with np.load(OUR_EVALSET) as ev:
        sources = ev['source_rows']
    in_mask = mask_ours[sources]
    nonneutral = np.abs(qfull[sources] - 0.5) > 0
    nonneutral_stored = np.abs(stored[sources] - 0.5) > 0
    sel = np.where(in_mask & nonneutral)[0]                   # positions among the 939 sources (primary)
    sel_s = np.where(in_mask & nonneutral_stored)[0]          # sensitivity: CoSpar's stored truth non-neutral
    cells = sources[sel]
    agree = np.abs(qfull[cells] - stored[cells]) < 1e-6
    ceil = split_half_ceiling(clone, tday, ctype, cons, TEN_FATES, th, np.sort(cells)) if len(cells) >= 3 else None
    np.savez_compressed(ROOT / 'out' / 't3-truth.npz', sources=sources, sel=sel, sel_stored=sel_s, q_truth=qfull[sources],
                        q_stored=stored[sources], clone=clone[sources], mask=in_mask)
    out = {'utc': now(), 'construction': cons, 'fates': 'ten mature fates', 'threshold': th, 'GT_align': gate,
           'n_sources': int(len(sources)), 'n_sources_in_mask': int(in_mask.sum()),
           'n_intersection': int(len(sel)), 'n_intersection_stored_truth': int(len(sel_s)),
           'n_clones_intersection': int(len(np.unique(clone[cells]))),
           'agreement_with_stored_truth_on_intersection': float(agree.mean()) if len(cells) else None,
           'truth_balance': {'neu_biased': int((qfull[cells] > 0.5).sum()), 'mo_biased': int((qfull[cells] < 0.5).sum())},
           'ceiling': ceil, 'seconds': time.time() - t0, 'environment': env()}
    write_json(ROOT / 'out' / 't3-truth.json', out)
    log(f'truth-ours: n = {len(sel)} (stored-truth version {len(sel_s)}), ceiling {None if ceil is None else round(ceil["ceiling"], 4)}')


def stage_t3_own_posthoc():
    """Post hoc, descriptive: CoSpar in its own setting (the reproduction maps on CoSpar's data and 40 PCs, all cells in
    the targets) scored on the cells of out/t3-truth.npz, i.e. the CoSpar-scored cells that are our day-2 test sources,
    with CoSpar's stored truth (the stored-truth sensitivity set).  Separates the cell-selection part of the 0.69 from
    the representation and hold-out part."""
    t1 = json.loads((ROOT / 'out' / 't1.json').read_text())
    A = dict(np.load(ROOT / 'out' / 't1-arrays.npz'))
    z = dict(np.load(ROOT / 'out' / 't3-truth.npz'))
    L = larry_arrays()
    clone, tday, _ = our_arrays()
    match, gate = align_larry(L, clone, tday)
    if not gate['pass']:
        raise SystemExit('GT-align failed')
    ours_to_larry = np.full(len(clone), -1)
    ours_to_larry[match] = np.arange(len(match))
    out = {'utc': now(), 'GT_align': gate, 'sets': {}}
    for key, sel in (('stored_truth_cells', z['sel_stored']), ('primary_cells', z['sel'])):
        cells = ours_to_larry[z['sources'][sel]]
        if (cells < 0).any():
            raise SystemExit('a cell of t3-truth.npz is not a CoSpar cell')
        pos = np.searchsorted(A['scored'], cells)
        ok = (pos < len(A['scored'])) & (A['scored'][np.minimum(pos, len(A['scored']) - 1)] == cells)
        pos, cells = pos[ok], cells[ok]
        truth = A['truth'][pos]
        block = {'n': int(len(cells)), 'n_not_scored_by_cospar': int((~ok).sum()), 'rows': {}}
        for k in A:
            if '|' in k:
                q = A[k][pos]
                block['rows'][k] = {'R': pearson(q, truth), 'R_ci95_cells': boot_r(q, truth, seed=20261010)}
        out['sets'][key] = block
        log(f't3-own {key}: n {len(cells)}; ' + '; '.join(f'{k} {v["R"]:.3f}' for k, v in block['rows'].items() if k.endswith('|0.05')))
    out['environment'] = env()
    write_json(ROOT / 'out' / 't3-own-posthoc.json', out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('s2xa', 'repro', 'repro-score', 'repro-ceiling-posthoc', 'truth-ours', 't3-own-posthoc'))
    ap.add_argument('--cells')
    ap.add_argument('--cost', choices=('SPD', 'GED'))
    ap.add_argument('--later', type=int, default=6)
    ap.add_argument('--out')
    ap.add_argument('--smoke', type=int, default=0, help='repro: random subset of this many cells (code-path check)')
    ap.add_argument('--tutorial', action='store_true', help='s2xa, post hoc: the tutorial Part III setting (days 2 and 4 merged)')
    args = ap.parse_args()
    if args.stage == 's2xa':
        run_s2xa(args.cells, args.cost, args.later, args.out, args.tutorial)
    elif args.stage == 'repro':
        run_repro(args.cost, args.out, args.smoke)
    elif args.stage == 'repro-score':
        stage_repro_score()
    elif args.stage == 'repro-ceiling-posthoc':
        stage_repro_ceiling_posthoc()
    elif args.stage == 't3-own-posthoc':
        stage_t3_own_posthoc()
    else:
        stage_truth_ours()


if __name__ == '__main__':
    main()
