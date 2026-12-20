#!/usr/bin/env python3
"""Positive control of the scDiffEq baseline: scDiffEq trained and scored in the authors' own Task-1 representation.

Runs in scDiffEq's own environment (interpreter ``$CW_SCDIFFEQ_PYTHON``; at most 8 threads), with the repository root
on ``PYTHONPATH`` and the unpacked LARRY-dataset 0.1.0.dev5 wheel (the authors' scoring code) put on sys.path.
Training and sampling run in ``experiments.baselines.scdiffeq_positive_control_runner``.

  prep     checks the authors' Task-1 AnnData (adata.Weinreb2020.in_vitro.task_02.fate_prediction.h5ad, figshare
           41591139) against our copies of the Weinreb data and writes the runner input
           $SCDIFFEQ_ROOT/pc/inputs/task1.h5ad
  score    the authors' scoring of every candidate checkpoint (see stage_score)
  report   results.json / results.md
  figure   validation loss per seed and test accuracy per candidate checkpoint

Inputs: the authors' file in $SCDIFFEQ_ROOT/pc/scdiffeq_data/ (with the download record PROVENANCE.json), the LARRY
counts file of the dataset repository (cell metadata), the GEO clone matrix of GSE140802, PRESCIENT's KEGG growth file,
the LARRY-dataset wheel and the fate-prediction reference (configs/baselines/larry_fate_prediction_reference.json).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

ROOT = Path(os.environ.get('SCDIFFEQ_ROOT', str(paths.work('scdiffeq'))))
PC = ROOT / 'pc'
AUTHORS_H5AD = PC / 'scdiffeq_data' / 'adata.Weinreb2020.in_vitro.task_02.fate_prediction.h5ad'
AUTHORS_SHA = '04c8664a7f740abf4be5540a50337dd78ecf2c8e59cbbc7b4c931b6617e4b71c'
AUTHORS_MD5 = 'cdb2851be31780c673d5e0b84f59ca5a'          # figshare API computed_md5 of file 41591139
INPUT = PC / 'inputs' / 'task1.h5ad'
OUT = PC / 'out'
RUNS = PC / 'runs'
LARRY_SRC = paths.third_party('LARRY-dataset', 'larry-src')
LARRY_WHEEL = paths.third_party('LARRY-dataset', 'larry_dataset-0.1.0.dev5-py3-none-any.whl')
LARRY_WHEEL_SHA = 'e0f15acb327bc3a4ee2b3ef0ffcf7a78df3a66bf82696dde2ed36158c7d6a945'
ORTHO = paths.data('processed', 'larry', 'counts.h5ad')
GEO_MTX = paths.data('external', 'larry_geo', 'GSM4185642_stateFate_inVitro_clone_matrix.mtx.gz')
GEO_MTX_SHA = '3ec9c54e9b1b53697f2a247609014c903e6670cc28a5cf0d8016810a101a7148'
PRESCIENT_GROWTH = paths.third_party('prescient-analysis', 'artifacts', 'data', 'data', 'Weinreb2020_fate',
                                     'Weinreb2020_growth-all_kegg.pt')
PRESCIENT_GROWTH_SHA = '38d2c5e09c5a70a491628db1266d3ff5c19f04dfd789e089150052ed5a354ec4'
REF = paths.repo('configs', 'baselines', 'larry_fate_prediction_reference.json')
OBS_KEEP = ['Time point', 'Well', 'train', 'test', 'W', 'Cell type annotation', 'clone_idx']


def log(msg):
    print(f'[scdiffeq-pc {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def fp(items):
    """Fingerprint rule of the fate-prediction reference: sha256(",".join(items))[:16]."""
    return hashlib.sha256(','.join(str(x) for x in items).encode()).hexdigest()[:16]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    os.replace(tmp, path)


def larry():
    if str(LARRY_SRC) not in sys.path:
        sys.path.insert(0, str(LARRY_SRC))
    import larry as _larry
    return _larry


def stage_prep():
    import anndata
    import pandas as pd
    import scipy.sparse as sp
    from scipy.io import mmread
    import sklearn.decomposition
    import sklearn.preprocessing
    import torch
    gates, info = {}, {}
    # -- the authors' file and code
    gates['GT-file-sha256'] = sha(AUTHORS_H5AD) == AUTHORS_SHA
    gates['GT-file-md5'] = md5(AUTHORS_H5AD) == AUTHORS_MD5
    gates['GT-larry-wheel'] = sha(LARRY_WHEEL) == LARRY_WHEEL_SHA
    ref = read_json(REF)
    lf = LARRY_SRC / 'larry' / 'tasks' / 'fate_prediction'
    gates['GT-larry-F_obs-file'] = sha(lf / 'F_obs.csv') == ref['files']['F_obs.csv']['sha256']
    gates['GT-larry-subsets-file'] = sha(lf / 'FatePredictionSubsets.pkl') == ref['files']['FatePredictionSubsets.pkl']['sha256']
    a = anndata.read_h5ad(AUTHORS_H5AD)
    o = a.obs
    n = a.n_obs
    info['authors_adata'] = {'shape': list(a.shape), 'obs': list(o.columns), 'obsm': {k: list(v.shape) for k, v in a.obsm.items()},
                             'layers': list(a.layers.keys()), 'X_type': type(a.X).__name__, 'X_dtype': str(a.X.dtype),
                             'X_pca_dtype': str(a.obsm['X_pca'].dtype)}
    gates['GT-index-is-geo-order'] = bool((o.index == pd.Index([str(i) for i in range(n)])).all())
    # -- the same cells, in the same order, as the cell metadata of the dataset repository's LARRY counts file
    w = anndata.read_h5ad(ORTHO, backed='r').obs
    for col in ('Library', 'Cell barcode', 'Cell type annotation'):
        gates[f'GT-cells-{col}'] = bool(len(w) == n and (o[col].astype(str).to_numpy() == w[col].astype(str).to_numpy()).all())
    gates['GT-cells-Time point'] = bool(np.array_equal(o['Time point'].to_numpy(float), w['Time point'].to_numpy(float)))
    gates['GT-cells-Well'] = bool(np.array_equal(o['Well'].to_numpy(int), w['Well'].to_numpy(int)))
    # -- clone_idx = the clone of each cell in the GEO clone matrix
    gates['GT-geo-mtx-sha256'] = sha(GEO_MTX) == GEO_MTX_SHA
    M = mmread(str(GEO_MTX)).tocsr()
    if M.shape[0] != n:
        M = M.T.tocsr()
    per_row = np.diff(M.indptr)
    geo_clone = np.full(n, np.nan)
    geo_clone[per_row == 1] = M.indices[M.indptr[:-1][per_row == 1]]
    ci_ = o['clone_idx'].to_numpy(float)
    gates['GT-clone-one-per-cell'] = bool(per_row.max() <= 1)
    gates['GT-clone-idx'] = bool(np.array_equal(np.isnan(ci_), np.isnan(geo_clone)) and
                                 np.array_equal(ci_[~np.isnan(ci_)], geo_clone[~np.isnan(geo_clone)]))
    info['barcoded_cells'] = int((~np.isnan(ci_)).sum())
    # -- the authors' train / test split (load_adata: train = Well in {0, 1}; LARRY-dataset: test = Well in {0, 2})
    well = o['Well'].to_numpy(int)
    t = o['Time point'].to_numpy(float)
    gates['GT-train-is-well01'] = bool(np.array_equal(o['train'].to_numpy(bool), np.isin(well, [0, 1])))
    gates['GT-test-is-well02'] = bool(np.array_equal(o['test'].to_numpy(bool), np.isin(well, [0, 2])))
    counts = {f'{int(d)}': {'train': int(((t == d) & np.isin(well, [0, 1])).sum()), 'well2': int(((t == d) & (well == 2)).sum())}
              for d in (2.0, 4.0, 6.0)}
    info['counts'] = counts
    max_group = max(v['train'] for v in counts.values())
    info['steps_per_epoch_expected'] = int(np.ceil(0.9 * max_group / 2048))
    gates['GT-steps-13'] = info['steps_per_epoch_expected'] == 13          # released runs: epoch 1339 = step 17420
    # -- X_pca: the LARRY-dataset SplitDataForTask recipe (StandardScaler and PCA(50) fitted on wells 0 / 1)
    X = a.X.toarray() if sp.issparse(a.X) else np.asarray(a.X)
    tr = np.isin(well, [0, 1])
    sc = sklearn.preprocessing.StandardScaler().fit(X[tr])
    Xs = sc.transform(X)
    Ls = a.layers['X_scaled']
    Ls = Ls.toarray() if sp.issparse(Ls) else np.asarray(Ls)
    info['scaled_max_abs_diff_train_fit'] = float(np.abs(Xs - Ls).max())
    sc_all = sklearn.preprocessing.StandardScaler().fit(X)
    info['scaled_max_abs_diff_all_fit'] = float(np.abs(sc_all.transform(X) - Ls).max())
    gates['GT-scaler-fit-on-train'] = info['scaled_max_abs_diff_train_fit'] < 1e-3 < info['scaled_max_abs_diff_all_fit']
    pca = sklearn.decomposition.PCA(n_components=50, random_state=0).fit(Ls[tr])
    Z = pca.transform(Ls)
    P = np.asarray(a.obsm['X_pca'], dtype=np.float64)
    corr = [abs(float(np.corrcoef(Z[:, k], P[:, k])[0, 1])) for k in range(50)]
    # 50 PCs explain ~11% of the variance and the tail eigenvalues are nearly equal, so single tail components are not
    # identifiable across randomized-SVD fits (a check of all 50 fails on the tail); the gate checks the leading 20
    # components, and the canonical correlations of the two 50-dim projections are recorded.
    q1 = np.linalg.qr(P[tr] - P[tr].mean(0))[0]
    q2 = np.linalg.qr(Z[tr] - Z[tr].mean(0))[0]
    cc = np.linalg.svd(q1.T @ q2, compute_uv=False)
    info['pca_refit_abs_corr'] = {'min': min(corr), 'min_first20': min(corr[:20]), 'per_component': [round(c, 6) for c in corr]}
    info['pca_canonical_corr'] = {'min': float(cc.min()), 'n_above_0.99': int((cc > 0.99).sum()),
                                  'values': [round(float(c), 6) for c in cc]}
    info['pca_explained_variance_ratio'] = [round(float(v), 6) for v in pca.explained_variance_ratio_]
    gates['GT-pca-refit-leading20'] = min(corr[:20]) > 0.999
    del X, Xs, Ls, Z
    # -- the authors' scoring tables: cached F_obs and subsets equal the fingerprints of the fate-prediction reference
    L = larry()
    F_obs = L.tasks.fate_prediction.F_obs
    F_obs.index = F_obs.index.astype(str)
    labels = F_obs.idxmax(1)
    gates['GT-F_obs-index'] = fp(F_obs.index.astype(int)) == ref['F_obs']['index_hash']
    gates['GT-F_obs-labels'] = fp([f'{r}:{l}' for r, l in zip(F_obs.index.astype(int), labels)]) == ref['F_obs']['label_hash']
    gates['GT-F_obs-day2-barcoded'] = bool(((t[F_obs.index.astype(int)] == 2.0) & ~np.isnan(ci_[F_obs.index.astype(int)])).all())
    subs = L.tasks.fate_prediction.InVitroFatePredictionSubsets().indices
    for key in ('unique_test.all_fates', 'unique_train.all_fates'):
        part, fate = key.split('.')
        idx = [int(x) for x in subs[part][fate]]
        gates[f'GT-subset-{key}'] = fp(idx) == ref['subsets'][key]['index_hash'] and len(idx) == ref['subsets'][key]['n']
    # -- growth weights: the authors' annotate_adata_with_growth_weights (w[0] of the KEGG file on the day-2 cells)
    gates['GT-growth-file'] = sha(PRESCIENT_GROWTH) == PRESCIENT_GROWTH_SHA
    wpt = torch.load(PRESCIENT_GROWTH, map_location='cpu', weights_only=False)
    w0 = np.asarray(wpt['w'][0], dtype=np.float64)
    gates['GT-growth-length'] = len(w0) == int((t == 2.0).sum())
    W = np.ones(n)
    W[t == 2.0] = w0
    info['W_day2'] = {'min': float(w0.min()), 'max': float(w0.max()), 'mean': float(w0.mean())}
    if not all(gates.values()):
        write_json(OUT / 'prep-failed.json', {'utc': now(), 'gates': gates, 'info': info})
        raise SystemExit('prep gates failed: ' + ', '.join(k for k, v in gates.items() if not v))
    # -- the runner input: the authors' obs columns used by training and scoring, X_pca as stored; X unused (zeros)
    obs = pd.DataFrame({'Time point': t, 'Well': well, 'train': np.isin(well, [0, 1]), 'test': np.isin(well, [0, 2]),
                        'W': W, 'Cell type annotation': o['Cell type annotation'].astype(str).to_numpy(),
                        'clone_idx': ci_}, index=o.index.copy())
    out = anndata.AnnData(X=np.zeros((n, 1), dtype=np.float32), obs=obs)
    out.obsm['X_pca'] = np.asarray(a.obsm['X_pca'])
    INPUT.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(INPUT)
    rec = {'utc': now(), 'gates': gates, 'info': info, 'input': str(INPUT), 'input_sha256': sha(INPUT),
           'authors_h5ad': str(AUTHORS_H5AD), 'authors_sha256': AUTHORS_SHA, 'authors_md5': AUTHORS_MD5,
           'provenance': read_json(AUTHORS_H5AD.parent / 'PROVENANCE.json'), 'larry_wheel_sha256': LARRY_WHEEL_SHA,
           'growth_file': str(PRESCIENT_GROWTH), 'reference': str(REF)}
    write_json(OUT / 'prep.json', rec)
    log(f'prep: {sum(gates.values())}/{len(gates)} gates pass; counts {counts}; steps/epoch {info["steps_per_epoch_expected"]}; '
        f'pca |corr| min {min(corr):.5f}; input sha256 {rec["input_sha256"][:16]}')


# ------------------------------------------------------------------------------------------------ score inputs

SEEDS = (0, 1, 2)
# the authors' released LARRY fate-prediction runs (see experiments.baselines.scdiffeq released); the five runs with
# velocity-ratio target 2.5 used the setting the runner reproduces
RELEASED = ROOT / 'released' / 'files'
RELEASED_RV25 = ('version_31', 'version_33', 'version_35', 'version_37', 'version_39')


# ------------------------------------------------------------------------------------------------ score

FATE_OUT = OUT / 'fate_prediction'


def _score_one(args):
    """One (seed, candidate): the authors' kNN labels of every sample, F_hat, the callback's processing and metrics."""
    seed, name = args
    import anndata
    import pandas as pd
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    L = larry()
    import scdiffeq as sdq
    from larry.tasks.fate_prediction import FateBias
    from larry.callbacks import FatePredictionCallback
    run_dir = RUNS / f'seed{seed}'
    rec = read_json(run_dir / f'xhat-{name}.json')
    xhat = np.load(run_dir / f'xhat-{name}.npy', mmap_mode='r')
    adata = anndata.read_h5ad(INPUT)
    F_obs = L.tasks.fate_prediction.F_obs
    F_obs.index = F_obs.index.astype(str)
    idx = F_obs.index
    if xhat.shape != (2081, 2000, 50) or rec['f_obs_index_sha256'] != hashlib.sha256('\n'.join(idx).encode()).hexdigest():
        raise SystemExit(f'seed {seed} {name}: sample layout')
    started = time.time()
    knn = sdq.tl.kNN(adata)                       # annoy on X_pca of all cells, 10 trees, euclidean, 20 neighbours
    raw = {}
    for i, key in enumerate(idx):
        x = np.asarray(xhat[i])
        if not np.isfinite(x).all():
            raise SystemExit(f'seed {seed} {name}: non-finite samples')
        raw[key] = knn.aggregate(x, obs_key='Cell type annotation', max_only=True)
    fb = FateBias()
    fb.F_hat, fb._obs_key = raw, 'Cell type annotation'
    F_hat = fb._fate_bias_matrix()
    F_hat.index = F_hat.index.astype(str)
    log_dir = FATE_OUT / f'seed{seed}'
    log_dir.mkdir(parents=True, exist_ok=True)
    cb = FatePredictionCallback(adata, N=2000)
    cb._log_dir, cb._ckpt_name = str(log_dir), name
    F_proc = cb.process_F_hat(F_hat)
    cb.compute_metrics(F_proc)
    acc = pd.read_csv(log_dir / 'fate_prediction_metrics' / name / 'accuracy.csv', index_col=0)['accuracy'].to_dict()
    undiff = F_hat.get('Undifferentiated', pd.Series(0.0, index=F_hat.index))
    all_undiff = (F_hat.drop(columns=['Undifferentiated'], errors='ignore').sum(1) == 0).reindex(idx).to_numpy()
    pred = F_proc.idxmax(1).reindex(idx)
    obs_lab = F_obs.idxmax(1)
    correct = (pred.to_numpy() == obs_lab.to_numpy())
    return {'seed': seed, 'candidate': name, 'accuracy': acc, 'correct': correct.tolist(), 'all_undiff': all_undiff.tolist(),
            'pred': pred.astype(str).tolist(), 'undiff_share_of_samples': float(undiff.reindex(idx).sum() / F_hat.reindex(idx).to_numpy().sum()),
            'rows_per_cell': float(F_hat.reindex(idx).to_numpy().sum(1).mean()), 'seconds': round(time.time() - started, 1),
            'xhat_sha256': rec['xhat_sha256']}


def released_hparams(v):
    import re
    out = {}
    txt = (RELEASED / f'{v}__hparams.yaml').read_text().splitlines()
    i = 0
    while i < len(txt):
        line = txt[i]
        m = re.match(r'^(\w+):\s*(.*)$', line)
        if m:
            k, val = m.group(1), m.group(2).strip()
            if val == '':
                sub, j = [], i + 1
                while j < len(txt) and txt[j].startswith(('- ', '  ')):
                    sub.append(txt[j].strip())
                    j += 1
                if all(s.startswith('- ') for s in sub):
                    out[k] = [s[2:] for s in sub]
                else:
                    out[k] = dict(s.split(': ', 1) for s in sub)
                i = j
                continue
            out[k] = val
        i += 1
    return out


def norm(v):
    """Comparable string form of an hparam value (ours from train.json, theirs from hparams.yaml)."""
    import re
    if isinstance(v, dict):
        return {k: norm(x) for k, x in sorted(v.items())}
    if isinstance(v, list):
        return [norm(x) for x in v]
    s = str(v)
    m = re.search(r"(torch\.optim[\w.]*)", s)
    if m:
        return m.group(1)
    s = s.strip("'\"")
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else repr(f)
    except ValueError:
        return {'True': 'true', 'False': 'false', 'None': 'null'}.get(s, s)


def boot_mean(correct_by_seed, clones, n_boot=2000, seed=20261012):
    """Percentile clone bootstrap of the seed mean of the accuracy (resample clones; a cell weighs its clone's count)."""
    uniq, inv = np.unique(clones, return_inverse=True)
    rng = np.random.default_rng(seed)
    C = np.asarray(correct_by_seed, dtype=float)              # seeds x cells
    vals = np.empty(n_boot)
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
        w = cnt[inv]
        vals[b] = float(np.mean(C @ w / w.sum()))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def stage_score(workers):
    import multiprocessing as mp
    import anndata
    import pandas as pd
    import statistics as st
    L = larry()
    from larry.tasks.fate_prediction.metrics import multi_idx_accuracy
    F_obs = L.tasks.fate_prediction.F_obs
    F_obs.index = F_obs.index.astype(str)
    gates = {}
    # -- the authors' scoring functions on known answers
    self_acc = multi_idx_accuracy(F_obs, F_obs)['accuracy']
    gates['GT-score-self'] = bool((self_acc == 1.0).all())
    subs = L.tasks.fate_prediction.InVitroFatePredictionSubsets().indices
    test_idx = [str(x) for x in subs['unique_test']['all_fates']]
    train_idx = [str(x) for x in subs['unique_train']['all_fates']]
    for lab, k in (('Neutrophil', 283), ('Monocyte', 292)):
        const = pd.DataFrame(0.0, index=F_obs.index, columns=F_obs.columns)
        const[lab] = 1.0
        a = multi_idx_accuracy(F_obs, const)['accuracy']['unique_test.all_fates']
        gates[f'GT-score-constant-{lab}'] = abs(a - k / 859) < 1e-12
    # -- runs: steps, hparams
    runs = {s: read_json(RUNS / f'seed{s}' / 'train.json') for s in SEEDS}
    rel = released_hparams(RELEASED_RV25[0])
    skip = {'version', 'num_workers', 'weight_key', 'obs_keys', 'h5ad_path'}
    hp_diff = {}
    for s, r in runs.items():
        ours = r['checks']['hparams']
        if r['epochs'] < 2500:
            skip_s = skip | {'train_step_size'}
        else:
            skip_s = skip
        shared = sorted(set(ours) & set(rel))
        diffs = {k: [norm(ours[k]), norm(rel[k])] for k in shared if norm(ours[k]) != norm(rel[k])}
        hp_diff[s] = {'differences': diffs, 'only_ours': sorted(set(ours) - set(rel)), 'only_released': sorted(set(rel) - set(ours))}
        gates[f'GT-hparams-seed{s}'] = all(k in skip_s for k in diffs)
        # a checkpoint saved at the end of epoch e (0-based) has global_step 13 (e + 1); on_train_end has epoch = E
        gates[f'GT-steps-seed{s}'] = (all(c['global_step'] == 13 * (c['epoch'] + (0 if n == 'swa' else 1))
                                          for n, c in r['candidates'].items()) and r['global_step'] == 13 * r['epochs'])
    # -- the authors' scoring of every (seed, candidate)
    jobs = [(s, name) for s in SEEDS for name in runs[s]['candidates']]
    cpus = sorted(os.sched_getaffinity(0))[:8]
    os.sched_setaffinity(0, cpus)                 # annoy builds with every visible core: keep the scoring on 8
    with mp.get_context('fork').Pool(workers) as pool:
        res = pool.map(_score_one, jobs)
    by = {(r['seed'], r['candidate']): r for r in res}
    gates['GT-samples'] = len(res) == len(jobs) == 21
    gates['GT-score-consistent'] = all(abs(float(np.mean(np.asarray(r['correct'])[[F_obs.index.get_loc(k) for k in test_idx]]))
                                           - r['accuracy']['unique_test.all_fates']) < 1e-12 for r in res)
    adata = anndata.read_h5ad(INPUT)
    pos = {k: i for i, k in enumerate(F_obs.index)}
    ti = np.array([pos[k] for k in test_idx])
    clones = adata.obs['clone_idx'].to_numpy(float)[np.array([int(k) for k in F_obs.index])][ti]
    out = {'utc': now(), 'gates': gates, 'hparams_vs_released': hp_diff, 'n_test_cells': len(ti),
           'n_test_clones': int(len(np.unique(clones))), 'candidates': {}, 'readings': {}}
    for (s, name), r in by.items():
        out['candidates'][f'seed{s}:{name}'] = {
            'accuracy': r['accuracy'], 'epoch': runs[s]['candidates'][name]['epoch'],
            'epoch_validation_loss': runs[s]['candidates'][name].get('epoch_validation_loss'),
            'test_acc_all_undiff_wrong': float(np.mean(np.asarray(r['correct'])[ti] & ~np.asarray(r['all_undiff'])[ti])),
            'share_all_undiff_test': float(np.mean(np.asarray(r['all_undiff'])[ti])),
            'undiff_share_of_samples': r['undiff_share_of_samples'], 'rows_per_cell': r['rows_per_cell'],
            'pred_counts_test': pd.Series(np.asarray(r['pred'])[ti]).value_counts().to_dict(), 'seconds': r['seconds']}

    def reading(pick):
        sel = {s: pick(s) for s in SEEDS}
        accs = [by[(s, sel[s])]['accuracy']['unique_test.all_fates'] for s in SEEDS]
        C = [np.asarray(by[(s, sel[s])]['correct'])[ti] for s in SEEDS]
        lo, hi = boot_mean(C, clones)
        return {'candidates': sel, 'per_seed': accs, 'mean': st.mean(accs), 'sd': st.stdev(accs), 'ci95': [lo, hi],
                'train_acc_per_seed': [by[(s, sel[s])]['accuracy']['unique_train.all_fates'] for s in SEEDS]}
    prim = reading(lambda s: 'best')
    lo, hi = prim['ci95']
    prim['band'] = [0.548 - 2 * 0.018, 0.548 + 2 * 0.018]
    prim['verdict'] = 'reproduced' if (hi >= prim['band'][0] and lo <= prim['band'][1]) else ('below' if hi < prim['band'][0] else 'above')
    prim['gap_to_0.548'] = prim['mean'] - 0.548
    prim['published_band'] = [0.548 - 2 * 0.026, 0.548 + 2 * 0.026]
    prim['published_band_overlap'] = bool(hi >= prim['published_band'][0] and lo <= prim['published_band'][1])
    out['readings']['primary_barcode_free'] = prim
    names = lambda s: list(runs[s]['candidates'])                    # noqa: E731
    out['readings']['second_authors_rule'] = reading(
        lambda s: max(names(s), key=lambda n: (by[(s, n)]['accuracy']['unique_train.all_fates'], n)))
    for k in ('last', 'swa'):
        out['readings'][f'descriptive_{k}'] = reading(lambda s, k=k: k)
    out['readings']['descriptive_kept_mean'] = {
        'per_seed': [st.mean(by[(s, n)]['accuracy']['unique_test.all_fates'] for n in names(s) if n.startswith(('best', 'top')))
                     for s in SEEDS]}
    out['gates_pass'] = all(gates.values())
    write_json(OUT / 'score.json', out)
    log(f'score: primary {prim["mean"]:.4f} [{lo:.4f}, {hi:.4f}] per seed {[round(a, 4) for a in prim["per_seed"]]} -> '
        f'{prim["verdict"]}; authors rule {out["readings"]["second_authors_rule"]["mean"]:.4f}; gates '
        f'{sum(gates.values())}/{len(gates)}')


# ------------------------------------------------------------------------------------------------ report and figure

V1_RELEASED = ROOT / 'out' / 'released.json'          # written by experiments.baselines.scdiffeq released


def stage_report():
    import pandas as pd
    sc = read_json(OUT / 'score.json')
    runs = {s: read_json(RUNS / f'seed{s}' / 'train.json') for s in SEEDS}
    rel = read_json(V1_RELEASED)['groups']['2.5|100.0']
    curves = {}
    for s, r in runs.items():
        m = pd.read_csv(r['metrics_csv'])
        vl = m[['epoch', 'epoch_validation_loss']].dropna()
        e = vl.loc[vl['epoch_validation_loss'].idxmin()]
        curves[s] = {'min_val_epoch': int(e['epoch']), 'min_val_loss': float(e['epoch_validation_loss']),
                     'median_epoch_s': float(np.median(np.diff([0.0] + r['epoch_wallclock_s']))),
                     'train_hours': round(r['seconds_total'] / 3600, 3), 'gpu': r['environment'].get('gpu'),
                     'host': r['environment'].get('host')}
    # score.json wrote two numpy-bool gates through default=str ("True"); read them back as booleans
    as_bool = lambda v: v if isinstance(v, bool) else str(v) == 'True'                        # noqa: E731
    gates = {k: as_bool(v) for k, v in {**read_json(OUT / 'prep.json')['gates'], **sc['gates']}.items()}
    out = {'utc': now(), 'readings': sc['readings'], 'gates': gates,
           'runs': curves, 'released_rv25': rel['summary'],
           'released_min_val_epochs': [r['min_val_epoch'] for r in rel['rows'] if r.get('min_val_epoch') is not None],
           'n_test_cells': sc['n_test_cells'], 'n_test_clones': sc['n_test_clones'], 'candidates': sc['candidates'],
           'hparams_vs_released': sc['hparams_vs_released']}
    write_json(OUT / 'results.json', out)
    p, a2 = sc['readings']['primary_barcode_free'], sc['readings']['second_authors_rule']
    f = lambda x: f'{x:.3f}'                                               # noqa: E731
    lines = ['# scDiffEq positive control (generated by experiments.baselines.scdiffeq_positive_control report)', '',
             f'{runs[0]["epochs"]} epochs, StepLR {runs[0]["model"]["train_step_size"]}; GPU {curves[0]["gpu"]} ({curves[0]["host"]}); '
             f'{sc["n_test_cells"]} test cells in {sc["n_test_clones"]} clones.', '',
             '| reading | seeds 0 / 1 / 2 | mean +/- SD | 95% clone bootstrap | reference |', '|---|---|---|---|---|',
             f'| barcode-free (lowest validation loss) | {" / ".join(f(x) for x in p["per_seed"])} | {f(p["mean"])} +/- {f(p["sd"])} | '
             f'[{f(p["ci95"][0])}, {f(p["ci95"][1])}] | 0.548 +/- 0.018 -> {p["verdict"]} |',
             f'| authors\' rule (best training-clone accuracy) | {" / ".join(f(x) for x in a2["per_seed"])} | {f(a2["mean"])} +/- {f(a2["sd"])} | '
             f'[{f(a2["ci95"][0])}, {f(a2["ci95"][1])}] | 0.550 +/- 0.031 |']
    for k in ('descriptive_last', 'descriptive_swa'):
        d = sc['readings'][k]
        lines.append(f'| {k[12:]} | {" / ".join(f(x) for x in d["per_seed"])} | {f(d["mean"])} +/- {f(d["sd"])} | '
                     f'[{f(d["ci95"][0])}, {f(d["ci95"][1])}] | |')
    lines += ['', '| seed:candidate | epoch | val loss | test (859) | train (628) | all (2,081) | test, all-undiff wrong | all-undiff share |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k, c in sc['candidates'].items():
        vl = c.get('epoch_validation_loss')
        lines.append(f'| {k} | {c["epoch"]} | {"" if vl is None else f"{vl:.3f}"} | {f(c["accuracy"]["unique_test.all_fates"])} | '
                     f'{f(c["accuracy"]["unique_train.all_fates"])} | {f(c["accuracy"]["all"])} | {f(c["test_acc_all_undiff_wrong"])} | '
                     f'{f(c["share_all_undiff_test"])} |')
    lines += ['', '| seed | min validation-loss epoch | min loss | median s / epoch | training h |', '|---|---:|---:|---:|---:|']
    for s, c in curves.items():
        lines.append(f'| {s} | {c["min_val_epoch"]} | {c["min_val_loss"]:.3f} | {c["median_epoch_s"]:.2f} | {c["train_hours"]} |')
    lines += ['', f'Gates: {sum(out["gates"].values())} / {len(out["gates"])} pass' +
              ('' if all(out['gates'].values()) else ' (failed: ' + ', '.join(k for k, v in out['gates'].items() if not v) + ')')]
    (OUT / 'results.md').write_text('\n'.join(lines) + '\n')
    log(f'report written; primary {p["mean"]:.4f} {p["verdict"]}')


def stage_figure():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    res = read_json(OUT / 'results.json')
    runs = {s: read_json(RUNS / f'seed{s}' / 'train.json') for s in SEEDS}
    rel = read_json(V1_RELEASED)['groups']['2.5|100.0']['rows']
    colors = {0: '#2a6fbb', 1: '#d1772b', 2: '#3b9b5a'}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={'width_ratios': [1.25, 1]})
    for s, r in runs.items():
        m = pd.read_csv(r['metrics_csv'])[['epoch', 'epoch_validation_loss']].dropna()
        g = m.groupby(m['epoch'] // 50)['epoch_validation_loss'].median()
        ax1.plot(g.index * 50 + 25, g.values, color=colors[s], lw=2, label=f'seed {s}')
        b = res['runs'][str(s)] if str(s) in res['runs'] else res['runs'][s]
        ax1.plot([b['min_val_epoch']], [b['min_val_loss']], 'o', color=colors[s], ms=8, mec='white', mew=2)
    eps = res['released_min_val_epochs']
    ax1.axvspan(min(eps), max(eps), color='#999999', alpha=0.15, lw=0)
    ax1.text(min(eps), ax1.get_ylim()[1], ' released runs: min epochs', va='top', fontsize=8, color='#555555')
    ax1.set_xlabel('epoch')
    ax1.set_ylabel('validation loss (median per 50 epochs)')
    ax1.set_title('A  validation loss; dot = lowest single epoch', loc='left', fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    names = ['best', 'top2', 'top3', 'top4', 'top5', 'last', 'swa']
    for s in SEEDS:
        ys = [res['candidates'][f'seed{s}:{n}']['accuracy']['unique_test.all_fates'] for n in names]
        ax2.plot(np.arange(len(names)) + (s - 1) * 0.12, ys, 'o', color=colors[s], ms=7, mec='white', mew=1.5, label=f'seed {s}')
    rv = [r['min_val_test'] for r in rel if r.get('min_val_test') is not None]
    ax2.plot(np.full(len(rv), -0.9), rv, 'D', color='#777777', ms=6, mec='white', mew=1.2, label='released Rv 2.5 (best)')
    ax2.axhspan(0.512, 0.584, color='#999999', alpha=0.15, lw=0)
    for y, t in ((283 / 859, 'constant Neu'), (292 / 859, 'constant Mo')):
        ax2.axhline(y, color='#bbbbbb', lw=1, ls='--')
        ax2.text(len(names) - 0.6, y, t, fontsize=7, color='#777777', va='bottom', ha='right')
    ax2.set_xticks([-0.9] + list(range(len(names))))
    ax2.set_xticklabels(['released'] + names, fontsize=8)
    ax2.set_ylabel('10-class accuracy, 859 test cells')
    ax2.set_title('B  accuracy per candidate; band = 0.548 +/- 2 x 0.018', loc='left', fontsize=10)
    ax2.legend(frameon=False, fontsize=7, loc='lower left')
    for ax in (ax1, ax2):
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(OUT / f'fig-scdiffeq-pc.{ext}', dpi=160)
    log('figure written')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['prep', 'score', 'report', 'figure'])
    ap.add_argument('--workers', type=int, default=7)
    args = ap.parse_args()
    log(f'{args.stage} start {now()}')
    if args.stage == 'prep':
        stage_prep()
    elif args.stage == 'score':
        stage_score(args.workers)
    elif args.stage == 'report':
        stage_report()
    elif args.stage == 'figure':
        stage_figure()


if __name__ == '__main__':
    main()
