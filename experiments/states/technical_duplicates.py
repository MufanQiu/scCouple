#!/usr/bin/env python3
"""LARRY cells that share a cell barcode across libraries: the technical-duplicate pairs.

In the public LARRY in vitro data (Weinreb et al. 2020, GEO GSM4185642) some cells share their cell barcode with
another cell of the same day and the same clone that sits in a different library.  This module finds every
same-barcode pair, places it in its library relation (category W = same library group, i.e. same experiment, day and
well) and clone status, and compares the expression of the candidate pairs with matched controls.  The pair files
(out/pairs.npz, out/pairs.json) define the technical duplicates that are removed from training (the shared-encoder
corpus, the training views of the dynamics and fate pipelines); out/expr-pairs.npz and out/expr.json hold the
per-pair expression statistics.  It also provides the fate-evaluation recount (Eval) that the per-cell fate scorer uses
to drop cells from the evaluation.  CPU only; nothing is trained, nothing is sampled.

Stages (outputs under $DUPBC_ROOT, default <work>/states/technical_duplicates):
  convert   GEO normalized counts -> integer UMI counts (per-cell minimum non-zero value) and checks
  pairs     same-barcode pairs, categories, chance expectations under the inDrops v3 barcode design, evaluation roles
  expr      expression statistics of the pair classes and the controls, and the per-pair dispersion rule
"""
from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import ci, git_head, now, read_json, sha

ROOT = Path(os.environ.get('DUPBC_ROOT', str(paths.work('states/technical_duplicates'))))
OUT = ROOT / 'out'

# public GEO GSM4185642 files (python -m experiments.data.fetch_geo larry)
GEO = paths.data('external/larry_geo')
GP = 'GSM4185642_stateFate_inVitro_'
GEO_FILES = {k: GEO / f'{GP}{k}' for k in ('metadata.txt.gz', 'cell_barcodes.txt.gz', 'library_names.txt.gz',
                                            'gene_names.txt.gz', 'clone_matrix.mtx.gz', 'normed_counts.mtx.gz')}
GEO_CLONE_EVAL = GEO / f'{GP}clone_matrix.mtx.gz'           # the copy the evaluation sets were built from (same file)
REP_META = paths.data('processed/larry/cells.tsv')        # the reference export's metadata rows
CF_EVALSET = paths.work('fate', 'clone_fate_metrics') / 'evalset.npz'
EF_ROOT = paths.work('fate', 'clone_fate_calibration')
ASSIGN = paths.work('per_cell_scoring')

N_HALF = 384
B_SPACE = N_HALF * N_HALF                          # inDrops v3: two 8-nt halves, 384 sequences each
ENDS = (6.0, 4.0)
CTRL_SEED = 20261011
N_CTRL = 5                                         # matched control pairs per duplicate-candidate pair


def log(msg):
    print(f'[technical-duplicates {time.strftime("%H:%M:%S")}] {msg}', flush=True)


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
           'threads': os.environ.get('OMP_NUM_THREADS'), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
           'runtime': str(paths.repo()), 'runtime_head': git_head(paths.repo()),
           'core_head': git_head(paths.repo('src', 'cellworldmodel')),
           'script_sha256': sha(Path(__file__).resolve())}
    for mod in ('scipy', 'sklearn', 'pandas'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # noqa: BLE001
            out[mod] = None
    return out


def limit_threads(n):
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=n)


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ the data set


def geo_metadata():
    """GEO metadata (one row per cell, the row order of the normed counts and of the benchmark) plus derived columns."""
    import pandas as pd
    m = pd.read_csv(GEO_FILES['metadata.txt.gz'], sep='\t')
    lib = m['Library'].astype(str)
    m['experiment'] = np.where(lib.str.startswith('LSK_'), 'LSK', np.where(lib.str.startswith('LK_'), 'LK', 'd'))
    m['day'] = m['Time point'].astype(float)
    m['group'] = m['experiment'] + '|d' + m['day'].astype(int).astype(str) + '|w' + m['Well'].astype(str)
    return m


def clone_of_rows(path):
    from scipy.io import mmread
    cm = mmread(str(path)).tocsr()
    per_row = np.diff(cm.indptr)
    if per_row.max() > 1:
        raise SystemExit('a cell carries more than one clone')
    clone = np.full(cm.shape[0], -1, dtype=np.int64)
    clone[np.repeat(np.arange(cm.shape[0]), per_row)] = cm.indices
    return clone, cm.shape


def bench_metadata():
    import pandas as pd
    return pd.read_csv(REP_META, sep='\t')


def read_lines_gz(path):
    with gzip.open(path, 'rt') as f:
        return [x.rstrip('\n') for x in f]


# ------------------------------------------------------------------------------------------------ convert


def stage_convert(threads):
    """Normed counts -> integer UMI counts.  GEO writes total-count normalized values (the authors: cells within each
    experiment normalized to the same total); dividing a cell's values by its smallest non-zero value gives integers
    when that cell has a gene with exactly one UMI; otherwise the smallest multiplier m in 1..8 that makes every value
    integral within 1e-6 is used (recorded per cell)."""
    import scipy.sparse as sp
    from scipy.io import mmread
    target = OUT / 'counts.npz'
    if target.exists():
        raise SystemExit(f'{target} exists')
    started = time.time()
    meta = geo_metadata()
    genes = read_lines_gz(GEO_FILES['gene_names.txt.gz'])
    bcs = read_lines_gz(GEO_FILES['cell_barcodes.txt.gz'])
    libs = read_lines_gz(GEO_FILES['library_names.txt.gz'])
    checks = {'cell_barcodes_equal_metadata': bcs == meta['Cell barcode'].astype(str).tolist(),
              'library_names_equal_metadata': libs == meta['Library'].astype(str).tolist()}
    with limit_threads(threads):
        X = mmread(str(GEO_FILES['normed_counts.mtx.gz']))
        X = sp.csr_matrix(X)
    X.sum_duplicates()
    X.sort_indices()
    checks['shape'] = [int(X.shape[0]), int(X.shape[1])]
    checks['rows_equal_metadata'] = X.shape[0] == len(meta)
    checks['columns_equal_genes'] = X.shape[1] == len(genes)
    checks['all_positive'] = bool((X.data > 0).all())
    nz = np.diff(X.indptr)
    checks['every_row_non_empty'] = bool((nz > 0).all())
    vmin = np.minimum.reduceat(X.data, X.indptr[:-1])
    raw = X.data / np.repeat(vmin, nz)
    mult = np.zeros(X.shape[0], dtype=np.int64)
    maxerr = np.full(X.shape[0], np.inf)
    counts = np.zeros(len(raw), dtype=np.int64)
    todo = np.ones(X.shape[0], dtype=bool)
    for m in range(1, 9):
        r = raw * m
        err = np.abs(r - np.rint(r))
        cell_err = np.maximum.reduceat(err, X.indptr[:-1])
        ok = todo & (cell_err <= 1e-6)
        sel = np.repeat(ok, nz)
        counts[sel] = np.rint(r[sel]).astype(np.int64)
        mult[ok] = m
        maxerr[ok] = cell_err[ok]
        todo &= ~ok
        if not todo.any():
            break
    checks['cells_not_integral'] = int(todo.sum())
    Y = sp.csr_matrix((counts.astype(np.int32), X.indices.copy(), X.indptr.copy()), shape=X.shape)
    total = np.asarray(Y.sum(1)).ravel().astype(np.int64)
    normed_total = np.asarray(X.sum(1)).ravel()
    ngenes = nz.astype(np.int64)
    sp.save_npz(target, Y, compressed=True)
    np.savez_compressed(OUT / 'counts-cells.npz', total=total, ngenes=ngenes, vmin=vmin, multiplier=mult,
                        max_int_error=maxerr, normed_total=normed_total)
    # normalization check: normed total versus scale x raw total, per experiment
    exp = meta['experiment'].to_numpy()
    norm = {}
    for e in np.unique(exp):
        sel = exp == e
        nt = normed_total[sel]
        norm[e] = {'cells': int(sel.sum()), 'normed_total_min': float(nt.min()), 'normed_total_max': float(nt.max()),
                   'normed_total_median': float(np.median(nt)),
                   'scale_times_umi_over_normed_total_median': float(np.median(vmin[sel] / mult[sel] * total[sel] / nt))}
    lib_stats = {}
    for lib, idx in meta.groupby('Library').indices.items():
        lib_stats[lib] = {'cells': int(len(idx)), 'umi_min': int(total[idx].min()), 'umi_median': float(np.median(total[idx])),
                          'genes_median': float(np.median(ngenes[idx])), 'experiment': str(exp[idx[0]]),
                          'day': float(meta['day'].to_numpy()[idx[0]])}
    rec = {'utc': now(), 'inputs': {k: {'path': str(p), 'sha256': sha(p)} for k, p in GEO_FILES.items()
                                    if k in ('normed_counts.mtx.gz', 'metadata.txt.gz', 'gene_names.txt.gz',
                                             'cell_barcodes.txt.gz', 'library_names.txt.gz')},
           'checks': checks, 'multiplier_counts': {int(k): int(v) for k, v in zip(*np.unique(mult, return_counts=True))},
           'max_integrality_error': float(np.max(maxerr[np.isfinite(maxerr)])), 'nnz': int(X.nnz),
           'umi_total': {'min': int(total.min()), 'median': float(np.median(total)), 'max': int(total.max())},
           'normalization_by_experiment': norm, 'libraries': lib_stats,
           'counts_sha256': sha(target), 'cells_sha256': sha(OUT / 'counts-cells.npz'),
           'seconds': round(time.time() - started, 1), 'environment': env()}
    rec['pass'] = bool(all(v for k, v in checks.items() if k not in ('shape', 'cells_not_integral'))
                       and checks['cells_not_integral'] == 0)
    write_json(OUT / 'convert.json', rec)
    log(f'convert: {X.shape}, nnz {X.nnz}, non-integral cells {checks["cells_not_integral"]}, pass {rec["pass"]}')
    if not rec['pass']:
        raise SystemExit('convert checks failed')


def counts_matrix():
    import scipy.sparse as sp
    rec = read_json(OUT / 'convert.json')
    if not rec['pass'] or sha(OUT / 'counts.npz') != rec['counts_sha256']:
        raise SystemExit('counts.npz missing, changed or failed its checks')
    return sp.load_npz(OUT / 'counts.npz').tocsr(), npz(OUT / 'counts-cells.npz')


# ------------------------------------------------------------------------------------------------ pairs

CAT_NAMES = ('W', 'Sd', 'Se', 'De', 'Dx')   # same group; same day other well; same day other experiment; other day
STATUS_NAMES = ('SC', 'DCl', 'OB', 'NB')     # same clone; different clones; one barcoded; none barcoded


def frame():
    """Per-cell arrays shared by the stages (GEO order)."""
    m = geo_metadata()
    clone, shape = clone_of_rows(GEO_FILES['clone_matrix.mtx.gz'])
    libs, lib_code = np.unique(m['Library'].astype(str).to_numpy(), return_inverse=True)
    groups, grp_code = np.unique(m['group'].astype(str).to_numpy(), return_inverse=True)
    bcs, bc_code = np.unique(m['Cell barcode'].astype(str).to_numpy(), return_inverse=True)
    return {'meta': m, 'clone': clone, 'n_clones': int(shape[1]), 'libs': libs, 'lib': lib_code, 'groups': groups,
            'grp': grp_code, 'bc': bc_code, 'n_bc': len(bcs), 'day': m['day'].to_numpy(),
            'exp': m['experiment'].to_numpy(), 'ctype': m['Cell type annotation'].astype(str).to_numpy(),
            'barcode': m['Cell barcode'].astype(str).to_numpy()}


def all_pairs(F):
    """Every pair of cells that share the full 16-nt cell barcode (i < j), with category and clone status codes."""
    order = np.argsort(F['bc'], kind='stable')
    bc_sorted = F['bc'][order]
    starts = np.flatnonzero(np.r_[True, bc_sorted[1:] != bc_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    I, J = [], []
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        for a, b in itertools.combinations(order[s:e], 2):
            I.append(min(a, b))
            J.append(max(a, b))
    i, j = np.array(I, dtype=np.int64), np.array(J, dtype=np.int64)
    srt = np.lexsort((j, i))
    i, j = i[srt], j[srt]
    return i, j, pair_codes(F, i, j)


def pair_codes(F, i, j):
    day, exp, grp, c = F['day'], F['exp'], F['grp'], F['clone']
    same_day = day[i] == day[j]
    same_exp = exp[i] == exp[j]
    cat = np.where(grp[i] == grp[j], 0, np.where(same_day & same_exp, 1, np.where(same_day, 2, np.where(same_exp, 3, 4))))
    both = (c[i] >= 0) & (c[j] >= 0)
    one = (c[i] >= 0) ^ (c[j] >= 0)
    status = np.where(both & (c[i] == c[j]), 0, np.where(both, 1, np.where(one, 2, 3)))
    return {'cat': cat.astype(np.int8), 'status': status.astype(np.int8), 'same_lib': F['lib'][i] == F['lib'][j]}


def half_frequencies(F):
    h1 = np.array([b[:8] for b in F['barcode']])
    h2 = np.array([b[9:] for b in F['barcode']])
    u1, c1 = np.unique(h1, return_counts=True)
    u2, c2 = np.unique(h2, return_counts=True)
    p1, p2 = c1 / c1.sum(), c2 / c2.sum()
    return {'n_half1': int(len(u1)), 'n_half2': int(len(u2)), 'halves_overlap': int(len(set(u1) & set(u2))),
            'lengths': sorted({len(b) for b in F['barcode']}), 'sum_p1_sq': float((p1 ** 2).sum()),
            'sum_p2_sq': float((p2 ** 2).sum()), 'B_eff': float(1.0 / ((p1 ** 2).sum() * (p2 ** 2).sum()))}


def chance_expectations(F, B_eff):
    """Expected same-barcode pairs per category under independent barcodes (uniform 1/147,456 and the half-frequency
    model 1/B_eff), all pairs and both-barcoded pairs; and expected same-clone same-barcode pairs = number of same-clone
    cell pairs in the category / B (barcodes are drawn per droplet, independently of the clone)."""
    nl = len(F['libs'])
    lib_n = np.bincount(F['lib'], minlength=nl).astype(np.float64)
    bar = F['clone'] >= 0
    lib_nb = np.bincount(F['lib'][bar], minlength=nl).astype(np.float64)
    lib_day = np.zeros(nl)
    lib_exp = np.empty(nl, dtype=object)
    lib_grp = np.zeros(nl, dtype=np.int64)
    for li in range(nl):
        k = np.flatnonzero(F['lib'] == li)[0]
        lib_day[li], lib_exp[li], lib_grp[li] = F['day'][k], F['exp'][k], F['grp'][k]

    def cat_of(a, b):
        if lib_grp[a] == lib_grp[b]:
            return 0
        sd, se = lib_day[a] == lib_day[b], lib_exp[a] == lib_exp[b]
        return 1 if sd and se else (2 if sd else (3 if se else 4))
    # same-clone cell pairs per library pair: clone x library counts
    cl = F['clone'][bar]
    M = np.zeros((F['n_clones'], nl))
    np.add.at(M, (cl, F['lib'][bar]), 1.0)
    SC = M.T @ M                                           # SC[a, b] = number of same-clone cell pairs across a, b
    exp_all, exp_both, exp_sc = np.zeros(5), np.zeros(5), np.zeros(5)
    lib_pairs = {}
    for a in range(nl):
        for b in range(a + 1, nl):
            c = cat_of(a, b)
            exp_all[c] += lib_n[a] * lib_n[b]
            exp_both[c] += lib_nb[a] * lib_nb[b]
            exp_sc[c] += SC[a, b]
            lib_pairs[(a, b)] = {'cat': CAT_NAMES[c], 'n_a': lib_n[a], 'n_b': lib_n[b], 'nb_a': lib_nb[a],
                                 'nb_b': lib_nb[b], 'same_clone_cell_pairs': SC[a, b]}
    out = {}
    for c, name in enumerate(CAT_NAMES):
        out[name] = {'cell_pairs': exp_all[c], 'both_barcoded_cell_pairs': exp_both[c],
                     'same_clone_cell_pairs': exp_sc[c],
                     'expected_same_barcode_uniform': exp_all[c] / B_SPACE, 'expected_same_barcode_Beff': exp_all[c] / B_eff,
                     'expected_both_barcoded_uniform': exp_both[c] / B_SPACE,
                     'expected_both_barcoded_Beff': exp_both[c] / B_eff,
                     'expected_same_clone_uniform': exp_sc[c] / B_SPACE, 'expected_same_clone_Beff': exp_sc[c] / B_eff}
    return out, lib_pairs


def poisson_sf(obs, mu):
    from scipy.stats import poisson
    return float(poisson.sf(obs - 1, mu)) if obs > 0 else 1.0


def eval_roles():
    """Evaluation and training roles of every cell (the clone-fate test key and the calibration units)."""
    ev = npz(CF_EVALSET)
    val = npz(EF_ROOT / 'evalset-val.npz')
    bm = bench_metadata()
    t = bm['time'].to_numpy(dtype=float)
    split = bm['split'].astype(str).to_numpy()
    n = len(bm)
    clone = ev['clone_of']
    roles = {}
    roles['test_source'] = np.isin(np.arange(n), ev['source_rows'])
    sel6 = ev['exclusion_clones'][ev['desc_t6'][ev['exclusion_clones']].sum(1) >= 2]
    sel4 = ev['exclusion_clones'][ev['desc_t4'][ev['exclusion_clones']].sum(1) >= 2]
    roles['test_source_d6'] = roles['test_source'] & np.isin(clone, sel6)
    roles['test_relative_d6'] = np.isclose(t, 6.0) & (clone >= 0) & np.isin(clone, sel6)
    roles['test_relative_d4'] = np.isclose(t, 4.0) & (clone >= 0) & np.isin(clone, sel4)
    vclone = val['clone_of']
    vu6 = val['exclusion_clones'][val['desc_t6'][val['exclusion_clones']].sum(1) >= 2]
    vu4 = val['exclusion_clones'][val['desc_t4'][val['exclusion_clones']].sum(1) >= 2]
    roles['cal_source'] = np.isin(np.arange(n), val['source_rows'])
    roles['cal_source_d6'] = roles['cal_source'] & np.isin(vclone, vu6)
    roles['cal_relative_d6'] = np.isclose(t, 6.0) & (vclone >= 0) & np.isin(vclone, vu6)
    roles['cal_relative_d4'] = np.isclose(t, 4.0) & (vclone >= 0) & np.isin(vclone, vu4)
    roles['prior_ref_d6'] = np.isin(np.arange(n), ev['ref_rows_t6'])
    roles['prior_ref_d4'] = np.isin(np.arange(n), ev['ref_rows_t4'])
    ref_clones6 = np.unique(clone[ev['ref_rows_t6']])
    roles['prior_relative_d6'] = np.isclose(t, 6.0) & (clone >= 0) & np.isin(clone, ref_clones6)
    roles['cal_prior_ref_d6'] = np.isin(np.arange(n), val['ref_rows_t6'])
    roles['atlas'] = np.isin(np.arange(n), ev['atlas_main'])
    roles['train'] = split == 'train'
    roles['val'] = split == 'val'
    roles['test'] = split == 'test'
    in_x = (clone >= 0) & np.isin(clone, ev['exclusion_clones'])
    roles['exclusion_clone_cell'] = in_x
    return roles, {'split': split, 'time': t, 'ev': ev, 'val': val}


def role_counts(i, j, roles):
    """For pairs (i, j): how many pairs touch each role (either cell), and both cells."""
    out = {}
    for name, r in roles.items():
        out[name] = {'either': int((r[i] | r[j]).sum()), 'both': int((r[i] & r[j]).sum())}
    return out


def split_combos(i, j, split):
    a = np.array([f'{x}-{y}' if x <= y else f'{y}-{x}' for x, y in zip(split[i], split[j])])
    return {k: int(v) for k, v in zip(*np.unique(a, return_counts=True))}


def stage_pairs():
    target = OUT / 'pairs.json'
    if target.exists():
        raise SystemExit(f'{target} exists')
    F = frame()
    m = F['meta']
    bm = bench_metadata()
    ev = npz(CF_EVALSET)
    clone_eval, _ = clone_of_rows(GEO_CLONE_EVAL)
    checks = {'rows': len(m) == len(bm) == 130887,
              'time_equals_benchmark': bool(np.array_equal(F['day'], bm['time'].to_numpy(dtype=float))),
              'cell_type_equals_benchmark': bool(np.array_equal(F['ctype'], bm['cell_type'].astype(str).to_numpy())),
              'clone_matrix_equals_evaluation_copy': bool(np.array_equal(F['clone'], clone_eval)),
              'clone_equals_evalset_clone_of': bool(np.array_equal(F['clone'], ev['clone_of'])),
              'no_barcode_twice_in_a_library': True}
    i, j, codes = all_pairs(F)
    checks['no_barcode_twice_in_a_library'] = bool(not codes['same_lib'].any())
    halves = half_frequencies(F)
    expect, lib_pairs = chance_expectations(F, halves['B_eff'])
    cat, status = codes['cat'], codes['status']
    observed = {}
    for c, cname in enumerate(CAT_NAMES):
        sel = cat == c
        observed[cname] = {'pairs': int(sel.sum())}
        for s, sname in enumerate(STATUS_NAMES):
            observed[cname][sname] = int((sel & (status == s)).sum())
        e = expect[cname]
        observed[cname]['obs_over_expected_Beff'] = observed[cname]['pairs'] / e['expected_same_barcode_Beff']
        observed[cname]['p_poisson_excess_Beff'] = poisson_sf(observed[cname]['pairs'], e['expected_same_barcode_Beff'])
        observed[cname]['same_clone_obs_over_expected_Beff'] = (observed[cname]['SC'] / e['expected_same_clone_Beff']
                                                               if e['expected_same_clone_Beff'] > 0 else None)
        observed[cname]['p_poisson_same_clone_Beff'] = poisson_sf(observed[cname]['SC'], e['expected_same_clone_Beff'])
    # the candidate pairs: same barcode, same day, same clone, different library
    dc = (F['day'][i] == F['day'][j]) & (status == 0)
    di, dj = i[dc], j[dc]
    by_day = {}
    for d in (2.0, 4.0, 6.0):
        sel = F['day'][di] == d
        cells = np.unique(np.r_[di[sel], dj[sel]])
        nbar = int(((F['day'] == d) & (F['clone'] >= 0)).sum())
        by_day[str(int(d))] = {'pairs': int(sel.sum()), 'cells': int(len(cells)), 'barcoded_cells_of_day': nbar,
                               'share_of_barcoded': len(cells) / nbar}
    by_lib = {}
    for a, b in zip(F['lib'][di], F['lib'][dj]):
        k = '|'.join(sorted((F['libs'][a], F['libs'][b])))
        by_lib[k] = by_lib.get(k, 0) + 1
    # per well group: observed and expected within-group pairs
    groups = {}
    for gi, gname in enumerate(F['groups']):
        libs_g = np.unique(F['lib'][F['grp'] == gi])
        e_all = sum(lib_pairs[(a, b)]['n_a'] * lib_pairs[(a, b)]['n_b'] for a, b in itertools.combinations(libs_g, 2))
        e_sc = sum(lib_pairs[(a, b)]['same_clone_cell_pairs'] for a, b in itertools.combinations(libs_g, 2))
        sel = (cat == 0) & (F['grp'][i] == gi)
        groups[gname] = {'libraries': [str(F['libs'][x]) for x in libs_g], 'cells': int((F['grp'] == gi).sum()),
                         'pairs': int(sel.sum()), 'expected_Beff': e_all / halves['B_eff'],
                         'SC': int((sel & (status == 0)).sum()), 'DCl': int((sel & (status == 1)).sum()),
                         'OB': int((sel & (status == 2)).sum()), 'NB': int((sel & (status == 3)).sum()),
                         'expected_same_clone_Beff': e_sc / halves['B_eff']}
    # clone structure of the candidate pairs
    c = F['clone']
    size_all = np.bincount(c[c >= 0], minlength=F['n_clones'])
    size_day = {d: np.bincount(c[(c >= 0) & (F['day'] == d)], minlength=F['n_clones']) for d in (2.0, 4.0, 6.0)}
    pc = c[di]
    only_pair = size_all[pc] == 2
    lib_by = {}
    roles, aux = eval_roles()
    value = {'utc': now(), 'checks': checks, 'pass': all(checks.values()),
             'barcode_design': {'assumed': 'inDrops v3: cell barcode = two 8-nt halves, each from a list of 384 '
                                           '(384 x 384 = 147,456)', 'B_space': B_SPACE, **halves},
             'n_cells': int(len(m)), 'n_distinct_barcodes': int(F['n_bc']), 'n_same_barcode_pairs': int(len(i)),
             'categories': {'W': 'same experiment, day and well (library group)', 'Sd': 'same day and experiment, other well',
                            'Se': 'same day, other experiment', 'De': 'other day, same experiment',
                            'Dx': 'other day and experiment'},
             'status': {'SC': 'both in a clone, the same clone', 'DCl': 'both in a clone, different clones',
                        'OB': 'one of the two in a clone', 'NB': 'neither in a clone'},
             'observed': observed, 'expected': expect, 'groups': groups,
             'brief_pairs': {'definition': 'same cell barcode, same day, same clone, different library',
                             'pairs': int(dc.sum()), 'by_day': by_day, 'by_library_pair': by_lib,
                             'category_counts': {CAT_NAMES[k]: int(v) for k, v in zip(*np.unique(cat[dc], return_counts=True))},
                             'same_cell_type_share': float(np.mean(F['ctype'][di] == F['ctype'][dj])),
                             'clones': int(len(np.unique(pc))), 'pairs_whose_clone_is_only_the_pair': int(only_pair.sum()),
                             'clone_size_quantiles': {q: float(np.quantile(size_all[pc], q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                             'split_combinations': split_combos(di, dj, aux['split']),
                             'roles': role_counts(di, dj, roles)},
             'environment': env()}
    write_json(target, value)
    np.savez_compressed(OUT / 'pairs.npz', i=i, j=j, cat=cat, status=status)
    log(f'pairs: {len(i)} same-barcode pairs; W {observed["W"]["pairs"]} (expected '
        f'{expect["W"]["expected_same_barcode_Beff"]:.0f}); candidate pairs {int(dc.sum())}; checks {value["pass"]}')
    if not value['pass']:
        raise SystemExit('pairs checks failed')


def pairs_arrays():
    rec = read_json(OUT / 'pairs.json')
    if not rec['pass']:
        raise SystemExit('pairs checks failed')
    return rec, npz(OUT / 'pairs.npz')


# ------------------------------------------------------------------------------------------------ the per-cell fate scorer

_M = {}


def AV():
    """The per-cell fate scorer (experiments.fate.per_cell_scoring, read only): its row readers and the scorer modules
    it loads (the self-coupling core in its s2xa space)."""
    if 'av' not in _M:
        os.environ.setdefault('CWM_WOTFREE_SPACE', 's2xa')
        if os.environ['CWM_WOTFREE_SPACE'] != 's2xa' or 'CWM_WOTFREE_ROOT' in os.environ:
            raise SystemExit('the self-coupling core must read its own s2xa workspace')
        os.environ.setdefault('ASSIGN_ROOT', str(ASSIGN))
        if Path(os.environ['ASSIGN_ROOT']) != ASSIGN:
            raise SystemExit('ASSIGN_ROOT must be the per-cell scoring workspace (read only)')
        from experiments.fate import per_cell_scoring
        _M['av'] = per_cell_scoring
    return _M['av']


def cf():
    return AV().cf()


def ef():
    return AV().ef()


# ------------------------------------------------------------------------------------------------ expression


def pair_stats(X, n_umi, i, j, depth=None, rng=None):
    """Per pair: UMIs, genes, shared genes, Jaccard, overlap of the smaller set, Pearson r of log1p(CP10k) over the
    genes detected in either cell, and the binomial-split dispersion phi = chi2 / (G - 1), where for the G genes with
    s_g = x_g + y_g > 0, chi2 = sum (x_g - f s_g)^2 / (s_g f (1 - f)) and f = n_x / (n_x + n_y).  phi is about 1 when
    the two profiles are two random parts of one pool of molecules, and larger when the cells differ.  depth = (n_x', n_y')
    thins each cell binomially to that many UMIs first (when it has more)."""
    out = np.full((len(i), 13), np.nan)
    for k, (a, b) in enumerate(zip(i, j)):
        xa = X.indices[X.indptr[a]:X.indptr[a + 1]]
        va = X.data[X.indptr[a]:X.indptr[a + 1]].astype(np.int64)
        xb = X.indices[X.indptr[b]:X.indptr[b + 1]]
        vb = X.data[X.indptr[b]:X.indptr[b + 1]].astype(np.int64)
        if depth is not None:
            ta, tb = depth[0][k], depth[1][k]
            if va.sum() > ta:
                va = thin(va, ta, rng)
            if vb.sum() > tb:
                vb = thin(vb, tb, rng)
            ka, kb = va > 0, vb > 0
            xa, va, xb, vb = xa[ka], va[ka], xb[kb], vb[kb]
        g = np.union1d(xa, xb)
        x = np.zeros(len(g))
        y = np.zeros(len(g))
        x[np.searchsorted(g, xa)] = va
        y[np.searchsorted(g, xb)] = vb
        nx, ny = x.sum(), y.sum()
        s = x + y
        f = nx / (nx + ny)
        chi2 = float(((x - f * s) ** 2 / (s * f * (1 - f))).sum())
        lx, ly = np.log1p(x / nx * 1e4), np.log1p(y / ny * 1e4)
        r = float(np.corrcoef(lx, ly)[0, 1]) if len(g) > 2 else np.nan
        shared = float(((x > 0) & (y > 0)).sum())
        gx, gy = float((x > 0).sum()), float((y > 0).sum())
        hi = s >= 10
        chi2_hi = float(((x[hi] - f * s[hi]) ** 2 / (s[hi] * f * (1 - f))).sum())
        phi_hi = chi2_hi / (hi.sum() - 1) if hi.sum() > 1 else np.nan
        out[k] = [nx, ny, gx, gy, shared, shared / len(g), shared / min(gx, gy), r, chi2 / (len(g) - 1), len(g), f,
                  phi_hi, float(hi.sum())]
    return out


PLAN = {'task1': {'per_pair_rule': {
    'statistic': 'phi', 'reference': 'C1-depth', 'quantile': 0.05,
    'rule': 'a pair is duplicate-like when its phi is below the 5th percentile of phi over the depth-matched sister '
            'controls (C1-depth): more similar than 95% of sister pairs at the same depth',
    'sensitivity': 'share of the split_null pairs (exact binomial splits of the DC pairs\' pooled molecules, i.e. true '
                   'duplicates at the DC depths) that the rule calls duplicate-like',
    'corrected_share': '(share duplicate-like - 0.05) / (sensitivity - 0.05), clipped to [0, 1]: the estimated fraction of '
                       'true duplicates in a class if the others behave like sisters (descriptive)'}}}
STAT_COLS = ('umi_a', 'umi_b', 'genes_a', 'genes_b', 'shared_genes', 'jaccard', 'overlap_of_smaller', 'pearson_log1p',
             'phi', 'genes_union', 'fraction_a', 'phi_genes_s_ge_10', 'genes_s_ge_10')


def thin(v, target, rng):
    """Binomial thinning of a count vector to an expected total `target` (each UMI kept with p = target / total)."""
    p = target / v.sum()
    return rng.binomial(v, p)


def split_null(X, i, j, rng):
    """phi of an exact binomial split of the pair's pooled molecules (the 'one cell, two random parts' reference)."""
    out = np.full(len(i), np.nan)
    for k, (a, b) in enumerate(zip(i, j)):
        xa = X.indices[X.indptr[a]:X.indptr[a + 1]]
        va = X.data[X.indptr[a]:X.indptr[a + 1]].astype(np.int64)
        xb = X.indices[X.indptr[b]:X.indptr[b + 1]]
        vb = X.data[X.indptr[b]:X.indptr[b + 1]].astype(np.int64)
        g = np.union1d(xa, xb)
        s = np.zeros(len(g), dtype=np.int64)
        s[np.searchsorted(g, xa)] += va
        s[np.searchsorted(g, xb)] += vb
        f = va.sum() / (va.sum() + vb.sum())
        x = rng.binomial(s, f).astype(np.float64)
        y = s - x
        nx, ny = x.sum(), y.sum()
        f2 = nx / (nx + ny)
        out[k] = float(((x - f2 * s) ** 2 / (s * f2 * (1 - f2))).sum()) / (len(g) - 1)
    return out


def summary(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {'n': 0}
    return {'n': int(len(a)), 'median': float(np.median(a)), 'q05': float(np.quantile(a, 0.05)),
            'q25': float(np.quantile(a, 0.25)), 'q75': float(np.quantile(a, 0.75)), 'q95': float(np.quantile(a, 0.95)),
            'mean': float(a.mean())}


def median_ci(a, rng, n_boot=2000):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = np.array([np.median(a[rng.integers(0, len(a), len(a))]) for _ in range(n_boot)])
    return ci(b)


def control_pairs(F, di, dj, in_w_pair, rng):
    """C1: for each candidate pair (clone c, day d), up to N_CTRL pairs of other cells of clone c on day d with
    different barcodes in different libraries, neither cell in any within-group same-barcode pair (sisters).
    C3: for each candidate pair (cell a in library A, cell b in library B), up to N_CTRL pairs (a', b') with a' in A of
    a's cell type and b' in B of b's cell type, different barcodes, not in one clone, neither in any within-group
    same-barcode pair (unrelated cells of the same types and libraries).  Returns arrays and the parent index."""
    c, day, lib, bc, ct = F['clone'], F['day'], F['lib'], F['bc'], F['ctype']
    by_clone_day = {}
    for idx in np.flatnonzero((c >= 0) & ~in_w_pair):
        by_clone_day.setdefault((c[idx], day[idx]), []).append(idx)
    by_lib_type = {}
    for idx in np.flatnonzero(~in_w_pair):
        by_lib_type.setdefault((lib[idx], ct[idx]), []).append(idx)
    c1, c1p, c3, c3p = [], [], [], []
    for k, (a, b) in enumerate(zip(di, dj)):
        cand = np.array(by_clone_day.get((c[a], day[a]), []), dtype=np.int64)
        pairs = [(x, y) for x, y in itertools.combinations(cand, 2) if lib[x] != lib[y] and bc[x] != bc[y]]
        if pairs:
            pick = rng.permutation(len(pairs))[:N_CTRL]
            for p in pick:
                c1.append(pairs[p])
                c1p.append(k)
        A = np.array(by_lib_type.get((lib[a], ct[a]), []), dtype=np.int64)
        Bc = np.array(by_lib_type.get((lib[b], ct[b]), []), dtype=np.int64)
        got, tries = 0, 0
        while got < N_CTRL and tries < 200 and len(A) and len(Bc):
            tries += 1
            x, y = A[rng.integers(len(A))], Bc[rng.integers(len(Bc))]
            if bc[x] == bc[y] or (c[x] >= 0 and c[x] == c[y]) or x == y:
                continue
            c3.append((x, y))
            c3p.append(k)
            got += 1
    c1 = np.array(c1, dtype=np.int64).reshape(-1, 2)
    c3 = np.array(c3, dtype=np.int64).reshape(-1, 2)
    return c1, np.array(c1p, dtype=np.int64), c3, np.array(c3p, dtype=np.int64)


def stage_expr(threads=8):
    target = OUT / 'expr.json'
    if target.exists():
        raise SystemExit(f'{target} exists')
    P = PLAN
    F = frame()
    _, PA = pairs_arrays()
    i, j, cat, status = PA['i'], PA['j'], PA['cat'], PA['status']
    X, cells = counts_matrix()
    n_umi = cells['total']
    rng = np.random.default_rng(CTRL_SEED)
    w = cat == 0
    dc = (F['day'][i] == F['day'][j]) & (status == 0)
    in_w_pair = np.zeros(len(F['day']), dtype=bool)
    in_w_pair[i[w]] = True
    in_w_pair[j[w]] = True
    di, dj = i[dc], j[dc]
    c1, c1p, c3, c3p = control_pairs(F, di, dj, in_w_pair, rng)
    c2 = np.flatnonzero(np.isin(cat, (1, 2)) & (status == 1))           # same day, other group, two clones
    classes = {'DC': (di, dj, None),
               'C1': (c1[:, 0], c1[:, 1], None), 'C1-depth': (c1[:, 0], c1[:, 1], c1p),
               'C3': (c3[:, 0], c3[:, 1], None), 'C3-depth': (c3[:, 0], c3[:, 1], c3p),
               'C2': (i[c2], j[c2], None)}
    for s, sname in enumerate(STATUS_NAMES[1:], start=1):
        sel = w & (status == s)
        classes[f'W-{sname}'] = (i[sel], j[sel], None)
    stats, out_classes = {}, {}
    with limit_threads(threads):
        for name, (a, b, parent) in classes.items():
            depth = None
            if parent is not None:
                depth = (n_umi[di][parent], n_umi[dj][parent])
            st = pair_stats(X, n_umi, a, b, depth=depth, rng=rng)
            stats[name] = st
            out_classes[name] = {'pairs': int(len(a))}
            for ci_, col in enumerate(STAT_COLS):
                out_classes[name][col] = summary(st[:, ci_])
            ratio = np.minimum(st[:, 0], st[:, 1]) / np.maximum(st[:, 0], st[:, 1])
            out_classes[name]['umi_ratio_min_over_max'] = summary(ratio)
            out_classes[name]['umi_sum'] = summary(st[:, 0] + st[:, 1])
            out_classes[name]['phi_median_ci95'] = median_ci(st[:, 8], rng) if len(a) else None
            out_classes[name]['same_cell_type_share'] = float(np.mean(F['ctype'][a] == F['ctype'][b])) if len(a) else None
            log(f'expr {name}: {len(a)} pairs, phi median {out_classes[name]["phi"].get("median")}')
        null = split_null(X, di, dj, rng)
    # relative depth: UMIs of each candidate copy against cells of its library and cell type outside W pairs
    med = {}
    for idx in np.flatnonzero(~in_w_pair):
        med.setdefault((F['lib'][idx], F['ctype'][idx]), []).append(n_umi[idx])
    med = {k: float(np.median(v)) for k, v in med.items()}
    rel = np.array([n_umi[x] / med.get((F['lib'][x], F['ctype'][x]), np.nan) for x in np.r_[di, dj]])
    rel_sum = np.array([(n_umi[a] + n_umi[b]) / med.get((F['lib'][a], F['ctype'][a]), np.nan) for a, b in zip(di, dj)])
    cut = float(np.quantile(stats['C1-depth'][:, 8], P['task1']['per_pair_rule']['quantile']))
    dup_like = {name: float(np.mean(st[:, 8] < cut)) for name, st in stats.items() if len(st)}
    sens = float(np.mean(null < cut))
    corrected = {name: float(np.clip((v_ - 0.05) / (sens - 0.05), 0, 1)) if sens > 0.05 else None
                 for name, v_ in dup_like.items()}
    value = {'utc': now(), 'classes': out_classes,
             'definitions': {'DC': 'the candidate pairs: same barcode, same day, same clone, different library',
                             'C1': 'sister controls: same clone and day, another barcode, another library (matched to '
                                   'each DC pair, up to 5), cells outside within-group same-barcode pairs',
                             'C1-depth': 'C1 with each cell thinned binomially to the UMIs of the matched DC pair cells',
                             'C3': 'unrelated controls: the DC pair\'s two libraries and cell types, another barcode, '
                                   'not one clone (up to 5 per DC pair)', 'C3-depth': 'C3 thinned like C1-depth',
                             'C2': 'chance collisions: same barcode and day, other library group, two different clones',
                             'W-DCl': 'within-group same-barcode pairs in two different clones',
                             'W-OB': 'within-group same-barcode pairs, one cell in a clone',
                             'W-NB': 'within-group same-barcode pairs, neither cell in a clone'},
             'split_null_phi_DC': summary(null),
             'relative_depth_DC_cells': summary(rel), 'relative_depth_DC_pair_sum': summary(rel_sum),
             'per_pair_rule': {'cut_phi': cut, 'rule': P['task1']['per_pair_rule'],
                               'share_duplicate_like': dup_like, 'sensitivity_split_null': sens,
                               'corrected_share': corrected},
             'environment': env()}
    write_json(target, value)
    cols = {name: st for name, st in stats.items()}
    np.savez_compressed(OUT / 'expr-pairs.npz', **{f'{k}|stats': v for k, v in cols.items()},
                        **{f'{k}|i': classes[k][0] for k in classes}, **{f'{k}|j': classes[k][1] for k in classes},
                        split_null=null, c1_parent=c1p, c3_parent=c3p)
    log(f'expr written; cut {cut:.3f}; duplicate-like shares {dup_like}')


# ------------------------------------------------------------------------------------------------ fate-evaluation recount


class Eval:
    """The fate protocol (ot_fate_baseline.weinreb_context / weinreb_val / weinreb_calibrated, the clone-fate test key
    and the calibration units) on the evaluation arrays after the cells in `drop` are
    removed: relatives recounted, test and calibration sources removed, units below m = 2 relatives or without a
    source removed, prior reference cells removed.  Exclusion clones and every training input stay as they are."""

    def __init__(self, drop):
        c_f = cf()
        self.c_f, self.ef = c_f, ef()
        self.drop = drop
        keep = ~drop
        ev = npz(CF_EVALSET)
        val = npz(EF_ROOT / 'evalset-val.npz')
        bm = bench_metadata()
        t = bm['time'].to_numpy(dtype=float)
        self.ev, self.val = ev, val
        clone, coarse, fine = ev['clone_of'], ev['coarse_label'], ev['fine_label']
        vclone = val['clone_of']
        n_cl, n_un = ev['desc_t6'].shape[0], val['desc_t6'].shape[0]
        self.desc, self.vdesc, self.desc_fine = {}, {}, {}
        for T in ENDS:
            m = np.isclose(t, T) & (clone >= 0) & keep
            dsc = np.zeros((n_cl, 6), dtype=np.int64)
            np.add.at(dsc, (clone[m], coarse[m]), 1)
            dfn = np.zeros((n_cl, 11), dtype=np.int64)
            np.add.at(dfn, (clone[m], fine[m]), 1)
            self.desc[T], self.desc_fine[T] = dsc, dfn
            mv = np.isclose(t, T) & (vclone >= 0) & keep
            vd = np.zeros((n_un, 6), dtype=np.int64)
            np.add.at(vd, (vclone[mv], coarse[mv]), 1)
            self.vdesc[T] = vd
        neu = self.desc_fine[4.0][:, c_f.NEUTROPHIL] + self.desc_fine[6.0][:, c_f.NEUTROPHIL]
        mono = self.desc_fine[4.0][:, c_f.MONOCYTE] + self.desc_fine[6.0][:, c_f.MONOCYTE]
        with np.errstate(invalid='ignore', divide='ignore'):
            self.neu_frac = np.where(neu + mono > 0, neu / np.maximum(neu + mono, 1), np.nan)
        self.keep = keep
        self._ctx = {}

    def gate_arrays(self):
        """With no cell dropped, the recounts equal the saved evaluation arrays."""
        ev, val = self.ev, self.val
        out = {}
        for T in ENDS:
            tag = f't{int(T)}'
            out[f'desc_{tag}'] = bool(np.array_equal(self.desc[T], ev[f'desc_{tag}']))
            out[f'desc_fine_{tag}'] = bool(np.array_equal(self.desc_fine[T], ev[f'desc_fine_{tag}']))
            out[f'val_desc_{tag}'] = bool(np.array_equal(self.vdesc[T], val[f'desc_{tag}']))
        out['clone_neu_fraction'] = bool(np.array_equal(self.neu_frac, ev['clone_neu_fraction'], equal_nan=True))
        return out

    def context(self, T):
        if T in self._ctx:
            return self._ctx[T]
        c_f, E, ev, val, keep = self.c_f, self.ef, self.ev, self.val, self.keep
        tag = f't{int(T)}'
        desc = self.desc[T]
        size = desc.sum(1)
        src_rows, src_clone = ev['source_rows'], ev['source_clone']
        src_keep = keep[src_rows]
        excl = ev['exclusion_clones']
        has = np.zeros(desc.shape[0], dtype=bool)
        has[src_clone[src_keep]] = True
        clones = excl[(size[excl] >= 2) & has[excl]]
        src_index = np.flatnonzero(np.isin(src_clone, clones) & src_keep)
        position = {c: k for k, c in enumerate(clones)}
        pos = np.array([position[c] for c in src_clone[src_index]], dtype=np.int64)
        n = len(clones)
        q = (desc[clones] / size[clones, None])[pos]
        ref = ev[f'ref_rows_{tag}']
        ref = ref[keep[ref] & (size[ev['clone_of'][ref]] >= 1)]
        rc = ev['clone_of'][ref]
        frac = desc[rc] / desc[rc].sum(1, keepdims=True)
        prior_hat = c_f.smooth_probs(np.repeat(frac.mean(0, keepdims=True), len(src_index), 0), c_f.K)
        per = (lambda v, pos=pos, n=n: c_f.per_clone(v, pos, n))
        g = per(c_f.cross_entropy(q, prior_hat))
        # calibration units
        vdesc = self.vdesc[T]
        vsize = vdesc.sum(1)
        vsrc, vsrc_clone = val['source_rows'], val['source_clone']
        vkeep = keep[vsrc]
        elig = val['exclusion_clones']
        vhas = np.zeros(vdesc.shape[0], dtype=bool)
        vhas[vsrc_clone[vkeep]] = True
        vclones = elig[(vsize[elig] >= 2) & vhas[elig]]
        vsrc_index = np.flatnonzero(np.isin(vsrc_clone, vclones) & vkeep)
        vposition = {c: k for k, c in enumerate(vclones)}
        vpos = np.array([vposition[c] for c in vsrc_clone[vsrc_index]], dtype=np.int64)
        vn = len(vclones)
        vq = (vdesc[vclones] / vsize[vclones, None])[vpos]
        vref = val[f'ref_rows_{tag}']
        vref = vref[keep[vref] & (vsize[val['clone_of'][vref]] >= 1)]
        vfr = vdesc[val['clone_of'][vref]] / vdesc[val['clone_of'][vref]].sum(1, keepdims=True)
        vprior_hat = E.smooth(np.repeat(vfr.mean(0, keepdims=True), len(vpos), 0))
        ctx = {'clones': clones, 'src_index': src_index, 'pos': pos, 'n': n, 'q': q, 'prior_hat': prior_hat, 'g': g,
               'per': per, 'weights': c_f.bootstrap_weights(n), 'ref_rows': ref,
               'vclones': vclones, 'vsrc_index': vsrc_index, 'vpos': vpos, 'vn': vn, 'vq': vq,
               'vw': E.clone_weights(vpos, vn), 'vprior_hat': vprior_hat, 'vref_rows': vref,
               'n_sources': int(len(src_index)), 'n_val_sources': int(len(vsrc_index))}
        self._ctx[T] = ctx
        return ctx

    def calibrated(self, arrays, T):
        c_f, E = self.c_f, self.ef
        c = self.context(T)
        tag = f't{int(T)}'
        vphat = E.smooth(arrays[f'val_{tag}'][c['vsrc_index']])
        tb = E.tb_fit(np.log(vphat), c['vq'], c['vw'], c['vprior_hat'][0])
        tphat = c_f.smooth_probs(arrays[f'test_{tag}'][c['src_index']], c_f.K)
        pc = E.tb_apply(tphat, tb)
        return {'tb': tb, 'phat': tphat, 'pcal': pc, 's_cal': c['per'](c_f.cross_entropy(c['q'], pc)),
                's_raw': c['per'](c_f.cross_entropy(c['q'], tphat))}

    def constant(self, T):
        c_f, E = self.c_f, self.ef
        c = self.context(T)
        ctb = E.tb_fit(np.log(c['vprior_hat']), c['vq'], c['vw'], c['vprior_hat'][0])
        s = c['per'](c_f.cross_entropy(c['q'], E.tb_apply(c['prior_hat'], ctb)))
        return {'tb': ctb, 's': s, 'ig': c_f.paired_clone_test(c['g'] - s, c['weights'])}


# ------------------------------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('convert', 'pairs', 'expr'))
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == 'convert':
        stage_convert(a.threads)
    elif a.stage == 'pairs':
        stage_pairs()
    elif a.stage == 'expr':
        stage_expr(a.threads)


if __name__ == '__main__':
    main()
