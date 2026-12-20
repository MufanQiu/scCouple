#!/usr/bin/env python3
"""The two asymmetries that favour WOT over the generator in the per-cell fate comparisons, measured on LARRY (Weinreb)
and CellTag-multi.  CPU only, nothing is retrained.

(1) Transductive access. WOT (default) solves its first transport step with the test early cells inside the problem
    (their states, not their barcodes). WOT (inductive) keeps WOT (default)'s solver, parameters and later-cell draws
    and restricts the first-step sources to the training early cells; each test or calibration source takes the uniform
    mean of the first-step conditionals of its 20 nearest training sources in the train z-scored coordinates, chained
    through WOT (default)'s second-step plan (the recipe of experiments.fate.wot_inductive). A calibration source that
    is itself a training source is left out of its own neighbourhood (on CellTag-multi 261 of the 350 calibration
    sources are training cells; on LARRY no scored source is), so that calibration and test predictions are built the
    same way; the literal variant that keeps the cell in its own neighbourhood is scored as a descriptive CellTag-multi
    row.
      LARRY: the arrays of experiments.fate.wot_inductive, recomputed here with its code (check: equal to its stored
      file).
      CellTag-multi: new, day 3 -> 12 -> 21 (checked first: this code rebuilds WOT (default) = the stored row).
(2) Readout. WOT reads a fate from the observed annotation of each later cell it couples to; the generator's samples are
    read by the 20-nearest-neighbour fate classifier. Here every coupled later cell (the WOT draws) is read by the
    classifier that labelled the generator's samples (LARRY: the fate pipeline's classifier on atlas_main without the
    technical-duplicate partner cells; CellTag-multi: the atlas classifier of the second lineage system), leaving the
    cell out of its own neighbourhood when it is a reference cell, and the transport rows are mixed with these labels
    instead of the annotations. The scorers smooth the resulting compositions as they smooth every transport row.

The generator's rows are the ones reported (LARRY lambda* = 3, CellTag-multi lambda = 1; rounds 0-2), read from their
label files and scored in the same scorer call as the WOT rows (paired clone bootstrap); the call is checked against the
stored score files. The fate pipeline, its scorers, the diagnosis code and the second lineage system's code are used
read only; every write of this module goes under ROOT (checked at each write).

Stages (CPU, at most THREADS threads):
  probe   sizes and overlaps of both systems (no transport, no score) -> ROOT/probe.json
  w       LARRY: transports, both readouts, checks, the per-cell fate scorer (calibrated information gain, days 6 and 4)
          -> ROOT/w/
  c       CellTag-multi: transports, both readouts, checks, the fate pipeline's CellTag-multi scoring protocol (day 21)
          -> ROOT/c/
  report  the readings of both systems -> ROOT/fairwot-readings.json
ROOT: environment variable FAIRWOT_ROOT (default <work>/wot_asymmetry_check).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head, now, read_json

ROOT = Path(os.environ.get('FAIRWOT_ROOT', str(paths.work('wot_asymmetry_check'))))
FATE = paths.work('fate')                                # fate pipeline workspace (read only)
E3_ARRAYS = paths.work('reference_checks', 'e3', 'wot-inductive.npz')   # WOT (inductive) on LARRY (read only)
CTFIT_D34 = paths.work('earlier_runs', 'celltag_multi_fit', 'diag', 'd34.json')   # leave-one-out labels of the day-21 draws
K_NN = 20                                                  # neighbours of the inductive extension
GATE_TOL = 1e-12
_M = {}


def log(msg):
    print(f'[wot-asymmetry {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def arr_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def guard(path):
    """Every write of this module lies under ROOT, never in another module's workspace."""
    p = Path(path).resolve()
    if ROOT.resolve() not in p.parents:
        raise SystemExit(f'{p} lies outside {ROOT}')
    return Path(path)


def write_json(path, value):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def save_npz(path, **arrays):
    path = guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return sha(path)


def runtime():
    return {'utc': now(), 'host': os.uname().nodename, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
            'runtime': str(paths.repo()), 'runtime_head': git_head(paths.repo()),
            'core_head': git_head(paths.repo('src', 'cellworldmodel')),
            'script_sha256': sha(Path(__file__).resolve()), 'threads': os.environ.get('OMP_NUM_THREADS')}


def FD():
    """The fate pipeline, read only (its workspace must be the default one)."""
    d = importlib.import_module('experiments.fate.pipeline')
    if Path(d.FATE) != FATE:
        raise SystemExit(f'the fate pipeline reads {d.FATE}, expected {FATE}')
    return d


def maxdiff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float('inf') if a.shape != b.shape else float(np.abs(a - b).max())


# ------------------------------------------------------------------------------------------------ classifier readout

def loo_vote(model, ref_rows, zq, rows, chunk=4096):
    """Leave-one-out vote of any fitted KNeighborsClassifier: the majority class (ties to the smaller encoded
    class, as sklearn's predict) of the k nearest reference cells of each queried cell, leaving the cell out of its own
    neighbourhood when it is a reference cell (rows < 0: never a reference cell).  Returns encoded class indices (into
    model.classes_) and the mask of the queried cells that were reference cells."""
    k = int(model.n_neighbors)
    order = np.argsort(ref_rows, kind='stable')
    sref = np.asarray(ref_rows)[order]
    yref = np.asarray(model._y)
    ncls = len(model.classes_)
    out = np.empty(len(rows), dtype=np.int64)
    was_ref = np.zeros(len(rows), dtype=bool)
    for i0 in range(0, len(rows), chunk):
        r_ = np.asarray(rows[i0:i0 + chunk])
        _, ind = model.kneighbors(zq[i0:i0 + chunk], n_neighbors=k + 1)
        j = np.minimum(np.searchsorted(sref, r_), len(sref) - 1)
        isref = (sref[j] == r_) & (r_ >= 0)
        p = np.where(isref, order[j], -1)
        for i in range(len(r_)):
            nb = ind[i]
            keep = nb[nb != p[i]][:k] if isref[i] else nb[:k]
            out[i0 + i] = int(np.argmax(np.bincount(yref[keep], minlength=ncls)))
        was_ref[i0:i0 + chunk] = isref
    return out, was_ref


# ------------------------------------------------------------------------------------------------ Weinreb (LARRY)

W_PAIRS_MAIN = ('WOT', 'WOT-clf', 'WOT-ind', 'WOT-ind-clf')


def w_classifier(D, m, partner, threads, z, split, fine):
    """The fate pipeline's classifier (dedup_classifier: KNN(20) on atlas_main without the partner cells, fine
    annotations, train z-scores of the training view) with the reference rows recomputed by the same rule; checks: the
    fitted reference coordinates are those rows in that order, and the classifier's fine labels of its reference cells
    are the observed fine annotations (so the classifier reads into the annotation's label space)."""
    clf = D.dedup_classifier(m)(threads)
    with np.load(m.P2.CF_EVALSET) as ev:
        ref = np.asarray(ev['atlas_main'], dtype=np.int64)
    ref = ref[~partner[ref]]
    zref = ((z[ref] - clf.mu) / clf.sd).astype(np.float32)
    names = np.asarray(clf.model.classes_)
    idx_of_class = np.array([clf.index[str(n)] for n in names], dtype=np.int64)   # encoded class -> CELLTYPES index
    gates = {'n_reference': int(len(ref)), 'n_atlas_reported': int(clf.n_atlas),
             'fit_X_equal_reference_rows': bool(np.array_equal(np.asarray(clf.model._fit_X), zref)),
             'reference_labels_equal_observed_fine': bool(np.array_equal(idx_of_class[np.asarray(clf.model._y)], fine[ref])),
             'n_neighbors': int(clf.model.n_neighbors)}
    gates['pass'] = bool(gates['fit_X_equal_reference_rows'] and gates['reference_labels_equal_observed_fine']
                         and gates['n_reference'] == gates['n_atlas_reported'] and gates['n_neighbors'] == K_NN)
    if not gates['pass']:
        raise SystemExit(f'LARRY classifier check failed: {gates}')
    return clf, ref, idx_of_class, gates


def w_export_gate(D, clf, ref, idx_of_class, threads):
    """The classifier as used here reproduces the stored labels of an export of the generator (round 2, lambda* = 3,
    seed 0, test_t6 and test_t4): the vote over the first k of k + 1 neighbours equals the stored labels (sampled points
    are never reference cells), and equals sklearn's predict on the first 4,096 samples."""
    ml = D.LAM('L3')
    exp_dir = ml.EXPORTS / 'D1-r2-s0'
    rec = read_json(exp_dir / 'summary.json')
    if sha(exp_dir / 'fate64.npz') != rec['sha256']['fate64']:
        raise SystemExit(f'{exp_dir}/fate64.npz changed')
    stored = ml.labels_npz(ml.LABELS / 'D1-r2-s0.npz')
    out = {'export': str(exp_dir), 'labels': str(ml.LABELS / 'D1-r2-s0.npz')}
    with np.load(exp_dir / 'fate64.npz') as f:
        for key in ('test_t6', 'test_t4'):
            raw = f[key]
            zq = ((raw - clf.mu) / clf.sd).astype(np.float32)
            enc, was_ref = loo_vote(clf.model, ref, zq, np.full(len(raw), -1, dtype=np.int64))
            mine = idx_of_class[enc].reshape(stored[key].shape)
            pred = clf.labels(raw[:4096])
            out[key] = {'n_samples': int(len(raw)), 'labels_equal_stored': bool(np.array_equal(mine, stored[key])),
                        'n_differ': int((mine != stored[key]).sum()),
                        'vote_equal_sklearn_predict_first_4096': bool(np.array_equal(idx_of_class[enc[:4096]], pred)),
                        'any_reference': bool(was_ref.any())}
            log(f'LARRY export check {key}: {out[key]}')
    out['pass'] = bool(all(out[k]['labels_equal_stored'] and out[k]['vote_equal_sklearn_predict_first_4096']
                           for k in ('test_t6', 'test_t4')))
    return out


def stage_w(threads):
    """LARRY: WOT (default) and inductive WOT, each read by the annotation and by the classifier; checks; scores."""
    from sklearn.neighbors import NearestNeighbors
    D = FD()
    sc = D.SC()
    m = D.CH('s2xeX')
    cfm = m.M()['cf']
    partner = D.pool_masks()['partner']
    saved = (m.M()['diag'].Context, m.M()['ef'].val_context)
    D.dedup_diagnosis_pools(m, partner)                   # WOT (default)'s contexts (stage_wot), undone before scoring
    out = {'utc': now(), 'runtime': runtime(), 'plan_sha256_s2xe_fate': None, 'gates': {}, 'steps': {}}
    arrays = {n: {} for n in W_PAIRS_MAIN}
    with m.limit_threads(threads):
        mods = m.M()
        diag, ef = mods['diag'], mods['ef']
        params = diag.PARAMETERS['wot']
        ctx = diag.Context()
        g = ctx.growth()
        vctx = ef.val_context(ctx, ef.load_evalsets()[0])
        z = m.rep_array()
        X = z.astype(np.float64)
        meta = m.metadata()
        t = meta['time'].astype(float).to_numpy()
        split = meta['split'].astype(str).to_numpy()
        coarse = ctx.coarse
        if not np.array_equal(coarse, cfm.FINE_TO_COARSE[ctx.fine]):
            raise SystemExit('coarse annotation is not FINE_TO_COARSE of the fine annotation')
        keep = m.pool_keep(len(t))
        src2 = np.where(np.isclose(t, m.SOURCE_TIME) & (split == 'train') & keep)[0]
        if not np.isfinite(g[src2]).all():
            raise SystemExit('growth is missing for a training source')
        with np.load(m.TABLES / 'D1-r1-s0.npz') as tz:                     # check: the round-1 table's training sources
            tab_src = np.load(m.SPACE_CFG[m.SPACE]['kept_rows'])[tz['2_4__source_rows']]
        out['gates']['training_sources_equal_D1_r1_table'] = bool(np.array_equal(np.sort(tab_src), src2))
        out['n_training_sources'] = int(len(src2))
        mu, sd = m.standardization(z, split)
        zs = ((z - mu) / sd).astype(np.float32)
        nn = NearestNeighbors(n_neighbors=K_NN).fit(zs[src2])
        stored = m.fixed_arrays('WOT')
        with np.load(E3_ARRAYS) as e3z:
            e3 = {k: e3z[k] for k in e3z.files}
        clf, ref, idx_of_class, out['gates']['classifier'] = w_classifier(D, m, partner, threads, z, split, ctx.fine)
        out['gates']['export_labels'] = w_export_gate(D, clf, ref, idx_of_class, threads)
        if not out['gates']['export_labels']['pass']:
            raise SystemExit(f'LARRY export-label check failed: {out["gates"]["export_labels"]}')
        cache = {}
        oh = m.P2.onehot6
        for kind, c in (('test', ctx), ('val', vctx)):
            t0 = time.time()
            d4 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[0]).choice(c.pool4, m.WOT_DRAWS, replace=False))
            d6 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[1]).choice(c.pool6, m.WOT_DRAWS, replace=False))
            key = (arr_sha(d4), arr_sha(d6))
            if key not in cache:
                pi46, info46 = m.P2.wot_step(X, d4, d6, g, params)
                pi24, info24 = m.P2.wot_step(X, src2, d4, g, params)
                cache[key] = (pi46, pi24 / pi24.sum(1, keepdims=True), {'step_46': info46, 'step_24_train': info24})
                del pi24
            pi46, t24, info = cache[key]
            # the classifier's coarse labels of the draws (leave-one-out for reference cells)
            labs = {}
            for day, d_ in (('4', d4), ('6', d6)):
                zq = ((z[d_] - clf.mu) / clf.sd).astype(np.float32)
                enc, was_ref = loo_vote(clf.model, ref, zq, d_)
                labs[day] = cfm.FINE_TO_COARSE[idx_of_class[enc]]
                info[f'd{day}_classifier'] = {'n': int(len(d_)), 'reference_cells_left_out': int(was_ref.sum()),
                                              'agreement_with_annotation': float((labs[day] == coarse[d_]).mean()),
                                              'confusion [rows annotation, cols classifier]':
                                                  np.array([[int(((coarse[d_] == a) & (labs[day] == b)).sum())
                                                             for b in range(len(cfm.CLASSES))]
                                                            for a in range(len(cfm.CLASSES))])}
            # WOT (default): the call of experiments.fate.wot_inductive (per_source_objective.wot_chain over the
            # context's sources, pi46 shared)
            dchain = m.P2.wot_chain(X, c.test_rows, d4, d6, g, params, pi46=pi46)
            f4d, f6d = m.P2.fates(dchain, coarse, d4, d6)
            out['gates'][f'wot_default_{kind}_vs_stored'] = max(maxdiff(f4d[c.source_pos], stored[f'{kind}_t4']),
                                                                maxdiff(f6d[c.source_pos], stored[f'{kind}_t6']))
            arrays['WOT'][f'{kind}_t4'], arrays['WOT'][f'{kind}_t6'] = f4d[c.source_pos], f6d[c.source_pos]
            f4c = dchain['cond_24'] @ oh(labs['4'])
            f6c = dchain['cond_26'] @ oh(labs['6'])
            f6c = f6c / f6c.sum(1, keepdims=True)
            arrays['WOT-clf'][f'{kind}_t4'], arrays['WOT-clf'][f'{kind}_t6'] = f4c[c.source_pos], f6c[c.source_pos]
            del dchain
            # inductive WOT: the extension of experiments.fate.wot_inductive (20 nearest training sources, chunks of
            # 256), both readouts
            rows_ = c.test_rows[c.source_pos]
            if np.isin(rows_, src2).any():
                raise SystemExit(f'{kind}: a scored source is a training source')
            nbr = nn.kneighbors(zs[rows_], return_distance=False)
            oh4, oh6 = oh(coarse[d4]), oh(coarse[d6])
            oh4c, oh6c = oh(labs['4']), oh(labs['6'])
            p46, p46c = pi46 @ oh6, pi46 @ oh6c
            q_f4, q_f6 = np.empty((len(rows_), oh4.shape[1])), np.empty((len(rows_), oh6.shape[1]))
            q_f4c, q_f6c = np.empty_like(q_f4), np.empty_like(q_f6)
            for i0 in range(0, len(rows_), 256):
                q = t24[nbr[i0:i0 + 256]].mean(1)
                q_f4[i0:i0 + 256], q_f6[i0:i0 + 256] = q @ oh4, q @ p46
                q_f4c[i0:i0 + 256], q_f6c[i0:i0 + 256] = q @ oh4c, q @ p46c
            arrays['WOT-ind'][f'{kind}_t4'], arrays['WOT-ind'][f'{kind}_t6'] = q_f4, q_f6 / q_f6.sum(1, keepdims=True)
            arrays['WOT-ind-clf'][f'{kind}_t4'] = q_f4c
            arrays['WOT-ind-clf'][f'{kind}_t6'] = q_f6c / q_f6c.sum(1, keepdims=True)
            out['gates'][f'wot_inductive_{kind}_vs_e3'] = max(maxdiff(arrays['WOT-ind'][f'{kind}_t4'], e3[f'{kind}_t4']),
                                                              maxdiff(arrays['WOT-ind'][f'{kind}_t6'], e3[f'{kind}_t6']))
            out['steps'][kind] = {'d4_sha256': key[0], 'd6_sha256': key[1], 'n_sources_scored': int(len(rows_)),
                                  'n_coupling_sources_default': int(len(c.test_rows)), 'seconds': round(time.time() - t0, 1),
                                  **info}
            log(f'LARRY {kind}: done ({out["steps"][kind]["seconds"]}s); WOT (default) vs stored '
                f'{out["gates"][f"wot_default_{kind}_vs_stored"]:.2e}, inductive vs stored inductive '
                f'{out["gates"][f"wot_inductive_{kind}_vs_e3"]:.2e}; classifier agreement d4 '
                f'{info["d4_classifier"]["agreement_with_annotation"]:.3f}, d6 {info["d6_classifier"]["agreement_with_annotation"]:.3f}')
        del cache
    m.M()['diag'].Context, m.M()['ef'].val_context = saved
    readout_gate = [out['gates'][f'wot_default_{k}_vs_stored'] for k in ('test', 'val')] + \
                   [out['gates'][f'wot_inductive_{k}_vs_e3'] for k in ('test', 'val')]
    out['gates']['annotation_readout_pass'] = bool(max(readout_gate) <= GATE_TOL)
    if not (out['gates']['annotation_readout_pass'] and out['gates']['training_sources_equal_D1_r1_table']):
        write_json(ROOT / 'w' / 'w-gates-failed.json', out)
        raise SystemExit(f'LARRY checks failed: {readout_gate}')
    out['arrays_sha256'] = save_npz(ROOT / 'w' / 'wot-rows.npz', **{f'{n}|{k}': v for n, a in arrays.items()
                                                                     for k, v in a.items()})
    # scores: the per-cell fate scorer (calibration units without the partner cells), the generator's rows from their
    # label files
    st = sc.star()
    r1, r2 = st.get('D1-r1', 'D1-r1'), st.get('D1-r2', 'D1-r2')
    avail = sc.available_rows()
    rows = {'L-e': avail['L-e'], r1: avail[r1], r2: avail[r2], **{n: [(None, arrays[n])] for n in W_PAIRS_MAIN}}
    pairs = [(r2, n) for n in W_PAIRS_MAIN] + [('WOT-ind', 'WOT'), ('WOT-ind-clf', 'WOT-clf'), ('WOT-clf', 'WOT'),
                                              ('WOT-ind-clf', 'WOT-ind'), ('WOT-ind-clf', 'WOT')]
    res = sc.score_rows(rows, pairs, cal=sc.CalEval(partner))
    ref_score = read_json(FATE / 'score' / 'score.json')['endpoints']
    gate = {}
    for day in ('day6', 'day4'):
        for name in ('L-e', r1, r2, 'WOT'):
            a, b = res['endpoints'][day]['rows'][name], ref_score[day]['rows'][name]
            gate[f'{day}|{name}'] = max(abs(a['calibrated_ig']['estimate'] - b['calibrated_ig']['estimate']),
                                        *[abs(x - y) for x, y in zip(a['calibrated_ig']['ci95'], b['calibrated_ig']['ci95'])])
        a = res['endpoints'][day]['comparisons'][f'{r2} - WOT']['calibrated_ig']
        b = ref_score[day]['comparisons'][f'{r2} - WOT']['calibrated_ig']
        gate[f'{day}|{r2} - WOT'] = max(abs(a['difference'] - b['difference']), *[abs(x - y) for x, y in zip(a['ci95'], b['ci95'])],
                                        *[abs(x - y) for x, y in zip(a['per_seed'], b['per_seed'])])
    out['gates']['score_json_max_abs_diff'] = gate
    out['gates']['score_pass'] = bool(max(gate.values()) <= GATE_TOL)
    out['names'] = {'round 0': 'L-e', 'round 1': r1, 'round 2': r2}
    out['score'] = res
    write_json(ROOT / 'w' / 'w-score.json', out)
    log(f'LARRY scored; checks {json.dumps(clean({k: v for k, v in out["gates"].items() if k not in ("classifier", "export_labels")}))}')
    if not out['gates']['score_pass']:
        raise SystemExit('LARRY score check failed')


# ------------------------------------------------------------------------------------------------ CellTag-multi

C_ROWS_WOT = ('WOT-C', 'WOT-C-clf', 'WOT-C-ind', 'WOT-C-ind-clf')
C_CHREODE = ('L-e-C', 'D1-C', 'D1-C-r2')


def c_context(threads):
    """CellTag-multi pieces: the CellTag-multi chain module, task, design (cm_design), WOT draws, coordinates, the
    atlas."""
    D = FD()
    ct = D.CT(1)
    wf = ct.WF
    Dm = wf.D()
    cc = ct.ctx()                                          # diag cm_context('C') (the scorer's context)
    task = cc['task']
    design = Dm.cm_design(cc['S'])
    if design['targets'] != [12.0, 21.0]:
        raise SystemExit(f'unexpected CellTag chain {design["targets"]}')
    d12, d21 = ct.wot_draws(design)
    z = ct.rep_array()
    mu, sd = ct.standardization(z)
    zs = ((z - mu) / sd).astype(np.float32)
    src3 = np.where(task.early & (task.split == 'train'))[0]
    return {'D': D, 'rec': None, 'ct': ct, 'wf': wf, 'Dm': Dm, 'cc': cc, 'task': task, 'design': design, 'd12': d12,
            'd21': d21, 'z': z, 'zs': zs, 'src3': src3, 'threads': threads}


def c_step(Dm, X, src, dst):
    """One WOT step of the second lineage system's wot: uniform masses, the diagnosis solver (cost / median, POT unbalanced
    Sinkhorn, OT_PARAMS)."""
    import ot
    M = Dm.mods()
    a = np.full(len(src), 1.0 / len(src))
    b = np.full(len(dst), 1.0 / len(dst))
    pi, info = M['diag'].sinkhorn(a, b, ot.dist(X[src], X[dst]), M['ss'].OT_PARAMS)
    if not (pi.sum(1) > 0).all():
        raise SystemExit('a WOT coupling row lost all mass')
    return pi, info


def stage_c(threads):
    """CellTag-multi: WOT (default) rebuilt (checked), inductive WOT, both readouts; the fate pipeline's CellTag-multi
    scoring protocol (stage_c_score)."""
    from sklearn.neighbors import NearestNeighbors
    C = c_context(threads)
    D, ct, wf, Dm, cc, task, d = C['D'], C['ct'], C['wf'], C['Dm'], C['cc'], C['task'], C['design']
    ss = Dm.mods()['ss']
    d12, d21, z, zs, src3 = C['d12'], C['d21'], C['z'], C['zs'], C['src3']
    out = {'utc': now(), 'runtime': runtime(), 'plan_sha256_s2xe_fate': None, 'gates': {}, 'steps': {}}
    wot_rec = read_json(FATE / 'C' / 'out' / 'wot-C.json')
    out['gates']['draws_equal_stored'] = bool([arr_sha(x) for x in (d12, d21)] == [st['draw_sha256'] for st in wot_rec['steps']])
    with np.load(ct.table_path(0)) as tz:                                  # the training sources of the D1-C tables
        out['gates']['training_sources_equal_D1C_table'] = bool(np.array_equal(np.sort(tz['3_12__source_rows']), src3))
    test_rows, cal_rows = task.eval_rows, d['cal_rows']
    out['n'] = {'cells': int(len(z)), 'default_sources': int(len(d['src'])), 'test_ot_sources': int(len(task.ot_sources())),
                'eval_rows': int(len(test_rows)), 'cal_rows': int(len(cal_rows)), 'training_sources': int(len(src3)),
                'cal_rows_that_are_training_sources': int(np.isin(cal_rows, src3).sum()),
                'eval_rows_that_are_training_sources': int(np.isin(test_rows, src3).sum()),
                'd12': int(len(d12)), 'd21': int(len(d21))}
    if out['n']['eval_rows_that_are_training_sources']:
        raise SystemExit('a test source is a training source')
    if not (out['gates']['draws_equal_stored'] and out['gates']['training_sources_equal_D1C_table']):
        raise SystemExit(f'CellTag-multi draw / training-source checks failed: {out["gates"]}')
    with wf.limit_threads(threads):
        X = z.astype(np.float64)
        lab_obs = d['labels_of'][d21]
        # the atlas classifier's leave-one-out labels of the day-21 draws
        atlas = ct.pac().Atlas(zs, threads)
        enc, was_ref = loo_vote(atlas.model, atlas.rows, zs[d21], d21)
        lab_clf = np.asarray(atlas.model.classes_)[enc].astype(np.int64)
        conf = np.array([[int(((lab_obs == a) & (lab_clf == b)).sum()) for b in range(task.C)] for a in range(task.C)])
        d34 = read_json(CTFIT_D34)
        out['gates']['classifier'] = {
            'reference_cells_left_out': int(was_ref.sum()), 'n_d21': int(len(d21)),
            'loo_accuracy': float((lab_clf == lab_obs).mean()), 'confusion [rows annotation, cols classifier]': conf,
            'ctfit_d34_confusion_equal': bool(np.array_equal(conf, np.array(d34['loo_confusion_d21 [rows obs, cols knn]']))),
            'ctfit_d34_accuracy_diff': abs(float((lab_clf == lab_obs).mean()) - d34['loo_accuracy_d21_targets'])}
        out['gates']['classifier']['export_labels'] = c_export_gate(ct, atlas, z, ct.standardization(z))
        cg = out['gates']['classifier']
        cg['pass'] = bool(cg['ctfit_d34_confusion_equal'] and cg['export_labels']['pass'])
        log(f'C classifier: {json.dumps(clean({k: v for k, v in cg.items() if k != "export_labels"}))}; export '
            f'{cg["export_labels"]["pass"]}')
        if not cg['pass']:
            raise SystemExit('CellTag-multi classifier check failed')
        # WOT (default): the second lineage system's WOT chain with its intermediates kept
        t0 = time.time()
        pi1, i1 = c_step(Dm, X, d['src'], d12)
        trans1 = pi1 / pi1.sum(1, keepdims=True)
        del pi1
        pi2, i2 = c_step(Dm, X, d12, d21)
        trans = trans1 @ pi2
        del trans1
        ti, ci_ = np.searchsorted(d['src'], test_rows), np.searchsorted(d['src'], cal_rows)
        rows = {}
        for name, lab in (('WOT-C', lab_obs), ('WOT-C-clf', lab_clf)):
            mass = trans @ ss.onehot(lab, task.C)
            f = mass / mass.sum(1, keepdims=True)
            rows[name] = {'test': f[ti], 'cal': f[ci_], 'eval_rows': test_rows, 'cal_rows': cal_rows,
                          'cal_clones': d['cal_clones']}
        del trans
        out['steps']['default'] = {'step_3_12': i1, 'step_12_21': i2, 'seconds': round(time.time() - t0, 1)}
        stored = ct.wot_arrays()
        out['gates']['wot_default_vs_stored'] = {
            'max_abs_diff': {k: maxdiff(rows['WOT-C'][k], stored[k]) for k in ('test', 'cal')},
            'index_arrays_equal': {k: bool(np.array_equal(rows['WOT-C'][k], stored[k])) for k in ('eval_rows', 'cal_rows', 'cal_clones')}}
        wg = out['gates']['wot_default_vs_stored']
        wg['pass'] = bool(max(wg['max_abs_diff'].values()) <= GATE_TOL and all(wg['index_arrays_equal'].values()))
        log(f'C WOT (default) rebuilt ({out["steps"]["default"]["seconds"]}s): {wg}')
        if not wg['pass']:
            raise SystemExit('CellTag-multi WOT (default) check failed')
        # inductive WOT: training day-3 sources only; 20 nearest training sources (self left out)
        t0 = time.time()
        pi3, i3 = c_step(Dm, X, src3, d12)
        t3 = pi3 / pi3.sum(1, keepdims=True)
        del pi3
        nn = NearestNeighbors(n_neighbors=K_NN + 1).fit(zs[src3])
        p2 = {'obs': pi2 @ ss.onehot(lab_obs, task.C), 'clf': pi2 @ ss.onehot(lab_clf, task.C)}
        ind = {'obs': {}, 'clf': {}, 'self': {}}
        nstat = {}
        for kind, rows_ in (('test', test_rows), ('cal', cal_rows)):
            nbr = nn.kneighbors(zs[rows_], return_distance=False)
            j = np.minimum(np.searchsorted(src3, rows_), len(src3) - 1)
            own = np.where(src3[j] == rows_, j, -1)
            loo = np.empty((len(rows_), K_NN), dtype=np.int64)
            for i in range(len(rows_)):
                loo[i] = nbr[i][nbr[i] != own[i]][:K_NN] if own[i] >= 0 else nbr[i][:K_NN]
            nstat[kind] = {'n': int(len(rows_)), 'training_sources': int((own >= 0).sum()),
                           'self_among_21': int(((nbr == own[:, None]) & (own[:, None] >= 0)).any(1).sum())}
            for variant, nb in (('loo', loo), ('self', nbr[:, :K_NN])):
                if variant == 'self' and kind == 'test':
                    continue
                q_obs = np.empty((len(rows_), task.C))
                q_clf = np.empty((len(rows_), task.C))
                for i0 in range(0, len(rows_), 256):
                    q = t3[nb[i0:i0 + 256]].mean(1)
                    q_obs[i0:i0 + 256] = q @ p2['obs']
                    if variant == 'loo':
                        q_clf[i0:i0 + 256] = q @ p2['clf']
                if variant == 'loo':
                    ind['obs'][kind] = q_obs / q_obs.sum(1, keepdims=True)
                    ind['clf'][kind] = q_clf / q_clf.sum(1, keepdims=True)
                else:
                    ind['self'][kind] = q_obs / q_obs.sum(1, keepdims=True)
        ind['self']['test'] = ind['obs']['test']                # no test source is a training source
        del t3
        out['steps']['inductive'] = {'step_3_12_train': i3, 'neighbours': nstat, 'seconds': round(time.time() - t0, 1)}
        for name, key in (('WOT-C-ind', 'obs'), ('WOT-C-ind-clf', 'clf'), ('WOT-C-ind-self', 'self')):
            rows[name] = {'test': ind[key]['test'], 'cal': ind[key]['cal'], 'eval_rows': test_rows, 'cal_rows': cal_rows,
                          'cal_clones': d['cal_clones']}
        log(f'C inductive WOT done ({out["steps"]["inductive"]["seconds"]}s); neighbours {nstat}')
    out['arrays_sha256'] = save_npz(ROOT / 'c' / 'wot-rows.npz', **{f'{n}|{k}': v for n, a in rows.items() for k, v in a.items()})
    # scores: stage_c_score's protocol (copied lines), the generator's rows from their label files
    res, gate = c_score(D, ct, wf, Dm, cc, rows)
    out.update(res)
    out['gates']['score_json_max_abs_diff'] = gate
    out['gates']['score_pass'] = bool(max(gate.values()) <= GATE_TOL)
    write_json(ROOT / 'c' / 'c-score.json', out)
    log(f'CellTag-multi scored; checks {json.dumps(clean({k: v for k, v in out["gates"].items() if k != "classifier"}))[:600]}')
    if not out['gates']['score_pass']:
        raise SystemExit('CellTag-multi score check failed')


def c_export_gate(ct, atlas, z, musd):
    """The atlas classifier reproduces the stored labels of an export of the generator (round 2, seed 0: test and cal at
    day 21),
    with the vote over the first k of k + 1 neighbours (samples are never reference cells), and equals the atlas's own
    predict on the first 4,096 samples."""
    mu, sd = musd
    ct2 = FD().CT(2)
    exp_dir = ct2.WF.EXPORTS / 'D1-C-s0'
    rec = read_json(exp_dir / 'summary.json')
    if sha(exp_dir / 'fate64.npz') != rec['sha256']['fate64']:
        raise SystemExit(f'{exp_dir}/fate64.npz changed')
    lp = ct2.WF.LABELS / 'D1-C-s0.npz'
    if sha(lp) != read_json(lp.with_suffix('.json'))['labels_sha256']:
        raise SystemExit(f'{lp} changed')
    out = {'export': str(exp_dir), 'labels': str(lp)}
    with np.load(exp_dir / 'fate64.npz') as f, np.load(lp) as L:
        for kind in ('test', 'cal'):
            raw = f[f'{kind}_t21']
            zq = ((raw - mu) / sd).astype(np.float32)
            enc, was_ref = loo_vote(atlas.model, atlas.rows, zq, np.full(len(raw), -1, dtype=np.int64))
            mine = np.asarray(atlas.model.classes_)[enc].reshape(L[kind].shape)
            pred = atlas.labels(((raw[:4096] - mu) / sd))
            out[kind] = {'n_samples': int(len(raw)), 'labels_equal_stored': bool(np.array_equal(mine, L[kind])),
                         'n_differ': int((mine != L[kind]).sum()),
                         'vote_equal_atlas_predict_first_4096': bool(np.array_equal(mine.ravel()[:4096], pred))}
    out['pass'] = bool(all(out[k]['labels_equal_stored'] and out[k]['vote_equal_atlas_predict_first_4096']
                           for k in ('test', 'cal')))
    return out


C_PAIRS = ([('D1-C-r2', n) for n in C_ROWS_WOT]
           + [('WOT-C-ind', 'WOT-C'), ('WOT-C-ind-clf', 'WOT-C-clf'), ('WOT-C-clf', 'WOT-C'), ('WOT-C-ind-clf', 'WOT-C-ind'),
              ('WOT-C-ind-clf', 'WOT-C'), ('WOT-C-ind-self', 'WOT-C-ind')])


def c_score(D, ct, wf, Dm, cc, wot_rows):
    """The fate pipeline's stage_c_score lines (diag cm_calibrated, cross-fit calibration, paired clone bootstrap with
    5,000 resamples, per-seed values, the one-sided p) on rounds 0-2 (lambda = 1, as reported) and the WOT rows; check:
    the rows and the round 2 - WOT (default) contrast equal the stored c-score.json."""
    sc = D.SC()
    cf = wf.M()['cf']
    P = ct.pac()
    c = cc
    stored_rows = D.c_rows()
    rows_in = {n: stored_rows[n] for n in C_CHREODE}
    rows_in.update({n: [(None, a)] for n, a in wot_rows.items()})
    rows, scores, pers = {}, {}, {}
    for name, per in rows_in.items():
        res = [(s, Dm.cm_calibrated('C', a)) for s, a in per]
        rows[name], scores[name] = P.summarize(res, c)
        pers[name] = res
    contrasts = {}
    for x, y in C_PAIRS:
        t = {k: cf.paired_clone_test(scores[y][k] - scores[x][k], c['weights']) for k in ('uncal', 'cal')}
        t['cal']['p_one_sided_greater'] = sc.one_sided(t['cal'])
        if any(s is not None for s, _ in pers[x]):
            t['per_seed'] = wf.per_seed_contrast(pers[x], pers[y], c)
        ps = [v['cal'] for v in t.get('per_seed', {}).values()]
        t['reading'] = sc.AV1().reading(*t['cal']['ci95'], ps or None)
        contrasts[f'{x} - {y}'] = t
    ref = read_json(FATE / 'score' / 'c-score.json')
    gate = {}
    for name in (*C_CHREODE, 'WOT-C'):
        a, b = rows[name], ref['rows'][name]
        gate[name] = max(max(abs(a[k]['estimate'] - b[k]['estimate']), *[abs(u - v) for u, v in zip(a[k]['ci95'], b[k]['ci95'])])
                         for k in ('cal', 'uncal'))
    a, b = contrasts['D1-C-r2 - WOT-C'], ref['contrasts']['D1-C-r2 - WOT-C']
    gate['D1-C-r2 - WOT-C'] = max(abs(a['cal']['estimate'] - b['cal']['estimate']),
                                  *[abs(u - v) for u, v in zip(a['cal']['ci95'], b['cal']['ci95'])],
                                  *[abs(a['per_seed'][s]['cal'] - b['per_seed'][s]['cal']) for s in b['per_seed']])
    const = Dm.cm_constant('C')
    return {'unit': {'n_clones': int(c['n']), 'n_sources': int(len(c['q']))}, 'rows': rows, 'contrasts': contrasts,
            'calibrated_constant': {'ig': const['ig'], 'tb': const['tb']}}, gate


# ------------------------------------------------------------------------------------------------ probe

def stage_probe(threads):
    """Sizes and overlaps of both systems (no transport, no score) -> ROOT/probe.json."""
    out = {'runtime': runtime()}
    C = c_context(threads)
    task, d, src3, d21 = C['task'], C['design'], C['src3'], C['d21']
    ct = C['ct']
    with C['wf'].limit_threads(threads):
        atlas = ct.pac().Atlas(C['zs'], threads)
    out['C'] = {'cells': int(len(C['z'])), 'default_sources': int(len(d['src'])),
                'test_ot_sources': int(len(task.ot_sources())), 'eval_rows': int(len(task.eval_rows)),
                'cal_rows': int(len(d['cal_rows'])), 'training_sources': int(len(src3)),
                'cal_rows_that_are_training_sources': int(np.isin(d['cal_rows'], src3).sum()),
                'eval_rows_that_are_training_sources': int(np.isin(task.eval_rows, src3).sum()),
                'd12': int(len(C['d12'])), 'd21': int(len(d21)), 'atlas_reference': int(len(atlas.rows)),
                'd21_in_atlas': int(np.isin(d21, atlas.rows).sum()),
                'pools': [int(len(p)) for p in d['pools']],
                'est_gb_float64_train_step': round(len(src3) * len(C['d12']) * 8 / 1e9, 2)}
    log(f'probe C: {out["C"]}')
    D = C['D']
    m = D.CH('s2xeX')
    partner = D.pool_masks()['partner']
    saved = (m.M()['diag'].Context, m.M()['ef'].val_context)
    D.dedup_diagnosis_pools(m, partner)
    try:
        diag, ef = m.M()['diag'], m.M()['ef']
        ctx = diag.Context()
        vctx = ef.val_context(ctx, ef.load_evalsets()[0])
        meta = m.metadata()
        t = meta['time'].astype(float).to_numpy()
        split = meta['split'].astype(str).to_numpy()
        keep = m.pool_keep(len(t))
        src2 = np.where(np.isclose(t, m.SOURCE_TIME) & (split == 'train') & keep)[0]
        with np.load(m.P2.CF_EVALSET) as ev:
            ref = np.asarray(ev['atlas_main'], dtype=np.int64)
        ref = ref[~partner[ref]]
        w = {'training_sources': int(len(src2)), 'classifier_reference': int(len(ref))}
        for kind, c in (('test', ctx), ('val', vctx)):
            d4 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[0]).choice(c.pool4, m.WOT_DRAWS, replace=False))
            d6 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[1]).choice(c.pool6, m.WOT_DRAWS, replace=False))
            w[kind] = {'coupling_sources': int(len(c.test_rows)), 'scored_sources': int(len(c.source_pos)),
                       'scored_sources_that_are_training': int(np.isin(c.test_rows[c.source_pos], src2).sum()),
                       'd4_in_reference': int(np.isin(d4, ref).sum()), 'd6_in_reference': int(np.isin(d6, ref).sum())}
        out['W'] = w
    finally:
        m.M()['diag'].Context, m.M()['ef'].val_context = saved
    log(f'probe W: {out["W"]}')
    write_json(ROOT / 'probe.json', out)


# ------------------------------------------------------------------------------------------------ report

def p_observed(c):
    """The one-sided p in the direction of the observed difference (p of 'difference > 0' when it is positive, of
    'difference < 0' when it is negative), from the scorer's p_one_sided_greater."""
    pg = c['p_one_sided_greater']
    return pg if c['difference'] > 0 else 1.0 - pg


def wording(c):
    """Reading of a contrast: an interval without 0 -> better / worse; with 0 -> higher / lower by x, one-sided p."""
    lo, hi = c['ci95']
    if lo > 0:
        return f'better (+{c["difference"]:.3f})'
    if hi < 0:
        return f'worse ({c["difference"]:.3f})'
    return f'{"higher" if c["difference"] > 0 else "lower"} by {abs(c["difference"]):.3f}, one-sided p = {p_observed(c):.2f}'


def stage_report():
    """Both systems' rows (estimate, 95% interval, half width, per seed) and contrasts (difference, interval, one-sided
    p in the observed direction and of 'difference > 0', per seed, wording), with the checks ->
    ROOT/fairwot-readings.json."""
    w = read_json(ROOT / 'w' / 'w-score.json')
    c = read_json(ROOT / 'c' / 'c-score.json')
    out = {'utc': now(), 'runtime': runtime(),
           'note': ('development comparisons: the test clones of both systems were read many times before; intervals: '
                    'paired clone bootstrap (Weinreb 2,000 resamples over 230 clones, CellTag-multi 5,000 over 115), '
                    'clone sampling only, not seed-to-seed variation; the generator\'s rows are three-seed means'),
           'gates': {'W': {k: v for k, v in w['gates'].items()}, 'C': {k: v for k, v in c['gates'].items()}},
           'W': {}, 'C': {}}
    names = w['names']
    lab = {'L-e': 'round 0', names['round 1']: 'round 1 (lambda* = 3)', names['round 2']: 'round 2 (lambda* = 3)',
           'WOT': 'WOT (default), annotation', 'WOT-clf': 'WOT (default), classifier',
           'WOT-ind': 'WOT (inductive), annotation', 'WOT-ind-clf': 'WOT (inductive), classifier'}
    for day in ('day6', 'day4'):
        e = w['score']['endpoints'][day]
        rows = {}
        for n, L in lab.items():
            r = e['rows'][n]['calibrated_ig']
            rows[L] = {'name': n, 'ig': r['estimate'], 'ci95': r['ci95'], 'pm': (r['ci95'][1] - r['ci95'][0]) / 2,
                       'per_seed': e['rows'][n].get('per_seed_ig')}
        con = {}
        for k, v in e['comparisons'].items():
            ci = v['calibrated_ig']
            x, y = k.split(' - ')
            con[f'{lab[x]} - {lab[y]}'] = {'difference': ci['difference'], 'ci95': ci['ci95'],
                                           'p_one_sided_greater': ci['p_one_sided_greater'], 'p_observed': p_observed(ci),
                                           'per_seed': ci['per_seed'], 'wording': wording(ci)}
        out['W'][day] = {'n_clones': e['n_clones'], 'n_sources': e['n_sources'], 'rows': rows, 'contrasts': con,
                         'prior': e['rows']['prior']['calibrated_ig']}
    clab = {'L-e-C': 'round 0', 'D1-C': 'round 1 (lambda = 1)', 'D1-C-r2': 'round 2 (lambda = 1)',
            'WOT-C': 'WOT (default), annotation', 'WOT-C-clf': 'WOT (default), classifier',
            'WOT-C-ind': 'WOT (inductive), annotation', 'WOT-C-ind-clf': 'WOT (inductive), classifier',
            'WOT-C-ind-self': 'WOT (inductive, self kept in the calibration neighbourhoods), annotation'}
    rows = {}
    for n, L in clab.items():
        r = c['rows'][n]['cal']
        rows[L] = {'name': n, 'ig': r['estimate'], 'ci95': r['ci95'], 'pm': (r['ci95'][1] - r['ci95'][0]) / 2,
                   'per_seed': {str(p['seed']): p['cal']['estimate'] for p in c['rows'][n]['per_seed']}}
    con = {}
    for k, v in c['contrasts'].items():
        x, y = k.split(' - ')
        ci = {'difference': v['cal']['estimate'], 'ci95': v['cal']['ci95'], 'p_one_sided_greater': v['cal']['p_one_sided_greater']}
        con[f'{clab[x]} - {clab[y]}'] = {**ci, 'p_observed': p_observed(ci),
                                         'per_seed': {s: p['cal'] for s, p in v.get('per_seed', {}).items()} or None,
                                         'wording': wording(ci)}
    out['C']['day21'] = {'n_clones': c['unit']['n_clones'], 'n_sources': c['unit']['n_sources'], 'rows': rows, 'contrasts': con,
                         'prior': c['calibrated_constant']['ig']}
    out['sources'] = {'w': str(ROOT / 'w' / 'w-score.json'), 'w_sha256': sha(ROOT / 'w' / 'w-score.json'),
                      'c': str(ROOT / 'c' / 'c-score.json'), 'c_sha256': sha(ROOT / 'c' / 'c-score.json')}
    write_json(ROOT / 'fairwot-readings.json', out)
    log(f'readings -> {ROOT / "fairwot-readings.json"}')


def main():
    ap = argparse.ArgumentParser(prog='python -m experiments.fate.wot_asymmetry_check')
    sub = ap.add_subparsers(dest='stage', required=True)
    for s in ('probe', 'w', 'c', 'report'):
        p = sub.add_parser(s)
        p.add_argument('--threads', type=int, default=4)                 # report: unused
    a = ap.parse_args()
    if a.stage == 'report':
        stage_report()
    else:
        {'probe': stage_probe, 'w': stage_w, 'c': stage_c}[a.stage](a.threads)


if __name__ == '__main__':
    main()
