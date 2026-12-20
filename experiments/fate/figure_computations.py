#!/usr/bin/env python3
"""Figure computations of the per-cell fate pipeline on the CPU.

  t6  single-fate share of the 64 samples per source, size-matched to the clones (the figure-numbers computation, copied)
  t7  gene-wise Spearman correlation with the predicted neutrophil (Neu) share (the figure-numbers computation, copied)
  t1  fate-bias scores: every row's Neu score of the 939 test sources and the LARRY-protocol r per frame (the figure CPU
      analyses' computation without its CoSpar-protocol half)
  t2  map data: SPRING coordinates, truth and predicted Neu shares (the figure CPU analyses' stage_t2, called unchanged)
  t3  one bipotent and one unipotent source and their predicted descendants (the figure CPU analyses' stage_t3, copied)

Each stage reads one space: 's2xe' = the pipeline's rows in the shared space (training view, the de-duplicated
classifier) or 's2xa' = the earlier adapted-space inputs that the figure modules used.  With 's2xa' the stage checks its
output against the stored outputs of the figure modules (reproduction checks): the copies must reproduce them exactly.
The 's2xa' inputs and those stored outputs are not in the public release, so 's2xa' runs only where they exist.
One deviation in the shared-space runs of t6: every row draws its size-matched subsamples from its own stream
default_rng([20261009, 6, i]) (i = fixed stream index for the method), so a row's value does not depend on which
other rows exist yet; the figure-numbers computation used one stream through all rows (kept for the reproduction check).
Called by experiments.fate.pipeline (stage fig), which sets D to the pipeline module.
"""
import csv
import json
from pathlib import Path

import numpy as np

from experiments.common.module_copies import fresh_copy

D = None                                                     # the driver module, set by the loader
_M = {}
SEEDS = (0, 1, 2)
K = 64
N_SHOW = 16
EX_SEED = 20261013
# Keep the published streams fixed when changing the set or order of reported methods.
T6_STREAMS = {'OT-CFM': 0, 'PRESCIENT': 1, 'PI-SDE': 2, 'L-e': 3, 'D1-r1': 4, 'D1-r2': 5, 'D1-r1-det': 7}
T6_WOT_STREAM = 8
T6_P = ('OT-CFM', 'PRESCIENT', 'PI-SDE', 'L-e')
FC_T1_ROWS = ('OT-CFM', 'PRESCIENT', 'PI-SDE', 'scDiffEq', 'CoSpar-SPD', 'WOT', 'D1-r2')
S2XE_T1_ROWS = FC_T1_ROWS + ('L-e',)                         # the shared-space figure shows round 0 as well
T3_ROWS = ('D1-r2', 'PRESCIENT', 'PI-SDE', 'OT-CFM', 'scDiffEq')
FIG4E_ROWS = ('D1-r1', 'D1-r1-det')                          # round 1 and the deterministic landscape
LAM_EXPORT_ROWS = ('D1-r2',) + FIG4E_ROWS                    # samples and labels read from the row's lambda chain
BL_DIR = {'OT-CFM': 'otcfm', 'PRESCIENT': 'prescient', 'PI-SDE': 'pisde'}


def sc():
    if 'sc' not in _M:
        _M['sc'] = D.SC()
    return _M['sc']


def FP():
    return sc().FP1()


def FC(space):
    """The figure CPU analyses module (experiments.analyses.figure_cpu_analyses, its own instance per space,
    figcpu_v1_1013_<space>) with its module readers pointed at the space."""
    key = f'fc-{space}'
    if key not in _M:
        fc = fresh_copy('experiments.analyses.figure_cpu_analyses', name=f'figcpu_v1_1013_{space}', register=True,
                        reuse=True)
        fc.WF = (lambda: D.CH('s2xeX')) if space == 's2xe' else sc().ro
        fc.AV1 = sc().AV1
        fc.FP = sc().FP1
        _M[key] = fc
    return _M[key]


def out_dir(space):
    p = D.FATE / 'score' / 'fig' if space == 's2xe' else D.FATE / 'gate' / 'fig-off'
    p.mkdir(parents=True, exist_ok=True)
    return p


def npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def W_of(space):
    return D.CH('s2xeX') if space == 's2xe' else sc().ro()


def lam_chain(name):
    """(chain module, row name in it) of a figure row in the shared space: a row with a lambda* other than 1 (the figures
    use the rows at lambda*) is read from its lambda chain, every other row from the main chain."""
    v = sc().star().get(name)
    return (D.chain(v), name) if v else (D.CH('s2xeX'), name)


def lam_note(out, space):
    """The figure file with the rows that stand for the lambda-1 rows (shared space only)."""
    return {**out, 'lambda_rows': sc().star()} if space == 's2xe' else out


def rows_reader(space):
    """name -> [(seed, arrays)] or None: the pipeline's rows (shared space; a row with lambda* != 1 is its row at
    lambda*, never the lambda-1 row) or the adapted-space rows the figure modules read."""
    if space == 's2xe':
        if 'rows' not in _M:
            rows = sc().available_rows()
            for k, v in sc().star().items():
                rows.pop(k, None)
                if v in rows:
                    rows[k] = rows[v]
            _M['rows'] = rows
        return lambda name: _M['rows'].get(name)
    fp = FP()
    A = fp.A()

    def read(name):
        if name in A.R1_FILES:
            return [(s, A.fate_keys(npz(fp.EVALV3 / 's2xa' / 'fate' / f'{A.R1_FILES[name]}-s{s}-fate.npz'))) for s in SEEDS]
        if name in ('scDiffEq', 'CoSpar-SPD'):
            return FC('s2xa').row_arrays(name)
        if name == 'WOT':
            return [(None, A.WF().fixed_arrays('WOT'))]
        return [(s, A.WF().row_arrays(name, s)) for s in SEEDS]
    return read


def leaves(a, b, path=''):
    """Largest difference between the numeric leaves of two JSON-like values, |a - b| / max(1, |a|, |b|) (absolute for
    values up to 1, relative above: an effective number of targets near 5,000 differs by 5e-12 between two runs of the
    same WOT chain, whose fates agree to 3e-16); inf if the structure differs."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return float('inf'), f'{path}: keys {sorted(set(a) ^ set(b))[:5]}'
        worst = (0.0, '')
        for k in a:
            d = leaves(a[k], b[k], f'{path}/{k}')
            worst = max(worst, d, key=lambda x: x[0])
        return worst
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return float('inf'), f'{path}: lengths {len(a)} != {len(b)}'
        worst = (0.0, '')
        for i, (x, y) in enumerate(zip(a, b)):
            worst = max(worst, leaves(x, y, f'{path}[{i}]'), key=lambda x_: x_[0])
        return worst
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return (0.0, '') if a == b else (float('inf'), f'{path}: {a!r} != {b!r}')
    a, b = float(a), float(b)
    if np.isnan(a) and np.isnan(b):
        return 0.0, ''
    return abs(a - b) / max(1.0, abs(a), abs(b)), path


# ------------------------------------------------------------------------------------------------ t6 (single-fate share)


def entropy_counts(cnt):
    p = cnt / cnt.sum(-1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(-1)


def stage_t6(space):
    """The figure-numbers stage_t6 on the space's rows: share of sources whose 64 samples all reach one fate, and the
    size-matched statistics (20 multivariate-hypergeometric subsamples of each source's 64 labels to its clone's size m,
    capped at 64) minus the clones' own, paired clone bootstrap; WOT as a distribution reference (multinomial draws)."""
    fp = FP()
    Aa = fp.A()
    W = W_of(space)
    Dm = W.D()
    c_f = Aa.cf()
    read = rows_reader(space)
    rows = {}
    for name in T6_STREAMS:
        r = read(name)
        if r is not None and len(r) == len(SEEDS):
            rows[name] = dict(r)
    missing = [n for n in T6_STREAMS if n not in rows]
    if space == 's2xa' and missing:
        raise SystemExit(f'the reproduction check needs every row: {missing}')

    def counts_of(name, s, key):
        f = rows[name][s][key]
        cnt = np.rint(f * K)
        if np.abs(cnt - f * K).max() > 1e-6:
            raise SystemExit(f'{name} s{s}: fractions are not counts / 64')
        return cnt
    c = Dm.weinreb_context('first', 6.0)
    sel, pos, n, Wb = c['sel'], c['pos'], c['n'], c['weights']
    src = sel['src_index']
    ev = npz(c_f.OUT / 'evalset.npz')
    ccounts = ev['desc_t6'][sel['clones']].astype(np.float64)
    m = ccounts.sum(1)
    clone_top = ccounts.max(1) / m
    clone_H = entropy_counts(ccounts)
    clone_single = (ccounts.max(1) == m).astype(np.float64)
    m_src = np.minimum(m[pos], K).astype(np.int64)
    shared = np.random.default_rng([20261009, 6])
    stream = (lambda i: shared) if space == 's2xa' else (lambda i: np.random.default_rng([20261009, 6, i]))
    out = {'utc': D.now(), 'space': space, 'n_sources': int(len(src)), 'n_clones': int(n), 'rows_missing': missing,
           'rng': ('one stream through all rows (the figure-numbers computation)' if space == 's2xa' else
                   'per-row streams default_rng([20261009, 6, i]), i = fixed method index in T6_STREAMS, WOT reference i = 8'),
           'clones': {'top_share': {'median': float(np.median(clone_top)), 'q25_q75': [float(np.quantile(clone_top, 0.25)), float(np.quantile(clone_top, 0.75))]},
                      'entropy': {'median': float(np.median(clone_H)), 'q25_q75': [float(np.quantile(clone_H, 0.25)), float(np.quantile(clone_H, 0.75))], 'mean': float(clone_H.mean())},
                      'single_fate_share': float(clone_single.mean()),
                      'm': {'median': float(np.median(m)), 'q25_q75': [float(np.quantile(m, 0.25)), float(np.quantile(m, 0.75))]}},
           'rows': {}}
    draws = 20

    def sm_stats(cnt, rng):
        top, H, single = np.zeros(len(cnt)), np.zeros(len(cnt)), np.zeros(len(cnt))
        for _ in range(draws):
            dr = np.stack([rng.multivariate_hypergeometric(cnt[i].astype(np.int64), m_src[i]) for i in range(len(cnt))])
            top += dr.max(1) / m_src
            H += entropy_counts(dr.astype(np.float64))
            single += (dr.max(1) == m_src)
        return top / draws, H / draws, single / draws
    for name, i in T6_STREAMS.items():
        if name not in rows:
            continue
        rng = stream(i)
        per = {}
        for s in SEEDS:
            cnt = counts_of(name, s, 'test_t6')[src]
            top64, H64, single64 = cnt.max(1) / K, entropy_counts(cnt), (cnt.max(1) == K).astype(np.float64)
            top_sm, H_sm, single_sm = sm_stats(cnt, rng)
            per[s] = {'top64': top64, 'H64': H64, 'single64': single64, 'top_sm': top_sm, 'H_sm': H_sm, 'single_sm': single_sm}
        avg = {k: np.mean([per[s][k] for s in SEEDS], 0) for k in per[0]}
        row = {'sources_64': {'top_share': {'median': float(np.median(avg['top64'])), 'q25_q75': [float(np.quantile(avg['top64'], 0.25)), float(np.quantile(avg['top64'], 0.75))]},
                              'entropy': {'median': float(np.median(avg['H64'])), 'q25_q75': [float(np.quantile(avg['H64'], 0.25)), float(np.quantile(avg['H64'], 0.75))], 'mean': float(avg['H64'].mean())},
                              'single_fate_share': float(avg['single64'].mean()),
                              'per_seed_single_fate_share': [float(per[s]['single64'].mean()) for s in SEEDS]},
               'size_matched': {'top_share_median': float(np.median(avg['top_sm'])), 'entropy_mean': float(avg['H_sm'].mean()),
                                'single_fate_share': float(avg['single_sm'].mean())}}
        for stat, ck, kk in (('D_single', clone_single, 'single_sm'), ('D_entropy', clone_H, 'H_sm'), ('D_top', clone_top, 'top_sm')):
            diff = c_f.per_clone(avg[kk], pos, n) - ck
            t = c_f.paired_clone_test(diff, Wb)
            t['per_seed'] = [float((c_f.per_clone(per[s][kk], pos, n) - ck).mean()) for s in SEEDS]
            t['reading'] = fp.seed_rule({'ci95': t['ci95'], 'per_seed': t['per_seed']})
            t['p_one_sided_greater'] = sc().one_sided(t)
            row[stat] = t
        if name in T6_P:
            row['reading_R6'] = {'most_sources_single_fate_64': bool(row['sources_64']['single_fate_share'] > 0.5),
                                 'more_single_fate_than_clones': row['D_single']['reading'] == 'above (established)',
                                 'supported': bool(row['sources_64']['single_fate_share'] > 0.5
                                                   and row['D_single']['reading'] == 'above (established)')}
        out['rows'][name] = row
        D.log(f't6 {space} {name}: single64 {row["sources_64"]["single_fate_share"]:.3f}; size-matched single '
              f'{row["size_matched"]["single_fate_share"]:.3f} vs clones {clone_single.mean():.3f}; D_single '
              f'{row["D_single"]["estimate"]:+.3f} {row["D_single"]["reading"]}')
    wr = read('WOT')
    if wr is not None:
        rng = stream(T6_WOT_STREAM)
        wot = wr[0][1]['test_t6'][src]
        wtop, wH = wot.max(1), -np.where(wot > 0, wot * np.log(np.maximum(wot, 1e-300)), 0).sum(1)
        sm_single = np.zeros(len(src))
        sm_H = np.zeros(len(src))
        for _ in range(draws):
            dr = np.stack([rng.multinomial(m_src[i], wot[i] / wot[i].sum()) for i in range(len(src))])
            sm_single += (dr.max(1) == m_src)
            sm_H += entropy_counts(dr.astype(np.float64))
        out['rows']['WOT (distribution, reference)'] = {
            'distribution': {'top_share_median': float(np.median(wtop)), 'entropy_mean': float(wH.mean())},
            'size_matched_multinomial': {'single_fate_share': float((sm_single / draws).mean()), 'entropy_mean': float((sm_H / draws).mean())},
            'D_single': c_f.paired_clone_test(c_f.per_clone(sm_single / draws, pos, n) - clone_single, Wb),
            'D_entropy': c_f.paired_clone_test(c_f.per_clone(sm_H / draws, pos, n) - clone_H, Wb)}
    if space == 's2xa':
        ref = D.read_json(fp.OUT / 't6.json')
        mine = {'clones': out['clones'], 'rows': {k: {kk: {x: y for x, y in vv.items() if x != 'p_one_sided_greater'}
                                                         if isinstance(vv, dict) else vv for kk, vv in v.items()}
                                                  for k, v in out['rows'].items()}}
        d, where = leaves(mine, {'clones': ref['clones'], 'rows': ref['rows']})
        out['GT_t6_off'] = {'reference': str(fp.OUT / 't6.json'), 'max_abs_diff': d, 'where': where, 'pass': bool(d <= 1e-12)}
        D.log(f't6 reproduction check: {out["GT_t6_off"]}')
    D.write_json(out_dir(space) / 't6.json', lam_note(out, space))
    if space == 's2xa' and not out['GT_t6_off']['pass']:
        raise SystemExit('the t6 reproduction check failed')


# ------------------------------------------------------------------------------------------------ t7 (gene correlations)


def stage_t7(space, n_boot=200):
    """The figure-numbers stage_t7 on the space's rows: Spearman of every gene detected in >= 5 % of the 939 test sources
    with the predicted Neu score (round 2, round 0: mean over seeds; WOT), top 50 by |rho|, the ranks of the pre-specified
    marker genes, and the ranking agreement with the clonal truth (clone bootstrap, 200 draws)."""
    from scipy.stats import spearmanr
    fp = FP()
    Aa = fp.A()
    W = W_of(space)
    Dm = W.D()
    c_f = Aa.cf()
    read = rows_reader(space)
    ev = npz(c_f.OUT / 'evalset.npz')
    src_rows = ev['source_rows']
    _, xn, genes = W.weinreb_expression()
    genes = np.array(genes)
    X = xn[src_rows].toarray().astype(np.float64)
    det = (X > 0).mean(0) >= 0.05
    Xg, gnames = X[:, det], genes[det]
    scores, per_seed = {}, {}
    for name in ('D1-r2', 'L-e'):
        r = read(name)
        if r is None:
            raise SystemExit(f'{name} has no labels yet')
        S = [Aa.neumo_scores(a['test_t6']) for _, a in r]
        per_seed[name] = S
        scores[name] = np.mean(S, 0)
    wot = read('WOT')[0][1]
    scores['WOT'] = Aa.neumo_scores(wot['test_t6'])
    per_seed['WOT'] = [scores['WOT']]
    if any(len(v) != len(src_rows) for v in scores.values()):
        raise SystemExit('predictions are not on the 939 test sources')
    truth = ev['clone_neu_fraction'][ev['source_clone']]
    fin = np.isfinite(truth)
    c = Dm.weinreb_context('first', 6.0)
    sidx = c['sel']['src_index']
    tr = truth[sidx]
    f40 = np.isfinite(tr)
    label = (tr[f40] > 0.5).astype(int)
    gate = {}
    if space == 's2xa':                                      # the stored AUROC of the earlier space (r40.json)
        r40 = D.read_json(fp.WOTFREE / 's2xa' / 'out' / 'r40.json')['neu_mo']['rows']
        for name in ('D1-r2', 'L-e', 'WOT'):
            au = float(np.mean([c_f.auroc(label, s[sidx][f40]) for s in per_seed[name]]))
            gate[name] = {'ours': au, 'reference': r40[name]['auroc'], 'abs_diff': abs(au - r40[name]['auroc'])}
    else:                                                    # the pipeline's scorer: per-seed AUROC of score.json
        rows_sc = D.read_json(D.FATE / 'score' / 'score.json')['endpoints']['day6']['rows']
        for name in ('D1-r2', 'L-e', 'WOT'):
            ref = list(rows_sc[sc().star().get(name, name)]['neu_mo']['per_seed_auroc'].values())   # the row at lambda*
            ours = [float(c_f.auroc(label, s[sidx][f40])) for s in per_seed[name]]
            gate[name] = {'ours': ours, 'reference': ref, 'abs_diff': float(np.max(np.abs(np.array(ours) - np.array(ref))))}
    gpass = bool(all(v['abs_diff'] <= 1e-12 for v in gate.values()))
    R_all = fp.rank_cols(Xg)
    R_tr = fp.rank_cols(Xg[fin])
    rho = {name: fp.spearman_genes(R_all, s) for name, s in scores.items()}
    rho_tr = {name: fp.spearman_genes(R_tr, s[fin]) for name, s in scores.items()}
    rho_tr['clonal truth'] = fp.spearman_genes(R_tr, truth[fin])
    gidx = {g: i for i, g in enumerate(gnames)}
    L5, LTEXT = fp.L5, fp.LTEXT
    out = {'utc': D.now(), 'space': space, 'n_cells': int(len(src_rows)), 'n_truth_cells': int(fin.sum()),
           'n_genes_tested': int(det.sum()), 'GT_expr': {'auroc': gate, 'pass': gpass},
           'bound_genes_tested': {g: g in gidx for g in L5 + LTEXT}, 'rows': {}}

    def top50(r):
        ok = np.isfinite(r)
        order = np.argsort(-np.abs(np.where(ok, r, 0)), kind='stable')[:50]
        return [(str(gnames[i]), float(r[i])) for i in order]

    truth_top = {g for g, _ in top50(rho_tr['clonal truth'])}
    for name in ('D1-r2', 'L-e', 'WOT', 'clonal truth'):
        r_main = rho_tr[name] if name == 'clonal truth' else rho[name]
        t50 = top50(r_main)
        names50 = [g for g, _ in t50]
        rank = np.empty(len(r_main), dtype=np.int64)
        rank[np.argsort(-np.abs(np.nan_to_num(r_main)), kind='stable')] = np.arange(1, len(r_main) + 1)
        row = {'cells': 'truth subset' if name == 'clonal truth' else 'all 939 test sources', 'top50': t50,
               'overlap_L5': [g for g in L5 if g in names50], 'overlap_Ltext': [g for g in LTEXT if g in names50],
               'bound_genes': {g: {'rank_by_abs_rho': int(rank[gidx[g]]), 'rho': float(r_main[gidx[g]])} for g in L5 + LTEXT if g in gidx}}
        if name != 'clonal truth':
            ok = np.isfinite(rho_tr[name]) & np.isfinite(rho_tr['clonal truth'])
            row['ranking_corr_with_truth'] = float(spearmanr(rho_tr[name][ok], rho_tr['clonal truth'][ok]).statistic)
            row['ranking_corr_with_truth_all_cells_rho'] = float(spearmanr(rho[name][ok], rho_tr['clonal truth'][ok]).statistic)
            row['top50_overlap_with_truth_top50'] = int(len(set(names50) & truth_top))
            row['top50_truth_subset_overlap_with_truth_top50'] = int(len({g for g, _ in top50(rho_tr[name])} & truth_top))
            row['reading_R7'] = {'overlaps_L5': bool(row['overlap_L5'])}
        out['rows'][name] = row
        D.log(f't7 {space} {name}: L5 in top 50 {row["overlap_L5"]}; L-text {row["overlap_Ltext"]}; '
              f'rank corr {row.get("ranking_corr_with_truth")}')
    clones = ev['source_clone'][fin]
    uc, inv = np.unique(clones, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(uc))]
    brng = np.random.default_rng([20261009, 7])
    Xt, sc_t, tt = Xg[fin], {k: v[fin] for k, v in scores.items()}, truth[fin]
    boot = {name: [] for name in scores}
    for b in range(n_boot):
        pick = brng.integers(0, len(uc), len(uc))
        idx = np.concatenate([members[k] for k in pick])
        Rb = fp.rank_cols(Xt[idx])
        rt = fp.spearman_genes(Rb, tt[idx])
        for name in scores:
            rr = fp.spearman_genes(Rb, sc_t[name][idx])
            ok = np.isfinite(rr) & np.isfinite(rt) & (np.abs(rr) > 0) & (np.abs(rt) > 0)
            boot[name].append(float(spearmanr(rr[ok], rt[ok]).statistic))
    for name in scores:
        out['rows'][name]['ranking_corr_with_truth_ci95'] = fp.ci(np.array(boot[name]))
    out['n_boot'] = n_boot
    if space == 's2xa':
        ref = D.read_json(fp.OUT / 't7.json')
        d, where = leaves(json.loads(json.dumps(D.clean(out['rows']))), ref['rows'])
        out['GT_t7_off'] = {'reference': str(fp.OUT / 't7.json'), 'max_abs_diff': d, 'where': where, 'pass': bool(d <= 1e-12)}
        D.log(f't7 reproduction check: {out["GT_t7_off"]}')
    D.write_json(out_dir(space) / 't7.json', lam_note(out, space))
    if not gpass or (space == 's2xa' and not out['GT_t7_off']['pass']):
        raise SystemExit('a t7 check failed')


# ------------------------------------------------------------------------------------------------ t1 / t2 (fate-bias scores)


def stage_t1(space):
    """The figure CPU analyses' stage_t1, LARRY-protocol half: every row's Neu score (K p_Neu + 1) / (K (p_Neu + p_Mo) +
    2) of the 939 test sources and Pearson r with the clones' Neu share in three frames (all Neu/Mo sources,
    Cd34-detected, smoothed Cd34 region; clone bootstrap); checks: the SPRING h5ad order equals the metadata, and the r on
    the 168 day-6 analysis sources equals the scorer's (score.json in the shared space, the stored references in the
    earlier space)."""
    fc = FC(space)
    c_f, A = fc.cf(), fc.AV1()
    W = W_of(space)
    Dm = W.D()
    read = rows_reader(space)
    names = S2XE_T1_ROWS if space == 's2xe' else FC_T1_ROWS
    rows = {n: read(n) for n in names}
    missing = [n for n, r in rows.items() if r is None]
    if missing:
        raise SystemExit(f't1 rows missing: {missing}')
    ev = fc.evalset()
    src, sclone = ev['source_rows'], ev['source_clone']
    truth = ev['clone_neu_fraction'][sclone]
    fin = np.isfinite(truth)
    meta = W.metadata()
    t = meta['time'].astype(float).to_numpy()
    sp, gate_order = fc.spring_and_order()
    cd = fc.cd34_arrays()
    sm, high, sinfo = fc.cd34_smooth(sp, cd, t)
    subsets = {'cd34': np.where(fin & cd['detected'][src])[0], 'all': np.where(fin)[0],
               'cd34_smooth': np.where(fin & high[src])[0]}
    scores = {name: {s: A.neumo_scores(a['test_t6']) for s, a in rows[name]} for name in names}
    out = {'utc': D.now(), 'space': space, 'GT_order': gate_order,
           'cd34': {'gene_index': cd['gene_index'], 'smooth': sinfo, 'n_sources_detected': int(cd['detected'][src].sum()),
                    'n_sources_smooth_high': int(high[src].sum())},
           'larry': {}, 'gates': {}}
    for key, idx in subsets.items():
        y = truth[idx]
        Wb, n_cl = fc.clone_weights(sclone[idx])
        block = fc.r_block(scores, idx, y, Wb)
        rr = {}
        for name, (per, boot) in block.items():
            rr[name] = {'r': float(np.mean(list(per.values()))), 'r_ci95': fc.ci(boot),
                        'per_seed': {str(s): v for s, v in per.items()}}
        out['larry'][key] = {'n_cells': int(len(idx)), 'n_clones': n_cl, 'n_neu_biased': int((y > 0.5).sum()),
                             'n_mo_biased': int((y < 0.5).sum()), 'small_n': bool(len(idx) < 50), 'rows': rr,
                             'contrasts': fc.contrasts(block, names, fc.COMPARATORS)}
        D.log(f't1 {space} larry {key}: n {len(idx)} ({n_cl} clones); ' + '; '.join(f'{k} {v["r"]:+.3f}' for k, v in rr.items()))
    c = Dm.weinreb_context('first', 6.0)
    sel = c['sel']
    tr = ev['clone_neu_fraction'][sclone[sel['src_index']]]
    f168 = np.isfinite(tr)
    bw = c['weights'][:, c['pos'][f168]]
    if space == 's2xe':
        rs = D.read_json(D.FATE / 'score' / 'score.json')['endpoints']['day6']['rows']
        ref = {name: rs[sc().star().get(name, name)]['neu_mo'] for name in names}            # the row at lambda*
    else:
        au = D.read_json(fc.ASSIGN / 'out' / 'auroc.json')['rows']
        scd = D.read_json(fc.SCD / 'out' / 'score.json')['endpoints']['day6']['rows']
        cs = D.read_json(fc.COSPAR / 'out' / 'score.json')['endpoints']['day6']['rows']
        ref = {'OT-CFM': au['OT-CFM'], 'PRESCIENT': au['PRESCIENT'], 'PI-SDE': au['PI-SDE'], 'WOT': au['WOT'],
               'D1-r2': au['D1-r2'], 'scDiffEq': scd['scDiffEq']['neu_mo'], 'CoSpar-SPD': cs['CoSpar-SPD']['neu_mo']}
    g168 = {}
    for name in names:
        S = [x[sel['src_index']][f168] for x in scores[name].values()]
        r = float(np.mean([c_f.weighted_pearson(x, tr[f168], np.ones(len(x)))[0] for x in S]))
        lo, hi = fc.ci(np.mean([c_f.weighted_pearson(x, tr[f168], bw) for x in S], 0))
        g168[name] = max(abs(r - ref[name]['r']), abs(lo - ref[name]['r_ci95'][0]), abs(hi - ref[name]['r_ci95'][1]))
    out['gates']['GT_r168'] = {'n': int(f168.sum()), 'max_abs_diff': g168, 'pass': bool(all(v <= 1e-12 for v in g168.values()))}
    D.log(f'r check on the 168 sources, {space}: {out["gates"]["GT_r168"]}')
    if space == 's2xa':
        ref1 = D.read_json(fc.ROOT / 'out' / 't1.json')
        d, where = leaves(json.loads(json.dumps(D.clean(out['larry']))), ref1['larry'])
        z_ref = npz(fc.ROOT / 'out' / 't1-cells.npz')
        dz = max(float(np.abs(scores[n][s] - z_ref[f'score|{n}|{s}']).max()) for n in names for s in scores[n])
        out['gates']['GT_t1_off'] = {'larry_max_abs_diff': d, 'where': where, 'scores_max_abs_diff': dz,
                                     'pass': bool(d <= 1e-12 and dz <= 1e-12)}
        D.log(f't1 reproduction check: {out["gates"]["GT_t1_off"]}')
    D.write_json(out_dir(space) / 't1.json', lam_note(out, space))
    np.savez_compressed(out_dir(space) / 't1-cells.npz', src=src, clone=sclone, truth=truth, cd34_norm=cd['norm'][src],
                        cd34_log=cd['log'][src], cd34_smooth=sm[src], cd34_high=high[src],
                        **{f'score|{n}|{s}': x for n, d_ in scores.items() for s, x in d_.items()})
    if not all(g['pass'] for g in out['gates'].values()) or not gate_order['pass']:
        raise SystemExit('a t1 check failed')


def stage_t2(space):
    """The figure CPU analyses' stage_t2 unchanged (its module globals pointed at this space's t1 outputs and rows; its
    input-binding check replaced by a record that names no plan, plan_sha256 None)."""
    fc = FC(space)
    fc.OUT = out_dir(space)
    fc.T1_ROWS = S2XE_T1_ROWS if space == 's2xe' else FC_T1_ROWS
    fc.bound = lambda: {'plan_sha256': None}
    fc.verify = lambda prefixes=None: {}
    fc.stage_t2()
    if space == 's2xa':
        ref = fc.ROOT / 'out' / 'fig3a-cells.csv'
        same = D.sha(ref) == D.sha(out_dir(space) / 'fig3a-cells.csv')
        rec = D.read_json(out_dir(space) / 't2.json')
        rec['GT_t2_off'] = {'reference': str(ref), 'csv_identical': bool(same), 'pass': bool(same)}
        D.write_json(out_dir(space) / 't2.json', lam_note(rec, space))
        D.log(f't2 reproduction check: {rec["GT_t2_off"]}')
        if not same:
            raise SystemExit('the t2 reproduction check failed')


# ------------------------------------------------------------------------------------------------ t3 (example sources)


def t3_inputs(space):
    """Readers of the figure CPU analyses' stage_t3 for the space: samples (rows, day-4 and day-6 samples of seed 0), the
    saved labels each row's classification produced (for the label check), the WOT context cells (for the WOT check),
    the classifier and the reference cells shown as nearest atlas cells."""
    W = W_of(space)
    if space == 's2xa':
        fc = FC('s2xa')
        return {'W': W, 'classifier': W.Classifier, 'atlas_drop': None, 'sample_arrays': fc.sample_arrays,
                'saved': lambda name: (('fractions', npz(fc.EV3_FATE / f'{fc.EV3[name][0]}-s0-fate.npz')['test_t6'])
                                       if name in fc.EV3 else
                                       ('labels', npz(fc.WF_S2XA / 'labels' / 'D1-r2-s0.npz')['test_t6']) if name == 'D1-r2'
                                       else ('labels', npz(fc.SCD / 'out' / 'labels' / 'best-s0.npz')['test_t6'])),
                'cells': fc.COSPAR / 'inputs' / 'cells-diag-test.npz'}
    ev3 = D.EV()

    def sample_arrays(name, s=0):
        if name in BL_DIR:
            z = npz(ev3.run_dir('e', BL_DIR[name], 'weinreb', s) / 'fate64' / 'fate64.npz')
            r, a4, a6 = z['test_rows'], z['test_t4'], z['test_t6']
        elif name in LAM_EXPORT_ROWS:
            z = npz(lam_chain(name)[0].EXPORTS / f'{name}-s{s}' / 'fate64.npz')
            r, a4, a6 = z['test_rows'], z['test_t4'], z['test_t6']
        elif name == 'scDiffEq':
            z = npz(D.SD / 'runs' / f'seed{s}' / 'samples-best.npz')
            r, a4, a6 = z['fate_test_rows'], z['fate_test_t4'], z['fate_test_t6']
        else:
            raise SystemExit(name)
        n = len(r)
        return r, a4.reshape(n, K, -1), a6.reshape(n, K, -1)

    def saved(name):
        if name in BL_DIR:
            return 'fractions', npz(D.BL / 'fate' / f'{BL_DIR[name]}-s0-fate.npz')['test_t6']
        if name in LAM_EXPORT_ROWS:
            return 'labels', npz(lam_chain(name)[0].LABELS / f'{name}-s0.npz')['test_t6']
        return 'fractions', npz(D.SD / 'fate' / 'best-s0-fate.npz')['test_t6']
    return {'W': W, 'classifier': D.dedup_classifier(W), 'atlas_drop': D.pool_masks()['partner'],
            'sample_arrays': sample_arrays, 'saved': saved, 'cells': D.CS / 'inputs' / 'cells-diag-test.npz'}


def stage_t3(space, threads, extra=None):
    """The figure CPU analyses' stage_t3 on the space: the pre-specified example rules (bipotent and unipotent day-2
    sources among the 250 day-6 analysis sources, clone counts only), relatives and 64 predicted descendants per row
    placed on SPRING at the nearest reference cell (the classifier's reference set), WOT descendants drawn from the
    source's transport rows; checks: the classifier reproduces each row's saved seed-0 labels, and the WOT chain on the
    saved context cells reproduces the WOT row.  extra (the rule, its ranking and the rank-1 files stay as they are):
    'ranks23' also writes the rank-2 and rank-3 sources of both rules (fig3c-points-rank23.csv,
    fig3c-examples-rank23.json); 'all' also writes every one of the 250 day-6 analysis sources (fig3c-points-all.csv.gz,
    fig3c-sources-all.json; the example field is the source's position).  'fig4e' runs the same code on FIG4E_ROWS only
    (round 1 and the deterministic landscape on the same round-1 tables, rows at lambda*, seed 0), without WOT, and
    writes only fig4e files: the rank 1-3 sources of both rules (fig4e-points.csv), all 250 day-6 analysis sources
    (fig4e-points-all.csv.gz), their summaries (fig4e-sources.json) and the run record (t3-fig4e.json); the fig3c files
    are not touched."""
    fc = FC(space)
    inp = t3_inputs(space)
    W = inp['W']
    c_f = fc.cf()
    ev = fc.evalset()
    src, sclone = ev['source_rows'], ev['source_clone']
    meta = W.metadata()
    t = meta['time'].astype(float).to_numpy()
    sp, _ = fc.spring_and_order()
    fine = ev['fine_label']
    coarse_of = c_f.FINE_TO_COARSE
    c = W.D().weinreb_context('first', 6.0)
    ex = fc.choose_examples(ev, c['sel']['src_index'], src, sclone)
    chosen = {'bipotent': ex['bipotent'][0], 'unipotent': ex['unipotent'][0]}
    D.log(f't3 {space} chosen: {chosen}')
    clf = inp['classifier'](threads)
    rows, with_wot = (FIG4E_ROWS, False) if extra == 'fig4e' else (T3_ROWS, True)
    gl, labels6, samples = {}, {}, {}
    for name in rows:
        r, a4, a6 = inp['sample_arrays'](name, 0)
        if not np.array_equal(r, src):
            raise SystemExit(f'{name}: sample rows differ from the evalset sources')
        lab6 = clf.labels(a6.reshape(-1, a6.shape[-1])).reshape(len(r), K)
        kind, saved = inp['saved'](name)
        if kind == 'fractions':
            mine = W.P2.counts6(lab6, K) / K
            gl[name] = {'compared': 'class fractions', 'max_abs_diff': float(np.abs(mine - saved).max())}
        else:
            gl[name] = {'compared': 'labels', 'mismatches': int((saved != lab6).sum())}
        labels6[name] = lab6
        samples[name] = (a4, a6)
        D.log(f'label check {space} {name}: {gl[name]}')
    gl_pass = all(v.get('max_abs_diff', 0) <= 1e-12 and v.get('mismatches', 0) == 0 for v in gl.values())
    if not with_wot:
        X = W.rep_array().astype(np.float64)
    else:                                                     # the Fig. 3c path, in its original order
        mods = W.M()
        diag = mods['diag']
        params = diag.PARAMETERS['wot']
        ctx = diag.Context()
        g = ctx.growth()
        X = W.rep_array().astype(np.float64)
        cells = npz(inp['cells'])
        with W.limit_threads(threads):
            chain = W.P2.wot_chain(X, cells['src'], cells['d4'], cells['d6'], g, params)
        f4, f6 = W.P2.fates(chain, ctx.coarse, cells['d4'], cells['d6'])
        base = W.fixed_arrays('WOT')
        spos = cells['source_pos']
        gw = {'test_t4': float(np.abs(f4[spos] - base['test_t4']).max()),
              'test_t6': float(np.abs(f6[spos] - base['test_t6']).max())}
        gw_pass = all(v <= 1e-12 for v in gw.values())
        D.log(f'WOT check {space}: {gw}')
        if not np.array_equal(cells['src'][spos], src):
            raise SystemExit('WOT context sources differ from the evalset sources')
    from sklearn.neighbors import NearestNeighbors
    zs = ((X.astype(np.float32) - clf.mu) / clf.sd).astype(np.float32)
    atlas = ev['atlas_main']
    if inp['atlas_drop'] is not None:
        atlas = atlas[~inp['atlas_drop'][atlas]]
    nn = {}
    for day in (4.0, 6.0):
        rows_d = atlas[np.isclose(t[atlas], day)]
        nn[day] = (rows_d, NearestNeighbors(n_neighbors=1).fit(zs[rows_d]))
    def one(kind, d):
        """Points and summary of one source in the order the figure CPU analyses write them."""
        points = []
        i, r0, cl = d['source_pos'], d['row'], d['clone']
        rel = np.where(ev['clone_of'] == cl)[0]
        ex_rec = {'source': d, 'source_spring': sp[r0].tolist(), 'relatives': {}, 'rows': {}}
        clone_comp = {}
        for day in (2.0, 4.0, 6.0):
            rr = rel[np.isclose(t[rel], day)]
            if day == 2.0:
                rr = rr[rr != r0]
            ex_rec['relatives'][f'day{int(day)}'] = {'n': int(len(rr)), 'fine': [c_f.CELLTYPES[x] for x in fine[rr]]}
            if day > 2.0:
                clone_comp[f'day{int(day)}'] = np.bincount(coarse_of[fine[rr]], minlength=6).tolist()
            for x in rr:
                points.append({'example': kind, 'layer': 'relative', 'method': 'clone', 'day': int(day), 'row': int(x),
                               'x': sp[x, 0], 'y': sp[x, 1], 'fine': c_f.CELLTYPES[fine[x]],
                               'coarse': c_f.CLASSES[coarse_of[fine[x]]], 'drawn': 1, 'sample': -1})
        points.append({'example': kind, 'layer': 'source', 'method': 'clone', 'day': 2, 'row': int(r0), 'x': sp[r0, 0],
                       'y': sp[r0, 1], 'fine': c_f.CELLTYPES[fine[r0]], 'coarse': c_f.CLASSES[coarse_of[fine[r0]]],
                       'drawn': 1, 'sample': -1})
        ex_rec['clone_composition_coarse'] = clone_comp
        for name in rows:
            a4, a6 = samples[name]
            rr = {}
            for day, arr in ((4.0, a4), (6.0, a6)):
                lab = clf.labels(arr[i])
                rows_d, model = nn[day]
                dist, idx = model.kneighbors(((arr[i] - clf.mu) / clf.sd).astype(np.float32))
                near = rows_d[idx[:, 0]]
                rr[f'day{int(day)}'] = {'composition_coarse_64': np.bincount(coarse_of[lab], minlength=6).tolist(),
                                        'n_distinct_samples': int(len(np.unique(arr[i], axis=0)))}
                for j in range(K):
                    points.append({'example': kind, 'layer': 'predicted', 'method': name, 'day': int(day),
                                   'row': int(near[j]), 'x': sp[near[j], 0], 'y': sp[near[j], 1],
                                   'fine': c_f.CELLTYPES[lab[j]], 'coarse': c_f.CLASSES[coarse_of[lab[j]]],
                                   'drawn': int(j < N_SHOW and day == 6.0), 'sample': j, 'nn_distance': float(dist[j, 0])})
                if day == 6.0 and not np.array_equal(lab, labels6[name][i]):
                    raise SystemExit(f'{name}: labels of the example differ from the gated labels')
            ex_rec['rows'][name] = rr
        if not with_wot:
            return points, ex_rec
        pos = int(np.where(cells['src'] == r0)[0][0])
        rng = np.random.default_rng([EX_SEED, r0])
        rr = {}
        for day, cond, tgt in ((4.0, chain['cond_24'], cells['d4']), (6.0, chain['cond_26'], cells['d6'])):
            p = cond[pos] / cond[pos].sum()
            comp = np.zeros(6)
            np.add.at(comp, coarse_of[fine[tgt]], p)
            pick = rng.choice(len(tgt), size=K, replace=True, p=p)
            rr[f'day{int(day)}'] = {'composition_coarse_distribution': comp.tolist(),
                                    'effective_targets': float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))}
            for j, k_ in enumerate(pick):
                x = tgt[k_]
                points.append({'example': kind, 'layer': 'predicted', 'method': 'WOT', 'day': int(day), 'row': int(x),
                               'x': sp[x, 0], 'y': sp[x, 1], 'fine': c_f.CELLTYPES[fine[x]],
                               'coarse': c_f.CLASSES[coarse_of[fine[x]]], 'drawn': int(j < N_SHOW and day == 6.0),
                               'sample': j, 'nn_distance': 0.0})
        ex_rec['rows']['WOT'] = rr
        return points, ex_rec

    keys = ['example', 'layer', 'method', 'day', 'sample', 'row', 'x', 'y', 'fine', 'coarse', 'drawn', 'nn_distance']

    def write_points(path, points):
        import gzip
        with (gzip.open(path, 'wt', newline='') if str(path).endswith('.gz') else open(path, 'w', newline='')) as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for p in points:
                row = {k: p.get(k, '') for k in keys}
                row['x'], row['y'] = f'{p["x"]:.3f}', f'{p["y"]:.3f}'
                if 'nn_distance' in p:
                    row['nn_distance'] = f'{p["nn_distance"]:.4f}'
                w.writerow(row)

    if extra == 'fig4e':
        od = out_dir(space)
        top = {f'{kind}-rank{r + 1}': ex[kind][r] for kind in ('bipotent', 'unipotent') for r in range(3)
               if len(ex[kind]) > r}
        every = {f'source-{int(i)}': {'source_pos': int(i), 'row': int(src[i]), 'clone': int(sclone[i])}
                 for i in c['sel']['src_index']}
        files = {}
        for what, sel, name_ in (('top', top, 'fig4e-points.csv'), ('all', every, 'fig4e-points-all.csv.gz')):
            pts_x, ex_x = [], {}
            for kind, d in sel.items():
                pts, ex_x[kind] = one(kind, d)
                pts_x += pts
            write_points(od / name_, pts_x)
            files[what] = {'points': str(od / name_), 'points_sha256': D.sha(od / name_), 'n_sources': len(sel),
                           'n_points': len(pts_x), 'sources': sel, 'examples': ex_x}
            D.log(f't3 {space} fig4e {what}: {len(sel)} sources, {len(pts_x)} points -> {od / name_}')
        D.write_json(od / 'fig4e-sources.json', lam_note({
            'utc': D.now(), 'space': space, 'what': 'fig4e', 'rows': list(rows), 'seed': 0, 'rules': ex,
            'classes': list(c_f.CLASSES), 'files': files,
            'note': ('same code, classifier, reference cells and drawn rule as the Fig. 3c files (t3); rows at lambda*, '
                     'seed 0; no WOT layer; the example field is <rule>-rank<k> or source-<source position>')}, space))
        D.write_json(od / 't3-fig4e.json', lam_note({
            'utc': D.now(), 'space': space, 'what': 'fig4e', 'rows': list(rows), 'runtime_head': D.git_head(D.WORK),
            'points': {k: {'path': v['points'], 'sha256': v['points_sha256'], 'n_sources': v['n_sources'],
                           'n_points': v['n_points']} for k, v in files.items()},
            'reference_cells': ('atlas_main' if inp['atlas_drop'] is None else
                                'atlas_main without the partners (amendment 1 classifier reference set)'),
            'gates': {'GT_labels': {'rows': gl, 'pass': bool(gl_pass)}}}, space))
        if not gl_pass:
            raise SystemExit('the fig4e label check failed')
        return

    points, examples = [], {}
    for kind, d in chosen.items():
        pts, examples[kind] = one(kind, d)
        points += pts
    od = out_dir(space)
    path = od / 'fig3c-points.csv'
    write_points(path, points)
    if extra == 'ranks23':
        more = {f'{kind}-rank{r + 1}': ex[kind][r] for kind in ('bipotent', 'unipotent') for r in (1, 2) if len(ex[kind]) > r}
    elif extra == 'all':
        more = {f'source-{int(i)}': {'source_pos': int(i), 'row': int(src[i]), 'clone': int(sclone[i])}
                for i in c['sel']['src_index']}
    else:
        more = {}
    if more:
        pts_x, ex_x = [], {}
        for kind, d in more.items():
            pts, ex_x[kind] = one(kind, d)
            pts_x += pts
        px = od / ('fig3c-points-rank23.csv' if extra == 'ranks23' else 'fig3c-points-all.csv.gz')
        write_points(px, pts_x)
        jx = od / ('fig3c-examples-rank23.json' if extra == 'ranks23' else 'fig3c-sources-all.json')
        D.write_json(jx, {'utc': D.now(), 'space': space, 'what': extra, 'rules': ex, 'sources': more, 'examples': ex_x,
                          'classes': list(c_f.CLASSES), 'points': str(px), 'points_sha256': D.sha(px),
                          'note': ('same code, classifier, samples (seed 0) and WOT draws (default_rng([EX_SEED, row])) as '
                                   'the rank-1 files; the rule and its ranking are unchanged'),
                          **({'lambda_rows': sc().star()} if space == 's2xe' else {})})
        D.log(f't3 {space} {extra}: {len(more)} sources, {len(pts_x)} points -> {px}')
    d6 = np.where(np.isclose(t, 6.0))[0]
    np.savez_compressed(od / 'fig3c-background.npz', day6_rows=d6.astype(np.int32), day6_spring=sp[d6].astype(np.float32))
    out = {'utc': D.now(), 'space': space, 'rules': ex, 'chosen': chosen, 'examples': examples,
           'classes': list(c_f.CLASSES), 'points_csv': str(path), 'points_sha256': D.sha(path),
           'reference_cells': ('atlas_main' if inp['atlas_drop'] is None else
                               'atlas_main without the partners (amendment 1 classifier reference set)'),
           'gates': {'GT_labels': {'rows': gl, 'pass': bool(gl_pass)}, 'GT_wot': {'max_abs_diff': gw, 'pass': bool(gw_pass)}}}
    if space == 's2xa':
        same = D.sha(fc.ROOT / 'out' / 'fig3c-points.csv') == D.sha(path)
        ref = D.read_json(fc.ROOT / 'out' / 'fig3c-examples.json')
        d_, where = leaves(json.loads(json.dumps(D.clean({k: out[k] for k in ('rules', 'chosen', 'examples', 'classes')}))), ref)
        out['gates']['GT_t3_off'] = {'points_csv_identical': bool(same), 'examples_max_abs_diff': d_, 'where': where,
                                     'pass': bool(same and d_ <= 1e-12)}
        D.log(f't3 reproduction check: {out["gates"]["GT_t3_off"]}')
    D.write_json(od / 't3.json', lam_note(out, space))
    D.write_json(od / 'fig3c-examples.json', {k: out[k] for k in ('rules', 'chosen', 'examples', 'classes')})
    if not all(g['pass'] for g in out['gates'].values()):
        raise SystemExit('a t3 check failed')


def run(task, space, threads, extra=None):
    with W_of(space).limit_threads(threads):
        if task == 't6':
            stage_t6(space)
        elif task == 't7':
            stage_t7(space)
        elif task == 't1':
            stage_t1(space)
        elif task == 't2':
            stage_t2(space)
        elif task == 't3':
            stage_t3(space, threads, extra)
        else:
            raise SystemExit(f'unknown task {task}')
