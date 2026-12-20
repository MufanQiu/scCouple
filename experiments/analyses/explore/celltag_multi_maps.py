"""CellTag-multi maps, question D (day 3 -> day 21) on the main CellTag-multi chain.

1. Inputs: the CellTag-multi representation and metadata of the fate workspace (REPC; build.json sha256s); main-chain CPU exports copied into pass2/inputs: celltag-sources.csv, truth-celltag.csv,
   celltag-dist-day21.npz. Checks: the sources' export_row = truth metadata_row = fate64 test_rows (rounds 0 and 2,
   seed 0); all sources are day-3 cells of test clones; the clone's annotated day-21 relatives from the metadata
   reproduce the truth's relative counts; the dist file's smoothed rows equal (64 p + 0.5) / 65.5 of the saved
   per-sample labels (round 0 and round 2, seed 0).
2. 2-D layout: UMAP (umap-learn, n_neighbors 15, min_dist 0.1, euclidean, random_state 0) of every cell (days 3, 12,
   21) in train-standardised shared-space coordinates (mean and std of the training split, std floored at 1e-6).
3. Maps of calibrated P(reprogramming) on the 1,239 day-3 sources (round 0 and round 2: mean of seeds 0-2; WOT default)
   beside the clonal truth (q_day21_reprogramming of the 375 scored sources).
4. Three sources by rule among the 115 scored clones (annotated day-21 relatives): reprogramming without dead-end,
   dead-end without reprogramming, both; the largest clone (annotated day-21 relatives) first, ties by the lower
   source index; the clone's scored source with the lowest index. Their 64 round-2 seed-0 samples (fate64.npz of the
   round-2 export, source-major rows) are placed on the nearest training-split day-21 cell (same coordinates) and
   drawn at its UMAP position beside the clone's day-21 relatives.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.analyses.explore.forecast_inputs import F, INP, OUT, P2, TAB, env_info, log, read_json, scorer_stats, sha, write_json
from experiments.common import paths

TAG = 'D'
REPC = F / 'C' / 'reps' / 'celltags2xe'
CC = paths.work('self_coupling_rounds', 'celltag')
CLASSES = ('dead-end', 'reprogramming', 'transition')
FCOL = {'dead-end': '#d62728', 'reprogramming': '#2ca02c', 'transition': '#ff7f0e'}
K = 64
EXPORTS = {'round 0': (F / 'C' / 'exports' / 'L-e-C-s0', F / 'C' / 'labels' / 'L-e-C-s0'),
           'round 2': (CC / 'C' / 'L3' / 'r2' / 'exports' / 'D1-C-s0', CC / 'C' / 'L3' / 'r2' / 'labels' / 'D1-C-s0')}   # main CellTag-multi chain
DIST_ROW = {'round 0': 'L-e-C', 'round 2': 'D1-C-r2'}
MAP_ROWS = (('round 0 (L-e-C), mean of seeds 0-2', 'L-e-C', (0, 1, 2)),
            ('round 2 (D1-C-r2), mean of seeds 0-2', 'D1-C-r2', (0, 1, 2)),
            ('WOT (default)', 'WOT-C', ('none',)))
THREADS = int(os.environ.get('OMP_NUM_THREADS', '1'))


def main():
    from scipy.stats import pearsonr, spearmanr
    from sklearn.neighbors import NearestNeighbors
    t0 = time.time()
    checks = {'env': env_info()}
    build = read_json(REPC / 'build.json')
    checks['representations_sha256_ok'] = sha(REPC / 'representations.npz') == build['representations_sha256']
    checks['metadata_sha256_ok'] = sha(REPC / 'metadata.tsv') == build['metadata_sha256']
    meta = pd.read_csv(REPC / 'metadata.tsv', sep='\t', keep_default_na=False, dtype={'clone': str})
    with np.load(REPC / 'representations.npz') as z:
        Z = z['scvi128'].astype(np.float32)
    split = meta['split'].astype(str).to_numpy()
    t = meta['time'].astype(float).to_numpy()
    clone = meta['clone'].astype(str).to_numpy()
    fate = meta['fate'].astype(str).to_numpy()
    fidx = np.array([CLASSES.index(f) if f in CLASSES else -1 for f in fate])
    mu, sd = scorer_stats(Z, split)
    with np.load(REPC / 'metric_standardization.npz') as z:
        checks['train_stats_vs_metric_standardization_max_abs'] = {'mean': float(np.abs(z['mean'] - mu[0]).max()),
                                                                    'std': float(np.abs(z['std'] - sd[0]).max())}
    Zs = ((Z - mu) / sd).astype(np.float32)

    src = pd.read_csv(INP / 'celltag-sources.csv')
    tru = pd.read_csv(INP / 'truth-celltag.csv')
    dist = np.load(INP / 'celltag-dist-day21.npz')
    rows = src['export_row'].to_numpy()
    checks['dist_classes'] = [str(x) for x in dist['classes']]
    checks['sources'] = {
        'n': int(len(src)), 'index_is_position': bool(np.array_equal(src['index'], np.arange(len(src)))),
        'export_row_equals_truth_metadata_row': bool(np.array_equal(rows, tru['metadata_row'].to_numpy())),
        'all_day3': bool(np.allclose(t[rows], 3.0)), 'all_test_clone': bool((meta['clone_split'].to_numpy()[rows] == 'test').all()),
        'clone_column_equals_metadata': bool(np.array_equal(src['clone'].astype(str).to_numpy(), clone[rows])),
        'n_scored': int(tru['scored_day21'].sum()),
        'n_clone_units': int(tru.loc[tru['scored_day21'], 'clone_unit_day21'].nunique())}
    ex_check = {}
    for name, (exp, lab) in EXPORTS.items():
        summ = read_json(exp / 'summary.json')
        labj = read_json(lab.with_suffix('.json'))
        e = {'fate64_sha256_ok': sha(exp / 'fate64.npz') == summ['sha256']['fate64'],
             'labels_sha256_ok': sha(lab.with_suffix('.npz')) == labj['labels_sha256'],
             'labels_made_from_this_export': labj['export_sha256'].get('fate64') == summ['sha256']['fate64'],
             'layout': summ.get('layout')}
        with np.load(exp / 'fate64.npz') as z:
            e['test_rows_equal_sources'] = bool(np.array_equal(z['test_rows'], rows))
        with np.load(lab.with_suffix('.npz')) as z:
            L = z['test'].astype(np.int64)
        p = np.stack([(L == k).sum(1) for k in range(3)], 1) / K
        # distribution exports: smoothed = (64 p + 0.5) / 67 for the 6 Weinreb classes, i.e. 0.5 added per class; with
        # the 3 CellTag-multi classes the same rule divides by 64 + 1.5 = 65.5
        e['dist_smoothed_seed0_minus_label_rule_max_abs'] = float(
            np.abs(dist[f'{DIST_ROW[name]}|0|smoothed'] - (64 * p + 0.5) / (64 + 0.5 * 3)).max())
        e['dist_smoothed_seed0_minus_rule_over_67_max_abs'] = float(
            np.abs(dist[f'{DIST_ROW[name]}|0|smoothed'] - (64 * p + 0.5) / 67).max())
        ex_check[name] = e
    checks['exports'] = ex_check

    # the clones' annotated day-21 relatives against the truth
    d21 = np.isclose(t, 21.0)
    rel_rows = {}
    for c in np.unique(clone[rows]):
        rel_rows[c] = np.where(d21 & (clone == c))[0]
    cnt = np.zeros((len(src), 3))
    n_rel_all = np.zeros(len(src), dtype=int)
    for i, r in enumerate(rows):
        rr = rel_rows[clone[r]]
        n_rel_all[i] = len(rr)
        f_ = fidx[rr]
        cnt[i] = [(f_ == k).sum() for k in range(3)]
    sc = tru['scored_day21'].to_numpy()
    q_mine = cnt[sc] / cnt[sc].sum(1, keepdims=True)
    q_rec = tru.loc[sc, [f'q_day21_{c}' for c in CLASSES]].to_numpy()
    checks['truth_from_metadata_max_abs_diff'] = float(np.abs(q_mine - q_rec).max())
    checks['pass'] = bool(checks['representations_sha256_ok'] and checks['metadata_sha256_ok']
                          and all(checks['sources'][k] for k in ('index_is_position', 'export_row_equals_truth_metadata_row',
                                                                   'all_day3', 'all_test_clone'))
                          and checks['sources']['n_scored'] == 375 and checks['sources']['n_clone_units'] == 115
                          and all(e['fate64_sha256_ok'] and e['labels_sha256_ok'] and e['test_rows_equal_sources']
                                  and e['dist_smoothed_seed0_minus_label_rule_max_abs'] < 1e-6 for e in ex_check.values())
                          and checks['truth_from_metadata_max_abs_diff'] < 1e-9)
    log(TAG, f'checks: {checks}')
    write_json(TAB / 'D_checks.json', checks)
    if not checks['pass']:
        raise SystemExit('input checks failed')

    # UMAP layout of every cell. The coordinates differ between nodes even with the same seed and thread count, so a
    # saved layout with the same parameters and input checksum is reused (the drawn layout stays fixed across reruns).
    import umap
    params = {'package': f'umap-learn {umap.__version__}', 'n_neighbors': 15, 'min_dist': 0.1, 'metric': 'euclidean',
              'random_state': 0, 'input': 'train-standardised s2xe (scvi128) of all cells, days 3, 12, 21'}
    upath = OUT / 'D_umap.npz'
    U = None
    if upath.exists():
        with np.load(upath) as z:
            if ('params' in z.files and str(z['representations_sha256']) == build['representations_sha256']
                    and z['umap'].shape == (len(Zs), 2)):
                prev = json.loads(str(z['params']))
                if all(prev.get(k) == v for k, v in params.items()):
                    U = z['umap'].astype(np.float32)
                    checks['umap'] = {**prev, 'reused_from': str(upath), 'reused_file_sha256': sha(upath)}
    if U is None:
        t1 = time.time()
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric='euclidean', random_state=0, verbose=True)
        U = reducer.fit_transform(Zs).astype(np.float32)
        checks['umap'] = {**params, 'n_cells': int(len(U)), 'seconds': round(time.time() - t1, 1),
                          'threads_env': os.environ.get('OMP_NUM_THREADS'), 'host': os.uname().nodename,
                          'slurm_job': os.environ.get('SLURM_JOB_ID')}
        np.savez_compressed(upath, umap=U, params=json.dumps(checks['umap']),
                            representations_sha256=build['representations_sha256'], rows='celltags2xe metadata order')
    log(TAG, f'UMAP: {checks["umap"]}')

    # predicted P(reprogramming) maps
    ri = CLASSES.index('reprogramming')
    pred = {}
    for title, key, seeds in MAP_ROWS:
        pred[title] = np.mean([dist[f'{key}|{s}|calibrated'][:, ri] for s in seeds], axis=0)
    truth_q = tru['q_day21_reprogramming'].to_numpy()
    unit = tru['clone_unit_day21'].to_numpy()
    summ_rows = []
    for title, _, _ in MAP_ROWS:
        p = pred[title]
        u = np.unique(unit[sc])
        pu = np.array([p[sc][unit[sc] == k].mean() for k in u])
        qu = np.array([truth_q[sc][unit[sc] == k].mean() for k in u])
        summ_rows.append({'row': title, 'mean_p_all_1239': float(p.mean()), 'mean_p_scored_375': float(p[sc].mean()),
                          'min_p': float(p.min()), 'max_p': float(p.max()),
                          'spearman_sources_375': float(spearmanr(p[sc], truth_q[sc])[0]),
                          'pearson_sources_375': float(pearsonr(p[sc], truth_q[sc])[0]),
                          'spearman_clone_units_115': float(spearmanr(pu, qu)[0]),
                          'pearson_clone_units_115': float(pearsonr(pu, qu)[0])})
    summ_rows.append({'row': 'clonal truth', 'mean_p_scored_375': float(truth_q[sc].mean()),
                      'min_p': float(truth_q[sc].min()), 'max_p': float(truth_q[sc].max())})
    msum = pd.DataFrame(summ_rows)
    msum.to_csv(TAB / 'D_map_summary.csv', index=False, float_format='%.4f')

    d3 = np.where(np.isclose(t, 3.0))[0]

    def box(points, extra=None, q=(0.5, 99.5), frac=0.04):
        # view = the 0.5-99.5 percentile box of the given cells (plus extra points), padded by 4%
        lo, hi = np.percentile(points, q[0], axis=0), np.percentile(points, q[1], axis=0)
        if extra is not None:
            lo, hi = np.minimum(lo, extra.min(0)), np.maximum(hi, extra.max(0))
        pad = frac * (hi - lo)
        return lo - pad, hi + pad
    lo, hi = box(U[d3])
    outside = int(((U[rows] < lo) | (U[rows] > hi)).any(1).sum())
    checks['maps_view'] = {'box': '0.5-99.5 percentiles of the day-3 cells, padded 4%', 'sources_outside_view': outside,
                           'scored_sources_outside_view': int(((U[rows[sc]] < lo) | (U[rows[sc]] > hi)).any(1).sum())}
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 8.8))
    for r in range(2):
        for ci in range(4):
            a = axes[r, ci]
            a.scatter(U[d3, 0], U[d3, 1], s=0.15, color='#dcdcdc', linewidths=0, rasterized=True)
            if ci < 3:
                title = MAP_ROWS[ci][0]
                p = pred[title]
                m = np.ones(len(p), bool) if r == 0 else sc
                o = np.argsort(p[m])
                h = a.scatter(U[rows[m][o], 0], U[rows[m][o], 1], s=5 if r == 0 else 8, c=p[m][o], cmap='viridis',
                              vmin=0, vmax=1, linewidths=0)
                rr = msum[msum.row == title].iloc[0]
                a.set_title(title.replace(', mean', '\nmean') + f'\nSpearman vs truth: {rr.spearman_sources_375:.2f} '
                            f'(375 sources),\n{rr.spearman_clone_units_115:.2f} (115 clone units)', fontsize=7.2)
            else:
                if r == 0:
                    a.scatter(U[rows[~sc], 0], U[rows[~sc], 1], s=3, color='#9a9a9a', linewidths=0)
                o = np.argsort(truth_q[sc])
                h = a.scatter(U[rows[sc][o], 0], U[rows[sc][o], 1], s=5 if r == 0 else 8, c=truth_q[sc][o], cmap='viridis',
                              vmin=0, vmax=1, linewidths=0)
                a.set_title('clonal truth (375 scored sources):\nreprogramming share of the\nclone\'s annotated '
                            'day-21\nrelatives', fontsize=7.2)
            a.set_xlim(lo[0], hi[0])
            a.set_ylim(lo[1], hi[1])
            a.set_xticks([])
            a.set_yticks([])
            if ci == 0:
                a.set_ylabel('all 1,239 day-3 sources' if r == 0 else '375 scored sources', fontsize=8.5)
    cb = fig.colorbar(h, ax=axes.ravel().tolist(), shrink=0.6, pad=0.01)
    cb.set_label('P(reprogramming), calibrated / clonal share', fontsize=8)
    fig.suptitle('D. CellTag-multi: day-3 sources on a UMAP of all cells (grey: all 116,050 day-3 cells), coloured by '
                 'predicted P(reprogramming) at day 21 beside the clonal truth\n(view: body of the day-3 cells; '
                 f'{outside} of 1,239 sources lie outside it)', fontsize=9.5)
    fig.savefig(P2 / 'D_maps.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # three sources by rule and their 64 round-2 samples
    tr21 = np.where(d21 & (split == 'train'))[0]
    nn = NearestNeighbors(n_neighbors=1, n_jobs=THREADS).fit(Zs[tr21])
    exp, lab = EXPORTS['round 2']
    with np.load(exp / 'fate64.npz') as z:
        S = z['test_t21'].astype(np.float32)
    with np.load(lab.with_suffix('.npz')) as z:
        L2 = z['test'].astype(np.int64)
    dist_nn, idx = nn.kneighbors(((S - mu) / sd).astype(np.float32))
    prow = tr21[idx[:, 0]].reshape(len(rows), K)
    pdist = dist_nn[:, 0].reshape(len(rows), K)
    np.savez_compressed(OUT / 'D_placed_round2_s0.npz', row=prow.astype(np.int32), dist=pdist.astype(np.float32))
    cand = pd.DataFrame({'pos': np.arange(len(src)), 'clone': clone[rows], 'scored': sc, 'unit': unit,
                         'n_dead_end': cnt[:, 0].astype(int), 'n_reprogramming': cnt[:, 1].astype(int),
                         'n_transition': cnt[:, 2].astype(int), 'n_day21_relatives_all': n_rel_all})
    cand['n_annotated'] = cand[['n_dead_end', 'n_reprogramming', 'n_transition']].sum(1)
    cand = cand[cand['scored']]
    first = cand.sort_values('pos').groupby('clone', sort=False).head(1)
    rules = {'reprogramming without dead-end': (first.n_reprogramming >= 1) & (first.n_dead_end == 0),
             'dead-end without reprogramming': (first.n_dead_end >= 1) & (first.n_reprogramming == 0),
             'both reprogramming and dead-end': (first.n_reprogramming >= 1) & (first.n_dead_end >= 1)}
    sel_rows = []
    for name, m in rules.items():
        g = first[m].sort_values(['n_annotated', 'pos'], ascending=[False, True])
        top = g.iloc[0]
        i = int(top.pos)
        lab_c = np.bincount(L2[i], minlength=3) / K
        sel_rows.append({'rule': name, 'clones_in_stratum': int(m.sum()), 'source_pos': i, 'metadata_row': int(rows[i]),
                         'clone': top.clone, 'n_annotated_day21': int(top.n_annotated),
                         'n_day21_relatives_all': int(top.n_day21_relatives_all),
                         **{f'relatives_{c}': int(top[f'n_{c.replace("-", "_")}']) for c in CLASSES},
                         **{f'samples_{c}': float(lab_c[k]) for k, c in enumerate(CLASSES)},
                         'samples_distinct_cells': int(len(np.unique(prow[i]))),
                         'samples_median_nn_distance': float(np.median(pdist[i])),
                         **{f'pred_{title.split(" (")[0].replace(" ", "_")}': float(pred[title][i]) for title, _, _ in MAP_ROWS[:2]},
                         'truth_q_reprogramming': float(truth_q[i])})
    sel = pd.DataFrame(sel_rows)
    sel.to_csv(TAB / 'D_selected.csv', index=False, float_format='%.4f')
    log(TAG, f'selected:\n{sel.to_string()}')

    fig, axes = plt.subplots(3, 2, figsize=(11, 14.5))
    allu = np.where(d21)[0]
    srcs = U[rows[sel['source_pos'].to_numpy()]]
    elo, ehi = box(U[allu], extra=srcs)
    for r, srow in sel.iterrows():
        i = int(srow.source_pos)
        rr = rel_rows[clone[rows[i]]]
        for ci in range(2):
            a = axes[r, ci]
            a.scatter(U[allu, 0], U[allu, 1], s=0.15, color='#dcdcdc', linewidths=0, rasterized=True)
            if ci == 0:
                un = rr[fidx[rr] < 0]
                if len(un):
                    a.scatter(U[un, 0], U[un, 1], s=14, facecolors='none', edgecolors='#1f77b4', linewidths=0.7,
                              label='not annotated')
                for k, c in enumerate(CLASSES):
                    m = rr[fidx[rr] == k]
                    a.scatter(U[m, 0], U[m, 1], s=16, color=FCOL[c], linewidths=0, label=c)
                a.set_title(f'{srow.rule}: clone {srow.clone}, source {i}\nday-21 relatives: dead-end '
                            f'{srow["relatives_dead-end"]}, reprogramming {srow.relatives_reprogramming}, transition '
                            f'{srow.relatives_transition}, not annotated {int(srow.n_day21_relatives_all - srow.n_annotated_day21)}',
                            fontsize=7.5)
            else:
                pts = prow[i]
                for k, c in enumerate(CLASSES):
                    m = L2[i] == k
                    a.scatter(U[pts[m], 0], U[pts[m], 1], s=16, color=FCOL[c], linewidths=0, alpha=0.8, label=c)
                a.set_title(f'64 round-2 samples (seed 0) on their nearest training day-21 cell\nlabels: dead-end '
                            f'{srow["samples_dead-end"]:.2f}, reprogramming {srow.samples_reprogramming:.2f}, transition '
                            f'{srow.samples_transition:.2f}; {srow.samples_distinct_cells} distinct cells', fontsize=7.5)
            a.scatter(U[rows[i], 0], U[rows[i], 1], marker='*', s=120, color='k', label='day-3 source')
            a.set_xlim(elo[0], ehi[0])
            a.set_ylim(elo[1], ehi[1])
            a.set_xticks([])
            a.set_yticks([])
            if r == 0:
                a.legend(fontsize=6.5, loc='lower left', frameon=False, markerscale=0.9)
    fig.suptitle('D. CellTag-multi: three scored clones by rule; left, the clone\'s day-21 relatives; right, the source\'s '
                 '64 round-2 samples\nplaced on the nearest training-split day-21 cell (UMAP of all cells; grey: all '
                 'day-21 cells; view: body of the day-21 cells and the sources)', fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(P2 / 'D_examples.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
    order = np.random.default_rng(0).permutation(len(U))
    dcol = {3.0: '#4c72b0', 12.0: '#dd8452', 21.0: '#55a868'}
    axes[0].scatter(U[order, 0], U[order, 1], s=0.1, c=[dcol[x] for x in t[order]], linewidths=0, rasterized=True)
    axes[0].legend([plt.Line2D([0], [0], marker='o', ls='', color=v) for v in dcol.values()],
                   [f'day {k:g} ({int(np.isclose(t, k).sum()):,})' for k in dcol], fontsize=7, frameon=False)
    axes[0].set_title('all 251,351 cells by day', fontsize=9)
    axes[1].scatter(U[allu, 0], U[allu, 1], s=0.1, color='#dcdcdc', linewidths=0, rasterized=True)
    for k, c in enumerate(CLASSES):
        m = np.where(d21 & (fidx == k))[0]
        axes[1].scatter(U[m, 0], U[m, 1], s=0.6, color=FCOL[c], linewidths=0, rasterized=True, label=f'{c} ({len(m):,})')
    axes[1].legend(fontsize=7, frameon=False, markerscale=8)
    axes[1].set_title('day-21 cells with an annotated fate', fontsize=9)
    axes[2].scatter(U[d3, 0], U[d3, 1], s=0.1, color='#dcdcdc', linewidths=0, rasterized=True)
    axes[2].scatter(U[rows[~sc], 0], U[rows[~sc], 1], s=3, color='#7f7f7f', linewidths=0, label='unscored sources (864)')
    axes[2].scatter(U[rows[sc], 0], U[rows[sc], 1], s=5, color='k', linewidths=0, label='scored sources (375)')
    axes[2].legend(fontsize=7, frameon=False, markerscale=3)
    axes[2].set_title('the 1,239 day-3 sources (grey: all day-3 cells)', fontsize=9)
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle('D. CellTag-multi: UMAP of all cells (train-standardised shared-space coordinates)', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(P2 / 'D_umap_overview.png', dpi=150)
    plt.close(fig)

    checks['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'D_checks.json', checks)
    print(msum.round(4).to_string(), flush=True)
    log(TAG, 'done')


if __name__ == '__main__':
    main()
