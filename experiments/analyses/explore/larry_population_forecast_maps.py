"""Population forecast maps, question C: LARRY in vitro in the population setting (5,650 day-2 test cells x 8 samples).

Forecasts of the population figure's rows on Weinreb (the pretrained model and the model trained from scratch: 8
samples per day-2 test cell, 45,200 rows per day; the five snapshot baselines: one prediction per cell, 5,650 rows),
read from the joint scorer's links (sha256 against sources.json).

Placement rule and check as in spring_placement (the fate figure code's placement step): z-score with the 20-NN
classifier's statistics (full training split of REP_FULL, std floored at 1e-6), nearest
reference cell of the same day among the classifier's reference set (84,219 cells), drawn at its SPRING position.
Check: re-place round 2 of the fate pipeline's lambda = 3 chain (W/lam/L3, seed 0) for the 250 day-6 scored sources and
match the recorded nearest rows in fig3c-points-all.csv.gz for >= 99.9% of samples; the pass-1 input copies must be the
fate pipeline's exports of that chain (git blob ids in BLOBS).

Coordinates: the scorer's Weinreb view (REPS / 'weinreb' in the forecasting workspace, 122,408 rows) is
compared with the fate representation at its parent rows (the forecasts live in the view's coordinates). Provenance
check: the scorer's printed variance ratios are recomputed for every arm, seed and day (view statistics, as the
scorer).

Density on SPRING (60 x 60 grid over the extent of all cells of the day) beside the observed test-split cells; TV of
the gridded densities; distinct reference cells reached. The model's 45,200 samples are compared at the baselines'
size with a fixed random subsample of 5,650 (one per source cell on average); full-size values are in the table.
"""
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.analyses.explore.forecast_inputs import (ARMS, F, OUT, P1, P2, REPS, SEEDS, TAB, arm_key, env_info,
                                                           extent, grid_density, load_forecast, load_reference, log,
                                                           matched, read_json, scorer_gate, scorer_log_ratios,
                                                           scorer_stats, sha, tkey, tv, write_json)
from experiments.common import paths

TAG = 'C'
ORTHOLOG = str(paths.data('processed', 'larry', 'counts.h5ad'))
REP_FULL = F / 'W' / 'reps' / 'weinrebs2xe'
VIEW_FATE = F / 'W' / 'reps' / 'weinrebs2xex'
VIEW_DYN = REPS / 'weinreb'
META_SHA = 'f1346bd1e4c5dd33acdb0bc68c8e5f3bbbc1eff9c731f89390e12c8b16b682d4'
N_REF = 84219
K = 64
DAYS = (4, 6)
N_MATCHED = 5650
INP1 = P1 / 'inputs'
BLOBS = {'fig3c-points-all.csv.gz': '336d3110c719259b6f7e24fbe39f35d7a24789aa',      # fate figure exports
         'fig3c-sources-all.json': 'f43e9ecd1168a5d9d0179d1c2f724faf43fc89a6',
         'weinreb-sources.csv': 'ee5466f80efd792246620d37b495fd408fb6b244'}
THREADS = int(os.environ.get('OMP_NUM_THREADS', '1'))


def git_blob(path):
    import hashlib
    b = open(path, 'rb').read()
    return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()


def spring_and_order(meta):
    """SPRING of every Weinreb cell and the row-order check (as spring_placement: cell types and time points equal row
    by row)."""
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
    ok = bool(len(sp) == len(meta) and np.array_equal(ctype, meta['cell_type'].astype(str).to_numpy())
              and np.allclose(tp, meta['time'].astype(float).to_numpy()))
    return sp, ok


def main():
    from sklearn.neighbors import NearestNeighbors
    t0 = time.time()
    checks = {'env': env_info()}
    # pass-1 inputs (copies of the fate figure exports); git blob ids of the expected versions
    checks['pass1_inputs_blob_ok'] = {name: git_blob(INP1 / name) == blob for name, blob in BLOBS.items()}

    meta = pd.read_csv(REP_FULL / 'metadata.tsv', sep='\t')
    checks['metadata_sha256_ok'] = sha(REP_FULL / 'metadata.tsv') == META_SHA
    build = read_json(REP_FULL / 'build.json')
    checks['representations_sha256_ok'] = sha(REP_FULL / 'representations.npz') == build['representations_sha256']
    with np.load(REP_FULL / 'representations.npz') as z:
        Z = z['scvi128'].astype(np.float32)
    split = meta['split'].astype(str).to_numpy()
    t = meta['time'].astype(float).to_numpy()
    sp, order_ok = spring_and_order(meta)
    checks['spring_order_ok'] = order_ok
    view = read_json(F / 'out' / 'view.json')
    checks['pool_masks_sha256_ok'] = sha(F / 'out' / 'pool-masks.npz') == view['pool_masks_sha256']
    with np.load(F / 'out' / 'pool-masks.npz') as z:
        in_x, partner = z['in_x'], z['partner']
    train = np.where(split == 'train')[0]
    mu = Z[train].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(Z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    with np.load(REP_FULL / 'metric_standardization.npz') as z:
        checks['classifier_stats_vs_metric_standardization_max_abs'] = {
            'mean': float(np.abs(z['mean'] - mu[0]).max()), 'std': float(np.abs(z['std'] - sd[0]).max())}
    ref = np.where((split == 'train') & ~in_x & ~partner)[0]
    kept = np.load(VIEW_FATE / 'kept_rows.npy')
    checks['reference_cells'] = {'n': int(len(ref)), 'expected': N_REF,
                                 'equal_to_view_training_rows': bool(np.array_equal(ref, kept[split[kept] == 'train'])),
                                 'per_day': {f'day{d}': int(np.isclose(t[ref], d).sum()) for d in (2, 4, 6)}}
    ok = (all(checks['pass1_inputs_blob_ok'].values()) and checks['metadata_sha256_ok'] and checks['representations_sha256_ok'] and order_ok
          and checks['pool_masks_sha256_ok'] and len(ref) == N_REF and checks['reference_cells']['equal_to_view_training_rows'])
    checks['inputs_pass'] = bool(ok)
    log(TAG, f'inputs: {checks}')
    if not ok:
        write_json(TAB / 'C_checks.json', checks)
        raise SystemExit('input checks failed')
    zs = ((Z - mu) / sd).astype(np.float32)
    nn = {}
    for d in DAYS:
        rows_d = ref[np.isclose(t[ref], d)]
        nn[d] = (rows_d, NearestNeighbors(n_neighbors=1, n_jobs=THREADS).fit(zs[rows_d]))

    def place(arr_raw, d):
        rows_d, model = nn[d]
        dist, idx = model.kneighbors(((arr_raw - mu) / sd).astype(np.float32))
        return rows_d[idx[:, 0]], dist[:, 0]

    # check: round 2 re-placed vs the recorded points (placement rule of spring_placement)
    lab_json = read_json(F / 'W' / 'lam' / 'L3' / 'labels' / 'D1-r2-s0.json')
    f64 = F / 'W' / 'lam' / 'L3' / 'exports' / 'D1-r2-s0' / 'fate64.npz'
    checks['round2_fate64_sha256_ok'] = sha(f64) == lab_json['export_sha256']['fate64']
    with np.load(f64) as z:
        r_rows, a4, a6 = z['test_rows'], z['test_t4'], z['test_t6']
    sources = pd.read_csv(INP1 / 'weinreb-sources.csv')
    pos250 = np.where(sources['scored_day6'])[0]
    pts = pd.read_csv(INP1 / 'fig3c-points-all.csv.gz')
    pred = pts[(pts['layer'] == 'predicted') & (pts['method'] == 'D1-r2')].copy()
    pred['pos'] = pred['example'].str.replace('source-', '', regex=False).astype(int)
    gate = {}
    for d, arr in ((4, a4), (6, a6)):
        mine, _ = place(arr.reshape(len(r_rows), K, -1)[pos250].reshape(-1, arr.shape[-1]), d)
        o = pred[pred['day'] == d].sort_values(['pos', 'sample'])
        if not np.array_equal(o['pos'].to_numpy().reshape(-1, K)[:, 0], pos250):
            raise SystemExit('recorded points incomplete')
        same = mine == o['row'].to_numpy()
        gate[f'day{d}'] = {'n': int(same.size), 'matched': int(same.sum())}
    share = sum(v['matched'] for v in gate.values()) / sum(v['n'] for v in gate.values())
    checks['gate_round2_vs_owner_points'] = {**gate, 'share': share, 'threshold': 0.999, 'pass': bool(share >= 0.999)}
    log(TAG, f'gate: {checks["gate_round2_vs_owner_points"]}')
    write_json(TAB / 'C_checks.json', checks)
    if share < 0.999:
        raise SystemExit('placement gate failed')

    # the scorer's view: coordinates against the fate representation, and the scorer's variance ratios
    vmeta = pd.read_csv(VIEW_DYN / 'metadata.tsv', sep='\t')
    with np.load(VIEW_DYN / 'representations.npz') as z:
        ZV = z['scvi128'].astype(np.float32)
    with np.load(VIEW_DYN / 'parent_row_ids.npz') as z:
        parent = z['parent_row_ids']
    vsplit = vmeta['split'].astype(str).to_numpy()
    vt = vmeta['time'].astype(float).to_numpy()
    checks['dyn_view'] = {
        'rows': int(len(vmeta)), 'parent_rows_in_range': bool(parent.max() < len(meta)),
        'view_minus_fate_coordinates_max_abs': float(np.abs(ZV - Z[parent]).max()),
        'view_cell_type_equal_at_parent': bool(np.array_equal(vmeta['cell_type'].astype(str).to_numpy(),
                                                              meta['cell_type'].astype(str).to_numpy()[parent])),
        'view_time_equal_at_parent': bool(np.array_equal(vt, t[parent])),
        'view_test_rows_are_fate_test_rows': bool(np.array_equal(np.sort(parent[vsplit == 'test']),
                                                                 np.where(split == 'test')[0])),
        'day2_test_sources': int(((vsplit == 'test') & np.isclose(vt, 2)).sum())}
    vmu, vsd = scorer_stats(ZV, vsplit)
    vref, vref_rec = load_reference('weinreb')
    checks['scorer_real_cells_equal_view_training_cells'] = {
        f'day{d}': bool(np.array_equal(vref[tkey(d)], ZV[(vsplit == 'train') & np.isclose(vt, d)])) for d in DAYS}
    provenance, fc_raw = {}, {}
    for label, key in ARMS:
        for s in SEEDS:
            raw = load_forecast('weinreb', key, s, provenance)
            for d in DAYS:
                fc_raw[(label, s, d)] = raw[tkey(d)]
    checks['forecast_files'] = provenance
    checks['forecast_rows_per_day'] = {label: int(fc_raw[(label, 0, 4)].shape[0]) for label, _ in ARMS}
    targets = {float(d): ((ZV[np.isclose(vt, d) & (vsplit == 'test')] - vmu) / vsd).astype(np.float32) for d in DAYS}
    std_by_name = {(arm_key('weinreb', key), s, float(d)): ((fc_raw[(label, s, d)] - vmu) / vsd).astype(np.float32)
                   for label, key in ARMS for s in SEEDS for d in DAYS}
    for s in SEEDS:
        for d in DAYS:
            std_by_name[('real_cells', s, float(d))] = ((vref[tkey(d)] - vmu) / vsd).astype(np.float32)
    gate_s = scorer_gate('weinreb', targets, std_by_name, scorer_log_ratios('weinreb'))
    pd.DataFrame(gate_s.pop('rows')).to_csv(TAB / 'C_scorer_gate.csv', index=False)
    checks['scorer_variance_ratio_gate'] = gate_s
    log(TAG, f'dyn view: {checks["dyn_view"]}; scorer gate: {gate_s}')
    write_json(TAB / 'C_checks.json', checks)
    if not gate_s['pass']:
        raise SystemExit('scorer provenance gate failed')

    # placement of every arm, seed and day
    placed = {}
    for label, _ in ARMS:
        for s in SEEDS:
            for d in DAYS:
                rows, dist = place(fc_raw[(label, s, d)], d)
                placed[f'{label}|{s}|{d}|row'] = rows.astype(np.int32)
                placed[f'{label}|{s}|{d}|dist'] = dist.astype(np.float32)
        log(TAG, f'{label} placed ({time.time() - t0:.0f}s)')
    np.savez_compressed(OUT / 'C_placed.npz', **placed)

    dens_rows, maps = [], {}
    for d in DAYS:
        alld = np.where(np.isclose(t, d))[0]
        obs = np.where(np.isclose(t, d) & (split == 'test'))[0]
        ref_d = nn[d][0]
        rng2d = extent(sp[alld])
        h_obs = grid_density(sp[obs], rng2d)
        maps[(d, 'observed test cells')] = h_obs
        sub = ref_d[matched(len(ref_d), N_MATCHED, f'weinreb|ref|{d}')]
        maps[(d, 'reference cells')] = grid_density(sp[sub], rng2d)
        dens_rows.append({'day': d, 'row': 'observed test cells', 'seed': 'n/a', 'n': len(obs), 'tv_matched': 0.0,
                          'distinct_matched': np.nan, 'n_full': len(obs), 'tv_full': 0.0, 'distinct_full': np.nan,
                          'median_nn_distance': np.nan, 'n_reference_cells': len(ref_d)})
        dens_rows.append({'day': d, 'row': 'reference cells as forecast', 'seed': 'n/a', 'n': len(sub),
                          'tv_matched': tv(maps[(d, 'reference cells')].ravel(), h_obs.ravel()),
                          'distinct_matched': len(sub), 'n_full': len(ref_d),
                          'tv_full': tv(grid_density(sp[ref_d], rng2d).ravel(), h_obs.ravel()),
                          'distinct_full': len(ref_d), 'median_nn_distance': np.nan, 'n_reference_cells': len(ref_d)})
        for label, _ in ARMS:
            for s in SEEDS:
                rows = placed[f'{label}|{s}|{d}|row']
                pick = rows[matched(len(rows), N_MATCHED, f'weinreb|{label}|{s}|{d}')]
                h_m = grid_density(sp[pick], rng2d)
                if s == 0:
                    maps[(d, label)] = h_m
                dens_rows.append({'day': d, 'row': label, 'seed': s, 'n': len(pick),
                                  'tv_matched': tv(h_m.ravel(), h_obs.ravel()), 'distinct_matched': len(np.unique(pick)),
                                  'n_full': len(rows), 'tv_full': tv(grid_density(sp[rows], rng2d).ravel(), h_obs.ravel()),
                                  'distinct_full': len(np.unique(rows)),
                                  'median_nn_distance': float(np.median(placed[f'{label}|{s}|{d}|dist'])),
                                  'n_reference_cells': len(ref_d)})
    dens = pd.DataFrame(dens_rows)
    dens.to_csv(TAB / 'C_density.csv', index=False, float_format='%.4f')
    dens[dens['seed'].astype(str).isin(['0', '1', '2'])].groupby(['day', 'row'], sort=False)[
        ['tv_matched', 'distinct_matched', 'tv_full', 'distinct_full', 'median_nn_distance']].agg(['mean', 'std']) \
        .to_csv(TAB / 'C_density_seed_summary.csv', float_format='%.4f')

    cols = ['observed test cells', 'reference cells'] + [label for label, _ in ARMS]
    fig, axes = plt.subplots(2, len(cols), figsize=(1.75 * len(cols), 4.1), squeeze=False)
    for r, d in enumerate(DAYS):
        alld = np.where(np.isclose(t, d))[0]
        (x0, x1), (y0, y1) = extent(sp[alld])
        vmax = max(maps[(d, c)].max() for c in cols)
        vmin = vmax * 1e-4
        for ci, c in enumerate(cols):
            a = axes[r, ci]
            hh = maps[(d, c)]
            a.imshow(np.log10(np.where(hh.T > 0, hh.T, np.nan)), origin='lower', extent=(x0, x1, y0, y1), cmap='magma_r',
                     vmin=np.log10(vmin), vmax=np.log10(vmax), aspect='auto', interpolation='nearest')
            a.set_facecolor('#f4f4f4')
            a.set_xticks([])
            a.set_yticks([])
            if c == 'observed test cells':
                txt = f'n = {int(dens[(dens.day == d) & (dens.row == c)].n.iloc[0]):,}'
            elif c == 'reference cells':
                rr = dens[(dens.day == d) & (dens.row == 'reference cells as forecast')].iloc[0]
                txt = f'TV {rr.tv_matched:.2f}'
            else:
                rr = dens[(dens.day == d) & (dens.row == c) & (dens.seed.astype(str) == '0')].iloc[0]
                txt = f'TV {rr.tv_matched:.2f} | {int(rr.distinct_matched):,}'
            a.text(0.03, 0.97, txt, transform=a.transAxes, fontsize=6.5, va='top',
                   bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.8))
            if r == 0:
                a.set_title(c.replace('Chreode ', 'Chreode\n')
                            .replace('observed test', 'observed\ntest').replace('reference cells', 'reference cells\n(5,650)'),
                            fontsize=7.5)
            if ci == 0:
                a.set_ylabel(f'day {d}', fontsize=8.5)
    fig.suptitle('C. LARRY in vitro, population setting: forecasts of the 5,650 day-2 test cells (seed 0; 5,650 per method, '
                 'Chreode a random 5,650 of 45,200)\nplaced on SPRING by the pass-1 rule, beside the observed test cells; '
                 'log10 share per bin, 60 x 60 grid; text: TV vs observed | distinct reference cells reached', fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(P2 / 'C_density.png', dpi=150)
    plt.close(fig)

    checks['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'C_checks.json', checks)
    print(dens[dens['seed'].astype(str).isin(['n/a', '0'])].round(4).to_string(), flush=True)
    log(TAG, 'done')


if __name__ == '__main__':
    main()
