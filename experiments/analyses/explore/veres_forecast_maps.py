"""Population forecast maps, question A: Veres islets (stage-5 days 0 -> 1..7), saved population forecasts drawn as
cells.

1. Row correspondence (stops on failure). Representation rows = metadata.tsv rows (cell_id = row; build.json sha256s);
   the representation's expression source is the Veres counts file (processed/veres/counts.h5ad), whose index is the
   cell_id and whose '# library.barcode' is the converted dataset's obs index; cell types, days and published tSNE are
   compared row by row. The test split is the metadata 'split' column (Veres uses its own train/val/test split; the
   scorer takes sources = day-0 test cells and targets = test cells of each day). Provenance check: the scorer's
   printed variance ratio is recomputed for every arm, seed and day from the files read here.
2. Label rule: 20 nearest training-split cells of the same day (sklearn KNeighborsClassifier(20), the form of the fate
   classifier) in the scorer's train-standardised scvi128; check = the rule applied to the held-out test cells of each
   day recovers their own Assigned_cluster (accuracy reported, no threshold).
3. Composition per day and method (seeds 0-2) against the observed test cells.
4. Each forecast cell placed on its nearest training-split cell of the same day (NearestNeighbors(1), same
   coordinates) and drawn at that cell's published tSNE position; density on a 60 x 60 grid over the tSNE extent of
   all cells of the day beside the observed test cells; distinct cells reached; total variation of the gridded
   densities. The model draws 8 samples per day-0 test cell (9,904), the baselines one (1,238): maps and TV use a fixed
   random subsample of 1,238 of the model's samples (matched size); full-size values are in the table.

The converted Veres dataset (dataset.h5ad with its checksums.json) is not redistributed; place it under
paths.work('external', 'veres').
"""
import os
import time

import h5py
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.analyses.explore.forecast_inputs import (ARMS, OUT, P2, REPS, SEEDS, TAB, arm_key, env_info, extent,
                                                           grid_density, load_forecast, load_reference, log, matched,
                                                           read_json, scorer_gate, scorer_log_ratios, scorer_stats, sha,
                                                           tkey, tv, write_json)
from experiments.common import paths

TAG = 'A'
REP = REPS / 'veres'
DATASET = str(paths.work('external', 'veres', 'dataset.h5ad'))
DATASET_CHECKSUMS = str(paths.work('external', 'veres', 'checksums.json'))
ORTHO = str(paths.data('processed', 'veres', 'counts.h5ad'))
DAYS = (1, 2, 3, 4, 5, 6, 7)
N_MATCHED = 1238
CLUSTERS = ('prog_sox2', 'prog_nkx61', 'neurog3_early', 'neurog3_mid', 'neurog3_late', 'fev_high_isl_low', 'sc_beta',
            'sc_alpha', 'sc_ec', 'phox2a', 'sst_hhex', 'exo')
CCOL = ('#c7c7c7', '#8c8c8c', '#fdd0a2', '#fd8d3c', '#d94801', '#9e9ac8', '#1f77b4', '#d62728', '#2ca02c', '#e377c2',
        '#17becf', '#8c564b')
THREADS = int(os.environ.get('OMP_NUM_THREADS', '1'))


def obs_col(f, name):
    g = f['obs'][name]
    if isinstance(g, h5py.Group):
        cats = np.array([c.decode() if isinstance(c, bytes) else c for c in g['categories'][:]], dtype=object)
        return cats[g['codes'][:]]
    v = g[:]
    if v.dtype.kind in ('O', 'S'):
        return np.array([x.decode() if isinstance(x, bytes) else x for x in v], dtype=object)
    return v


def correspondence(meta):
    c = {}
    build = read_json(REP / 'build.json')
    c['metadata_sha256_ok'] = sha(REP / 'metadata.tsv') == build['metadata_sha256']
    c['representations_sha256_ok'] = sha(REP / 'representations.npz') == build['representations_sha256']
    n = len(meta)
    c['n_rows'] = n
    c['cell_id_equals_row'] = bool(np.array_equal(meta['cell_id'].to_numpy(), np.arange(n)))
    c['dataset_sha256_ok'] = sha(DATASET) == read_json(DATASET_CHECKSUMS)['dataset.h5ad']
    with h5py.File(ORTHO, 'r') as f:
        o_index = obs_col(f, '_index').astype(str)
        o_bc = obs_col(f, '# library.barcode').astype(str)
        o_cl = obs_col(f, 'Assigned_cluster').astype(str)
        o_ct = obs_col(f, 'cell_type').astype(str)
        o_tp = obs_col(f, 'Time point').astype(float)
        o_ts = np.stack([obs_col(f, 'tSNE_dim1'), obs_col(f, 'tSNE_dim2')], 1).astype(float)
    with h5py.File(DATASET, 'r') as f:
        d_index = obs_col(f, '_index').astype(str)
        d_cl = obs_col(f, 'Assigned_cluster').astype(str)
        d_day = obs_col(f, 'stage5_day').astype(float)
        d_ts = np.stack([obs_col(f, 'tSNE_dim1'), obs_col(f, 'tSNE_dim2')], 1).astype(float)
    c['ortholog_rows'] = int(len(o_index))
    c['dataset_rows'] = int(len(d_index))
    c['ortholog_index_equals_cell_id'] = bool(len(o_index) == n and np.array_equal(o_index.astype(int),
                                                                                    meta['cell_id'].to_numpy()))
    c['ortholog_barcode_equals_dataset_index_row_by_row'] = bool(len(o_bc) == len(d_index) and np.array_equal(o_bc, d_index))
    c['dataset_index_unique'] = bool(len(np.unique(d_index)) == len(d_index))
    # if the dataset were in another order, map by barcode; here the same order is required and checked
    perm = np.arange(n)
    if not c['ortholog_barcode_equals_dataset_index_row_by_row'] and c['dataset_index_unique']:
        pos = {b: i for i, b in enumerate(d_index)}
        perm = np.array([pos.get(b, -1) for b in o_bc])
        c['mapped_by_barcode'] = bool((perm >= 0).all())
    ct = meta['cell_type'].astype(str).to_numpy()
    tm = meta['time'].astype(float).to_numpy()
    c['metadata_cell_type_equals_ortholog_cell_type'] = bool(np.array_equal(ct, o_ct))
    c['metadata_cell_type_equals_dataset_Assigned_cluster'] = bool(np.array_equal(ct, d_cl[perm]))
    c['ortholog_Assigned_cluster_equals_dataset'] = bool(np.array_equal(o_cl, d_cl[perm]))
    c['metadata_time_equals_dataset_stage5_day'] = bool(np.array_equal(tm, d_day[perm]))
    c['metadata_time_equals_ortholog_time_point'] = bool(np.array_equal(tm, o_tp))
    c['ortholog_tsne_minus_dataset_tsne_max_abs'] = float(np.abs(o_ts - d_ts[perm]).max())
    order_ok = c['ortholog_barcode_equals_dataset_index_row_by_row'] or c.get('mapped_by_barcode', False)
    keys = ('metadata_sha256_ok', 'representations_sha256_ok', 'cell_id_equals_row', 'dataset_sha256_ok',
            'ortholog_index_equals_cell_id', 'metadata_cell_type_equals_ortholog_cell_type',
            'metadata_cell_type_equals_dataset_Assigned_cluster', 'ortholog_Assigned_cluster_equals_dataset',
            'metadata_time_equals_dataset_stage5_day', 'metadata_time_equals_ortholog_time_point')
    c['pass'] = bool(order_ok and all(c[k] for k in keys) and c['ortholog_tsne_minus_dataset_tsne_max_abs'] == 0.0)
    return c, d_cl[perm], d_ts[perm]


def main():
    from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
    t0 = time.time()
    checks = {'env': env_info()}
    meta = pd.read_csv(REP / 'metadata.tsv', sep='\t')
    corr, cluster, tsne = correspondence(meta)
    checks['correspondence'] = corr
    log(TAG, f'correspondence: {corr}')
    if not corr['pass']:
        write_json(TAB / 'A_checks.json', checks)
        raise SystemExit('row correspondence failed')
    split = meta['split'].astype(str).to_numpy()
    t = meta['time'].astype(float).to_numpy()
    with np.load(REP / 'representations.npz') as z:
        Z = z['scvi128'].astype(np.float32)
    mu, sd = scorer_stats(Z, split)
    with np.load(REP / 'metric_standardization.npz') as z:
        checks['scorer_stats_vs_metric_standardization_max_abs'] = {'mean': float(np.abs(z['mean'] - mu[0]).max()),
                                                                     'std': float(np.abs(z['std'] - sd[0]).max())}
    Zs = ((Z - mu) / sd).astype(np.float32)
    counts = pd.crosstab(t, split)
    checks['split_counts'] = {f'day{int(d)}': {s: int(counts.loc[d, s]) for s in counts.columns} for d in counts.index}
    ref, ref_rec = load_reference('veres')
    checks['scorer_real_cells_equal_training_cells'] = {
        f'day{d}': bool(np.array_equal(ref[tkey(d)], Z[(split == 'train') & np.isclose(t, d)])) for d in DAYS}
    checks['scorer_real_cells_rule'] = ref_rec['rule']

    # forecasts: every arm and seed, sha256 against the scorer's sources.json
    provenance, fc = {}, {}
    for label, key in ARMS:
        for s in SEEDS:
            raw = load_forecast('veres', key, s, provenance)
            for d in DAYS:
                fc[(label, s, d)] = ((raw[tkey(d)] - mu) / sd).astype(np.float32)
    checks['forecast_files'] = provenance
    checks['forecast_rows_per_day'] = {label: int(fc[(label, 0, 1)].shape[0]) for label, _ in ARMS}

    # provenance gate: the scorer's variance ratio for every arm, seed and day
    targets = {float(d): Zs[np.isclose(t, d) & (split == 'test')] for d in DAYS}
    std_by_scorer_name = {(arm_key('veres', key), s, float(d)): fc[(label, s, d)]
                          for label, key in ARMS for s in SEEDS for d in DAYS}
    for s in SEEDS:
        for d in DAYS:
            std_by_scorer_name[('real_cells', s, float(d))] = ((ref[tkey(d)] - mu) / sd).astype(np.float32)
    gate_s = scorer_gate('veres', targets, std_by_scorer_name, scorer_log_ratios('veres'))
    pd.DataFrame(gate_s.pop('rows')).to_csv(TAB / 'A_scorer_gate.csv', index=False)
    checks['scorer_variance_ratio_gate'] = gate_s
    log(TAG, f'scorer gate: {gate_s}')
    write_json(TAB / 'A_checks.json', checks)
    if not gate_s['pass']:
        raise SystemExit('scorer provenance gate failed')

    # label rule and its gate
    knn, nn1, gate_rows, test_pred = {}, {}, [], {}
    for d in (0,) + DAYS:
        tr = np.where((split == 'train') & np.isclose(t, d))[0]
        te = np.where((split == 'test') & np.isclose(t, d))[0]
        model = KNeighborsClassifier(n_neighbors=20, n_jobs=THREADS).fit(Zs[tr], cluster[tr])
        pred = model.predict(Zs[te])
        row = {'day': d, 'n_train_reference': len(tr), 'n_test': len(te), 'accuracy': float(np.mean(pred == cluster[te]))}
        for c in CLUSTERS:
            m = cluster[te] == c
            row[f'recall|{c}'] = float(np.mean(pred[m] == c)) if m.any() else np.nan
            row[f'n_test|{c}'] = int(m.sum())
        gate_rows.append(row)
        if d in DAYS:
            knn[d] = model
            nn1[d] = (tr, NearestNeighbors(n_neighbors=1, n_jobs=THREADS).fit(Zs[tr]))
            test_pred[d] = pred
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(TAB / 'A_label_gate.csv', index=False, float_format='%.4f')
    w = gate[gate['day'] > 0]
    checks['label_gate'] = {'accuracy_days_1_7_pooled': float((w['accuracy'] * w['n_test']).sum() / w['n_test'].sum()),
                            'accuracy_per_day': dict(zip(gate['day'].astype(int).astype(str), gate['accuracy'].round(4))),
                            'rule': '20 nearest training-split cells of the same day, train-standardised scvi128'}
    log(TAG, f'label gate: {checks["label_gate"]}')

    # labels, composition and placement of every forecast
    comp_rows, labels, placed = [], {}, {}
    for d in DAYS:
        te = np.where((split == 'test') & np.isclose(t, d))[0]
        tr = nn1[d][0]
        obs = pd.Series(cluster[te]).value_counts(normalize=True).reindex(CLUSTERS, fill_value=0.0).to_numpy()
        lab_test = pd.Series(test_pred[d]).value_counts(normalize=True).reindex(CLUSTERS, fill_value=0.0).to_numpy()
        trc = pd.Series(cluster[tr]).value_counts(normalize=True).reindex(CLUSTERS, fill_value=0.0).to_numpy()
        # tv_vs_observed: against the test cells' own labels; tv_vs_rule_test: against the test cells labelled by the
        # same 20-NN rule (removes the rule's own bias from the comparison)
        comp_rows.append({'day': d, 'row': 'observed test cells', 'seed': 'n/a', 'n': len(te), **dict(zip(CLUSTERS, obs)),
                          'tv_vs_observed': 0.0, 'tv_vs_rule_test': tv(obs, lab_test)})
        comp_rows.append({'day': d, 'row': 'test cells labelled by the rule', 'seed': 'n/a', 'n': len(te),
                          **dict(zip(CLUSTERS, lab_test)), 'tv_vs_observed': tv(lab_test, obs), 'tv_vs_rule_test': 0.0})
        comp_rows.append({'day': d, 'row': 'training cells (own labels)', 'seed': 'n/a', 'n': len(tr),
                          **dict(zip(CLUSTERS, trc)), 'tv_vs_observed': tv(trc, obs), 'tv_vs_rule_test': tv(trc, lab_test)})
        for label, _ in ARMS:
            per = []
            for s in SEEDS:
                X = fc[(label, s, d)]
                lab = knn[d].predict(X)
                labels[f'{label}|{s}|{d}'] = np.array([CLUSTERS.index(x) for x in lab], dtype=np.int8)
                cmp_ = pd.Series(lab).value_counts(normalize=True).reindex(CLUSTERS, fill_value=0.0).to_numpy()
                per.append(cmp_)
                comp_rows.append({'day': d, 'row': label, 'seed': s, 'n': len(X), **dict(zip(CLUSTERS, cmp_)),
                                  'tv_vs_observed': tv(cmp_, obs), 'tv_vs_rule_test': tv(cmp_, lab_test)})
                dist, idx = nn1[d][1].kneighbors(X)
                placed[f'{label}|{s}|{d}|row'] = tr[idx[:, 0]].astype(np.int32)
                placed[f'{label}|{s}|{d}|dist'] = dist[:, 0].astype(np.float32)
            per = np.array(per)
            comp_rows.append({'day': d, 'row': label, 'seed': 'mean', 'n': len(X), **dict(zip(CLUSTERS, per.mean(0))),
                              'tv_vs_observed': float(np.mean([tv(x, obs) for x in per])),
                              'tv_sd': float(np.std([tv(x, obs) for x in per], ddof=1)),
                              'tv_vs_rule_test': float(np.mean([tv(x, lab_test) for x in per])),
                              **{f'sd|{c}': v for c, v in zip(CLUSTERS, per.std(0, ddof=1))}})
        log(TAG, f'day {d} labelled and placed ({time.time() - t0:.0f}s)')
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(TAB / 'A_composition.csv', index=False, float_format='%.4f')
    np.savez_compressed(OUT / 'A_placed.npz', **placed)
    np.savez_compressed(OUT / 'A_labels.npz', clusters=np.array(CLUSTERS), **labels)

    # density on the published tSNE
    dens_rows, maps = [], {}
    for d in DAYS:
        alld = np.where(np.isclose(t, d))[0]
        te = np.where((split == 'test') & np.isclose(t, d))[0]
        tr = nn1[d][0]
        rng2d = extent(tsne[alld])
        h_obs = grid_density(tsne[te], rng2d)
        maps[(d, 'observed test cells')] = h_obs
        sub = tr[matched(len(tr), N_MATCHED, f'veres|train|{d}')]
        h_ref = grid_density(tsne[sub], rng2d)
        maps[(d, 'training cells')] = h_ref
        dens_rows.append({'day': d, 'row': 'observed test cells', 'seed': 'n/a', 'n': len(te), 'tv_matched': 0.0,
                          'distinct_matched': np.nan, 'n_full': len(te), 'tv_full': 0.0, 'distinct_full': np.nan,
                          'median_nn_distance': np.nan, 'n_reference_cells': len(tr)})
        dens_rows.append({'day': d, 'row': 'training cells as forecast', 'seed': 'n/a', 'n': len(sub),
                          'tv_matched': tv(h_ref.ravel(), h_obs.ravel()), 'distinct_matched': len(sub), 'n_full': len(tr),
                          'tv_full': tv(grid_density(tsne[tr], rng2d).ravel(), h_obs.ravel()), 'distinct_full': len(tr),
                          'median_nn_distance': np.nan, 'n_reference_cells': len(tr)})
        for label, _ in ARMS:
            for s in SEEDS:
                rows = placed[f'{label}|{s}|{d}|row']
                pick = rows[matched(len(rows), N_MATCHED, f'veres|{label}|{s}|{d}')]
                h_m = grid_density(tsne[pick], rng2d)
                if s == 0:
                    maps[(d, label)] = h_m
                dens_rows.append({'day': d, 'row': label, 'seed': s, 'n': len(pick),
                                  'tv_matched': tv(h_m.ravel(), h_obs.ravel()), 'distinct_matched': len(np.unique(pick)),
                                  'n_full': len(rows), 'tv_full': tv(grid_density(tsne[rows], rng2d).ravel(), h_obs.ravel()),
                                  'distinct_full': len(np.unique(rows)),
                                  'median_nn_distance': float(np.median(placed[f'{label}|{s}|{d}|dist'])),
                                  'n_reference_cells': len(tr)})
    dens = pd.DataFrame(dens_rows)
    dens.to_csv(TAB / 'A_density.csv', index=False, float_format='%.4f')
    summ = dens[dens['seed'].astype(str).isin(['0', '1', '2'])].groupby(['day', 'row'], sort=False)[
        ['tv_matched', 'distinct_matched', 'tv_full', 'distinct_full', 'median_nn_distance']].agg(['mean', 'std'])
    summ.to_csv(TAB / 'A_density_seed_summary.csv', float_format='%.4f')

    # figures
    cols = ['observed test cells', 'training cells'] + [label for label, _ in ARMS]
    fig, axes = plt.subplots(len(DAYS), len(cols), figsize=(1.55 * len(cols), 1.55 * len(DAYS)), squeeze=False)
    for r, d in enumerate(DAYS):
        alld = np.where(np.isclose(t, d))[0]
        (x0, x1), (y0, y1) = extent(tsne[alld])
        vmax = max(maps[(d, c)].max() for c in cols)
        vmin = vmax * 1e-3
        for ci, c in enumerate(cols):
            a = axes[r, ci]
            hh = maps[(d, c)]
            a.imshow(np.log10(np.where(hh.T > 0, hh.T, np.nan)), origin='lower', extent=(x0, x1, y0, y1),
                     cmap='magma_r', vmin=np.log10(vmin), vmax=np.log10(vmax), aspect='auto', interpolation='nearest')
            a.set_facecolor('#f4f4f4')
            a.set_xticks([])
            a.set_yticks([])
            if c == 'observed test cells':
                txt = f'n = {int(dens[(dens.day == d) & (dens.row == c)].n.iloc[0]):,}'
            elif c == 'training cells':
                rr = dens[(dens.day == d) & (dens.row == 'training cells as forecast')].iloc[0]
                txt = f'TV {rr.tv_matched:.2f}'
            else:
                rr = dens[(dens.day == d) & (dens.row == c) & (dens.seed.astype(str) == '0')].iloc[0]
                txt = f'TV {rr.tv_matched:.2f} | {int(rr.distinct_matched):,}'
            a.text(0.03, 0.97, txt, transform=a.transAxes, fontsize=6.5, va='top',
                   bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.8))
            if r == 0:
                a.set_title(c.replace('Chreode ', 'Chreode\n')
                            .replace('observed test', 'observed\ntest').replace('training cells', 'training cells\n(1,238)'),
                            fontsize=7.5)
            if ci == 0:
                a.set_ylabel(f'day {d}', fontsize=8.5)
    fig.suptitle('A. Veres islets: forecasts from the day-0 test cells (seed 0) placed on their nearest training cell of the '
                 'day and drawn at its published tSNE position;\n1,238 forecasts per method (Chreode: random 1,238 of 9,904); '
                 'log10 share per bin, 60 x 60 grid; text: TV of gridded densities vs observed test cells | distinct cells '
                 'reached', fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(P2 / 'A_density.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(4, 2, figsize=(13, 13))
    order = ['observed test cells', 'test cells labelled by the rule', 'training cells (own labels)'] + \
        [label for label, _ in ARMS]
    for i, d in enumerate(DAYS):
        a = axes.flat[i]
        dd = comp[(comp['day'] == d) & (comp['seed'].astype(str).isin(['n/a', 'mean']))].set_index('row').loc[order]
        left = np.zeros(len(dd))
        for k, c in enumerate(CLUSTERS):
            v = dd[c].to_numpy()
            a.barh(range(len(dd)), v, left=left, color=CCOL[k], label=c, height=0.72)
            for j, (l_, w_) in enumerate(zip(left, v)):
                if w_ >= 0.07:
                    a.text(l_ + w_ / 2, j, f'{w_:.2f}', ha='center', va='center', fontsize=6, color='k')
            left += v
        a.set_yticks(range(len(dd)))
        a.set_yticklabels([f'{m}  ({x:.3f} | {y:.3f})' for m, x, y in zip(dd.index, dd['tv_vs_observed'],
                                                                         dd['tv_vs_rule_test'])], fontsize=7)
        a.invert_yaxis()
        a.set_xlim(0, 1)
        a.tick_params(axis='x', labelsize=7)
        a.set_title(f'day {d} (test cells n = {int(dd.loc["observed test cells", "n"]):,}; label-rule accuracy '
                    f'{checks["label_gate"]["accuracy_per_day"][str(d)]:.3f})', fontsize=8.5)
    ax = axes.flat[7]
    ax.axis('off')
    handles = [plt.Rectangle((0, 0), 1, 1, color=CCOL[k]) for k in range(len(CLUSTERS))]
    ax.legend(handles, CLUSTERS, loc='center', ncol=2, fontsize=9, frameon=False, title='Assigned_cluster')
    fig.suptitle('A. Veres islets: Assigned_cluster composition of forecasts (labels: 20 nearest training cells of the day; '
                 'methods: mean of seeds 0-2);\nin brackets, TV vs the observed test cells\' own labels | TV vs the test cells '
                 'labelled by the same rule', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(P2 / 'A_composition.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    for k, c in enumerate(CLUSTERS):
        m = cluster == c
        axes[0].scatter(tsne[m, 0], tsne[m, 1], s=0.4, color=CCOL[k], label=c, rasterized=True)
    axes[0].legend(markerscale=12, fontsize=7, frameon=False, loc='best')
    axes[0].set_title('published tSNE, all 51,274 cells, Assigned_cluster', fontsize=9)
    sc = axes[1].scatter(tsne[:, 0], tsne[:, 1], s=0.4, c=t, cmap='viridis', rasterized=True)
    cb = fig.colorbar(sc, ax=axes[1], shrink=0.8)
    cb.set_label('stage-5 day', fontsize=8)
    axes[1].set_title('published tSNE, stage-5 day', fontsize=9)
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle('A. Veres islets: orientation (published tSNE coordinates from the dataset obs)', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(P2 / 'A_tsne_overview.png', dpi=150)
    plt.close(fig)

    checks['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'A_checks.json', checks)
    print(comp[comp['seed'].astype(str).isin(['n/a', 'mean'])][['day', 'row', 'n', 'tv_vs_observed', 'tv_vs_rule_test']].round(4)
          .to_string(), flush=True)
    print(dens[dens['seed'].astype(str).isin(['n/a', '0'])][['day', 'row', 'n', 'tv_matched', 'distinct_matched',
                                                               'n_full', 'tv_full', 'distinct_full']].round(4).to_string(),
          flush=True)
    log(TAG, 'done')


if __name__ == '__main__':
    main()
