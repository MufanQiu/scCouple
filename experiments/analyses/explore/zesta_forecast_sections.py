"""Population forecast maps, question B: ZESTA zebrafish Stereo-seq (3.3 hpf -> 5.25, 10, 12, 18, 24 hpf).

1. Inputs and provenance: representation and metadata sha256 (build.json); metadata rows equal the raw Stereo-seq
   h5ad rows (bin_annotation = cell_type, spatial_x/y, time), whose published colours are used; the test split is the
   metadata 'split' column (ZESTA uses its own split; scorer sources = 3.3 hpf test bins, targets = test bins of each
   later time); the scorer's printed variance ratios are recomputed for every arm, seed and time.
2. Label rule as in A: 20 nearest training-split bins of the same time in the scorer's train-standardised scvi128;
   check = test bins recover their own cell_type (accuracy reported). Composition per time and method (seeds 0-2)
   against the observed test bins.
3. A look only: each forecast bin (seed 0; 234 per method, the model a random 234 of its 1,872) is mapped to its
   nearest observed bin of the same time (all splits, same coordinates), and the embryo section (spatial_x,
   spatial_y) is coloured by how many forecast bins land on each observed bin. The model predicts expression states,
   not positions: the position drawn is that of the nearest observed bin in state space.

The raw ZESTA Stereo-seq file (spatial_sixtime_slice_stereoseq.h5ad) is not redistributed; download it from STOmicsDB
and place it under paths.data('external', 'zesta') (python -m experiments.data.fetch_zesta).
"""
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm

from experiments.analyses.explore.forecast_inputs import (ARMS, OUT, P2, REPS, SEEDS, TAB, arm_key, env_info,
                                                           load_forecast, load_reference, log, matched, read_json,
                                                           scorer_gate, scorer_log_ratios, scorer_stats, sha, tkey, tv,
                                                           write_json)
from experiments.common import paths

TAG = 'B'
REP = REPS / 'zestaspatial'
RAW = str(paths.data('external', 'zesta', 'spatial_sixtime_slice_stereoseq.h5ad'))
TIMES = (5.25, 10.0, 12.0, 18.0, 24.0)
SOURCE_T = 3.3
N_MATCHED = 234
THREADS = int(os.environ.get('OMP_NUM_THREADS', '1'))


def raw_obs(meta):
    import anndata as ad
    a = ad.read_h5ad(RAW, backed='r')
    o = a.obs.copy()
    a.file.close()
    c = {'raw_rows': int(len(o))}
    tnum = o['time'].astype(str).str.replace('hpf', '', regex=False).astype(float).to_numpy()
    c['bin_annotation_equals_cell_type'] = bool(np.array_equal(o['bin_annotation'].astype(str).to_numpy(),
                                                               meta['cell_type'].astype(str).to_numpy()))
    c['layer_annotation_equal'] = bool(np.array_equal(o['layer_annotation'].astype(str).to_numpy(),
                                                      meta['layer_annotation'].astype(str).to_numpy()))
    c['spatial_max_abs_diff'] = float(max(np.abs(o['spatial_x'].to_numpy(float) - meta['spatial_x'].to_numpy(float)).max(),
                                          np.abs(o['spatial_y'].to_numpy(float) - meta['spatial_y'].to_numpy(float)).max()))
    c['time_equal'] = bool(np.allclose(tnum, meta['time'].to_numpy(float)))
    per = o.groupby(o['bin_annotation'].astype(str))['colors'].agg(lambda s: sorted(set(map(str, s))))
    c['one_colour_per_cell_type'] = bool(all(len(v) == 1 for v in per))
    colours = {k: v[0] for k, v in per.items()}
    c['pass'] = bool(c['bin_annotation_equals_cell_type'] and c['layer_annotation_equal'] and c['time_equal']
                     and c['spatial_max_abs_diff'] == 0.0 and c['one_colour_per_cell_type'])
    return c, colours


def main():
    from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
    t0 = time.time()
    checks = {'env': env_info()}
    build = read_json(REP / 'build.json')
    checks['metadata_sha256_ok'] = sha(REP / 'metadata.tsv') == build['metadata_sha256']
    checks['representations_sha256_ok'] = sha(REP / 'representations.npz') == build['representations_sha256']
    meta = pd.read_csv(REP / 'metadata.tsv', sep='\t')
    checks['cell_id_equals_row'] = bool(np.array_equal(meta['cell_id'].to_numpy(), np.arange(len(meta))))
    rawc, colours = raw_obs(meta)
    checks['raw_h5ad'] = rawc
    log(TAG, f'inputs: {checks}')
    if not (checks['metadata_sha256_ok'] and checks['representations_sha256_ok'] and checks['cell_id_equals_row']
            and rawc['pass']):
        write_json(TAB / 'B_checks.json', checks)
        raise SystemExit('input checks failed')
    split = meta['split'].astype(str).to_numpy()
    t = meta['time'].astype(float).to_numpy()
    ctype = meta['cell_type'].astype(str).to_numpy()
    xy = meta[['spatial_x', 'spatial_y']].to_numpy(float)
    with np.load(REP / 'representations.npz') as z:
        Z = z['scvi128'].astype(np.float32)
    mu, sd = scorer_stats(Z, split)
    with np.load(REP / 'metric_standardization.npz') as z:
        checks['scorer_stats_vs_metric_standardization_max_abs'] = {'mean': float(np.abs(z['mean'] - mu[0]).max()),
                                                                     'std': float(np.abs(z['std'] - sd[0]).max())}
    Zs = ((Z - mu) / sd).astype(np.float32)
    counts = pd.crosstab(t, split)
    checks['split_counts'] = {f'{d:g}': {s: int(counts.loc[d, s]) for s in counts.columns} for d in counts.index}
    ref, ref_rec = load_reference('zesta')
    checks['scorer_real_cells_equal_training_bins'] = {
        f'{d:g}': bool(np.array_equal(ref[tkey(d)], Z[(split == 'train') & np.isclose(t, d)])) for d in TIMES}

    provenance, fc = {}, {}
    for label, key in ARMS:
        for s in SEEDS:
            raw = load_forecast('zesta', key, s, provenance)
            for d in TIMES:
                fc[(label, s, d)] = ((raw[tkey(d)] - mu) / sd).astype(np.float32)
    checks['forecast_files'] = provenance
    checks['forecast_rows_per_time'] = {label: int(fc[(label, 0, TIMES[0])].shape[0]) for label, _ in ARMS}
    targets = {float(d): Zs[np.isclose(t, d) & (split == 'test')] for d in TIMES}
    std_by_name = {(arm_key('zesta', key), s, float(d)): fc[(label, s, d)] for label, key in ARMS for s in SEEDS
                   for d in TIMES}
    for s in SEEDS:
        for d in TIMES:
            std_by_name[('real_cells', s, float(d))] = ((ref[tkey(d)] - mu) / sd).astype(np.float32)
    gate_s = scorer_gate('zesta', targets, std_by_name, scorer_log_ratios('zesta'))
    pd.DataFrame(gate_s.pop('rows')).to_csv(TAB / 'B_scorer_gate.csv', index=False)
    checks['scorer_variance_ratio_gate'] = gate_s
    log(TAG, f'scorer gate: {gate_s}')
    write_json(TAB / 'B_checks.json', checks)
    if not gate_s['pass']:
        raise SystemExit('scorer provenance gate failed')

    # label rule and gate
    knn, gate_rows, test_pred = {}, [], {}
    for d in (SOURCE_T,) + TIMES:
        tr = np.where((split == 'train') & np.isclose(t, d))[0]
        te = np.where((split == 'test') & np.isclose(t, d))[0]
        model = KNeighborsClassifier(n_neighbors=20, n_jobs=THREADS).fit(Zs[tr], ctype[tr])
        pred = model.predict(Zs[te])
        gate_rows.append({'time': d, 'n_train_reference': len(tr), 'n_test': len(te),
                          'n_cell_types_present': int(len(np.unique(ctype[np.isclose(t, d)]))),
                          'accuracy': float(np.mean(pred == ctype[te]))})
        if d in TIMES:
            knn[d] = model
            test_pred[d] = pred
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(TAB / 'B_label_gate.csv', index=False, float_format='%.4f')
    w = gate[gate['time'] > SOURCE_T]
    checks['label_gate'] = {'accuracy_targets_pooled': float((w['accuracy'] * w['n_test']).sum() / w['n_test'].sum()),
                            'accuracy_per_time': {f'{a:g}': round(b, 4) for a, b in zip(gate['time'], gate['accuracy'])},
                            'rule': '20 nearest training-split bins of the same time, train-standardised scvi128'}
    log(TAG, f'label gate: {checks["label_gate"]}')

    # composition
    comp_rows, types_at = [], {}
    for d in TIMES:
        te = np.where((split == 'test') & np.isclose(t, d))[0]
        tr = np.where((split == 'train') & np.isclose(t, d))[0]
        types = sorted(np.unique(ctype[np.isclose(t, d)]), key=lambda c: -np.sum(ctype[np.isclose(t, d)] == c))
        types_at[d] = types

        def frac(labels):
            return pd.Series(labels).value_counts(normalize=True).reindex(types, fill_value=0.0).to_numpy()
        obs = frac(ctype[te])
        lt = frac(test_pred[d])
        base = {'time': d}
        # tv_vs_observed: against the test bins' own labels; tv_vs_rule_test: against the test bins labelled by the same
        # 20-NN rule (removes the rule's own bias from the comparison)
        comp_rows.append({**base, 'row': 'observed test bins', 'seed': 'n/a', 'n': len(te), **dict(zip(types, obs)),
                          'tv_vs_observed': 0.0, 'tv_vs_rule_test': tv(obs, lt)})
        comp_rows.append({**base, 'row': 'test bins labelled by the rule', 'seed': 'n/a', 'n': len(te),
                          **dict(zip(types, lt)), 'tv_vs_observed': tv(lt, obs), 'tv_vs_rule_test': 0.0})
        trc = frac(ctype[tr])
        comp_rows.append({**base, 'row': 'training bins (own labels)', 'seed': 'n/a', 'n': len(tr),
                          **dict(zip(types, trc)), 'tv_vs_observed': tv(trc, obs), 'tv_vs_rule_test': tv(trc, lt)})
        for label, _ in ARMS:
            per = []
            for s in SEEDS:
                cmp_ = frac(knn[d].predict(fc[(label, s, d)]))
                per.append(cmp_)
                comp_rows.append({**base, 'row': label, 'seed': s, 'n': len(fc[(label, s, d)]), **dict(zip(types, cmp_)),
                                  'tv_vs_observed': tv(cmp_, obs), 'tv_vs_rule_test': tv(cmp_, lt)})
            per = np.array(per)
            comp_rows.append({**base, 'row': label, 'seed': 'mean', 'n': len(fc[(label, 0, d)]),
                              **dict(zip(types, per.mean(0))), 'tv_vs_observed': float(np.mean([tv(x, obs) for x in per])),
                              'tv_sd': float(np.std([tv(x, obs) for x in per], ddof=1)),
                              'tv_vs_rule_test': float(np.mean([tv(x, lt) for x in per]))})
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(TAB / 'B_composition.csv', index=False, float_format='%.4f')

    # nearest observed bin of the same time (all splits) and counts per bin
    sec_rows, hits = [], {}
    for d in TIMES:
        allb = np.where(np.isclose(t, d))[0]
        nn = NearestNeighbors(n_neighbors=1, n_jobs=THREADS).fit(Zs[allb])
        for label, _ in ARMS:
            for s in SEEDS:
                X = fc[(label, s, d)]
                dist, idx = nn.kneighbors(X)
                rows = allb[idx[:, 0]]
                for kind, pick in (('matched', matched(len(rows), N_MATCHED, f'zesta|{label}|{s}|{d}')),
                                   ('full', np.arange(len(rows)))):
                    if kind == 'full' and len(rows) == N_MATCHED:
                        continue
                    r_ = rows[pick]
                    cnt = np.bincount(np.searchsorted(allb, r_), minlength=len(allb))
                    top = np.sort(cnt)[::-1]
                    sec_rows.append({'time': d, 'row': label, 'seed': s, 'kind': kind, 'n': len(r_),
                                     'n_bins_section': len(allb), 'distinct_bins_hit': int((cnt > 0).sum()),
                                     'share_bins_hit': float((cnt > 0).mean()), 'max_count': int(cnt.max()),
                                     'share_on_top10_bins': float(top[:10].sum() / len(r_)),
                                     'median_nn_distance': float(np.median(dist[pick, 0]))})
                    if s == 0 and kind == 'matched':
                        hits[(d, label)] = cnt
    sec = pd.DataFrame(sec_rows)
    sec.to_csv(TAB / 'B_sections.csv', index=False, float_format='%.4f')
    np.savez_compressed(OUT / 'B_hits_seed0_matched.npz', **{f'{d:g}|{k}': v for (d, k), v in hits.items()})

    # figures: sections
    labels = [label for label, _ in ARMS]
    # counts from 1 (orange) to the row maximum (near black), visible on the grey section
    cmap_counts = ListedColormap(plt.get_cmap('inferno_r')(np.linspace(0.3, 0.97, 256)))
    ncol = 1 + len(labels) + 1
    fig, axes = plt.subplots(len(TIMES), ncol, figsize=(1.75 * ncol, 1.9 * len(TIMES)), squeeze=False,
                             gridspec_kw={'width_ratios': [1] * (ncol - 1) + [1.3]})
    for r, d in enumerate(TIMES):
        allb = np.where(np.isclose(t, d))[0]
        P = xy[allb]
        vmax = max(hits[(d, k)].max() for k in labels)
        a = axes[r, 0]
        for c in types_at[d]:
            m = ctype[allb] == c
            a.scatter(P[m, 0], P[m, 1], s=1.2, color=colours[c], linewidths=0, rasterized=True)
        a.set_ylabel(f'{d:g} hpf', fontsize=8.5)
        for ci, k in enumerate(labels, start=1):
            a = axes[r, ci]
            cnt = hits[(d, k)]
            a.scatter(P[:, 0], P[:, 1], s=1.2, color='#e3e3e3', linewidths=0, rasterized=True)
            m = cnt > 0
            o = np.argsort(cnt[m])
            sc = a.scatter(P[m][o, 0], P[m][o, 1], s=3.5, c=cnt[m][o], cmap=cmap_counts,
                           norm=LogNorm(vmin=1, vmax=max(vmax, 2)), linewidths=0, rasterized=True)
            rr = sec[(sec.time == d) & (sec.row == k) & (sec.seed == 0) & (sec.kind == 'matched')].iloc[0]
            a.text(0.02, 0.02, f'{int(rr.distinct_bins_hit)} bins | max {int(rr.max_count)}', transform=a.transAxes,
                   fontsize=6, va='bottom')
        for ci in range(ncol - 1):
            a = axes[r, ci]
            a.set_aspect('equal')
            a.set_xticks([])
            a.set_yticks([])
            if r == 0:
                a.set_title('observed bins,\ncell type' if ci == 0 else labels[ci - 1].replace('Chreode ', 'Chreode\n'),
                            fontsize=7.5)
        la = axes[r, -1]
        la.axis('off')
        handles = [plt.Line2D([0], [0], marker='o', ls='', color=colours[c], markersize=4) for c in types_at[d]]
        la.legend(handles, types_at[d], loc='upper left', bbox_to_anchor=(0.0, 0.72), fontsize=4.6, frameon=False,
                  ncol=1 if len(handles) <= 12 else 2, handletextpad=0.2, columnspacing=0.5, borderaxespad=0)
        cax = la.inset_axes([0.0, 0.84, 0.6, 0.06])
        cb = fig.colorbar(sc, cax=cax, orientation='horizontal')
        cb.ax.tick_params(labelsize=5)
        cb.ax.xaxis.set_label_position('top')
        cb.set_label(f'forecast bins per observed bin (row max {vmax})', fontsize=5)
    fig.suptitle('B. ZESTA: each forecast bin (seed 0; 234 per method, Chreode a random 234 of 1,872) mapped to its '
                 'nearest observed bin of the same time in state space;\nsection (spatial_x, spatial_y as stored) coloured by '
                 'the number of forecast bins per observed bin (grey = none). The model predicts states, not positions.',
                 fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(P2 / 'B_sections.png', dpi=150)
    plt.close(fig)

    order = ['observed test bins', 'test bins labelled by the rule', 'training bins (own labels)'] + labels
    fig, axes = plt.subplots(len(TIMES), 1, figsize=(13, 3.3 * len(TIMES)))
    for a, d in zip(axes, TIMES):
        types = types_at[d]
        dd = comp[(comp['time'] == d) & (comp['seed'].astype(str).isin(['n/a', 'mean']))].set_index('row').loc[order]
        left = np.zeros(len(dd))
        for c in types:
            v = dd[c].fillna(0).to_numpy()
            a.barh(range(len(dd)), v, left=left, color=colours[c], label=c, height=0.72)
            for j, (l_, w_) in enumerate(zip(left, v)):
                if w_ >= 0.08:
                    a.text(l_ + w_ / 2, j, f'{w_:.2f}', ha='center', va='center', fontsize=5.8, color='k')
            left += v
        a.set_yticks(range(len(dd)))
        a.set_yticklabels([f'{m}  ({x:.3f} | {y:.3f})' for m, x, y in zip(dd.index, dd['tv_vs_observed'],
                                                                         dd['tv_vs_rule_test'])], fontsize=7)
        a.invert_yaxis()
        a.set_xlim(0, 1)
        a.tick_params(axis='x', labelsize=7)
        acc = checks['label_gate']['accuracy_per_time'][f'{d:g}']
        a.set_title(f'{d:g} hpf (test bins n = {int(dd.loc["observed test bins", "n"])}; label-rule accuracy {acc:.3f})',
                    fontsize=8.5)
        a.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), fontsize=5.8, frameon=False,
                 ncol=1 if len(types) <= 14 else 2)
    fig.suptitle('B. ZESTA: cell-type composition of forecasts (labels: 20 nearest training bins of the same time; methods: '
                 'mean of seeds 0-2);\nin brackets, TV vs the observed test bins\' own labels | TV vs the test bins labelled '
                 'by the same rule', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(P2 / 'B_composition.png', dpi=150)
    plt.close(fig)

    checks['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'B_checks.json', checks)
    print(comp[comp['seed'].astype(str).isin(['n/a', 'mean'])][['time', 'row', 'n', 'tv_vs_observed', 'tv_vs_rule_test']].round(4)
          .to_string(), flush=True)
    print(sec[(sec.seed == 0)].round(4).to_string(), flush=True)
    log(TAG, 'done')


if __name__ == '__main__':
    main()
