"""Landscape analyses, plots and summary tables (CPU, after landscape_inference and decoded_marker_genes). Exploratory
plots, not manuscript figures; tables/A_landscape_summary.json carries the reported numbers.

A_landscape_eps0.png      U(z, 4, 0) on SPRING, rounds 2 and 0 x days 2, 4, 6 (U minus its median over the drawn cells)
B_markers_by_class.png    marker genes x fate classes: decoded samples (rounds 2, 0), observed day-6 cells decoded / measured
B_gate2.png               check 2: per-gene correlation of decoded with measured expression, day-6 test cells
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import TwoSlopeNorm            # noqa: E402

from experiments.analyses.explore.landscape_inputs import (CLASSES, OUT, P3, TAB, log, metadata, read_json,  # noqa: E402
                                                            spring_and_gate, write_json)

DPI = 150
SHORT = {'Undifferentiated': 'Undif', 'Neutrophil': 'Neu', 'Monocyte': 'Mo', 'Baso/Mast/Eos': 'Baso/Mast/Eos',
         'Meg/Erythroid': 'Meg/Ery', 'Lymphoid/DC': 'Lymph/DC'}


def centered(u):
    return u - np.median(u)


def scatter_u(ax, xy, u, vmax, title, order_seed=0, s=1.5, cmap='RdYlBu_r', vmin=None):
    rng = np.random.default_rng(order_seed)
    o = rng.permutation(len(u))
    sc = ax.scatter(xy[o, 0], xy[o, 1], c=u[o], s=s, cmap=cmap,
                    norm=TwoSlopeNorm(0.0, -vmax if vmin is None else vmin, vmax), lw=0, rasterized=True)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')
    return sc


def landscape_plots(L, bg_xy, bg_day, summary):
    days = (2.0, 4.0, 6.0)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.4), constrained_layout=True)
    for r, (key, name) in enumerate((('U_round2_eps0', 'Round 2'), ('U_round0_eps0', 'Round 0'))):
        u = centered(L[key])
        vmin, vmax = float(np.quantile(u, 0.01)), float(np.quantile(u, 0.99))
        for c, d in enumerate(days):
            ax = axes[r, c]
            ax.scatter(bg_xy[bg_day == d, 0], bg_xy[bg_day == d, 1], s=0.3, c='#e6e6e6', lw=0, rasterized=True)
            sel = L['day'] == d
            sc = scatter_u(ax, L['spring'][sel], u[sel], vmax,
                           f'{name}, day {int(d)}: {int(sel.sum()):,} cells ({int((sel & L["is_test"]).sum()):,} test)',
                           vmin=vmin)
        cb = fig.colorbar(sc, ax=axes[r].tolist(), shrink=0.85)
        cb.set_label(f'{name}: U minus median; colour from the 1st ({vmin:.2f})\nto the 99th percentile ({vmax:.2f}), '
                     'white at the median', fontsize=8)
    fig.suptitle('Learned potential U(z, Delta = 4 days, eps = 0) of observed cells on the published SPRING layout '
                 '(all test cells + 20,000 others; grey: all cells of the day; each round on its own scale)', fontsize=10)
    fig.savefig(P3 / 'A_landscape_eps0.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def landscape_summary(L):
    out = {}
    for key in ('U_round2_eps0', 'U_round0_eps0', 'U_round2_epsNeu', 'U_round2_epsMo'):
        u = centered(L[key])
        rec = {'iqr_all_cells': float(np.quantile(u, 0.75) - np.quantile(u, 0.25)),
               'median_by_day': {f'day{int(d)}': float(np.median(u[L['day'] == d])) for d in (2.0, 4.0, 6.0)}}
        d6 = L['day'] == 6.0
        rec['median_by_class_day6'] = {CLASSES[c]: {'n': int((d6 & (L['coarse'] == c)).sum()),
                                                    'median': float(np.median(u[d6 & (L['coarse'] == c)]))
                                                    if (d6 & (L['coarse'] == c)).sum() else None}
                                       for c in range(len(CLASSES))}
        d4 = L['day'] == 4.0
        rec['median_by_class_day4'] = {CLASSES[c]: float(np.median(u[d4 & (L['coarse'] == c)]))
                                       for c in range(len(CLASSES)) if (d4 & (L['coarse'] == c)).sum() >= 20}
        from scipy.stats import spearmanr
        rec['spearman_with_day'] = float(spearmanr(u, L['day'])[0])
        out[key] = rec
    from scipy.stats import spearmanr
    out['spearman_round2_vs_round0_eps0'] = float(spearmanr(L['U_round2_eps0'], L['U_round0_eps0'])[0])
    out['spearman_round2_eps0_vs_epsNeu'] = float(spearmanr(L['U_round2_eps0'], L['U_round2_epsNeu'])[0])
    out['spearman_round2_eps0_vs_epsMo'] = float(spearmanr(L['U_round2_eps0'], L['U_round2_epsMo'])[0])
    out['spearman_round2_epsNeu_vs_epsMo'] = float(spearmanr(L['U_round2_epsNeu'], L['U_round2_epsMo'])[0])
    dd = centered(L['U_round2_epsNeu']) - centered(L['U_round2_epsMo'])
    d6 = L['day'] == 6.0
    out['epsNeu_minus_epsMo_median_by_class_day6'] = {
        CLASSES[c]: float(np.median(dd[d6 & (L['coarse'] == c)])) for c in range(len(CLASSES))
        if (d6 & (L['coarse'] == c)).sum() >= 20}
    return out


def heat(ax, M, row_labels, col_labels, title, vmin=0, vmax=1, cmap='viridis'):
    masked = np.ma.masked_invalid(M)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad('#f0f0f0')
    im = ax.imshow(masked, aspect='auto', cmap=cm, vmin=vmin, vmax=vmax, interpolation='nearest')
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=60, ha='right', fontsize=7)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=7)
    ax.set_title(title, fontsize=8)
    return im


def marker_plots(genes_df):
    cm = pd.read_csv(TAB / 'B_class_means.csv')
    genes = [g for g in genes_df.loc[genes_df['slot'] >= 0, 'gene']]
    groups = dict(zip(genes_df['gene'], genes_df['group']))
    sources = ('round 2 samples, decoded', 'round 0 samples, decoded', 'observed day-6 test cells, decoded',
               'observed day-6 test cells, measured')
    min_n = 20
    blocks = []
    for s in sources:
        d = cm[cm['source'] == s]
        M = np.full((len(genes), len(CLASSES)), np.nan)
        n = np.zeros(len(CLASSES), dtype=int)
        for j, c in enumerate(CLASSES):
            dc = d[d['class'] == c].set_index('gene')
            n[j] = int(dc['n'].iloc[0]) if len(dc) else 0
            if n[j] >= min_n:
                M[:, j] = np.log1p(dc.loc[genes, 'mean_cp10k'].to_numpy())
        blocks.append((s, M, n))
    allv = np.concatenate([b[1] for b in blocks], axis=1)
    gmax = np.nanmax(allv, axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 4, figsize=(17, 7.5), sharey=True)
    rows = [f'{g} ({groups[g].split()[0]})' for g in genes]
    for ax, (s, M, n) in zip(axes, blocks):
        im = heat(ax, M / gmax, rows, [f'{SHORT[c]} ({n[j]:,})' for j, c in enumerate(CLASSES)], s)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.7, pad=0.01).set_label(
        'log1p(mean CP10k) / its maximum over all columns of the gene', fontsize=8)
    fig.suptitle('Marker genes by fate class (day 6): decoded samples (saved 20-NN labels) beside observed day-6 '
                 f'test cells; grey = class with < {min_n} samples or cells; column label: class (n)', fontsize=10)
    fig.savefig(P3 / 'B_markers_by_class.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def b_summary(genes_df):
    """Numbers behind the B plots: agreement of decoded class means with observed class means (log1p mean CP10k)."""
    cm = pd.read_csv(TAB / 'B_class_means.csv')
    genes = [g for g in genes_df.loc[genes_df['slot'] >= 0, 'gene']]

    def block(src):
        d = cm[cm['source'] == src]
        M = d.pivot(index='gene', columns='class', values='mean_cp10k').loc[genes, list(CLASSES)]
        n = d.groupby('class')['n'].first().reindex(list(CLASSES))
        return np.log1p(M.to_numpy()), n.to_numpy()
    out = {'classes': list(CLASSES), 'min_n': 20}
    obs_m, n_obs = block('observed day-6 test cells, measured')
    obs_d, _ = block('observed day-6 test cells, decoded')
    for src in ('round 2 samples, decoded', 'round 0 samples, decoded', 'observed day-6 test cells, decoded'):
        M, n = block(src)
        rec = {'n_per_class': n.tolist()}
        for ref_name, R in (('vs observed measured', obs_m), ('vs observed decoded', obs_d)):
            ok = (n >= 20) & (n_obs >= 20)
            a, b = M[:, ok].ravel(), R[:, ok].ravel()
            arg = [bool(np.argmax(M[i, ok]) == np.argmax(R[i, ok])) for i in range(len(genes))]
            rec[ref_name] = {'classes_used': [c for c, k in zip(CLASSES, ok) if k],
                             'pearson_all_gene_class_pairs': float(np.corrcoef(a, b)[0, 1]),
                             'genes_with_same_top_class': int(sum(arg)), 'genes': len(genes),
                             'genes_with_other_top_class': [g for g, k in zip(genes, arg) if not k]}
        out[src] = rec
    write_json(TAB / 'B_summary.json', out)


def gate2_plot(g2):
    a = pd.DataFrame(g2['per_gene_null_batch']).set_index('gene')
    b = pd.DataFrame(g2['per_gene_leaf21']).set_index('gene')
    cls = g2['class_means_null_batch']['per_gene_pearson_across_classes']
    genes = list(a.index)
    x = np.arange(len(genes))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(x - 0.3, a['pearson_log1p'], 0.2, label='cells: Pearson, log1p CP10k (null-batch decode)')
    ax.bar(x - 0.1, a['spearman'], 0.2, label='cells: Spearman (null-batch decode)')
    ax.bar(x + 0.1, b['pearson_log1p'], 0.2, label='cells: Pearson, log1p (Weinreb-leaf decode)')
    ax.bar(x + 0.3, [cls[g] for g in genes], 0.2, label='class means: Pearson across classes (null batch)')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{g}\n{a.loc[g, "detected_share"]:.2f}' for g in genes], fontsize=7)
    ax.set_ylabel('correlation, decoded vs measured')
    ax.axhline(0, c='k', lw=0.6)
    ax.legend(fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.18))
    ax.set_title(f'Gate 2: encode-decode round trip of {g2["cells"]:,} observed day-6 test cells (second line under '
                 'each gene: share of cells with >= 1 measured molecule)', fontsize=9)
    fig.savefig(P3 / 'B_gate2.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def main():
    meta = metadata()
    sp = spring_and_gate(meta)
    day = meta['time'].astype(float).to_numpy()
    with np.load(OUT / 'A_landscape.npz') as z:
        L = {k: z[k] for k in z.files}
    summary = landscape_summary(L)
    write_json(TAB / 'A_landscape_summary.json', summary)
    landscape_plots(L, sp, day, summary)
    log('A plots done')
    genes_df = pd.read_csv(TAB / 'B_genes.csv')
    marker_plots(genes_df)
    gate2_plot(read_json(TAB / 'B_gate2.json')['gate2'])
    b_summary(genes_df)
    log('B plots done')


if __name__ == '__main__':
    main()
