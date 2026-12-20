"""Map analysis A: contact sheet of 24 progenitors and the total variation (TV) of their samples to the clonal relatives.

Selection rule (fixed before plotting): among the 250 day-6 scored day-2 test progenitors, stratum by the clone's
day-6 relatives (both neutrophil and monocyte >= 1; neutrophil only; monocyte only; neither); within a stratum the
largest clones first (number of day-6 relatives), ties by source index; 6 per stratum.
Columns: day-6 clonal relatives; round 0 (placed by spring_placement); round 2, PRESCIENT, PI-SDE, OT-CFM, WOT (the
fate figure's placements in fig3c-points-all.csv.gz, seed 0). All 64 day-6 samples are drawn.
TV = 0.5 * sum |samples' coarse fate fractions - relatives' relative counts| at day 6, per progenitor and method.
Seed 0 from the 64 drawn samples (WOT: its 64 draws; also its full transport-row composition); 3-seed mean from the
saved classifications (labels of the model's samples, baseline class fractions).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from experiments.analyses.explore.spring_inputs import (CLASSES, CLASS_COLORS, INP, K, OUT, STRATA, TAB, P1, composition,
                                                         read_json, scored_table, tv, write_json)

SHEET_METHODS = ('round 0', 'round 2', 'PRESCIENT', 'PI-SDE', 'OT-CFM', 'WOT')
TV_METHODS = ('round 0', 'round 2', 'PRESCIENT', 'PI-SDE', 'OT-CFM', 'scDiffEq', 'WOT')
RECORDED_NAME = {'round 2': 'D1-r2', 'PRESCIENT': 'PRESCIENT', 'PI-SDE': 'PI-SDE', 'OT-CFM': 'OT-CFM',
              'scDiffEq': 'scDiffEq', 'WOT': 'WOT'}


def main():
    df = scored_table()
    sc = df[df['scored_day6']].copy()
    pts = pd.read_csv(INP / 'fig3c-points-all.csv.gz')
    pts['pos'] = pts['example'].str.replace('source-', '', regex=False).astype(int)
    r0 = pd.read_csv(OUT / 'A_round0_points.csv.gz')
    r0['pos'] = r0['example'].str.replace('source-', '', regex=False).astype(int)
    sj = read_json(INP / 'fig3c-sources-all.json')
    cls_index = {c: i for i, c in enumerate(CLASSES)}
    checks = {}

    # relatives in the recorded points equal the truth counts at day 6
    rel6 = pts[(pts['layer'] == 'relative') & (pts['day'] == 6)]
    cnt = np.zeros((len(df), len(CLASSES)), int)
    for p_, c_ in zip(rel6['pos'], rel6['coarse']):
        cnt[p_, cls_index[c_]] += 1
    truth_cnt = df[[f'count_day6_{c}' for c in CLASSES]].to_numpy()
    idx = sc['index'].to_numpy()
    checks['relatives_day6_equal_truth_counts'] = bool(np.array_equal(cnt[idx], truth_cnt[idx]))
    q = truth_cnt / np.maximum(truth_cnt.sum(1, keepdims=True), 1)

    # seed-0 compositions of the 64 day-6 samples
    comp0 = {}
    for m in TV_METHODS:
        c = np.full((len(df), len(CLASSES)), np.nan)
        if m == 'round 0':
            d = r0[r0['day'] == 6]
        else:
            d = pts[(pts['layer'] == 'predicted') & (pts['method'] == RECORDED_NAME[m]) & (pts['day'] == 6)]
        tmp = np.zeros((len(df), len(CLASSES)))
        for p_, c_ in zip(d['pos'], d['coarse']):
            tmp[p_, cls_index[c_]] += 1
        c[idx] = tmp[idx] / K
        comp0[m] = c
    # cross-check with the saved classifications (seed 0)
    checks['seed0_points_vs_saved_classifications_max_abs'] = {
        m: float(np.abs(comp0[m][idx] - composition(m, 0, 6)[idx]).max()) for m in TV_METHODS if m != 'WOT'}
    wot_full = np.full((len(df), len(CLASSES)), np.nan)
    for k, v in sj['examples'].items():
        wot_full[int(k.split('-')[1])] = v['rows']['WOT']['day6']['composition_coarse_distribution']

    rec = sc[['index', 'metadata_row', 'clone', 'clone_unit_day6', 'stratum', 'n_rel_d6']].copy()
    for m in TV_METHODS:
        rec[f'tv_s0|{m}'] = tv(comp0[m][idx], q[idx])
    rec['tv_full_row|WOT'] = tv(wot_full[idx], q[idx])
    for m in TV_METHODS:
        if m == 'WOT':
            continue
        rec[f'tv_3seed|{m}'] = np.mean([tv(composition(m, s, 6)[idx], q[idx]) for s in (0, 1, 2)], axis=0)
    rec.to_csv(TAB / 'A_tv_per_progenitor.csv', index=False, float_format='%.4f')

    rows = []
    for st in ('all',) + STRATA:
        d = rec if st == 'all' else rec[rec['stratum'] == st]
        for col in [c for c in rec.columns if c.startswith('tv_')]:
            x = d[col].to_numpy()
            rows.append({'stratum': st, 'n_progenitors': len(d), 'n_clones': d['clone'].nunique(),
                         'measure': col.split('|')[0], 'method': col.split('|')[1], 'mean': x.mean(),
                         'median': np.median(x), 'q25': np.quantile(x, 0.25), 'q75': np.quantile(x, 0.75)})
    summ = pd.DataFrame(rows)
    summ.to_csv(TAB / 'A_tv_by_stratum.csv', index=False, float_format='%.4f')

    # selection
    sel = []
    for st in STRATA:
        d = sc[sc['stratum'] == st].sort_values(['n_rel_d6', 'index'], ascending=[False, True]).head(6)
        sel.append(d)
    sel = pd.concat(sel)
    out_sel = sel[['index', 'metadata_row', 'clone', 'stratum', 'n_rel_d6'] + [f'count_day6_{c}' for c in CLASSES]].copy()
    for m in TV_METHODS:
        out_sel[f'tv_s0|{m}'] = rec.set_index('index').loc[sel['index'], f'tv_s0|{m}'].to_numpy()
    out_sel.to_csv(TAB / 'A_selection.csv', index=False, float_format='%.4f')
    checks['selection'] = {'n': len(sel), 'per_stratum_available': sc['stratum'].value_counts().to_dict(),
                           'clones_with_two_selected_progenitors': int(sel['clone'].duplicated().sum())}

    # distinct placed cells per progenitor (day 6, seed 0): all 250 and the 24 selected
    dist_rows = []
    for m in SHEET_METHODS:
        if m == 'round 0':
            d = r0[r0['day'] == 6]
        else:
            d = pts[(pts['layer'] == 'predicted') & (pts['method'] == RECORDED_NAME[m]) & (pts['day'] == 6)]
        n_cells = d.groupby('pos')['row'].nunique()
        for what, ids in (('all 250', idx), ('24 selected', sel['index'].to_numpy())):
            x = n_cells.loc[ids].to_numpy()
            dist_rows.append({'method': m, 'set': what, 'min': int(x.min()), 'median': float(np.median(x)),
                              'max': int(x.max()), 'mean': float(x.mean())})
    pd.DataFrame(dist_rows).to_csv(TAB / 'A_distinct_cells.csv', index=False, float_format='%.2f')

    # contact sheet
    bg = np.load(INP / 'fig3c-background.npz')['day6_spring']
    lo, hi = bg.min(0), bg.max(0)
    pad = 0.04 * (hi - lo)
    ext = (lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1])
    H, xe, ye = np.histogram2d(bg[:, 0], bg[:, 1], bins=200, range=[[ext[0], ext[1]], [ext[2], ext[3]]])
    bgimg = np.log1p(H.T)
    cols = ('relatives',) + SHEET_METHODS
    titles = {'relatives': 'Clonal relatives\n(day 6)', 'round 0': 'Round 0', 'round 2': 'Round 2', 'PRESCIENT': 'PRESCIENT',
              'PI-SDE': 'PI-SDE', 'OT-CFM': 'OT-CFM', 'WOT': 'WOT\n(64 draws)'}
    nr, nc = len(sel), len(cols)
    fig, axes = plt.subplots(nr, nc, figsize=(1.45 * nc + 1.9, 1.3 * nr + 0.9), squeeze=False)
    fig.subplots_adjust(left=1.9 / (1.45 * nc + 1.9), right=0.995, top=1 - 0.75 / (1.3 * nr + 0.9),
                        bottom=0.15 / (1.3 * nr + 0.9), wspace=0.04, hspace=0.06)
    rel_all = pts[pts['layer'] == 'relative']
    src_layer = pts[pts['layer'] == 'source']
    for r, (_, srow) in enumerate(sel.iterrows()):
        pos = int(srow['index'])
        sxy = src_layer[src_layer['pos'] == pos][['x', 'y']].to_numpy()[0]
        for c, col in enumerate(cols):
            ax = axes[r, c]
            ax.imshow(bgimg, extent=ext, origin='lower', cmap='Greys', vmin=0, vmax=bgimg.max() * 2.2,
                      aspect='auto', interpolation='nearest')
            if col == 'relatives':
                d = rel_all[(rel_all['pos'] == pos) & (rel_all['day'] == 6)]
                txt = f'n = {len(d)}'
            elif col == 'round 0':
                d = r0[(r0['pos'] == pos) & (r0['day'] == 6)]
                txt = f'TV {rec.set_index("index").loc[pos, "tv_s0|round 0"]:.2f}'
            else:
                d = pts[(pts['layer'] == 'predicted') & (pts['method'] == RECORDED_NAME[col]) & (pts['pos'] == pos)
                        & (pts['day'] == 6)]
                txt = f'TV {rec.set_index("index").loc[pos, f"tv_s0|{col}"]:.2f}'
            if col != 'relatives':
                txt += f' | {d[["x", "y"]].drop_duplicates().shape[0]} cells'
            colors = [CLASS_COLORS[cls_index[x]] for x in d['coarse']]
            ax.scatter(d['x'], d['y'], s=7, c=colors, alpha=0.65, linewidths=0)
            ax.scatter([sxy[0]], [sxy[1]], marker='*', s=40, c='k', linewidths=0)
            ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=6.5, va='top', ha='left')
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[col], fontsize=8)
            if c == 0:
                comp = ', '.join(f'{CLASSES[k].split("/")[0][:5]} {int(srow[f"count_day6_{CLASSES[k]}"])}'
                                 for k in range(len(CLASSES)) if srow[f'count_day6_{CLASSES[k]}'] > 0)
                ax.set_ylabel(f'{srow["stratum"]}\nsource {pos}, clone {int(srow["clone"])}\n{comp}', fontsize=6.3,
                              rotation=0, ha='right', va='center', labelpad=4)
    handles = [Line2D([], [], marker='o', ls='', color=CLASS_COLORS[k], label=CLASSES[k], markersize=5)
               for k in range(len(CLASSES))]
    handles.append(Line2D([], [], marker='*', ls='', color='k', label='day-2 source', markersize=7))
    fig.legend(handles=handles, loc='upper center', ncol=7, fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.55, 1 - 0.05 / (1.3 * nr + 0.9)))
    fig.suptitle('A. LARRY in vitro, day-6 samples on SPRING (seed 0): 24 progenitors, 6 per stratum of day-6 relatives '
                 '(largest clones first). TV = total variation of fate composition vs relatives.', fontsize=8,
                 y=1 - 0.28 / (1.3 * nr + 0.9), x=0.55)
    fig.savefig(P1 / 'A_contact_sheet.png', dpi=150)
    plt.close(fig)

    # TV by stratum
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), sharey=True)
    for a, st in zip(axes, ('all',) + STRATA):
        d = rec if st == 'all' else rec[rec['stratum'] == st]
        data = [d[f'tv_s0|{m}'].to_numpy() for m in TV_METHODS]
        a.boxplot(data, widths=0.6, showfliers=False, medianprops={'color': 'k'})
        for i, x in enumerate(data):
            jit = np.random.default_rng(i).uniform(-0.18, 0.18, len(x))
            a.scatter(np.full(len(x), i + 1) + jit, x, s=3, alpha=0.35, c='#555555', linewidths=0)
            a.scatter([i + 1], [x.mean()], marker='D', s=18, c='#d62728', zorder=3)
        three = [d[f'tv_3seed|{m}'].mean() if f'tv_3seed|{m}' in d else np.nan for m in TV_METHODS]
        a.scatter(np.arange(1, len(TV_METHODS) + 1) + 0.3, three, marker='>', s=18, c='#1f77b4', zorder=3)
        a.set_xticks(range(1, len(TV_METHODS) + 1))
        a.set_xticklabels(TV_METHODS, rotation=45, ha='right', fontsize=7.5)
        a.set_title(f'{st} (n = {len(d)} progenitors, {d["clone"].nunique()} clones)', fontsize=8)
        a.tick_params(axis='y', labelsize=7.5)
    axes[0].set_ylabel('TV, samples vs day-6 relatives', fontsize=8)
    fig.legend(handles=[Line2D([], [], marker='D', ls='', color='#d62728', label='mean, seed 0'),
                        Line2D([], [], marker='>', ls='', color='#1f77b4', label='mean of 3 seeds')],
               loc='upper right', fontsize=7.5, frameon=False)
    fig.suptitle('A. Total variation between the 64 samples\' fate composition and the clonal relatives\' (day 6), '
                 'by stratum of relatives', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(P1 / 'A_tv_by_stratum.png', dpi=150)
    plt.close(fig)
    write_json(TAB / 'A_sheet_checks.json', checks)
    print(checks, flush=True)
    print(summ[summ['measure'] == 'tv_s0'].pivot(index='method', columns='stratum', values='mean').round(3), flush=True)


if __name__ == '__main__':
    main()
