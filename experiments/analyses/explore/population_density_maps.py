"""Map analysis C: every method's 64 samples pooled over the 939 day-2 test progenitors (seed 0) at day 4 and day 6,
placed on SPRING (spring_placement), as density maps beside the observed test-split cells of that day; and the
pooled fate-class composition (saved classifications, seeds 0-2) against the observed test cells' composition.

Density: 2-D histogram on a 60 x 60 grid over the SPRING extent of all cells of that day, normalised to 1; shown as
log10 share per bin. TV(density) = 0.5 * sum |share_method - share_observed| over the grid. Reference row: the train
reference cells of that day (the only positions a placed sample can take) treated as a forecast.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.analyses.explore.spring_inputs import CLASSES, CLASS_COLORS, OUT, P1, TAB, composition, tv, write_json

PLACED = ('round 0', 'round 2', 'PRESCIENT', 'PI-SDE', 'OT-CFM')
COMP = PLACED + ('scDiffEq',)
NB = 60


def main():
    pl = np.load(OUT / 'C_placed.npz')
    cells = np.load(OUT / 'cells.npz')
    sp, t, split, coarse, ref = cells['spring'], cells['time'], cells['split'], cells['coarse'], cells['ref_rows']
    dens_rows, comp_rows = [], []
    fig, axes = plt.subplots(2, 1 + len(PLACED), figsize=(2.6 * (1 + len(PLACED)), 5.6), squeeze=False)
    for r, day in enumerate((4, 6)):
        allday = np.where(np.isclose(t, day))[0]
        obs = np.where(np.isclose(t, day) & (split == 'test'))[0]
        ref_d = ref[np.isclose(t[ref], day)]
        lo, hi = sp[allday].min(0), sp[allday].max(0)
        rng = [[lo[0], hi[0]], [lo[1], hi[1]]]

        def hist(rows):
            h, _, _ = np.histogram2d(sp[rows, 0], sp[rows, 1], bins=NB, range=rng)
            return h / h.sum()
        h_obs = hist(obs)
        h = {'observed test cells': h_obs}
        for m in PLACED:
            rows = pl[f'{m}|{day}|row']
            h[m] = hist(rows)
            dens_rows.append({'day': day, 'method': m, 'n_samples': len(rows), 'tv_density_vs_observed': tv(h[m].ravel(), h_obs.ravel()),
                              'distinct_reference_cells_hit': int(len(np.unique(rows))),
                              'share_of_reference_cells_hit': len(np.unique(rows)) / len(ref_d),
                              'median_nn_distance': float(np.median(pl[f'{m}|{day}|dist'])),
                              'grid_bins_with_mass': int((h[m] > 0).sum())})
        dens_rows.append({'day': day, 'method': 'train reference cells (as forecast)', 'n_samples': len(ref_d),
                          'tv_density_vs_observed': tv(hist(ref_d).ravel(), h_obs.ravel()),
                          'distinct_reference_cells_hit': len(ref_d), 'share_of_reference_cells_hit': 1.0,
                          'median_nn_distance': np.nan, 'grid_bins_with_mass': int((hist(ref_d) > 0).sum())})
        dens_rows.append({'day': day, 'method': 'observed test cells', 'n_samples': len(obs), 'tv_density_vs_observed': 0.0,
                          'distinct_reference_cells_hit': np.nan, 'share_of_reference_cells_hit': np.nan,
                          'median_nn_distance': np.nan, 'grid_bins_with_mass': int((h_obs > 0).sum())})
        vmax = max(v.max() for v in h.values())
        vmin = vmax * 1e-4
        for c, (name, hh) in enumerate(h.items()):
            a = axes[r, c]
            img = np.log10(np.where(hh.T > 0, hh.T, np.nan))
            im = a.imshow(img, origin='lower', extent=(lo[0], hi[0], lo[1], hi[1]), cmap='magma_r',
                          vmin=np.log10(vmin), vmax=np.log10(vmax), aspect='auto', interpolation='nearest')
            a.set_facecolor('#f4f4f4')
            a.set_xticks([])
            a.set_yticks([])
            if name == 'observed test cells':
                txt = f'n = {len(obs):,}'
            else:
                dr = [x for x in dens_rows if x['day'] == day and x['method'] == name][0]
                txt = f'TV {dr["tv_density_vs_observed"]:.2f} | {dr["distinct_reference_cells_hit"]:,} cells'
            a.text(0.03, 0.97, txt, transform=a.transAxes, fontsize=7, va='top')
            if r == 0:
                a.set_title(name, fontsize=8.5)
            if c == 0:
                a.set_ylabel(f'day {day}', fontsize=9)
        cb = fig.colorbar(im, ax=axes[r, :].tolist(), shrink=0.8, pad=0.01)
        cb.set_label('log10 share per bin', fontsize=7)
        cb.ax.tick_params(labelsize=6.5)

        # composition
        obs_comp = np.bincount(coarse[obs], minlength=len(CLASSES)) / len(obs)
        comp_rows.append({'day': day, 'method': 'observed test cells', 'seed': 'n/a', **dict(zip(CLASSES, obs_comp)),
                          'tv_vs_observed': 0.0})
        ref_comp = np.bincount(coarse[ref_d], minlength=len(CLASSES)) / len(ref_d)
        comp_rows.append({'day': day, 'method': 'train reference cells', 'seed': 'n/a', **dict(zip(CLASSES, ref_comp)),
                          'tv_vs_observed': tv(ref_comp, obs_comp)})
        for m in COMP:
            per = []
            for s in (0, 1, 2):
                cmp_ = composition(m, s, day).mean(0)
                per.append(cmp_)
                comp_rows.append({'day': day, 'method': m, 'seed': s, **dict(zip(CLASSES, cmp_)),
                                  'tv_vs_observed': tv(cmp_, obs_comp)})
            per = np.array(per)
            comp_rows.append({'day': day, 'method': m, 'seed': 'mean', **dict(zip(CLASSES, per.mean(0))),
                              'tv_vs_observed': float(np.mean([tv(x, obs_comp) for x in per])),
                              **{f'sd|{c}': v for c, v in zip(CLASSES, per.std(0, ddof=1))}})
    fig.suptitle('C. LARRY in vitro: 64 samples x 939 day-2 test progenitors (seed 0) placed on SPRING, beside the '
                 'observed test-split cells of the same day (60 x 60 grid; TV = total variation of the gridded densities)',
                 fontsize=8.5)
    fig.savefig(P1 / 'C_density.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    dens = pd.DataFrame(dens_rows)
    dens.to_csv(TAB / 'C_density.csv', index=False, float_format='%.4f')
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(TAB / 'C_composition.csv', index=False, float_format='%.4f')

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9))   # own y labels per day (each carries its TV values)
    order = ['observed test cells', 'train reference cells'] + list(COMP)
    for a, day in zip(axes, (4, 6)):
        d = comp[(comp['day'] == day) & (comp['seed'].astype(str).isin(['n/a', 'mean']))].set_index('method').loc[order]
        left = np.zeros(len(d))
        for k, c in enumerate(CLASSES):
            v = d[c].to_numpy()
            a.barh(range(len(d)), v, left=left, color=CLASS_COLORS[k], label=c, height=0.7)
            for i, (l_, w_) in enumerate(zip(left, v)):
                if w_ >= 0.06:
                    a.text(l_ + w_ / 2, i, f'{w_:.2f}', ha='center', va='center', fontsize=6.5, color='w')
            left += v
        a.set_yticks(range(len(d)))
        a.set_yticklabels([f'{m}  (TV {tv_:.3f})' for m, tv_ in zip(d.index, d['tv_vs_observed'])], fontsize=7.5)
        a.invert_yaxis()
        a.set_xlim(0, 1)
        a.set_title(f'day {day}: pooled fate-class composition (methods: mean of seeds 0-2)', fontsize=8.5)
        a.tick_params(axis='x', labelsize=7)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc='lower center', ncol=6, fontsize=7.5, frameon=False)
    fig.suptitle('C. Composition of 64 x 939 pooled samples (saved 20-NN classifications) vs observed test-split '
                 'cells; TV vs observed in brackets', fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(P1 / 'C_composition.png', dpi=150)
    plt.close(fig)
    write_json(TAB / 'C_summary.json', {'density': dens_rows, 'grid_bins': NB})
    print(dens.round(4).to_string(), flush=True)
    print(comp[comp['seed'].astype(str).isin(['n/a', 'mean'])].round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()
