"""Map analysis B: per-progenitor calibrated information gain (IG) of round 0 and round 2 at day 6.

Metric (the reported calibrated IG): per scored source and seed,
IG = CE(q, prior) - CE(q, p) = sum_c q_c (log p_c - log prior_c), q = the clone's relative day-6 counts
(truth-weinreb.csv q_day6_*), p = the calibrated distribution (weinreb-dist-day6.npz <row>|<seed>|calibrated),
prior = truth.json weinreb_prior.day6.prior_hat. Row value = mean over the clone units (clone_unit_day6) of the mean
over the unit's sources, then mean over seeds 0-2. Check: both rows within 0.001 of the registered figure values
(values_subset.json fate_ig_day6) before any per-progenitor value is used. Gain = round 2 minus round 0, per
progenitor, seed-averaged.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr

from experiments.analyses.explore.spring_inputs import CLASSES, INP, P1, STRATA, TAB, read_json, scored_table, write_json

ROWS = {'round 0': 'L-e', 'round 2': 'D1-r2-L3'}
VALUES_KEY = {'round 0': 'L-e', 'round 2': 'D1-r2'}
STRATUM_COLORS = {'both Neu and Mo': '#6a3d9a', 'Neu only': '#1f77b4', 'Mo only': '#d62728', 'neither': '#7f7f7f'}
N_BOOT, BOOT_SEED = 2000, 20261024


def unit_mean(values, units, mask):
    """Mean over clone units of the mean over the unit's sources (sources selected by mask)."""
    u = units[mask]
    v = values[mask]
    uniq = np.unique(u)
    return float(np.mean([v[u == x].mean() for x in uniq])), len(uniq)


def main():
    z = np.load(INP / 'weinreb-dist-day6.npz')
    if tuple(str(c) for c in z['classes']) != CLASSES:
        raise SystemExit('class order differs')
    prior = np.asarray(read_json(INP / 'truth.json')['weinreb_prior']['day6']['prior_hat'], float)
    vals = read_json(INP / 'values_subset.json')['fate_ig_day6']
    df = scored_table()
    sc = df['scored_day6'].to_numpy()
    q = df[[f'q_day6_{c}' for c in CLASSES]].to_numpy()
    units = df['clone_unit_day6'].to_numpy()
    ig = {}
    gate = {}
    for name, row in ROWS.items():
        per_seed = []
        for s in (0, 1, 2):
            p = z[f'{row}|{s}|calibrated'].astype(np.float64)
            v = np.full(len(df), np.nan)
            v[sc] = (q[sc] * (np.log(p[sc]) - np.log(prior))).sum(1)
            per_seed.append(v)
        per_seed = np.array(per_seed)
        ig[name] = per_seed
        seed_vals = [unit_mean(per_seed[s], units, sc)[0] for s in (0, 1, 2)]
        mine = float(np.mean(seed_vals))
        ref = vals[VALUES_KEY[name]]['ig']
        gate[name] = {'row': row, 'values_json_score_row': vals[VALUES_KEY[name]]['score_row'],
                      'clone_unit_mean': mine, 'values_json': ref['value'], 'abs_diff': abs(mine - ref['value']),
                      'per_seed_mine': seed_vals, 'per_seed_values_json': ref.get('per_seed'),
                      'per_seed_max_abs_diff': float(np.max(np.abs(np.array(seed_vals) - np.array(ref['per_seed'])))),
                      'plain_mean_over_250_progenitors_and_seeds': float(np.nanmean(per_seed[:, sc])),
                      'n_clone_units': unit_mean(per_seed[0], units, sc)[1], 'n_progenitors': int(sc.sum())}
    gate['pass'] = bool(all(gate[n]['abs_diff'] <= 0.001 for n in ROWS))
    write_json(TAB / 'B_gate.json', gate)
    print(gate, flush=True)
    if not gate['pass']:
        raise SystemExit('gate B failed; no per-progenitor value is used')

    d = df[sc].copy()
    for name in ROWS:
        for s in (0, 1, 2):
            d[f'ig_{name}_s{s}'] = ig[name][s][sc]
        d[f'ig_{name}'] = ig[name][:, sc].mean(0)
    d['gain'] = d['ig_round 2'] - d['ig_round 0']
    keep = ['index', 'metadata_row', 'clone', 'clone_unit_day6', 'stratum', 'n_rel_d6', 'dpt_day2', 'cd34_norm',
            'cd34_detected', 'cd34_smooth', 'cd34_smooth_high', 'spring_x', 'spring_y'] + \
        [c for c in d.columns if c.startswith('ig_')] + ['gain']
    d[keep].to_csv(TAB / 'B_per_progenitor.csv', index=False, float_format='%.5f')

    # summaries with clone-unit bootstrap
    u = d['clone_unit_day6'].to_numpy()
    uniq = np.unique(u)
    members = {x: np.where(u == x)[0] for x in uniq}
    rng = np.random.default_rng(BOOT_SEED)
    boots = [rng.choice(uniq, size=len(uniq), replace=True) for _ in range(N_BOOT)]

    def unit_weighted(mask, col='gain'):
        v = d[col].to_numpy()
        um = [v[members[x][mask[members[x]]]].mean() for x in uniq if mask[members[x]].any()]
        return float(np.mean(um)), len(um)

    def boot_ci(stat):
        out = []
        for b in boots:
            idx = np.concatenate([members[x] for x in b])
            out.append(stat(idx))
        return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]

    all_mask = np.ones(len(d), bool)
    summary = {'gain_clone_unit_mean': unit_weighted(all_mask)[0],
               'gain_plain_mean': float(d['gain'].mean()), 'gain_median': float(d['gain'].median()),
               'share_progenitors_gain_positive': float((d['gain'] > 0).mean()),
               'n_progenitors': len(d), 'n_clone_units': len(uniq)}
    for cov in ('dpt_day2', 'cd34_smooth', 'cd34_norm'):
        x, y = d[cov].to_numpy(), d['gain'].to_numpy()
        rho = spearmanr(x, y).statistic
        ci = boot_ci(lambda idx: spearmanr(x[idx], y[idx]).statistic)
        summary[f'spearman_gain_vs_{cov}'] = {'rho': float(rho), 'ci95_clone_bootstrap': ci}
        for name in ROWS:
            summary[f'spearman_ig_{name}_vs_{cov}'] = float(spearmanr(x, d[f'ig_{name}'].to_numpy()).statistic)
    strat = {}
    for st in STRATA:
        m = (d['stratum'] == st).to_numpy()
        val, nu = unit_weighted(m)

        def stat(idx, m=m):
            v = d['gain'].to_numpy()
            sub = idx[m[idx]]
            return float(v[sub].mean()) if len(sub) else np.nan
        strat[st] = {'n_progenitors': int(m.sum()), 'n_clone_units': nu, 'gain_clone_unit_mean': val,
                     'gain_plain_mean': float(d['gain'][m].mean()),
                     'gain_plain_mean_ci95_clone_bootstrap': boot_ci(stat),
                     'ig_round0_clone_unit_mean': unit_weighted(m, 'ig_round 0')[0],
                     'ig_round2_clone_unit_mean': unit_weighted(m, 'ig_round 2')[0]}
    summary['by_stratum'] = strat
    terc = np.quantile(d['dpt_day2'], [1 / 3, 2 / 3])
    lab = np.digitize(d['dpt_day2'], terc)
    summary['by_dpt_tercile'] = {
        name: {'dpt_range': [float(d['dpt_day2'][lab == k].min()), float(d['dpt_day2'][lab == k].max())],
               'n_progenitors': int((lab == k).sum()), 'gain_clone_unit_mean': unit_weighted(lab == k)[0],
               'ig_round0_clone_unit_mean': unit_weighted(lab == k, 'ig_round 0')[0],
               'ig_round2_clone_unit_mean': unit_weighted(lab == k, 'ig_round 2')[0]}
        for k, name in enumerate(('early', 'middle', 'late'))}
    det = d['cd34_detected'].to_numpy() > 0
    summary['by_cd34_detected'] = {f'detected={int(k)}': {'n_progenitors': int((det == k).sum()),
                                                          'gain_clone_unit_mean': unit_weighted(det == k)[0]}
                                   for k in (True, False)}
    write_json(TAB / 'B_summary.json', summary)
    print(summary, flush=True)

    # covariate panels
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.7))
    col = [STRATUM_COLORS[s] for s in d['stratum']]
    for a, cov, lab_ in ((axes[0], 'dpt_day2', 'diffusion pseudotime of the day-2 progenitor (dpt_day2)'),
                         (axes[1], 'cd34_smooth', 'Cd34, smoothed over SPRING neighbours (cd34_smooth)')):
        x = d[cov].to_numpy()
        a.scatter(x, d['gain'], s=9, c=col, alpha=0.75, linewidths=0)
        qs = np.quantile(x, np.linspace(0, 1, 11))
        b = np.clip(np.digitize(x, qs[1:-1]), 0, 9)
        a.plot([x[b == k].mean() for k in range(10)], [d['gain'][b == k].mean() for k in range(10)], '-o', c='k', ms=3,
               lw=1, label='decile means')
        a.axhline(0, c='#999999', lw=0.7)
        s_ = summary[f'spearman_gain_vs_{cov}']
        a.set_title(f'gain vs {cov}: Spearman {s_["rho"]:.2f} [{s_["ci95_clone_bootstrap"][0]:.2f}, '
                    f'{s_["ci95_clone_bootstrap"][1]:.2f}]', fontsize=8)
        a.set_xlabel(lab_, fontsize=8)
        a.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel('IG gain per progenitor, round 2 - round 0 (nats)', fontsize=8)
    a = axes[2]
    data = [d['gain'][d['stratum'] == st].to_numpy() for st in STRATA]
    a.boxplot(data, widths=0.6, showfliers=False, medianprops={'color': 'k'})
    for i, x in enumerate(data):
        jit = np.random.default_rng(i).uniform(-0.18, 0.18, len(x))
        a.scatter(np.full(len(x), i + 1) + jit, x, s=6, alpha=0.5, c=STRATUM_COLORS[STRATA[i]], linewidths=0)
        a.scatter([i + 1], [strat[STRATA[i]]['gain_clone_unit_mean']], marker='D', s=20, c='k', zorder=3)
    a.axhline(0, c='#999999', lw=0.7)
    a.set_xticks(range(1, 5))
    a.set_xticklabels([f'{st}\n(n={strat[st]["n_progenitors"]})' for st in STRATA], fontsize=7)
    a.set_title('gain by stratum of day-6 relatives (diamond: clone-unit mean)', fontsize=8)
    a = axes[3]
    a.scatter(d['ig_round 0'], d['ig_round 2'], s=9, c=col, alpha=0.75, linewidths=0)
    lim = [min(d['ig_round 0'].min(), d['ig_round 2'].min()), max(d['ig_round 0'].max(), d['ig_round 2'].max())]
    a.plot(lim, lim, c='#999999', lw=0.7)
    a.set_xlabel('IG round 0 (nats, mean of 3 seeds)', fontsize=8)
    a.set_ylabel('IG round 2', fontsize=8)
    a.set_title('per-progenitor IG, round 2 vs round 0', fontsize=8)
    for a in axes:
        a.tick_params(labelsize=7)
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=s) for s, c in STRATUM_COLORS.items()]
    fig.legend(handles=handles, loc='upper right', fontsize=7, frameon=False, ncol=4)
    fig.suptitle(f'B. LARRY in vitro day 6: per-progenitor calibrated IG gain of self-coupling (250 progenitors, '
                 f'{len(uniq)} clones; gate passed: {gate["round 0"]["clone_unit_mean"]:.4f} / '
                 f'{gate["round 2"]["clone_unit_mean"]:.4f} vs values.json)', fontsize=9, x=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(P1 / 'B_gain_covariates.png', dpi=150)
    plt.close(fig)

    # SPRING maps
    bg = np.load(INP / 'fig3a-background.npz')['day2_spring']
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    lim = float(np.nanpercentile(np.abs(np.concatenate([d['ig_round 0'], d['ig_round 2'], d['gain']])), 97))
    for a, colname, title in ((axes[0], 'ig_round 0', 'IG round 0'), (axes[1], 'ig_round 2', 'IG round 2'),
                              (axes[2], 'gain', 'gain = round 2 - round 0')):
        a.scatter(bg[:, 0], bg[:, 1], s=0.3, c='#dddddd', linewidths=0, rasterized=True)
        o = np.argsort(np.abs(d[colname].to_numpy()))
        sca = a.scatter(d['spring_x'].to_numpy()[o], d['spring_y'].to_numpy()[o], c=d[colname].to_numpy()[o], s=16,
                        cmap='RdBu_r', norm=TwoSlopeNorm(0, -lim, lim), linewidths=0.2, edgecolors='k')
        a.set_title(f'{title} (nats per relative; colour clipped at +/-{lim:.2f})', fontsize=8.5)
        a.set_xticks([])
        a.set_yticks([])
        plt.colorbar(sca, ax=a, shrink=0.7)
    fig.suptitle('B. Per-progenitor IG on the day-2 SPRING layout (250 scored day-6 progenitors, mean of 3 seeds; '
                 'grey: all day-2 cells)', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(P1 / 'B_gain_spring.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
