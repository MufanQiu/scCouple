"""One-step update decomposition, questions B and C: information gain per group of test clones (CPU; main-chain
exports only, no model).

Per-progenitor calibrated IG at day 6 exactly as per_progenitor_information_gain: IG = sum_c q_c (log p_c - log
prior_c) per scored source and seed, q = truth-weinreb.csv q_day6_*, p = weinreb-dist-day6.npz <row>|<seed>|calibrated,
prior = truth.json weinreb_prior.day6.prior_hat; rows round 0 and round 2 of the main chain; gain = round 2 - round 0.
Per clone unit (clone_unit_day6, the bootstrap unit of the fate scores): mean over the unit's sources of the
seed-averaged values.

The interval code is copied from the fate metrics (fate.clone_fate_metrics): bootstrap_weights (clone multiplicities,
default_rng(20260924), 2,000 resamples, the same resamples for every row: paired) and paired_clone_test (mean of
per-clone differences, percentile interval, normal-approximation p). Subsets follow the maturity diagnostic of the
self-coupling diagnostics: fresh bootstrap_weights(len(members)) with the same default seed inside each subset, members
sorted by clone position.

Checks: B1 the clone-unit means of both rows equal the registered fate_ig.day6 values; B2 the overall paired test equals
the registered round 2 minus round 0 contrast of the calibrated IG (estimate and interval).

B: gain by the clone's day-6 relatives -- the strata of the SPRING maps (both Neu and Mo: Neu >= 1 and Mo >= 1; Neu
only; Mo only; neither) and the dominant fate (the class with the largest day-6 relative count; ties listed as their own
group).
C: the maturity terciles of the fate splits reproduced by the maturity diagnostic's definition: the 230 test clones
ordered by the mean dpt_day2 of their scored sources (stable sort), np.array_split into 3 (77 / 77 / 76), clone-mean
gain per tercile, bootstrap within each tercile; compared with the registered fate_splits.terciles.day6.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.analyses.explore.landscape_inputs import CLASSES, log, read_json, write_json
from experiments.analyses.explore.update_terms_inputs import INP, P1_INP, P4, TAB

ROWS = {'round 0': 'L-e', 'round 2': 'D1-r2-L3'}
VALUES_KEY = {'round 0': 'L-e', 'round 2': 'D1-r2'}
N_BOOT, BOOT_SEED = 2000, 20260924                 # N_BOOT, BOOT_SEED of fate.clone_fate_metrics
STRATA = ('both Neu and Mo', 'Neu only', 'Mo only', 'neither')
TERCILES = ('early (low pseudotime)', 'middle', 'late (high pseudotime)')


# ---------------------------------------------------------------- copied from fate.clone_fate_metrics
def bootstrap_weights(n_clones, n_boot=N_BOOT, seed=BOOT_SEED):
    """Clone multiplicities of each bootstrap resample (the same resamples for every row: paired)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clones, size=(n_boot, n_clones))
    weights = np.zeros((n_boot, n_clones), dtype=np.float64)
    np.add.at(weights, (np.repeat(np.arange(n_boot), n_clones), draws.ravel()), 1.0)
    return weights


def normal_sf(x):
    from math import erfc, sqrt
    return 0.5 * erfc(x / sqrt(2.0))


def paired_clone_test(diff, weights):
    """Paired clone-level statistic: mean of per-clone differences, bootstrap interval and p-value."""
    diff = np.asarray(diff, dtype=np.float64)
    n = diff.shape[0]
    estimate = float(diff.mean())
    boot = weights @ diff / n
    se = float(boot.std(ddof=1))
    low, high = (float(x) for x in np.quantile(boot, [0.025, 0.975]))
    if se > 0:
        p = min(1.0, 2.0 * normal_sf(abs(estimate) / se))
    else:
        p = 1.0 if estimate == 0 else 0.0
    return {'estimate': estimate, 'ci95': [low, high], 'se': se, 'p': p, 'n_clones': int(n)}


def one_sided(t):
    """The fate scoring's one_sided: p of 'difference > 0' from the bootstrap standard error."""
    if t['se'] > 0:
        return float(normal_sf(t['estimate'] / t['se']))
    return 0.0 if t['estimate'] > 0 else 1.0
# ----------------------------------------------------------------------------------------------------------------------


def per_clone(values, pos, n):
    return np.bincount(pos, weights=values, minlength=n) / np.bincount(pos, minlength=n)


def main():
    z = np.load(P1_INP / 'weinreb-dist-day6.npz')
    if tuple(str(c) for c in z['classes']) != CLASSES:
        raise SystemExit('class order differs')
    prior = np.asarray(read_json(P1_INP / 'truth.json')['weinreb_prior']['day6']['prior_hat'], float)
    vals1 = read_json(P1_INP / 'values_subset.json')['fate_ig_day6']
    vals4 = read_json(INP / 'values_subset_f1_f13.json')
    tru = pd.read_csv(P1_INP / 'truth-weinreb.csv')
    sc = tru['scored_day6'].to_numpy().astype(bool)
    d = tru[sc].reset_index(drop=True)
    q = d[[f'q_day6_{c}' for c in CLASSES]].to_numpy()
    pos = d['clone_unit_day6'].to_numpy().astype(np.int64)
    n = int(pos.max()) + 1
    if sorted(np.unique(pos)) != list(range(n)):
        raise SystemExit('clone units are not 0..n-1')
    out = {'n_progenitors': int(len(d)), 'n_clone_units': n, 'bootstrap': {'n_boot': N_BOOT, 'seed': BOOT_SEED}}

    # per-progenitor IG (pass 1's formula), per seed and seed-averaged
    ig, ig_seed = {}, {}
    for name, row in ROWS.items():
        per = []
        for s in (0, 1, 2):
            p = z[f'{row}|{s}|calibrated'].astype(np.float64)[sc]
            per.append((q * (np.log(p) - np.log(prior))).sum(1))
        ig_seed[name] = np.array(per)
        ig[name] = ig_seed[name].mean(0)
    gain = ig['round 2'] - ig['round 0']
    gain_seed = ig_seed['round 2'] - ig_seed['round 0']

    # check B1: clone-unit row means against the registered fate_ig.day6 (per seed, then mean over seeds)
    gate = {}
    for name in ROWS:
        mine = float(np.mean([per_clone(ig_seed[name][s], pos, n).mean() for s in range(3)]))
        ref = vals1[VALUES_KEY[name]]['ig']['value']
        gate[name] = {'clone_unit_mean': mine, 'values_json': ref, 'abs_diff': abs(mine - ref)}
    # check B2: the overall paired test against the registered round 2 minus round 0 contrast
    W = bootstrap_weights(n)
    gc = per_clone(gain, pos, n)
    t = paired_clone_test(gc, W)
    f1 = vals4['fate_contrasts.calibrated_ig.round2_minus_round0']
    gate['round 2 - round 0'] = {'mine': t, 'p_one_sided': one_sided(t), 'values_json': f1,
                                 'abs_diff_estimate': abs(t['estimate'] - f1['value']),
                                 'abs_diff_ci95': [abs(a - b) for a, b in zip(t['ci95'], f1['ci95'])],
                                 'abs_diff_p_one_sided': abs(one_sided(t) - f1['p_one_sided'])}
    # tolerance 1e-6: the distribution export stores the calibrated probabilities the scorer used (pass 1 matched the
    # row means to < 1e-9); the achieved differences are written next to the verdict
    gate['tolerance'] = 1e-6
    gate['pass'] = bool(gate['round 0']['abs_diff'] < 1e-6 and gate['round 2']['abs_diff'] < 1e-6
                        and gate['round 2 - round 0']['abs_diff_estimate'] < 1e-6
                        and max(gate['round 2 - round 0']['abs_diff_ci95']) < 1e-6)
    out['gates'] = gate
    log(f'gates {gate}')
    if not gate['pass']:
        write_json(TAB / 'B_gain_groups.json', out)
        raise SystemExit('gate B failed')

    # clone attributes (constant within a clone unit: checked)
    cnt = d[[f'count_day6_{c}' for c in CLASSES]].to_numpy()
    for j in range(len(CLASSES)):
        if np.any(per_clone(cnt[:, j].astype(float), pos, n)[pos] != cnt[:, j]):
            raise SystemExit('relative counts differ within a clone unit')
    ccnt = np.zeros((n, len(CLASSES)), np.int64)
    ccnt[pos] = cnt
    neu, mo = ccnt[:, CLASSES.index('Neutrophil')], ccnt[:, CLASSES.index('Monocyte')]
    stratum = np.where((neu >= 1) & (mo >= 1), STRATA[0], np.where(neu >= 1, STRATA[1],
                                                                  np.where(mo >= 1, STRATA[2], STRATA[3])))
    top = ccnt.max(1, keepdims=True)
    is_top = ccnt == top
    n_top = is_top.sum(1)
    dominant = np.array([CLASSES[int(np.argmax(r))] if k == 1 else
                         'tie: ' + ' = '.join(CLASSES[j] for j in np.where(r)[0])
                         for r, k in zip(is_top, n_top)], dtype=object)
    n_src = np.bincount(pos, minlength=n)
    ig_c = {k: per_clone(v, pos, n) for k, v in ig.items()}
    gs_c = np.stack([per_clone(gain_seed[s], pos, n) for s in range(3)])

    def group_stats(mask):
        members = np.sort(np.where(mask)[0])
        w = bootstrap_weights(len(members))
        t_ = paired_clone_test(gc[members], w)
        return {'n_clones': int(len(members)), 'n_progenitors': int(n_src[members].sum()),
                'gain': t_['estimate'], 'ci95': t_['ci95'], 'se': t_['se'], 'p_two_sided': t_['p'],
                'p_one_sided': one_sided(t_), 'per_seed': [float(gs_c[s][members].mean()) for s in range(3)],
                'ig_round0': float(ig_c['round 0'][members].mean()), 'ig_round2': float(ig_c['round 2'][members].mean())}

    out['B_by_stratum'] = {st: group_stats(stratum == st) for st in STRATA}
    dom_names = [c for c in CLASSES if (dominant == c).any()] + sorted({x for x in dominant if x.startswith('tie')})
    out['B_by_dominant_fate'] = {k: group_stats(dominant == k) for k in dom_names}
    is_tie = np.array([x.startswith('tie') for x in dominant])
    if is_tie.any():
        out['B_by_dominant_fate']['tie (any two or more classes)'] = group_stats(is_tie)
    out['B_dominant_rule'] = ('dominant fate = the class with the largest day-6 relative count of the clone (counts of '
                              'truth-weinreb.csv count_day6_*); clones with two or more classes at the maximum are '
                              'listed as a tie group')
    out['B_stratum_by_dominant'] = pd.crosstab(pd.Series(stratum, name='stratum'),
                                               pd.Series(dominant, name='dominant')).to_dict()
    log(f'B by stratum {out["B_by_stratum"]}')
    log(f'B by dominant fate {out["B_by_dominant_fate"]}')

    # C: the fate splits' maturity terciles by the maturity diagnostic's definition
    dpt = d['dpt_day2'].to_numpy().astype(np.float64)
    clone_d = per_clone(dpt, pos, n)
    order = np.argsort(clone_d, kind='stable')
    thirds = np.array_split(order, 3)
    ref13 = vals4['fate_splits.terciles.day6']
    cterc = {}
    tercile_of_clone = np.empty(n, dtype=object)
    for name, members in zip(TERCILES, thirds):
        members = np.sort(members)
        tercile_of_clone[members] = name
        w = bootstrap_weights(len(members))
        t_ = paired_clone_test(gc[members], w)
        rr = ref13[name]
        r_diff = rr['diff']['round 2 - round 0']
        levels = {k: paired_clone_test(ig_c[k][members], w) for k in ('round 0', 'round 2')}
        cterc[name] = {
            'n_clones': int(len(members)), 'n_progenitors': int(n_src[members].sum()),
            'clone_mean_pseudotime_range': [float(clone_d[members].min()), float(clone_d[members].max())],
            'mean_pseudotime': float(clone_d[members].mean()),
            'gain': t_['estimate'], 'ci95': t_['ci95'], 'se': t_['se'], 'p_two_sided': t_['p'],
            'p_one_sided': one_sided(t_), 'per_seed': [float(gs_c[s][members].mean()) for s in range(3)],
            'ig_round0': levels['round 0']['estimate'], 'ig_round0_ci95': levels['round 0']['ci95'],
            'ig_round2': levels['round 2']['estimate'], 'ig_round2_ci95': levels['round 2']['ci95'],
            'values_json': {'n_clones': rr['n_clones'], 'mean_pseudotime': rr['mean_pseudotime']['value'],
                            'gain': r_diff['value'], 'ci95': r_diff['ci95'], 'se': r_diff['se'], 'p': r_diff['p'],
                            'p_one_sided': r_diff['p_one_sided'], 'ig_round0': rr['ig']['round 0']['value'],
                            'ig_round0_ci95': rr['ig']['round 0']['ci95'], 'ig_round2': rr['ig']['round 2']['value'],
                            'ig_round2_ci95': rr['ig']['round 2']['ci95']}}
        c = cterc[name]
        v = c['values_json']
        c['abs_diff'] = {'gain': abs(c['gain'] - v['gain']), 'ci95': max(abs(a - b) for a, b in zip(c['ci95'], v['ci95'])),
                         'se': abs(c['se'] - v['se']), 'p': abs(c['p_two_sided'] - v['p']),
                         'mean_pseudotime': abs(c['mean_pseudotime'] - v['mean_pseudotime']),
                         'ig_round0': abs(c['ig_round0'] - v['ig_round0']),
                         'ig_round2': abs(c['ig_round2'] - v['ig_round2']),
                         'ig_ci95': max(max(abs(a - b) for a, b in zip(c['ig_round0_ci95'], v['ig_round0_ci95'])),
                                        max(abs(a - b) for a, b in zip(c['ig_round2_ci95'], v['ig_round2_ci95'])))}
        c['n_clones_equal'] = c['n_clones'] == v['n_clones']
    out['C_terciles_R47'] = cterc
    out['C_definition'] = ('cell set: the 250 scored day-2 test progenitors of the 230 day-6 test clones; pseudotime: '
                           'dpt_day2 of truth-weinreb.csv (scanpy diffusion pseudotime over every day-2 cell of the '
                           's2xe training view, R47 root rule); aggregation: per clone unit the mean dpt_day2 of its '
                           'scored sources, clones sorted (stable) and split by np.array_split into 3 (77 / 77 / 76); '
                           'statistic: mean over the tercile clones of the per-clone seed-averaged IG difference; '
                           'interval: bootstrap_weights(len(tercile), 2000, 20260924) within each tercile')
    out['C_match_tolerance'] = 1e-6
    out['C_match'] = bool(all(c['n_clones_equal'] and c['abs_diff']['gain'] < 1e-6 and c['abs_diff']['ci95'] < 1e-6
                              and c['abs_diff']['mean_pseudotime'] < 1e-9 for c in cterc.values()))
    # pass 1's definition for comparison: terciles of the 250 progenitors by their own dpt_day2
    cuts = np.quantile(dpt, [1 / 3, 2 / 3])
    lab = np.digitize(dpt, cuts)
    out['C_pass1_progenitor_terciles'] = {
        name: {'n_progenitors': int((lab == k).sum()),
               'gain_clone_unit_mean': float(np.mean([gain[(lab == k) & (pos == u)].mean()
                                                      for u in np.unique(pos[lab == k])]))}
        for k, name in enumerate(TERCILES)}
    # how the two assignments differ: progenitors whose own tercile differs from their clone's tercile
    prog_terc_r47 = tercile_of_clone[pos]
    prog_terc_p1 = np.array([TERCILES[k] for k in lab], dtype=object)
    out['C_assignment_agreement'] = {'progenitors_same_tercile': int((prog_terc_r47 == prog_terc_p1).sum()),
                                     'progenitors': int(len(pos))}
    log(f'C terciles {cterc}')
    write_json(TAB / 'B_gain_groups.json', out)

    # per-clone table
    pd.DataFrame({'clone_unit_day6': np.arange(n), 'n_progenitors': n_src, 'stratum': stratum, 'dominant_fate': dominant,
                  **{f'count_day6_{c}': ccnt[:, j] for j, c in enumerate(CLASSES)},
                  'clone_mean_dpt_day2': clone_d, 'r47_tercile': tercile_of_clone,
                  'ig_round0': ig_c['round 0'], 'ig_round2': ig_c['round 2'], 'gain': gc,
                  'gain_s0': gs_c[0], 'gain_s1': gs_c[1], 'gain_s2': gs_c[2]}).to_csv(
        TAB / 'B_per_clone.csv', index=False, float_format='%.8f')

    # plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={'width_ratios': [4, 7, 3]})
    dom_plot = {k: v for k, v in out['B_by_dominant_fate'].items() if not k.startswith('tie: ')}
    for a, title, groups in ((axes[0], 'by stratum of day-6 relatives', out['B_by_stratum']),
                             (axes[1], 'by dominant fate of day-6 relatives (ties pooled)', dom_plot),
                             (axes[2], 'by maturity tercile (clone-mean pseudotime)', cterc)):
        names = list(groups)
        y = [groups[k]['gain'] for k in names]
        lo = [groups[k]['ci95'][0] for k in names]
        hi = [groups[k]['ci95'][1] for k in names]
        x = np.arange(len(names))
        a.errorbar(x, y, yerr=[np.subtract(y, lo), np.subtract(hi, y)], fmt='o', c='k', ms=5, capsize=3, lw=1)
        a.axhline(0, c='#999999', lw=0.7)
        a.axhline(t['estimate'], c='#d62728', lw=0.7, ls='--')
        a.set_xticks(x)
        ticks = [k.replace('tie: ', 'tie:\n').replace(' (', '\n(') + '\n' + str(groups[k]['n_clones']) + ' clones'
                 for k in names]
        if a is axes[1]:
            a.set_xticklabels(ticks, fontsize=7, rotation=30, ha='right')
        else:
            a.set_xticklabels(ticks, fontsize=7)
        a.set_title(title, fontsize=9)
        a.tick_params(labelsize=7)
    axes[0].set_ylabel('IG gain, round 2 - round 0 (nats; clone mean, 95% clone bootstrap)', fontsize=8)
    fig.suptitle(f'B, C. LARRY in vitro day 6: self-coupling gain by clone group (230 clones; dashed: all clones '
                 f'{t["estimate"]:+.3f} [{t["ci95"][0]:+.3f}, {t["ci95"][1]:+.3f}], = F1)', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(P4 / 'B_gain_by_clone_group.png', dpi=150)
    plt.close(fig)
    log('done')


if __name__ == '__main__':
    main()
