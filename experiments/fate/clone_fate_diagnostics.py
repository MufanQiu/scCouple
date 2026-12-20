"""Label-free couplings and diagnostics of the clone-level fate scoring on LARRY (Weinreb et al. 2020).

The scorer of ``experiments.fate.clone_fate_metrics`` gives every row the same sources, clones, classes and clone
bootstrap.  This module adds rows that use no lineage and the diagnostics of their per-source predictions:

  wot          WOT-style entropic unbalanced optimal transport (Schiebinger et al. 2019) from the test-split day-2
               cells to day 4 and on to day 6 (12,000 train-split target cells per step, drawn outside every evaluation
               clone; source mass from the published KEGG growth rates); the fate of a source is the coupling mass on
               the annotated classes of the target cells
  exact_ot     balanced exact OT with uniform marginals, 64 repeated one-to-one assignments, scored like 64 samples
  diagnostics  per-class correlations between predicted and observed class fractions, the crossing table of the
               predicted classes by the clone's majority fate, the neutrophil bias against the kNN prior's, and the
               neutrophil / monocyte correlation within committed sources, each with clone-bootstrap intervals

``Context`` holds the coordinates, splits, target pools and growth rates of the couplings; ``DiagData`` is the scorer's
data object of the main row set with these rows added.  ``PARAMETERS`` holds the coupling settings that other modules
reuse (``PARAMETERS['wot']``).  The stages that computed and scored these rows are not part of this repository; their
saved couplings are read from ``DIAG`` (baselines.npz, baselines.json).

The fate metrics module is loaded as a separate instance (``cf``), not the package-level one: ``DiagData`` derives
from that instance's ``Data``, and modules built on this one score through the same instance (``diag.cf``).
"""
from __future__ import annotations

import hashlib
import time

import numpy as np

from experiments.common import paths
from experiments.common.module_copies import fresh_copy

# a separate instance of the fate metrics module, not the package-level one
cf = fresh_copy('experiments.fate.clone_fate_metrics', name='clone_0924_fate', register=False)

OUT = cf.OUT
DIAG = OUT / 'diag'
GROWTH = paths.work('earlier_runs', 'baselines_intervention')   # published KEGG growth rates mapped to benchmark rows
GROWTH_TRAIN = GROWTH / 'growth_inputs/weinreb/growth-kegg.pt'
GROWTH_TRAIN_ROWS = GROWTH / 'growth_inputs/weinreb/training_rows.npz'
GROWTH_SOURCE = GROWTH / 'growth_reporting_inputs/weinreb/source_growth.npz'
GROWTH_SOURCE_INPUTS = GROWTH / 'growth_reporting_inputs/weinreb/inputs.json'
SEED = 20260924
MAJOR = 4  # Undifferentiated, Neutrophil, Monocyte, Baso/Mast/Eos
PARAMETERS = {
    'coordinates': 'train-standardized scVI-128 (the classifier and scorer coordinates)',
    'wot': {
        'formulation': 'entropic unbalanced OT (Schiebinger et al. 2019): min <C, pi> - eps H(pi) + lam1 KL(pi 1 | a) '
                       '+ lam2 KL(pi^T 1 | b); POT 0.9.6 ot.unbalanced.sinkhorn_unbalanced(method="sinkhorn", '
                       'reg_type="entropy"); one growth iteration',
        'cost': 'squared Euclidean distance divided by the median of the cost matrix, per step',
        'epsilon': 0.05, 'lambda1': 1.0, 'lambda2': 50.0, 'numItermax': 5000, 'stopThr': 1e-9,
        'sources_day2': 'all 5,650 test-split day-2 cells (the evaluation sources are rows of this coupling); no lineage',
        'day4_cells': '12,000 cells drawn without replacement (numpy default_rng(20260924)) from train-split day-4 cells '
                      'outside the exclusion clones',
        'day6_cells': '12,000 cells drawn without replacement (default_rng(20260925)) from the day-6 atlas (train-split '
                      'day-6 cells outside the exclusion clones)',
        'sensitivity': 'the same with seeds 20260926 / 20260927 for the day-4 / day-6 draws (row wot-seed2, descriptive)',
        'source_mass': 'a_i proportional to exp(2 g_i), g = the KEGG log growth rate per day that the PRESCIENT authors '
                       'published for every LARRY cell (Weinreb2020_growth-all_kegg.pt, one array per time point, its '
                       'cells in the same order as ours: time point, well and expression zero pattern checked row by '
                       'row), taken for the test-split day-2 cells (source_growth.npz) and the train-split day-4 cells '
                       '(growth-kegg.pt, w); target mass uniform; both normalized to sum 1',
        'fate_day4': 'row-normalized pi_24 mass on the six classes of the day-4 cells\' own annotated types',
        'fate_day6': 'D = rownorm(pi_24) pi_46 (the day-4 row masses of pi_46 carry growth); fate = D mass on the six '
                     'classes of the day-6 cells\' own annotated types, normalized per source',
    },
    'exact_ot': {
        'formulation': 'balanced exact OT with uniform marginals (ot.emd), one-to-one assignment',
        'repeats': 64, 'seeds': 'repeat r draws 5,650 day-4 and 5,650 day-6 cells with default_rng(20260924 + 1000 + r) '
                                'from the same pools as WOT',
        'samples': 'repeat r gives each source one day-4 cell (its assignment) and one day-6 cell (the assignment of '
                   'that day-4 cell); the annotated types over the 64 repeats are the source\'s 64 samples, scored '
                   'exactly like model samples',
    },
    'zero_dynamics': {
        'zero-d6atlas': 'the source\'s own day-2 coordinates classified by the day-6 atlas KNeighborsClassifier(20); '
                        'the label repeated as 64 identical samples (as deterministic models)',
        'zero-atlas': 'the same with the full (all-time) atlas classifier',
        'zero-d6atlas-vote': 'the 20-neighbour vote fractions of the day-6 atlas classifier as the fate distribution',
        'zero-atlas-vote': 'the vote fractions of the full atlas classifier',
        'zero-d6atlas-single': 'the day-6 atlas label as one observation with the pipeline pseudocount: '
                               'p = (onehot + 0.5) / (1 + 3)',
        'zero-atlas-single': 'the same for the full atlas label',
        'zero-annotation': 'the source\'s annotated day-2 cell type mapped to the six classes as one observation with '
                           'the pseudocount: p = (onehot + 0.5) / (1 + 3)',
    },
    'scoring': 'identical to the main analysis (clone_0924_fate.score_variant; distribution rows smoothed like the '
               'priors, (64 p + 0.5) / 67; sample rows (n + 0.5) / 67); the same clone bootstrap resamples as the '
               'main run, so contrasts with model rows are paired',
}


class Context:
    def __init__(self):
        meta = cf.metadata()
        self.t = meta['time'].to_numpy(dtype=float)
        self.split = meta['split'].astype(str).to_numpy()
        z = cf.representations()
        self.mu, self.sd = cf.standardization(z, self.split)
        self.zs = ((z - self.mu) / self.sd).astype(np.float64)
        ev = np.load(OUT / 'evalset.npz')
        self.ev = {key: ev[key] for key in ev.files}
        self.fine = self.ev['fine_label']
        self.coarse = cf.FINE_TO_COARSE[self.fine]
        self.test_rows = np.where(np.isclose(self.t, cf.SOURCE_TIME) & (self.split == 'test'))[0]
        position = {r: i for i, r in enumerate(self.test_rows)}
        self.source_pos = np.array([position[r] for r in self.ev['source_rows']])  # exported sources in the coupling
        clone = self.ev['clone_of']
        in_x = (clone >= 0) & np.isin(clone, self.ev['exclusion_clones'])
        self.pool4 = np.where(np.isclose(self.t, 4.0) & (self.split == 'train') & ~in_x)[0]
        self.pool6 = self.ev['atlas_d6']

    def growth(self):
        import torch
        rows = np.load(GROWTH_TRAIN_ROWS)
        train = torch.load(GROWTH_TRAIN, map_location='cpu', weights_only=False)
        g = np.full(len(self.t), np.nan)
        for index, key in enumerate(('2.0', '4.0', '6.0')):
            expect = np.where(np.isclose(self.t, float(key)) & (self.split == 'train'))[0]
            if not np.array_equal(rows[key], expect):
                raise SystemExit(f'growth training rows {key} differ from the metadata')
            g[rows[key]] = np.asarray(train['w'][index], dtype=np.float64)
        inputs = cf.read_json(GROWTH_SOURCE_INPUTS)
        source = np.load(GROWTH_SOURCE)
        for split in ('val', 'test'):
            expect = np.where(np.isclose(self.t, cf.SOURCE_TIME) & (self.split == split))[0]
            if not np.array_equal(np.asarray(inputs['source_rows'][split]), expect):
                raise SystemExit(f'growth source rows {split} differ from the metadata')
            g[expect] = source[split]
        return g


def onehot(labels, n=len(cf.CLASSES)):
    out = np.zeros((len(labels), n))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def sinkhorn(a, b, cost, params):
    import ot
    cost = cost / np.median(cost)
    plan_, log = ot.unbalanced.sinkhorn_unbalanced(a, b, cost, reg=params['epsilon'],
                                                   reg_m=(params['lambda1'], params['lambda2']), method='sinkhorn',
                                                   reg_type='entropy', numItermax=params['numItermax'],
                                                   stopThr=params['stopThr'], log=True)
    err = log.get('err', [])
    info = {'iterations_logged': len(err), 'final_err': float(err[-1]) if len(err) else None,
            'mass': float(plan_.sum()), 'row_mass_min_max': [float(plan_.sum(1).min()), float(plan_.sum(1).max())],
            'col_mass_rel_dev_max': float(np.abs(plan_.sum(0) * len(b) - plan_.sum()).max() / plan_.sum()),
            'finite': bool(np.isfinite(plan_).all())}
    return plan_, info


def wot(ctx, g, seed4, seed6, params):
    import ot
    d4 = np.sort(np.random.default_rng(seed4).choice(ctx.pool4, 12000, replace=False))
    d6 = np.sort(np.random.default_rng(seed6).choice(ctx.pool6, 12000, replace=False))
    a = np.exp(2.0 * g[ctx.test_rows])
    a /= a.sum()
    b = np.full(len(d4), 1.0 / len(d4))
    started = time.time()
    pi24, info24 = sinkhorn(a, b, ot.dist(ctx.zs[ctx.test_rows], ctx.zs[d4]), params)
    a2 = np.exp(2.0 * g[d4])
    a2 /= a2.sum()
    b2 = np.full(len(d6), 1.0 / len(d6))
    pi46, info46 = sinkhorn(a2, b2, ot.dist(ctx.zs[d4], ctx.zs[d6]), params)
    if not (pi24.sum(1) > 0).all() or not (pi46.sum(1) > 0).all():
        raise SystemExit('a coupling row lost all mass (kernel underflow)')
    t24 = pi24 / pi24.sum(1, keepdims=True)
    fate4 = t24 @ onehot(ctx.coarse[d4])
    desc6 = t24 @ (pi46 @ onehot(ctx.coarse[d6]))
    fate6 = desc6 / desc6.sum(1, keepdims=True)
    return ({'t4': fate4[ctx.source_pos], 't6': fate6[ctx.source_pos]},
            {'d4_rows_sha256': hashlib.sha256(d4.tobytes()).hexdigest(),
             'd6_rows_sha256': hashlib.sha256(d6.tobytes()).hexdigest(), 'step_24': info24, 'step_46': info46,
             'seconds': time.time() - started, 'seeds': [seed4, seed6],
             'growth_source_median': float(np.median(g[ctx.test_rows])), 'growth_day4_median': float(np.median(g[d4]))})


_POOL = {}


def _exact_repeat(r):
    import ot
    ctx = _POOL['ctx']
    n = len(ctx.test_rows)
    rng = np.random.default_rng(SEED + 1000 + r)
    d4 = np.sort(rng.choice(ctx.pool4, n, replace=False))
    d6 = np.sort(rng.choice(ctx.pool6, n, replace=False))
    u = np.full(n, 1.0 / n)
    p1, log1 = ot.emd(u, u, ot.dist(ctx.zs[ctx.test_rows], ctx.zs[d4]), numItermax=20_000_000, log=True)
    p2, log2 = ot.emd(u, u, ot.dist(ctx.zs[d4], ctx.zs[d6]), numItermax=20_000_000, log=True)
    s4, s6 = p1.argmax(1), p2.argmax(1)
    permutation = bool(np.array_equal(np.sort(s4), np.arange(n)) and np.array_equal(np.sort(s6), np.arange(n))
                       and log1.get('warning') is None and log2.get('warning') is None)
    return r, ctx.fine[d4[s4]], ctx.fine[d6[s6[s4]]], permutation


def exact_ot(ctx, workers):
    import multiprocessing
    _POOL['ctx'] = ctx
    n_rep = PARAMETERS['exact_ot']['repeats']
    lab4 = np.zeros((len(ctx.source_pos), n_rep), dtype=np.int8)
    lab6 = np.zeros((len(ctx.source_pos), n_rep), dtype=np.int8)
    permutations = []
    started = time.time()
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        for r, f4, f6, ok in pool.imap_unordered(_exact_repeat, range(n_rep)):
            lab4[:, r] = f4[ctx.source_pos]
            lab6[:, r] = f6[ctx.source_pos]
            permutations.append(ok)
    return ({'t4_main': lab4, 't6_main': lab6, 't6_d6': lab6},
            {'repeats': n_rep, 'all_one_to_one': bool(all(permutations)), 'seconds': time.time() - started})


def load_baselines():
    record = cf.read_json(DIAG / 'baselines.json')
    if cf.sha(DIAG / 'baselines.npz') != record['baselines_sha256']:
        raise SystemExit('baselines.npz changed')
    labels, dists = {}, {}
    with np.load(DIAG / 'baselines.npz') as archive:
        for key in archive.files:
            kind, name, part = key.split('__')
            (labels if kind == 'labels' else dists).setdefault(name, {})[part] = archive[key]
    return labels, dists, record


class DiagData(cf.Data):
    """The rows of the main scoring plan plus the coupling rows: sample rows as labels, distribution rows through the
    scorer's extra_distributions hook."""

    def __init__(self, labels, dists):
        super().__init__('main')
        labels_by_name = {'exact-OT': 'balanced exact OT, 64 repeated assignments', 'zero-d6atlas': PARAMETERS['zero_dynamics']['zero-d6atlas'],
                          'zero-atlas': PARAMETERS['zero_dynamics']['zero-atlas']}
        for name, arrays in labels.items():
            self.labels[(name, 0)] = arrays
            self.within[(name, 0)] = {'4.0': {'within_fraction': None}, '6.0': {'within_fraction': None}}
            self.entries.append({'name': name, 'seed': 0, 'label': labels_by_name.get(name, name)})
        self.extra_distributions = dists


def seed_mean_p(seeds):
    return np.mean([item['p'] for item in seeds], 0)


def neu_bias(item, k):
    if item.get('fine') is not None:
        return cf.neu_scores(item['fine'], k)[0]
    p = item['p']
    return (k * p[:, 1] + 1.0) / (k * (p[:, 1] + p[:, 2]) + 2.0)


def interval(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def diagnostics(data, variant, include_neu=True):
    sel = cf.variant_selection(data, variant)
    priors, _ = cf.prior_distributions(data, variant, sel)
    dists = cf.row_distributions(data, variant, sel, priors)
    q = sel['q'][sel['clone_pos']]
    n_clones = len(sel['clones'])
    weights = cf.bootstrap_weights(n_clones)
    source_boot = weights[:, sel['clone_pos']]
    per_source = 1.0 / np.bincount(sel['clone_pos'], minlength=n_clones)[sel['clone_pos']]
    groups = {'Neu': q[:, 1] > 0.5, 'Mo': q[:, 2] > 0.5, 'Undiff': q[:, 0] > 0.5, 'other': q[:, 3:].sum(1) > 0.5}
    groups['mixed'] = ~(groups['Neu'] | groups['Mo'] | groups['Undiff'] | groups['other'])
    truth = data.ev['clone_neu_fraction'][data.source_clone[sel['src_index']]]
    finite = np.isfinite(truth)
    knn_neu = cf.neumo_prior_scores(data, sel)['kNN-prior'] if include_neu else None
    k = variant['k']
    out = {'variant': variant, 'n_clones': int(n_clones), 'n_sources': int(len(q)),
           'group_sizes': {g: {'sources': int(m.sum()), 'clones': int(len(np.unique(sel['clone_pos'][m])))}
                           for g, m in groups.items()}, 'rows': {}}

    def group_means(p, w):
        """(B or 1, groups, 4) clone-weighted mean predicted (Neu, Mo, Undiff, other)."""
        four = np.stack([p[:, 1], p[:, 2], p[:, 0], p[:, 3:].sum(1)], 1)
        res = {}
        for g, m in groups.items():
            wg = w[:, m] * per_source[m]
            res[g] = (wg @ four[m]) / wg.sum(1, keepdims=True)
        return res

    for name, seeds in dists.items():
        row = {}
        # per-class correlations of predicted and observed class fractions
        classes = {}
        for c in range(MAJOR):
            est = np.mean([cf.weighted_pearson(item['p'][:, c], q[:, c], np.ones(len(q)))[0] for item in seeds])
            boot = np.mean([cf.weighted_pearson(item['p'][:, c], q[:, c], source_boot) for item in seeds], 0)
            classes[cf.CLASSES[c]] = {'r': float(est) if np.isfinite(est) else None, 'ci95': interval(boot)}
        row['per_class_r'] = classes
        # crossing table (mean prediction per clone-majority group) and its orientation
        p_mean = seed_mean_p(seeds)
        point = group_means(p_mean, np.ones((1, len(q))))
        boot = group_means(p_mean, source_boot)
        row['crossing'] = {g: dict(zip(('Neu', 'Mo', 'Undiff', 'other'), point[g][0].tolist())) for g in groups}
        d_neu = boot['Neu'][:, 0] - boot['Mo'][:, 0]
        d_mo = boot['Mo'][:, 1] - boot['Neu'][:, 1]
        diff_mask = groups['Neu'] | groups['Mo'] | groups['other']
        wu = source_boot[:, groups['Undiff']] * per_source[groups['Undiff']]
        wd = source_boot[:, diff_mask] * per_source[diff_mask]
        u_undiff = (wu @ p_mean[groups['Undiff'], 0]) / wu.sum(1)
        u_diff = (wd @ p_mean[diff_mask, 0]) / wd.sum(1)
        pu = float(np.average(p_mean[groups['Undiff'], 0], weights=per_source[groups['Undiff']]))
        pd_ = float(np.average(p_mean[diff_mask, 0], weights=per_source[diff_mask]))
        row['orientation'] = {
            'dNeu': {'estimate': float(point['Neu'][0, 0] - point['Mo'][0, 0]), 'ci95': interval(d_neu)},
            'dMo': {'estimate': float(point['Mo'][0, 1] - point['Neu'][0, 1]), 'ci95': interval(d_mo)},
            'dUndiff': {'estimate': pu - pd_, 'ci95': interval(u_undiff - u_diff)}}
        if include_neu:
            # neutrophil bias against the kNN prior's neutrophil bias
            biases = [neu_bias(item, k) for item in seeds]
            est = np.mean([cf.weighted_pearson(b, knn_neu, np.ones(len(q)))[0] for b in biases])
            boot = np.mean([cf.weighted_pearson(b, knn_neu, source_boot) for b in biases], 0)
            row['neu_bias_vs_knn'] = {'r': float(est) if np.isfinite(est) else None, 'ci95': interval(boot)}
            # restricted to Neu/Mo-committed sources with a finite clone neutrophil fraction
            restricted = []
            for item, b in zip(seeds, biases):
                committed = ((item['p'][:, 1] + item['p'][:, 2]) >= 0.5) & finite
                if committed.sum() >= 5:
                    r_bias = cf.weighted_pearson(b[committed], truth[committed], np.ones(committed.sum()))[0]
                    r_bias_boot = cf.weighted_pearson(b[committed], truth[committed], source_boot[:, committed])
                    r_neu = cf.weighted_pearson(item['p'][committed, 1], q[committed, 1], np.ones(committed.sum()))[0]
                    r_neu_boot = cf.weighted_pearson(item['p'][committed, 1], q[committed, 1], source_boot[:, committed])
                    restricted.append((committed.sum(), r_bias, r_bias_boot, r_neu, r_neu_boot))
            if restricted:
                row['restricted_neu_mo'] = {
                    'n_sources_mean': float(np.mean([x[0] for x in restricted])), 'n_seeds': len(restricted),
                    'r_neu_bias_vs_clone_neu_fraction': float(np.nanmean([x[1] for x in restricted])),
                    'ci95': interval(np.nanmean([x[2] for x in restricted], 0)),
                    'r_p_neu_vs_clone_neu': float(np.nanmean([x[3] for x in restricted])),
                    'ci95_p_neu': interval(np.nanmean([x[4] for x in restricted], 0))}
            else:
                row['restricted_neu_mo'] = {'n_sources_mean': 0.0, 'n_seeds': 0}
        out['rows'][name] = row
    return out
