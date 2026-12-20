"""Optimal-transport fate baseline in a given representation space, scored at clone level with calibration.

For every early source cell an OT coupling from the early time to the fate time, computed in a given representation
space, gives a predicted fate composition: the coupling-weighted composition of the observed annotations of the real
later cells (no space-dependent classifier).  The prediction is scored at clone level with the fate metrics: the
clone-weighted cross entropy against the clone's observed descendant composition, the information gain (IG) over the
global prior in nats and a paired clone bootstrap, uncalibrated and after the temperature + class-bias recalibration
fitted on non-test clones.

Systems (``SYSTEMS``):
  W  LARRY (Weinreb et al. 2020): the clone-level fate protocol of ``experiments.fate.clone_fate_metrics``; OT = the WOT
     coupling of ``experiments.fate.clone_fate_diagnostics`` (day 2 -> day 4 -> day 6, KEGG growth, 12,000-cell target
     draws); calibration on the validation units of ``experiments.fate.clone_fate_calibration`` with their own coupling
  C  CellTag-multi day 3 -> 12 -> 21 (``experiments.fate.second_lineage_systems.wot``, uniform masses); calibration on
     the non-test evaluable clones; one joint coupling of the test and calibration sources, every cell of a calibration
     clone removed from every target pool
  M  Watermelon PC9, not scored: ``System`` only (cells, splits and counts for the encoder's target pack and depth test)

OT variants: ``wot`` (entropic unbalanced OT: epsilon 0.05, lambda 1 / 50, cost divided by its median; growth on W,
uniform masses on C) and ``eot`` (balanced entropic OT with the same epsilon, cost scaling, draws and chain).

The module is a library.  Other modules use ``System`` (cells, splits, counts and coordinates of a system), ``mods``
(the fate modules this one builds on, loaded once), ``ot_one`` (one coupling), ``n2n_path`` (encoder checkpoints of the
count-split denoising space), the readers ``load_space`` and ``ot_arrays`` and the scorers ``weinreb_context``,
``weinreb_calibrated``, ``weinreb_constant``, ``cm_context``, ``cm_calibrated``, ``cm_constant``, ``clone_mean``.
The stages that built the representation spaces (they need external code that is not part of this repository), ran the
couplings and wrote the readings are not part of this repository.  Outputs live under ``ROOT`` (environment variable
CWM_BOTTLENECK_ROOT): out/spaces/, out/ot/, ckpt/.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

ROOT = Path(os.environ.get('CWM_BOTTLENECK_ROOT', str(paths.work('fate', 'ot_fate_baseline'))))
OUT = ROOT / 'out'
VENDOR = ROOT / 'vendor'
O2_CKPT = paths.work('earlier_runs', 'count_split_denoiser', 'ckpt', 'n2n')   # encoder checkpoints of systems W and C
SYSTEMS = {'W': 'weinreb', 'C': 'celltagiep', 'M': 'watermelon'}
# systems whose cells are read here without a clone-fate task (M: the encoders' depth test reads Watermelon's counts)
NO_FATE = {'M': 'Watermelon has no clone-fate task in this release; its cells serve the forecasting benchmark and the '
                'depth test of the encoders'}
PCA_SEED, N2N_SEED, M_DIRS, PER_FILE = 0, 0, 10, 1500
EOT = {'epsilon': 0.05, 'numItermax': 10000, 'stopThr': 1e-9, 'method': 'sinkhorn (POT, float64 kernel)'}
N_PERM, PERM_SEED = 1000, 20260927


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def log(msg):
    print(f'[ot-fate {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def env():
    import platform
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'threads': os.environ.get('OMP_NUM_THREADS')}
    for mod in ('scipy', 'sklearn', 'ot', 'torch'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # noqa: BLE001
            out[mod] = None
    try:
        out['vendor_commits'] = (VENDOR / 'COMMITS.txt').read_text().split('\n')
    except OSError:
        out['vendor_commits'] = None
    return out


_MODS = {}


def mods():
    """The fate modules this one builds on, loaded once: the calibration module (ef) brings the fate metrics instance
    (cf) and the coupling instance (diag); ss = second lineage-traced systems, calib = their calibration sets,
    lp = count and coordinate helpers."""
    if not _MODS:
        ef = importlib.import_module('experiments.fate.clone_fate_calibration')
        _MODS.update(ef=ef, cf=ef.cf, diag=ef.diag,
                     ss=importlib.import_module('experiments.fate.second_lineage_systems'),
                     calib=importlib.import_module('experiments.fate.second_system_calibration'),
                     lp=importlib.import_module('experiments.fate.lineage_readout'))
    return _MODS


def limit_threads(n):
    from threadpoolctl import threadpool_limits
    try:
        import torch
        torch.set_num_threads(max(1, n))
    except Exception:                                        # noqa: BLE001
        pass
    return threadpool_limits(limits=n)


CONSTRUCT = {'W': (), 'C': ('CellTag.UTR', 'GFP.CDS')}   # lineage / reporter transgene features


def base_of(name):
    """'C-nc' -> 'C' (post hoc: the construct-free variant of a system)."""
    return name.split('-')[0]


class System:
    def __init__(self, name, with_expr=True):
        M = mods()
        cf, ss, lp = M['cf'], M['ss'], M['lp']
        self.name = name
        base = base_of(name)
        self.base = base
        if base == 'W':
            import anndata as ad
            import scipy.sparse as sp
            meta = cf.metadata()
            self.t = meta['time'].to_numpy(dtype=float)
            self.split = meta['split'].astype(str).to_numpy()
            ev = np.load(cf.OUT / 'evalset.npz')
            self.fit = np.asarray(ev['atlas_main'], dtype=np.int64)
            z = cf.representations()
            mu, sd = cf.standardization(z, self.split)
            self.zs = ((z - mu) / sd).astype(np.float64)      # the coupling Context coordinates, exactly
            self.count_target = 'W'
            if with_expr:
                a = ad.read_h5ad(ss.WEINREB_H5AD)
                self.x = sp.csr_matrix(a.X, dtype=np.float32)
                self.genes = [str(g) for g in a.var_names]
        else:
            self.task = ss.Task(SYSTEMS[base])
            self.t, self.split = self.task.t, self.task.split
            self.fit = np.flatnonzero(self.split == 'train').astype(np.int64)
            self.zs = self.task.zs
            self.count_target = 'C'                            # stored integer counts: count recovery is the identity
            if with_expr:
                x, genes = lp.counts_qc(SYSTEMS[base])
                if x.shape[0] != len(self.task.meta):
                    raise SystemExit(f'{name}: counts rows differ from the Task metadata')
                import scipy.sparse as sp
                self.x = sp.csr_matrix(x, dtype=np.float32)
                self.genes = [str(g) for g in genes]
        if with_expr and name.endswith('-nc'):                 # post hoc: drop the transgene features entirely
            if base not in CONSTRUCT:
                raise SystemExit(f'{name}: system {base} has no construct-free variant')
            keep = np.array([g not in CONSTRUCT[base] for g in self.genes])
            self.dropped = [g for g in self.genes if g in CONSTRUCT[base]]
            if len(self.dropped) != len(CONSTRUCT[base]):
                raise SystemExit(f'{name}: construct features not all found ({self.dropped})')
            self.x = self.x[:, np.flatnonzero(keep)].tocsr()
            self.genes = [g for g, k in zip(self.genes, keep) if k]
        self.n = len(self.t)


def n2n_path(name, seed=N2N_SEED):
    if name in ('W', 'C'):
        return O2_CKPT / f'{name}-s{seed}.pt'
    return ROOT / 'ckpt' / 'n2n' / f'{name}-s{seed}.pt'


def residualize(Z, S, fit):
    """Z minus its least-squares prediction from the program scores S (fitted on the fit cells)."""
    s_mu, z_mu = S[fit].mean(0), Z[fit].mean(0)
    B = np.linalg.lstsq(S[fit] - s_mu, Z[fit] - z_mu, rcond=None)[0]
    R = Z - (S - s_mu) @ B
    fz = Z[fit] - z_mu
    r2 = 1.0 - ((R[fit] - R[fit].mean(0)) ** 2).sum() / (fz ** 2).sum()
    return R, float(r2)


def program_r2(Z, S, fit):
    return residualize(Z, S, fit)[1]


def load_space(name, space, S=None):
    if space == 'scvi':
        return (S or System(name, with_expr=False)).zs
    stem = f'{name}-seeds' if space.startswith('n2n-s') else name      # post hoc: other encoder seeds
    if space.startswith('pcaraw'):                                        # post hoc: unscaled PCA (an OT cost space)
        stem = f'{name}-raw'
    rec = read_json(OUT / 'spaces' / f'{stem}.json')
    path = OUT / 'spaces' / f'{stem}.npz'
    if sha(path) != rec['npz_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return z[space].astype(np.float64)


def balanced(a, b, cost):
    import ot
    M = cost / np.median(cost)
    plan_, log_ = ot.sinkhorn(a, b, M, reg=EOT['epsilon'], method='sinkhorn', numItermax=EOT['numItermax'],
                              stopThr=EOT['stopThr'], log=True)
    err = log_.get('err', [])
    info = {'iterations_logged': len(err), 'final_err': float(err[-1]) if len(err) else None,
            'mass': float(plan_.sum()), 'finite': bool(np.isfinite(plan_).all()),
            'row_mass_rel_dev_max': float(np.abs(plan_.sum(1) / a - 1).max())}
    return plan_, info


def eot_weinreb(ctx, seed4, seed6):
    """The WOT coupling of the coupling module (diag.wot) with the balanced solver: the same draws and chain,
    uniform marginals."""
    import ot
    diag = mods()['diag']
    d4 = np.sort(np.random.default_rng(seed4).choice(ctx.pool4, 12000, replace=False))
    d6 = np.sort(np.random.default_rng(seed6).choice(ctx.pool6, 12000, replace=False))
    a = np.full(len(ctx.test_rows), 1.0 / len(ctx.test_rows))
    b = np.full(len(d4), 1.0 / len(d4))
    pi24, i24 = balanced(a, b, ot.dist(ctx.zs[ctx.test_rows], ctx.zs[d4]))
    pi46, i46 = balanced(b, np.full(len(d6), 1.0 / len(d6)), ot.dist(ctx.zs[d4], ctx.zs[d6]))
    if not (pi24.sum(1) > 0).all() or not (pi46.sum(1) > 0).all():
        raise SystemExit('a balanced coupling row lost all mass')
    t24 = pi24 / pi24.sum(1, keepdims=True)
    fate4 = t24 @ diag.onehot(ctx.coarse[d4])
    desc6 = t24 @ (pi46 @ diag.onehot(ctx.coarse[d6]))
    fate6 = desc6 / desc6.sum(1, keepdims=True)
    return ({'t4': fate4[ctx.source_pos], 't6': fate6[ctx.source_pos]},
            {'d4_rows_sha256': hashlib.sha256(d4.tobytes()).hexdigest(),
             'd6_rows_sha256': hashlib.sha256(d6.tobytes()).hexdigest(), 'step_24': i24, 'step_46': i46})


def eot_chain(X, sources, pools, targets, labels_of, C):
    """The chained OT of the second lineage-traced systems (ss.wot) with the balanced solver (same draws:
    default_rng(SEED + T), WOT_POOL cells)."""
    import ot
    ss = mods()['ss']
    out, info = [], []
    prev_rows, trans = sources, None
    for T, pool in zip(targets, pools):
        draw = np.sort(np.random.default_rng(ss.SEED + int(T)).choice(pool, min(ss.WOT_POOL, len(pool)), replace=False))
        a = np.full(len(prev_rows), 1.0 / len(prev_rows))
        b = np.full(len(draw), 1.0 / len(draw))
        pi, inf = balanced(a, b, ot.dist(X[prev_rows], X[draw]))
        if not (pi.sum(1) > 0).all():
            raise SystemExit('a balanced coupling row lost all mass')
        trans = pi / pi.sum(1, keepdims=True) if trans is None else trans @ pi
        mass = trans @ ss.onehot(labels_of[draw], C)
        out.append(mass / mass.sum(1, keepdims=True))
        inf['draw_sha256'] = hashlib.sha256(draw.tobytes()).hexdigest()
        inf['n_draw'] = int(len(draw))
        info.append(inf)
        prev_rows = draw
    return out, info


def cm_design(S):
    """C: calibration clones and sources, joint OT sources, pools (drop, observed-annotation final pool)."""
    if S.base in NO_FATE:
        raise SystemExit(f'{S.name}: {NO_FATE[S.base]}')
    M = mods()
    calib = M['calib']
    task = S.task
    cs = calib.calibration_sets(task)
    cal_clones = cs['nontest'] if S.base == 'C' else cs['val']
    cal_rows = calib.source_rows(task, cal_clones)
    test_src = task.ot_sources()
    if np.intersect1d(test_src, cal_rows).size:
        raise SystemExit('calibration sources overlap the test OT sources')
    src = np.union1d(test_src, cal_rows)
    targets = list(task.spec.get('chain', task.spec['targets']))
    pools = [task.pool(t) for t in targets]
    if S.base == 'C':
        drop = np.isin(task.clone_pos, cal_clones) & (task.clone_pos >= 0)
        pools = [p[~drop[p]] for p in pools]
    pools[-1] = pools[-1][task.fate[pools[-1]] >= 0]
    labels_of = np.where(task.fate >= 0, task.fate, 0)        # only the final (annotated) pool's masses are used
    return {'cs': cs, 'cal_clones': cal_clones, 'cal_rows': cal_rows, 'src': src, 'targets': targets, 'pools': pools,
            'labels_of': labels_of, 'T': task.spec['primary']}


def ot_one(name, space, variant, S, cache):
    M = mods()
    ef, diag, ss = M['ef'], M['diag'], M['ss']
    X = load_space(name, space, S)
    started = time.time()
    info = {'utc': now(), 'system': name, 'space': space, 'variant': variant, 'environment': env()}
    if base_of(name) == 'W':
        if 'ctx' not in cache:
            ctx = diag.Context()
            cache['g'] = ctx.growth()
            cache['evs'] = ef.load_evalsets()[0]
            cache['ctx'] = ctx
        ctx, g, evs = cache['ctx'], cache['g'], cache['evs']
        ctx.zs = X
        vctx = ef.val_context(ctx, evs)
        vctx.zs = X
        if variant == 'wot':
            params = diag.PARAMETERS['wot']
            test, i1 = diag.wot(ctx, g, diag.SEED, diag.SEED + 1, params)
            val, i2 = diag.wot(vctx, g, diag.SEED, diag.SEED + 1, params)
        else:
            test, i1 = eot_weinreb(ctx, diag.SEED, diag.SEED + 1)
            val, i2 = eot_weinreb(vctx, diag.SEED, diag.SEED + 1)
        arrays = {'test_t4': test['t4'], 'test_t6': test['t6'], 'val_t4': val['t4'], 'val_t6': val['t6'],
                  'test_source_rows': ctx.ev['source_rows'], 'val_source_rows': evs['val']['source_rows']}
        info.update({'test': i1, 'val': i2})
    else:
        if 'design' not in cache:
            cache['design'] = cm_design(S)
        d = cache['design']
        task = S.task
        if variant == 'wot':
            fates, steps = ss.wot(X, d['src'], d['pools'], d['targets'], d['labels_of'], task.C, diag.sinkhorn)
        else:
            fates, steps = eot_chain(X, d['src'], d['pools'], d['targets'], d['labels_of'], task.C)
        j = d['targets'].index(d['T'])
        arrays = {'test': fates[j][np.searchsorted(d['src'], task.eval_rows)],
                  'cal': fates[j][np.searchsorted(d['src'], d['cal_rows'])],
                  'eval_rows': task.eval_rows, 'cal_rows': d['cal_rows'], 'cal_clones': d['cal_clones']}
        info.update({'steps': steps, 'n_sources': int(len(d['src'])), 'n_cal_sources': int(len(d['cal_rows'])),
                     'pool_sizes': {f't{int(t)}': int(len(p)) for t, p in zip(d['targets'], d['pools'])},
                     'final_pool_label_counts': np.bincount(task.fate[d['pools'][-1]], minlength=task.C)})
    info['seconds'] = round(time.time() - started, 1)
    return arrays, info


def ot_arrays(name, space, variant):
    path = OUT / 'ot' / name / f'{space}__{variant}.npz'
    rec = read_json(path.with_suffix('.json'))
    if sha(path) != rec['npz_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return {k: z[k] for k in z.files}, rec


class WData:
    """The part of the fate metrics' Data interface that variant_selection and prior_distributions need."""

    def __init__(self, ev):
        cf = mods()['cf']
        self.ev = ev
        meta = cf.metadata()
        self.split = meta['split'].astype(str).to_numpy()
        z = cf.representations()
        self.mu, self.sd = cf.standardization(z, self.split)
        self.z = z
        self.zs = ((z - self.mu) / self.sd).astype(np.float32)
        self.source_rows = ev['source_rows']
        self.source_clone = ev['source_clone']


_W = {}


def weinreb_context(key, T):
    """Selection, truth, global prior and bootstrap of a LARRY test set (key 'first' = the evaluation set of the fate
    metrics, keyed by clone index; any other key = the test set of the calibration module, keyed by clone unit)."""
    ck = (key, T)
    if ck in _W:
        return _W[ck]
    M = mods()
    cf, ef = M['cf'], M['ef']
    if 'evs' not in _W:
        _W['evs'] = ef.load_evalsets()[0]
    ev = dict(np.load(cf.OUT / 'evalset.npz')) if key == 'first' else _W['evs']['test']
    data = WData(ev)
    variant = {'id': f'd{int(T)}-m2', 'endpoint': T, 'm': 2, 'atlas': 'main', 'k': cf.K}
    sel = cf.variant_selection(data, variant)
    priors, pinfo = cf.prior_distributions(data, variant, sel)
    pos, n = sel['clone_pos'], len(sel['clones'])
    q_src = sel['q'][pos]
    prior_hat = cf.smooth_probs(priors['global-prior'], cf.K)
    g = cf.per_clone(cf.cross_entropy(q_src, prior_hat), pos, n)
    ctx = {'sel': sel, 'pos': pos, 'n': n, 'q': q_src, 'prior_hat': prior_hat, 'g': g,
           'weights': cf.bootstrap_weights(n), 'per': lambda v: cf.per_clone(v, pos, n), 'prior_info': pinfo,
           'kind': 'W'}
    _W[ck] = ctx
    return ctx


def weinreb_val(T):
    """Validation units at endpoint T, their truth, weights and prior (definitions of the calibration module)."""
    M = mods()
    ef = M['ef']
    if ('val', T) in _W:
        return _W[('val', T)]
    if 'evs' not in _W:
        _W['evs'] = ef.load_evalsets()[0]
    val = _W['evs']['val']
    tag = f't{int(T)}'
    vsel = ef.selection(val, T, 2)
    vpos, vn = vsel['clone_pos'], len(vsel['clones'])
    ref = val[f'ref_rows_{tag}']
    desc = val[f'desc_{tag}']
    frac = desc[val['clone_of'][ref]] / desc[val['clone_of'][ref]].sum(1, keepdims=True)
    out = {'vsel': vsel, 'vq': vsel['q'][vpos], 'vw': ef.clone_weights(vpos, vn), 'n': vn,
           'prior_hat': ef.smooth(np.repeat(frac.mean(0, keepdims=True), len(vpos), 0))}
    _W[('val', T)] = out
    return out


def weinreb_calibrated(arrays, space, T, key):
    M = mods()
    cf, ef = M['cf'], M['ef']
    c = weinreb_context(key, T)
    v = weinreb_val(T)
    tag = f't{int(T)}'
    vphat = ef.smooth(arrays[f'val_{tag}'][v['vsel']['src_index']])
    tb = ef.tb_fit(np.log(vphat), v['vq'], v['vw'], v['prior_hat'][0])
    tphat = cf.smooth_probs(arrays[f'test_{tag}'][c['sel']['src_index']], cf.K)
    pc = ef.tb_apply(tphat, tb)
    s_raw = c['per'](cf.cross_entropy(c['q'], tphat))
    s_cal = c['per'](cf.cross_entropy(c['q'], pc))
    return {'uncal': cf.paired_clone_test(c['g'] - s_raw, c['weights']),
            'cal': cf.paired_clone_test(c['g'] - s_cal, c['weights']), 'tb': tb, 's_raw': s_raw, 's_cal': s_cal,
            'phat': tphat, 'pcal': pc,
            'val_log_score': {'raw': float((v['vw'] * cf.cross_entropy(v['vq'], vphat)).sum()),
                              'tb': float((v['vw'] * cf.cross_entropy(v['vq'], ef.tb_apply(vphat, tb))).sum()),
                              'prior': float((v['vw'] * cf.cross_entropy(v['vq'], v['prior_hat'])).sum())}}


def weinreb_constant(T, key):
    M = mods()
    cf, ef = M['cf'], M['ef']
    c, v = weinreb_context(key, T), weinreb_val(T)
    ctb = ef.tb_fit(np.log(v['prior_hat']), v['vq'], v['vw'], v['prior_hat'][0])
    s = c['per'](cf.cross_entropy(c['q'], ef.tb_apply(c['prior_hat'], ctb)))
    return {'ig': cf.paired_clone_test(c['g'] - s, c['weights']), 'tb': ctb, 's': s}


_CM = {}


def cm_context(name):
    if name in _CM:
        return _CM[name]
    if base_of(name) in NO_FATE:
        raise SystemExit(f'{name}: {NO_FATE[base_of(name)]}')
    M = mods()
    cf, ss, ef, calib = M['cf'], M['ss'], M['ef'], M['calib']
    S = System(name, with_expr=False)
    task = S.task
    T = task.spec['primary']
    sel = task.selection(T, 2)
    src, pos, n = sel['src'], sel['unit_of'], sel['n_units']
    q = sel['q']
    ref, Q, ref_pos = task.reference(T, 'train', 1)
    prior = Q.mean(0)
    prior_hat = cf.smooth_probs(np.repeat(prior[None], len(src), 0), ss.K_SCORE)
    per = lambda v: cf.per_clone(v, pos, n)                   # noqa: E731
    g = per(cf.cross_entropy(q, prior_hat))
    ctx = {'S': S, 'task': task, 'T': T, 'sel': sel, 'src': src, 'pos': pos, 'n': n, 'q': q, 'prior': prior,
           'prior_hat': prior_hat, 'g': g, 'per': per, 'weights': cf.bootstrap_weights(n, ss.N_BOOT, ss.SEED),
           'kind': name}
    # calibration set (sources in the order of the OT output's cal_rows)
    cs = calib.calibration_sets(task)
    cal_clones = cs['nontest'] if name == 'C' else cs['val']
    cal_rows = calib.source_rows(task, cal_clones)
    comp = task.comp[T][task.clone_pos[cal_rows]]
    units, vpos = np.unique(task.clone_pos[cal_rows], return_inverse=True)
    if name == 'C':      # prior_hat per fold (leave-fold-out reference), as in the calibration of these systems
        fold_of = dict(zip(cs['nontest'].tolist(), cs['fold'].tolist()))
        pri = np.empty((len(cal_rows), task.C))
        for k in range(calib.N_FOLDS):
            fold_clones = cs['nontest'][cs['fold'] == k]
            keep = ~np.isin(ref_pos, fold_clones)
            m = np.array([fold_of[c] == k for c in task.clone_pos[cal_rows]])
            pri[m] = Q[keep].mean(0)
    else:
        pri = np.repeat(prior[None], len(cal_rows), 0)
    ctx['cal'] = {'rows': cal_rows, 'clones': cal_clones, 'q': comp / comp.sum(1, keepdims=True), 'pos': vpos,
                  'n': int(len(units)), 'w': ef.clone_weights(vpos, len(units)),
                  'prior_hat': cf.smooth_probs(pri, ss.K_SCORE), 'set': 'X' if name == 'C' else 'V'}
    _CM[name] = ctx
    return ctx


def cm_calibrated(name, arrays):
    M = mods()
    cf, ss, ef = M['cf'], M['ss'], M['ef']
    c = cm_context(name)
    cal = c['cal']
    if not np.array_equal(arrays['cal_rows'], cal['rows']):
        raise SystemExit(f'{name}: calibration rows differ')
    vphat = cf.smooth_probs(arrays['cal'], ss.K_SCORE)
    tb = ef.tb_fit(np.log(vphat), cal['q'], cal['w'], cal['prior_hat'].mean(0))
    tphat = cf.smooth_probs(arrays['test'][c['src']], ss.K_SCORE)
    pc = ef.tb_apply(tphat, tb)
    s_raw = c['per'](cf.cross_entropy(c['q'], tphat))
    s_cal = c['per'](cf.cross_entropy(c['q'], pc))
    return {'uncal': cf.paired_clone_test(c['g'] - s_raw, c['weights']),
            'cal': cf.paired_clone_test(c['g'] - s_cal, c['weights']), 'tb': tb, 's_raw': s_raw, 's_cal': s_cal,
            'phat': tphat, 'pcal': pc,
            'val_log_score': {'raw': float((cal['w'] * cf.cross_entropy(cal['q'], vphat)).sum()),
                              'tb': float((cal['w'] * cf.cross_entropy(cal['q'], ef.tb_apply(vphat, tb))).sum()),
                              'prior': float((cal['w'] * cf.cross_entropy(cal['q'], cal['prior_hat'])).sum())}}


def cm_constant(name):
    M = mods()
    cf, ef = M['cf'], M['ef']
    c = cm_context(name)
    cal = c['cal']
    ctb = ef.tb_fit(np.log(cal['prior_hat']), cal['q'], cal['w'], cal['prior_hat'].mean(0))
    s = c['per'](cf.cross_entropy(c['q'], ef.tb_apply(c['prior_hat'], ctb)))
    return {'ig': cf.paired_clone_test(c['g'] - s, c['weights']), 'tb': ctb, 's': s}


def clone_mean(p, pos, n):
    return np.stack([np.bincount(pos, weights=p[:, k], minlength=n) / np.bincount(pos, minlength=n)
                     for k in range(p.shape[1])], 1).mean(0)
