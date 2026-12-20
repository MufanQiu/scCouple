#!/usr/bin/env python3
"""CellTag-multi stages of the self-coupling core (day 3 -> day 12 -> day 21, reprogramming to iEPs).

The functions read the core module (core.py) through the global WF, which the caller sets to a core instance whose
space is the CellTag-multi space (``ct.WF = m``); every helper that is not specific to CellTag-multi is the core's.

Space: the expanded-corpus count-splitting encoder adapted without labels to the non-test CellTag-multi fit cells, its
latents in the export order of the CellTag-multi system.

Rows: WOT in this space (the fate diagnostics' ot_one on these coordinates: uniform masses, day 3 -> 12 -> 21 over the
system's WOT draws); the population-trained model (the LARRY population command with the space's dataset, a run-time
copy of paper_native_celltagiep's config); the round-1 table of a seed built from that model (K = 64 samples of every
training day-3 cell at day 12 and of every training day-12 cell at day 21, the D1 kernel density over the WOT draws, the
system's WOT solver on that kernel with uniform masses, chained through the day-12 draws, plus a 12 -> 21 table for
every training day-12 cell); the student trained on that table (three seeds, lambda 1); and the teacher row (the table
pipeline applied to the WOT sources).  Scores use the fate diagnostics' CellTag-multi context (day 21, clones with at
least two cells, calibration cross-fitted on the non-test clones); a model row is K = 64 samples per source at day 21,
labelled by the system's atlas rule (KNN(20) on the annotated target-time cells of training clones) in train-split
z-scores.

Functions called by the other modules: sources_stage, wot_stage, smoke_table, smoke, gt_stage, ready, job,
tables_stage, classify, and the table helpers kernel_d1 and sinkhorn_c.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
WF = None                                                     # the core module instance, set by the caller

ARMS = {'L-e-C': None, 'D1-C': 'D1C'}                         # arm -> table design (None: the population objective only)
SEEDS = (0, 1, 2)
T_EARLY, T_MID, T_PRIMARY = 3.0, 12.0, 21.0
PRED_OFFSET = 7000                                            # table predictions: PRED_SEED + 7000 + 10 seed + step
GT_TOL = 1e-6


def log(msg):
    print(f'[self-coupling C {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def pac():
    """The CellTag-multi module of the pretrained-adaptation study (read only: its sources rule, atlas classifier and
    summaries)."""
    return importlib.import_module('experiments.fate.pretrained_dynamics_adaptation_celltag_multi')


def ss():
    return WF.M()['ss']


def ctx():
    return WF.D().cm_context('C')


def task():
    return ctx()['task']


def rep_dir():
    return WF.SPACE_CFG[WF.SPACE]['rep_dir']


_Z = {}


def rep_array():
    """Raw coordinates of every CellTag-multi cell in this space (export order of the system)."""
    if 'z' not in _Z:
        cfg = WF.SPACE_CFG[WF.SPACE]
        path = cfg['rep_dir'] / 'representations.npz'
        if WF.sha(path) != cfg['sha256'] or WF.read_json(cfg['rep_dir'] / 'build.json')['representations_sha256'] != cfg['sha256']:
            raise SystemExit(f'{path} changed')
        with np.load(path) as z:
            _Z['z'] = z['scvi128'].astype(np.float32)
    return _Z['z']


def standardization(z):
    return WF.PA.standardization(z, task().split)


def table_path(seed):
    return WF.TABLES / f'D1C-r1-s{seed}.npz'


# ------------------------------------------------------------------------------------------------ space


def sources_stage():
    """Evaluation sources (task.eval_rows), calibration sources (the context's cross-fitted rows) and population sources
    (test day-3 cells, at most POP_MAX, the pretrained-adaptation study's rule and seed); they must equal that study's
    CellTag-multi sources."""
    WF.addendum_bound()
    P = pac()
    c = ctx()
    t = c['task']
    pop = np.where(t.early & (t.split == 'test'))[0]
    if len(pop) > P.POP_MAX:
        pop = np.sort(np.random.default_rng(P.POP_SEED).choice(pop, P.POP_MAX, replace=False))
    target = WF.OUT / 'c-sources.npz'
    if target.exists():
        raise SystemExit(f'{target} exists')
    arrays = {'eval_rows': t.eval_rows, 'cal_rows': c['cal']['rows'], 'pop_rows': pop}
    ref_path = P.OUT / 'c-sources.npz'
    with np.load(ref_path) as z:
        equal = {k: bool(np.array_equal(z[k], v)) for k, v in arrays.items()}
    if not all(equal.values()):
        raise SystemExit(f'sources differ from the pretrained-adaptation study\'s {ref_path}: {equal}')
    WF.OUT.mkdir(parents=True, exist_ok=True)
    np.savez(target, **arrays)
    WF.write_json(target.with_suffix('.json'), {'utc': WF.now(), 'sha256': WF.sha(target), 'n_eval': int(len(t.eval_rows)),
                                                'n_cal': int(len(c['cal']['rows'])), 'n_pop': int(len(pop)),
                                                'n_scored_sources': int(len(c['src'])), 'n_clones': int(c['n']),
                                                'equal_to_pretrain_adapt': {'path': str(ref_path), **equal}})
    log(f'sources: eval {len(t.eval_rows)}, cal {len(c["cal"]["rows"])}, pop {len(pop)}; {len(c["src"])} scored sources / '
        f'{c["n"]} clones')


def load_sources():
    path = WF.OUT / 'c-sources.npz'
    if WF.sha(path) != WF.read_json(path.with_suffix('.json'))['sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return {k: z[k].astype(np.int64) for k in z.files}


def ot_c(X):
    """The fate diagnostics' ot_one('C', ..., 'wot') on the given coordinates (its load_space replaced for the call)."""
    diag = WF.D()
    saved = diag.load_space
    diag.load_space = lambda name, space, S=None: X              # noqa: E731
    try:
        return diag.ot_one('C', 'given', 'wot', diag.System('C', with_expr=False), {})
    finally:
        diag.load_space = saved


def wot_stage(threads):
    """First check that the development space's CellTag-multi latents through this code path reproduce that space's
    stored WOT coupling within 1e-9; then WOT in this space -> OUT/wot-C.npz."""
    WF.addendum_bound()
    PA = WF.PA
    target = WF.OUT / 'wot-C.npz'
    if target.exists():
        raise SystemExit(f'{target} exists')
    with WF.limit_threads(threads):
        lat = WF.read_json(PA.CODEC_LAT / 's2-adapt-C' / 'encode.json')
        src = PA.CODEC_LAT / 's2-adapt-C' / 'C.npz'
        if WF.sha(src) != lat['latent']['C']['npz_sha256']:
            raise SystemExit(f'{src} changed')
        with np.load(src) as z:
            Xr = z['z'].astype(np.float64)
        mine, _ = ot_c(Xr)
        ref_path = PA.CODEC_OUT / 'ot' / 'C' / 's2a__wot.npz'
        if WF.sha(ref_path) != WF.read_json(ref_path.with_suffix('.json'))['npz_sha256']:
            raise SystemExit(f'{ref_path} changed')
        with np.load(ref_path) as z:
            ref = {k: z[k] for k in z.files}
        gate = {'reference': str(ref_path), 'max_abs_diff': {k: float(np.abs(mine[k] - ref[k]).max()) for k in ('test', 'cal')},
                'index_arrays_equal': {k: bool(np.array_equal(mine[k], ref[k])) for k in ('eval_rows', 'cal_rows', 'cal_clones')}}
        gate['pass'] = bool(all(v <= 1e-9 for v in gate['max_abs_diff'].values()) and all(gate['index_arrays_equal'].values()))
        log(f'reference WOT check: {gate}')
        if not gate['pass']:
            raise SystemExit('reference WOT check failed')
        arrays, info = ot_c(rep_array().astype(np.float64))
    np.savez(target, **arrays)
    info.update(npz_sha256=WF.sha(target), space=WF.SPACE, coordinates=str(rep_dir()), GT_wot_C=gate)
    WF.write_json(target.with_suffix('.json'), info)
    r = WF.D().cm_calibrated('C', arrays)
    log(f'WOT in this space written ({info["seconds"]}s); steps {json.dumps(WF.clean(info["steps"]))[:300]}')
    return r


def wot_arrays():
    path = WF.OUT / 'wot-C.npz'
    if WF.sha(path) != WF.read_json(path.with_suffix('.json'))['npz_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def wot_draws(design):
    """The system's WOT draws (default_rng(SEED + T), at most WOT_POOL cells of each pool)."""
    s = ss()
    return [np.sort(np.random.default_rng(s.SEED + int(T)).choice(p, min(s.WOT_POOL, len(p)), replace=False))
            for T, p in zip(design['targets'], design['pools'])]


def ready():
    """Check the CPU prerequisites of the GPU jobs (representations, sources, WOT with its check, the identity-model
    check, both student smokes and the table smoke) and write OUT/cpu-ready.json."""
    WF.addendum_bound()
    checks = {'reps': (rep_dir() / 'build.json').exists() and WF.SPACE_CFG[WF.SPACE]['sha256'] is not None,
              'sources': (WF.OUT / 'c-sources.json').exists(),
              'wot': (WF.OUT / 'wot-C.json').exists() and WF.read_json(WF.OUT / 'wot-C.json')['GT_wot_C']['pass'],
              'GT-D1-C cpu': (WF.OUT / 'gt-d1-c-cpu.json').exists() and WF.read_json(WF.OUT / 'gt-d1-c-cpu.json')['pass']}
    smokes = {arm: sorted(str(p) for p in (WF.ROOT / 'scratch').glob(f'smoke-c-{arm}-*/smoke.json')) for arm in ARMS}
    checks.update({f'smoke {arm}': bool(v) for arm, v in smokes.items()})
    tables_smoke = sorted(str(p) for p in (WF.ROOT / 'scratch').glob('smoke-c-tables-*/D1C-r1-s0.json'))
    checks['smoke tables'] = bool(tables_smoke)
    if not all(checks.values()):
        raise SystemExit(f'not ready: {checks}')
    WF.write_json(WF.OUT / 'cpu-ready.json', {'utc': WF.now(), 'checks': checks, 'smokes': smokes, 'tables_smoke': tables_smoke,
                                              'reps_sha256': WF.SPACE_CFG[WF.SPACE]['sha256'], 'environment': WF.env()})
    log(f'ready: {checks}')


# ------------------------------------------------------------------------------------------------ training, export


def arm_argv(arm, seed, out_dir, smoke=False, table=None):
    args = WF.base_argv(seed, out_dir, smoke)                 # the LARRY population command with the space's dataset
    if ARMS[arm] is not None:
        args += ['--lambda-psrc', f'{WF.LAMBDA:g}', '--psrc-targets', str(table or table_path(seed))]
    return args


def export(arm, seed, run_dir, out_dir, device, smoke=False):
    """K = 64 samples per source at D21 for the evaluation and calibration sources (ScaledNoiseGenerator(1, chunk 8)) and
    K = 8 population samples of the test D3 cells (unwrapped model); prediction seed = training seed."""
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = WF.evaluator()
    z = rep_array()
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    ckpt = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, z.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=WF.SOURCE_CHUNK).eval()
    src = load_sources()
    rows = {'test': src['eval_rows'], 'cal': src['cal_rows'], 'pop': src['pop_rows']}
    k, k_pop = WF.K, WF.K_POP
    if smoke:
        rows = {key: v[:16] for key, v in rows.items()}
        k, k_pop = 4, 2
    out_dir.mkdir(parents=True, exist_ok=False)
    delta = T_PRIMARY - T_EARLY
    started = time.time()
    fate = {f'{kind}_t21': ET.predict(wrapped, z[rows[kind]], delta, k, device, int(seed)) for kind in ('test', 'cal')}
    np.savez(out_dir / 'fate64.npz', test_rows=rows['test'], cal_rows=rows['cal'], **fate)
    pop = ET.predict(model, z[rows['pop']], delta, k_pop, device, int(seed))
    np.savez(out_dir / 'pop8.npz', source_rows=rows['pop'], t21=pop)
    for key, value in {**fate, 'pop': pop}.items():
        if value.ndim != 2 or value.shape[1] != z.shape[1] or not np.isfinite(value).all():
            raise SystemExit(f'{key}: bad prediction {value.shape}')
    WF.write_json(out_dir / 'summary.json', {
        'utc': WF.now(), 'arm': arm, 'space': WF.SPACE, 'system': 'C', 'seed': seed, 'smoke': smoke, 'run_dir': str(run_dir),
        'checkpoint': str(ckpt), 'checkpoint_sha256': WF.sha(ckpt), 'best_validation': results.get('best_validation'),
        'dim': int(z.shape[1]), 'k': {'fate64': k, 'pop8': k_pop}, 'prediction_seed': int(seed), 'delta': delta,
        'n_sources': {key: int(len(v)) for key, v in rows.items()},
        'layout': 'raw model coordinates; (n_sources * K, dim), source-major (row i*K + j)',
        'noise': WF.noise_parameters(model),
        'sha256': {name: WF.sha(out_dir / f'{name}.npz') for name in ('fate64', 'pop8')},
        'seconds': round(time.time() - started, 1), 'environment': WF.env()})
    log(f'export {arm} seed {seed} done {time.time() - started:.0f}s')


def job(arm, seed):
    device = WF.gpu_checks()
    WF.addendum_bound()
    if not (WF.OUT / 'cpu-ready.json').exists():
        raise SystemExit('the CPU stages have not passed (cpu-ready.json)')
    record = {'arm': arm, 'seed': seed, 'design': ARMS[arm], 'space': WF.SPACE, 'system': 'C', 'lambda': WF.LAMBDA}
    if ARMS[arm] is not None:
        record['table'] = str(table_path(seed))
        record['table_sha256'] = WF.table_record(table_path(seed))['sha256']
    run_dir, out_dir = WF.RUNS / arm / f'seed{seed}', WF.EXPORTS / f'{arm}-s{seed}'
    if out_dir.exists() or run_dir.exists():
        raise SystemExit(f'{run_dir} or {out_dir} exists')
    WF.run_training(arm_argv(arm, seed, run_dir), run_dir, record)
    export(arm, seed, run_dir, out_dir, device)


def smoke_table():
    """A uniform table over 64 drawn target cells per transition (every training source has a row): plumbing only."""
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, transition_key
    t = task()
    rng = np.random.default_rng(0)
    tables = {}
    for s, e in ((T_EARLY, T_MID), (T_EARLY, T_PRIMARY), (T_MID, T_PRIMARY)):
        src = np.where(np.isclose(t.t, s) & (t.split == 'train'))[0]
        tgt = np.sort(rng.choice(np.where(np.isclose(t.t, e) & (t.split == 'train'))[0], 64, replace=False))
        tables[transition_key(s, e)] = (src, tgt, np.full((len(src), len(tgt)), 1.0 / len(tgt)))
    path = WF.ROOT / 'scratch' / f'smoke-c-table-{time.strftime("%H%M%S")}' / 'uniform.npz'
    write_table(path, tables, TARGETS_SCHEMA, extra={'smoke': True})
    log(f'smoke table {path}')


def smoke(arm, table=None):
    """CPU: two updates of an arm (batch 64, small validation) and a tiny export; the config is compared with the
    reference LARRY run of seed 0 (CELLTAG_SMOKE_REF of the core instance when it is set)."""
    import torch
    base = WF.ROOT / 'scratch' / f'smoke-c-{arm}-{time.strftime("%H%M%S")}'
    if ARMS[arm] is not None and table is None:
        raise SystemExit('a student smoke needs --table')
    argv = arm_argv(arm, 0, str(base / 'run'), smoke=True, table=table)
    for flag, value, expect in WF.SMOKE_SIZES:
        WF.P2.setv(argv, flag, value, expect)
    argv += ['--batch-size', str(WF.SMOKE_BATCH)]
    seconds = WF.run_training(argv, base / 'run', {'smoke': arm, 'system': 'C', 'table': table})
    export(arm, 0, base / 'run', base / 'export', torch.device('cpu'), smoke=True)
    res = WF.read_json(base / 'run' / 'results.json')
    ref = WF.read_json(getattr(WF, 'CELLTAG_SMOKE_REF', None)              # the caller may name the reference run
                       or WF.ROOT / 's2xa' / 'runs' / 'L-e' / 'seed0' / 'results.json')
    keys = sorted(set(res['cfg']) | set(ref['cfg']))
    diff = {k: [ref['cfg'].get(k, '<absent>'), res['cfg'].get(k, '<absent>')] for k in keys
            if ref['cfg'].get(k, '<absent>') != res['cfg'].get(k, '<absent>')}
    allowed = {'epochs', 'batch_size', 'val_every', 'dataset', 'output_dir', 'lambda_psrc', 'psrc_targets', 'psrc_permute',
               'default_epochs'}    # CellTag config: 5,000 default epochs, unused (the recipe passes --epochs)
    unexpected = sorted(k for k in diff if k not in allowed and not k.startswith('validation'))
    WF.write_json(base / 'smoke.json', {'utc': WF.now(), 'arm': arm, 'system': 'C', 'table': table, 'train_seconds': seconds,
                                        'cfg': res['cfg'], 'cfg_diff_vs_s2xa_L_e_seed0 [s2xa L-e, this]': diff,
                                        'unexpected_cfg_keys': unexpected, 'n_params': res['n_params'],
                                        'dataset': res['dataset'], 'representation_dir': res.get('representation_dir'),
                                        'environment': WF.env()})
    log(f'smoke C {arm}: {base}; cfg differences vs the reference run: {sorted(diff)}; unexpected {unexpected}')
    if unexpected:
        raise SystemExit(f'smoke {arm}: unexpected cfg keys {unexpected}')


# ------------------------------------------------------------------------------------------------ D1 tables


def write_table(path, tables, schema, extra=None):
    """A psrc-targets-v1 table in the rows of this space (the core's write_table with the CellTag-multi fingerprints)."""
    build = WF.read_json(rep_dir() / 'build.json')
    archive = {'schema': np.array(schema), 'metadata_sha256': np.array(build['metadata_sha256']),
               'representations_sha256': np.array(build['representations_sha256']), 'transitions': np.array(list(tables))}
    summary = {}
    for key, (src, tgt, cond) in tables.items():
        cond32 = np.ascontiguousarray(cond, dtype=np.float32)
        sums = cond32.astype(np.float64).sum(1)
        if not (np.isfinite(cond32).all() and (cond32 >= 0).all() and np.abs(sums - 1.0).max() <= 1e-4):
            raise SystemExit(f'{path}: {key} rows are not finite non-negative distributions')
        archive[f'{key}__source_rows'] = np.asarray(src, dtype=np.int64)
        archive[f'{key}__target_rows'] = np.asarray(tgt, dtype=np.int64)
        archive[f'{key}__conditional'] = cond32
        summary[key] = {'n_sources': int(len(src)), 'n_targets': int(len(tgt)), 'row_sum_max_dev': float(np.abs(sums - 1).max())}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with open(tmp, 'wb') as f:
        np.savez(f, **archive)
    digest_ = WF.sha(tmp)
    os.replace(tmp, path)
    WF.write_json(path.with_suffix('.json'), {'utc': WF.now(), 'path': str(path), 'sha256': digest_, 'schema': schema,
                                              'space': WF.SPACE, 'system': 'C', 'tables': summary, **(extra or {}),
                                              'environment': WF.env()})
    return digest_


def median_sqdist(x, y, chunk=4096):
    """np.median of the squared distances (float64; rows computed in chunks on the device, the median on the host)."""
    n, m = x.shape[0], y.shape[0]
    flat = np.empty(n * m, dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        flat[s * m:e * m] = WF.sqdist(x[s:e], y).cpu().numpy().reshape(-1)
    return float(np.median(flat, overwrite_input=True))


def kernel_d1(samples, k, targets, eps, chunk=96):
    """The core's D1 kernel (model_kernels without the D2 projection; the median on the host for large matrices):
    log K_ij = log 1/k sum_k exp(-|yhat_ik - y_j|^2 / (eps m0)), m0 = median squared distance of the sample-0
    predictions to the targets."""
    import torch
    n = samples.shape[0] // k
    m = targets.shape[0]
    s3 = samples.reshape(n, k, -1)
    med = median_sqdist(s3[:, 0], targets)
    scale = 1.0 / (eps * med)
    logk = torch.empty((n, m), dtype=torch.float64, device=samples.device)
    lk = float(np.log(k))
    for s in range(0, n, chunk):
        x = s3[s:s + chunk].reshape(-1, samples.shape[1])
        c = x.shape[0] // k
        logk[s:s + c] = torch.logsumexp((WF.sqdist(x, targets) * (-scale)).reshape(c, k, m), 1) - lk
    return logk, med


def sinkhorn_c(a, b, logkernel, params):
    """The system's WOT solver on a kernel (the core's sinkhorn_kernel, POT method sinkhorn); POT's sinkhorn_stabilized
    for the same problem only if a row loses all mass (kernel underflow), recorded."""
    import ot
    try:
        plan_, info = WF.sinkhorn_kernel(a, b, logkernel, params)
        info['method'] = 'sinkhorn'
        return plan_, info
    except SystemExit as e:
        if 'lost all mass' not in str(e):
            raise
    eps = float(params['epsilon'])
    plan_, log_ = ot.unbalanced.sinkhorn_unbalanced(a, b, -eps * logkernel, reg=eps, reg_m=(params['lambda1'], params['lambda2']),
                                                    method='sinkhorn_stabilized', reg_type='entropy',
                                                    numItermax=params['numItermax'], stopThr=params['stopThr'], log=True)
    rows = plan_.sum(1)
    if not bool((rows > 0).all()):
        raise SystemExit('a coupling row lost all mass even with the stabilized solver')
    err = log_.get('err', [])
    return plan_, {'method': 'sinkhorn_stabilized', 'iterations_logged': len(err),
                   'final_err': float(err[-1]) if len(err) else None, 'mass': float(plan_.sum()),
                   'row_mass_min_max': [float(rows.min()), float(rows.max())]}


def conditional_stats(cond, labels=None, C=None):
    """Effective targets and largest weight of conditional rows (torch); pooled class composition for labelled targets."""
    import torch
    ent = -(cond * torch.log(torch.where(cond > 0, cond, torch.ones_like(cond)))).sum(1)
    q = lambda v: [float(torch.quantile(v.float().cpu()[:2_000_000], x)) for x in (0.05, 0.5, 0.95)]      # noqa: E731
    out = {'effective_targets_p5_p50_p95': q(ent.exp()), 'max_weight_p5_p50_p95': q(cond.max(1).values)}
    if labels is not None:
        comp = (cond @ torch.from_numpy(ss().onehot(labels, C)).to(cond.device)).cpu().numpy()
        out['pooled_class_composition'] = comp.mean(0).tolist()
    return out


def gt_identity_c(X, srcT, d12, d21, design, params, device):
    """Identity-model check: with every sample at its source (two identical samples), the kernel, plan and chain code
    reproduce WOT in this space (OUT/wot-C.npz) on the WOT sources."""
    import torch
    t = task()
    eps = float(params['epsilon'])
    T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    two = lambda rows: T_(np.repeat(X[rows].astype(np.float64), 2, axis=0))                   # noqa: E731
    unif = lambda n: torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)            # noqa: E731
    K1, _ = kernel_d1(two(srcT), 2, T_(X[d12]), eps)
    p1 = WF.sinkhorn_kernel(unif(len(srcT)), unif(len(d12)), K1, params)[0]
    del K1
    K2, _ = kernel_d1(two(d12), 2, T_(X[d21]), eps)
    p2 = WF.sinkhorn_kernel(unif(len(d12)), unif(len(d21)), K2, params)[0]
    del K2
    mass = (WF.rownorm(p1) @ p2 @ T_(ss().onehot(design['labels_of'][d21], t.C))).cpu().numpy()
    fates = mass / mass.sum(1, keepdims=True)
    ref = wot_arrays()
    mine = {'test': fates[np.searchsorted(srcT, t.eval_rows)], 'cal': fates[np.searchsorted(srcT, design['cal_rows'])]}
    out = {'max_abs_diff': {k: float(np.abs(mine[k] - ref[k]).max()) for k in ('test', 'cal')}}
    out['pass'] = all(v <= GT_TOL for v in out['max_abs_diff'].values())
    log(f'identity-model check: {out}')
    return out


def gt_stage(threads):
    """The identity-model check on the CPU before any GPU table job (same code) -> OUT/gt-d1-c-cpu.json."""
    import torch
    WF.addendum_bound()
    diag = WF.D()
    design = diag.cm_design(diag.System('C', with_expr=False))
    d12, d21 = wot_draws(design)
    started = time.time()
    with WF.limit_threads(threads):
        torch.set_num_threads(threads)
        out = gt_identity_c(rep_array(), design['src'], d12, d21, design, ss().OT_PARAMS, torch.device('cpu'))
    WF.write_json(WF.OUT / 'gt-d1-c-cpu.json', {'utc': WF.now(), **out, 'seconds': time.time() - started, 'environment': WF.env()})
    if not out['pass']:
        raise SystemExit('identity-model check (CPU) failed')


def tables_stage(seed, gate=False, smoke=False, source=None):
    """Round-1 tables of one seed from the population-trained model of the same seed: transitions 3_12 (every training
    day-3 cell over the day-12 draws, uniform masses), 3_21 (chained through the day-12 draws) and 12_21 (every
    training day-12 cell over the day-21 draws); the teacher row (the same pipeline on the WOT sources, scored like
    the WOT row); gate=True adds the identity-model check."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, transition_key
    device = WF.cuda_device() if smoke else WF.gpu_checks()
    if not smoke:
        WF.addendum_bound()
    out_root = (WF.ROOT / 'scratch' / f'smoke-c-tables-{time.strftime("%H%M%S")}') if smoke else None
    path = out_root / f'D1C-r1-s{seed}.npz' if smoke else table_path(seed)
    if path.exists():
        raise SystemExit(f'{path} exists')
    started = time.time()
    ET = WF.evaluator()
    diag = WF.D()
    t = task()
    design = diag.cm_design(diag.System('C', with_expr=False))
    if design['targets'] != [T_MID, T_PRIMARY]:
        raise SystemExit(f'unexpected CellTag chain {design["targets"]}')
    params = ss().OT_PARAMS
    eps = float(params['epsilon'])
    d12, d21 = wot_draws(design)
    wot_steps = WF.read_json(WF.OUT / 'wot-C.json')['steps']
    if [hashlib.sha256(d.tobytes()).hexdigest() for d in (d12, d21)] != [st['draw_sha256'] for st in wot_steps]:
        raise SystemExit('the day-12 / day-21 draws differ from the WOT draws in this space')
    X = rep_array()
    src3 = np.where(t.early & (t.split == 'train'))[0]
    all12 = np.where(np.isclose(t.t, T_MID) & (t.split == 'train'))[0]
    srcT = design['src']
    k = WF.K_TABLE
    if smoke:
        src3, srcT, k = src3[:40], srcT[:50], 4
        d12, d21 = d12[:300], d21[:200]
        all12 = np.unique(np.concatenate([d12, all12[:60]]))
    pos12 = np.searchsorted(all12, d12)
    if not np.array_equal(all12[np.minimum(pos12, len(all12) - 1)], d12):
        raise SystemExit('the D12 draws are not training D12 cells')
    run_dir = Path(source) if source is not None else WF.RUNS / 'L-e-C' / f'seed{seed}'
    ckpt = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, X.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=WF.SOURCE_CHUNK).eval()
    base = WF.PRED_SEED + PRED_OFFSET + 10 * seed
    timing = {}
    t0 = time.time()
    pred = {'3_12': ET.predict(wrapped, X[src3], T_MID - T_EARLY, k, device, base + 1),
            '12_21': ET.predict(wrapped, X[all12], T_PRIMARY - T_MID, k, device, base + 2),
            'teacher_3_12': ET.predict(wrapped, X[srcT], T_MID - T_EARLY, k, device, base + 3)}
    timing['predictions'] = time.time() - t0
    for key, value in pred.items():
        if not np.isfinite(value).all():
            raise SystemExit(f'non-finite predictions {key}')
    del model, wrapped
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    T_ = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    unif = lambda n: torch.full((n,), 1.0 / n, dtype=torch.float64, device=device)            # noqa: E731
    Y12, Y21 = T_(X[d12]), T_(X[d21])
    info = {'utc': WF.now(), 'space': WF.SPACE, 'system': 'C', 'design': 'D1C', 'seed': seed, 'source_run': str(run_dir),
            'source_checkpoint': str(ckpt), 'source_checkpoint_sha256': WF.sha(ckpt),
            'source_best_validation': results.get('best_validation'), 'k_table': k,
            'prediction_seeds': {'3_12': base + 1, '12_21': base + 2, 'teacher_3_12': base + 3},
            'kernel': {'eps': eps, 'normalization': 'median squared distance of the sample-0 predictions to the step targets'},
            'sinkhorn': params, 'masses': 'uniform (the CellTag WOT)', 'draws': 'the WOT draws (sha256 equal)', 'medians': {},
            'steps': {}, 'n': {'src3': int(len(src3)), 'all12': int(len(all12)), 'd12': int(len(d12)), 'd21': int(len(d21)),
                               'teacher_sources': int(len(srcT))}}
    t0 = time.time()
    s = T_(pred.pop('3_12'))
    K312, info['medians']['3_12'] = kernel_d1(s, k, Y12, eps)
    del s
    pi, info['steps']['3_12'] = sinkhorn_c(unif(len(src3)), unif(len(d12)), K312, params)
    del K312
    c312 = WF.rownorm(pi)
    del pi
    s12 = T_(pred['12_21'])
    sc = s12.reshape(len(all12), k, -1)[torch.from_numpy(pos12).to(device)].reshape(-1, X.shape[1])
    K12c, info['medians']['12_21_chain'] = kernel_d1(sc, k, Y21, eps)
    del sc
    chain, info['steps']['12_21_chain'] = sinkhorn_c(unif(len(d12)), unif(len(d21)), K12c, params)
    del K12c
    c321 = WF.rownorm(c312 @ chain)
    K12a, info['medians']['12_21_all'] = kernel_d1(s12, k, Y21, eps)
    del s12
    pi, info['steps']['12_21_all'] = sinkhorn_c(unif(len(all12)), unif(len(d21)), K12a, params)
    del K12a
    c1221 = WF.rownorm(pi)
    del pi
    timing['plans'] = time.time() - t0
    t0 = time.time()
    s = T_(pred.pop('teacher_3_12'))
    Kt, info['medians']['teacher_3_12'] = kernel_d1(s, k, Y12, eps)
    del s
    pi, info['steps']['teacher_3_12'] = sinkhorn_c(unif(len(srcT)), unif(len(d12)), Kt, params)
    del Kt
    mass = (WF.rownorm(pi) @ chain @ T_(ss().onehot(design['labels_of'][d21], t.C))).cpu().numpy()
    del pi
    fates = mass / mass.sum(1, keepdims=True)
    timing['teacher'] = time.time() - t0
    if gate and not smoke:
        t0 = time.time()
        info['GT_D1_C'] = gt_identity_c(X, srcT, d12, d21, design, params, device)
        timing['gate'] = time.time() - t0
        if not info['GT_D1_C']['pass']:
            raise SystemExit(f'identity-model check failed: {info["GT_D1_C"]}')
    labels21 = design['labels_of'][d21]
    stats = {'3_12': conditional_stats(c312), '3_21': conditional_stats(c321, labels21, t.C),
             '12_21': conditional_stats(c1221, labels21, t.C)}
    f32 = lambda x: x.to(torch.float32).cpu().numpy()      # noqa: E731
    tables = {transition_key(T_EARLY, T_MID): (src3, d12, f32(c312)),
              transition_key(T_EARLY, T_PRIMARY): (src3, d21, f32(c321)),
              transition_key(T_MID, T_PRIMARY): (all12, d21, f32(c1221))}
    del c312, c321, c1221, chain
    digest_ = write_table(path, tables, TARGETS_SCHEMA, extra={'design': 'D1C', 'round': 1, 'seed': seed, 'build': info,
                                                               'conditional_stats': stats, 'timing': timing})
    del tables
    teacher = {'test': fates[np.searchsorted(srcT, t.eval_rows)] if not smoke else fates,
               'cal': fates[np.searchsorted(srcT, design['cal_rows'])] if not smoke else fates,
               'eval_rows': t.eval_rows, 'cal_rows': design['cal_rows'], 'cal_clones': design['cal_clones']}
    if not smoke:
        WF.TEACHERS.mkdir(parents=True, exist_ok=True)
        tp = WF.TEACHERS / f'D1C-r1-s{seed}.npz'
        np.savez(tp, **teacher)
        WF.write_json(tp.with_suffix('.json'), {'utc': WF.now(), 'table_sha256': digest_, 'teacher_sha256': WF.sha(tp),
                                                'environment': WF.env()})
        r = WF.D().cm_calibrated('C', teacher)
        log(f'teacher T-D1-C seed {seed}: calibrated IG {r["cal"]["estimate"]:+.4f} (uncalibrated {r["uncal"]["estimate"]:+.4f})')
    log(f'D1-C tables seed {seed}: {path} ({digest_[:12]}) {time.time() - started:.0f}s {json.dumps(WF.clean(timing))}')


# ------------------------------------------------------------------------------------------------ labels and scores


def classify(threads):
    """Atlas labels (the system's rule: KNN(20) on the annotated target-time cells of training clones) of every export,
    in train-split z-scores of this space."""
    WF.addendum_bound()
    z = rep_array()
    mu, sd = standardization(z)
    src = load_sources()
    with WF.limit_threads(threads):
        atlas = pac().Atlas((z - mu) / sd, threads)
        for arm in ARMS:
            for seed in SEEDS:
                target = WF.LABELS / f'{arm}-s{seed}.npz'
                d = WF.EXPORTS / f'{arm}-s{seed}'
                if target.exists() or not (d / 'summary.json').exists():
                    continue
                rec = WF.read_json(d / 'summary.json')
                for name, dg in rec['sha256'].items():
                    if WF.sha(d / f'{name}.npz') != dg:
                        raise SystemExit(f'{d}/{name}.npz changed')
                arrays, within = {}, {}
                with np.load(d / 'fate64.npz') as f:
                    if not (np.array_equal(f['test_rows'], src['eval_rows']) and np.array_equal(f['cal_rows'], src['cal_rows'])):
                        raise SystemExit(f'{arm}-s{seed}: source rows differ')
                    for kind in ('test', 'cal'):
                        raw = f[f'{kind}_t21']
                        n = len(src['eval_rows'] if kind == 'test' else src['cal_rows'])
                        arrays[kind] = atlas.labels((raw - mu) / sd).reshape(n, WF.K)
                        within[kind] = WF.PA.within_share(raw, WF.K, mu, sd)
                WF.LABELS.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, **arrays)
                WF.write_json(target.with_suffix('.json'), {'utc': WF.now(), 'labels_sha256': WF.sha(target),
                                                            'export_sha256': rec['sha256'], 'within_source': within,
                                                            'classifier': 'atlas KNN(20), s2xa-C train z-scores'})
                log(f'classified C {arm}-s{seed}')


def label_arrays(arm, seed):
    path = WF.LABELS / f'{arm}-s{seed}.npz'
    rec = WF.read_json(path.with_suffix('.json'))
    if WF.sha(path) != rec['labels_sha256']:
        raise SystemExit(f'{path} changed')
    t = task()
    src = load_sources()
    with np.load(path) as z:
        return {'test': ss().counts_of(z['test'], t.C) / WF.K, 'cal': ss().counts_of(z['cal'], t.C) / WF.K,
                'cal_rows': src['cal_rows']}


def teacher_arrays(seed):
    path = WF.TEACHERS / f'D1C-r1-s{seed}.npz'
    rec = WF.read_json(path.with_suffix('.json'))
    if WF.sha(path) != rec['teacher_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
