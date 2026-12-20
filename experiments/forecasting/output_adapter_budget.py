#!/usr/bin/env python3
"""Is the output-adapter gap between the frozen pretrained and the frozen random generator robust to a longer adapter
budget?

A robustness check added after the main output-adapter reading (output_adapter.py with PROBE_SPACE=s2xe, U = 6,000
updates after the budget doubling) had been seen; it does not replace that reading.  Its adapters select late in their
budget.  The adapter's learning rate is warmup-cosine over the whole budget U (warmup 5 % of U, zero at U), so a longer
budget is a separate run with its own schedule, not a longer prefix of the U = 6,000 run.  Everything else is the main
reading's code path: output_adapter.py, its caches of the frozen generators, the learning rate selected at U = 6,000,
head seeds 0-2 (random arm R_s for seed s), validation every 100 updates, patience 2,000, min-delta 9e-6, the same
scoring.

Stages
  job      GPU, one benchmark: (1) gate: the U = 6,000 grid of the main reading rerun as it ran (24 lanes) and its
           selected lanes scored; gate.json compares the rerun with the main reading (default rule 'amendment-gate',
           ZESTA 'amendment-gate-2'; see gate_check); a failed gate stops the job.  (2) the six lanes at the selected
           learning rates (both arms x head seeds 0-2), fitted and scored at U = 12,000 and 24,000 with patience 2,000
           (the original recipe, reported descriptively), and at U = 12,000, 24,000, 48,000 and 96,000 without early
           stopping (the primary readings); --variants picks some of them.  Steps whose output exists are skipped; a
           step left half-written by an interrupted job is moved to partial/ and rerun.
  gate     CPU: recompute gate.json from a finished gate rerun.
  readings CPU: the readings from the main reading's U = 6,000 scores, the gate rerun and the longer budgets' scores.
  values   CPU: values.json (per study and budget, the numbers the figures use), from the readings.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import read_json

DYN = Path(os.environ.get('S2XE_DYN', str(paths.work('forecasting'))))   # the forecasting pipeline's work tree
OA_ROOT = DYN / 'output-adapter'
RT9 = paths.repo()                                 # the checkout that runs output_adapter.py
OAB = Path(os.environ.get('OABUDGET_ROOT', str(paths.work('output_adapter_budget'))))
REPS = DYN / 'space' / 'tier1ws' / 'reps' / 'n2nxe128'     # the forecasting pipeline's pool_root()
BENCHES = ('weinreb', 'veres', 'zesta')
PT, RND = 'PT-SL-s2xe+', 'R'
GRID_LRS = ('0.0003', '0.001', '0.003', '0.01')    # output_adapter.GRID_LRS
# longer-budget runs: key -> (U, patience).  Plain keys run without early stopping (patience 2,000 stopped several
# lanes while the cosine learning rate was still high) and are the primary readings; '<U>-patience2000' is the original
# recipe at that budget, reported descriptively
VARIANTS = {'12000-patience2000': (12000, 2000), '24000-patience2000': (24000, 2000), '24000': (24000, 0),
            '12000': (12000, 0), '48000': (48000, 0), '96000': (96000, 0)}
READ_KEYS = ('6000', '12000', '24000', '48000', '96000', '12000-patience2000', '24000-patience2000')
FIT_COMMON = ['--val-every', '100', '--min-delta', '9e-6', '--lane-chunk', '8', '--compile']
# strict gate: selected updates equal, adapter weights and test scores within these relative tolerances
GATE_W_REL, GATE_SCORE_REL = 1e-3, 1e-3
# relaxed gate ('amendment-gate', the default rule; see gate_check): scores within 1 %, per-seed contrast within 2 %
GATE_RULE = os.environ.get('OAB_GATE_RULE', 'amendment-gate')
AMEND_SCORE_REL, AMEND_CONTRAST_REL = 1e-2, 2e-2
GATE_RULE_BY_BENCH = {'zesta': 'amendment-gate-2'}     # ZESTA: the relaxed gate without the score tolerance
T975_DF2 = 4.302652729911275                       # t quantile 0.975, 2 degrees of freedom


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f'.tmp{os.getpid()}')   # two jobs of one study may write gate.json
    tmp.write_text(json.dumps(obj, indent=1, default=float) + '\n')
    tmp.replace(path)


def r9_selection(bench):
    return OA_ROOT / 'grid' / bench / 'selection-U6000.json'


def r9_grid(bench):
    return OA_ROOT / 'grid' / bench / 'U6000'


def gate_dir(bench):
    return OAB / 'gate' / bench / 'U6000'


def variant_dir(bench, key):
    U, patience = VARIANTS[key]
    return OAB / 'budget' / bench / (f'U{U}' if patience else f'U{U}-nostop')


# ------------------------------------------------------------------------------------------------ GPU job


def probe(argv, log):
    """output_adapter.py <argv> with the environment of the forecasting pipeline's output-adapter stage."""
    env = dict(os.environ, PROBE_SPACE='s2xe', S2XE_DYN=str(DYN), PROBE_ROOT=str(OA_ROOT),
               CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(REPS), CWM_PAPER_BENCH_STANDARDIZE_METRICS='1',
               PYTHONPATH=f'{RT9 / "src"}:{RT9}')
    cmd = [sys.executable, str(paths.repo('experiments', 'forecasting', 'output_adapter.py')), *argv]
    print(f'[{utc()}] {" ".join(cmd)}', flush=True)
    with open(log, 'a') as f:
        f.write(f'# {utc()} {" ".join(cmd)}\n')
        f.flush()
        rc = subprocess.run(cmd, env=env, cwd=str(RT9), stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise SystemExit(f'output_adapter.py {argv[0]}: exit {rc} (log {log})')


def fresh(out_dir, done_file):
    """True when the step must run; a directory without its final file (an interrupted job) is moved to partial/."""
    out_dir = Path(out_dir)
    if (out_dir / done_file).exists():
        print(f'[{utc()}] {out_dir / done_file} exists: skip', flush=True)
        return False
    if out_dir.exists():
        dest = OAB / 'partial' / f'{out_dir.parent.name}-{out_dir.name}-{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}'
        dest.parent.mkdir(parents=True, exist_ok=True)
        out_dir.rename(dest)
        print(f'[{utc()}] moved half-written {out_dir} to {dest}', flush=True)
    return True


def selected_lrs(bench):
    sel = read_json(r9_selection(bench))
    if sel['action'] != 'proceed' or sel['U'] != 6000:
        raise SystemExit(f'{r9_selection(bench)}: not the proceeding U = 6,000 selection')
    return {arm: float(v['lr']) for arm, v in sel['arms'].items()}


def stage_job(args):
    import torch
    gpu = torch.cuda.get_device_name(0)
    r9_gpu = read_json(r9_grid(args.bench) / 'fit.json')['environment']['gpu']
    if gpu != r9_gpu:
        raise SystemExit(f'GPU {gpu}, the main reading ran on {r9_gpu}: the gate needs the same GPU type')
    bench = args.bench
    logs = OAB / 'logs' / 'probe'
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f'{bench}-{os.environ.get("SLURM_JOB_ID", "local")}.log'
    # (1) gate: the main reading's U = 6,000 grid as cmd_grid ran it (fit, then the selected lanes scored as
    # --score-grid did)
    g = gate_dir(bench)
    if fresh(g, 'fit.json'):
        probe(['fit', '--bench', bench, '--backbones', PT, RND, '--replicates', 'full:0-2', '--lrs', *GRID_LRS,
               '--epochs', '6000', '--patience', '2000', *FIT_COMMON, '--out', str(g)], log)
    if not (g / 'scores-selected.json').exists():
        probe(['score', '--fit', str(g), '--hierarchical', '--selection', str(r9_selection(bench)),
               '--out', str(g / 'scores-selected.json')], log)
    gate = gate_check(bench)
    write_json(OAB / 'gate' / bench / 'gate.json', gate)
    print(json.dumps({'gate': bench, 'pass': gate['pass'], 'bitwise_heads': gate['heads']['bitwise_all_lanes']}),
          flush=True)
    if not gate['pass']:
        raise SystemExit(f'gate failed for {bench}: see {OAB / "gate" / bench / "gate.json"}')
    # (2) the longer budgets: six lanes at the selected learning rates
    lrs = selected_lrs(bench)
    for key in args.variants:
        U, patience = VARIANTS[key]
        d = variant_dir(bench, key)
        if fresh(d, 'fit.json'):
            probe(['fit', '--bench', bench, '--backbones', PT, RND, '--replicates', 'full:0-2', '--lr-map',
                   f'{PT}={lrs[PT]}', f'{RND}={lrs[RND]}', '--epochs', str(U), '--patience', str(patience),
                   *FIT_COMMON, '--out', str(d)], log)
        if not (d / 'scores.json').exists():
            probe(['score', '--fit', str(d), '--hierarchical', '--out', str(d / 'scores.json')], log)
    print(f'[{utc()}] {bench} done', flush=True)


# ------------------------------------------------------------------------------------------------ gate


def lane_key(lane):
    return (lane['arm'], lane['backbone'], lane['kind'], int(lane['index']), float(lane['lr']))


def gate_check(bench):
    """Compare the gate rerun with the main reading's U = 6,000 grid.

    Strict gate (pass_bound): same configuration, lanes and caches, every lane's selected update equal, the adapter
    weights of the selected lanes and their test energy distance and MMD^2 (plain and hierarchical) within the relative
    tolerances; bitwise equality reported.  Float-level run-to-run differences from the first validation on change
    single lanes' selected updates and the weights, so two relaxed rules check that the choices and the conclusion are
    unchanged: 'amendment-gate' (the default) requires the same learning-rate choice, the same selected updates of
    the six selected lanes, their test scores within 1 % and the per-seed pretrained-minus-random energy distance
    within 2 %; 'amendment-gate-2' (ZESTA, whose 234 test sources make small adapter differences visible in the
    scores) drops the score tolerance and records the score differences.  The rule applied is written to gate.json."""
    r9, new = r9_grid(bench), gate_dir(bench)
    f9, fn = read_json(r9 / 'fit.json'), read_json(new / 'fit.json')
    out = {'schema': 'output-adapter-budget-gate-v1', 'bench': bench, 'utc': utc(), 'r9_fit': str(r9),
           'rerun_fit': str(new),
           'r9_environment': f9['environment'], 'rerun_environment': fn['environment'],
           'tolerances': {'weights_rel': GATE_W_REL, 'scores_rel': GATE_SCORE_REL}}
    same_cfg = all(f9[k] == fn[k] for k in ('epochs', 'val_every', 'patience', 'min_delta', 'hidden', 'k', 'batch'))
    same_lanes = [lane_key(a) for a in f9['lanes']] == [lane_key(b) for b in fn['lanes']]
    same_caches = {b: c['sha256'] for b, c in f9['caches'].items()} == {b: c['sha256'] for b, c in fn['caches'].items()}
    upd = [(a['best_epoch'], b['best_epoch']) for a, b in zip(f9['lanes'], fn['lanes'])]
    out['config_equal'], out['lanes_equal'], out['caches_equal'] = same_cfg, same_lanes, same_caches
    out['selected_updates_equal'] = bool(same_lanes and all(x == y for x, y in upd))
    out['selected_updates'] = [{'arm': a['arm'], 'index': a['index'], 'lr': a['lr'], 'r9': x, 'rerun': y}
                               for a, (x, y) in zip(f9['lanes'], upd)]
    h9, hn = np.load(r9 / 'heads.npz'), np.load(new / 'heads.npz')
    lrs = selected_lrs(bench)
    chosen = [j for j, l in enumerate(f9['lanes']) if float(l['lr']) == lrs[l['arm'] if l['arm'] in lrs else RND]]
    heads = {'bitwise_all_lanes': all(np.array_equal(h9[k], hn[k]) for k in ('w1', 'b1', 'w2', 'b2')), 'lanes': {}}
    w_ok = True
    for j in chosen:
        rel = {}
        for k in ('w1', 'b1', 'w2', 'b2'):
            scale = float(np.abs(h9[k][j]).max()) or 1.0
            rel[k] = float(np.abs(h9[k][j].astype(np.float64) - hn[k][j]).max() / scale)
        heads['lanes'][str(j)] = {'arm': f9['lanes'][j]['arm'], 'index': f9['lanes'][j]['index'], 'max_rel_diff': rel}
        w_ok &= max(rel.values()) <= GATE_W_REL
    out['heads'] = heads
    s9 = {(r['arm'], r['index']): r for r in read_json(r9 / 'scores-selected.json')['rows']}
    sn = {(r['arm'], r['index']): r for r in read_json(new / 'scores-selected.json')['rows']}
    scores, s_ok = [], set(s9) == set(sn) and len(s9) == 6
    for key in sorted(s9):
        for mode in ('plain', 'hier'):
            for m in ('energy', 'mmd'):
                a, b = s9[key][mode][m], sn.get(key, {}).get(mode, {}).get(m)
                rel = None if b is None else abs(b - a) / abs(a)
                s_ok &= rel is not None and rel <= GATE_SCORE_REL
                scores.append({'arm': key[0], 'index': key[1], 'mode': mode, 'metric': m, 'r9': a, 'rerun': b,
                               'rel_diff': rel})
    out['scores'] = scores
    out['pass_bound'] = bool(same_cfg and same_lanes and same_caches and out['selected_updates_equal'] and w_ok and s_ok)
    # relaxed gate: the learning-rate choice, the six selected lanes' selected updates, their test scores within 1 % and
    # the per-seed pretrained-minus-random energy distance within 2 % of the main reading's
    lr_new = {}
    for arm in (PT, RND):
        means = {}
        for lane in fn['lanes']:
            if lane['arm'] == arm and lane['kind'] == 'full':
                means.setdefault(float(lane['lr']), []).append(lane['best_val'])
        means = {lr: float(np.mean(v)) for lr, v in means.items() if len(v) == 3}
        lr_new[arm] = min(means, key=lambda lr: (means[lr], lr))
    sel_upd = all(f9['lanes'][j]['best_epoch'] == fn['lanes'][j]['best_epoch'] for j in chosen)
    sc_ok = s_ok or all(s['rel_diff'] is not None and s['rel_diff'] <= AMEND_SCORE_REL for s in scores)
    contrast = []
    for i in range(3):
        a = s9[(PT, i)]['plain']['energy'] - s9[(RND, i)]['plain']['energy']
        b = sn[(PT, i)]['plain']['energy'] - sn[(RND, i)]['plain']['energy']
        contrast.append({'index': i, 'r9': a, 'rerun': b, 'rel_diff': abs(b - a) / abs(a)})
    amend = {'lr_selection': {'r9': lrs, 'rerun': lr_new, 'equal': lr_new == lrs},
             'selected_lane_updates_equal': bool(sel_upd), 'scores_within': AMEND_SCORE_REL, 'scores_ok': bool(sc_ok),
             'contrast_within': AMEND_CONTRAST_REL, 'contrast': contrast,
             'contrast_ok': all(c['rel_diff'] <= AMEND_CONTRAST_REL for c in contrast)}
    amend['pass'] = bool(same_cfg and same_lanes and same_caches and amend['lr_selection']['equal'] and sel_upd
                         and sc_ok and amend['contrast_ok'])
    # relaxed gate without the score tolerance (ZESTA): the same choices and the per-seed contrast within 2 %; the score
    # differences recorded, not gated
    amend['pass_without_scores'] = bool(same_cfg and same_lanes and same_caches and amend['lr_selection']['equal']
                                        and sel_upd and amend['contrast_ok'])
    out['amendment_gate'] = amend
    rule = GATE_RULE_BY_BENCH.get(bench, GATE_RULE)
    out['pass'] = {'amendment-gate': amend['pass'], 'amendment-gate-2': amend['pass_without_scores']}.get(
        rule, out['pass_bound'])
    out['rule'] = rule
    return out


def stage_gate(args):
    for bench in args.bench:
        gate = gate_check(bench)
        write_json(OAB / 'gate' / bench / 'gate.json', gate)
        print(json.dumps({'bench': bench, 'pass': gate['pass'], 'bitwise': gate['heads']['bitwise_all_lanes']}))


# ------------------------------------------------------------------------------------------------ readings


def t_cdf_df2(t):
    """Student t CDF with 2 degrees of freedom (closed form)."""
    return 0.5 + t / (2.0 * math.sqrt(2.0 + t * t))


def paired_t(diffs):
    """Mean, t 95 % interval (df 2) and one-sided p (alternative: mean below 0) of three paired differences."""
    d = np.asarray(diffs, dtype=np.float64)
    if d.size != 3:
        raise ValueError('three paired differences expected')
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(3.0)
    p = (1.0 if mean >= 0 else 0.0) if se == 0 else t_cdf_df2(mean / se)
    return {'per_seed': d.tolist(), 'mean': mean, 'sd': sd, 'lo': mean - T975_DF2 * se, 'hi': mean + T975_DF2 * se,
            'p_one_sided': float(p)}


def holm(pvals):
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    out, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (len(items) - i) * p))
        out[name] = running
    return out


def load_run(bench, key, ref='r9'):
    """Per arm and head seed: plain test scores, validation energy and selected update of one run's lanes at the
    selected learning rates (key '6000': the main reading's grid and its scores-selected.json with ref='r9', or the gate
    rerun with ref='u7')."""
    if key == '6000':
        U, patience = 6000, 2000
        base = r9_grid(bench) if ref == 'r9' else gate_dir(bench)
        fit_dir, scores = base, base / 'scores-selected.json'
    else:
        U, patience = VARIANTS[key]
        fit_dir = variant_dir(bench, key)
        scores = fit_dir / 'scores.json'
    fit = read_json(fit_dir / 'fit.json')
    if fit['epochs'] != U or fit['patience'] != (patience or None):
        raise ValueError(f'{fit_dir}: budget {fit["epochs"]}, patience {fit["patience"]}; expected {U}, {patience}')
    lrs = selected_lrs(bench)
    rows = read_json(scores)['rows']
    out = {}
    for arm in (PT, RND):
        ar = sorted((r for r in rows if r['arm'] == arm and r['kind'] == 'full'), key=lambda r: r['index'])
        if [r['index'] for r in ar] != [0, 1, 2] or any(float(r['lr']) != lrs[arm] for r in ar):
            raise ValueError(f'{scores}: {arm} lanes are not head seeds 0-2 at the selected learning rate')
        lanes = {int(l['index']): l for l in fit['lanes'] if l['arm'] == arm and float(l['lr']) == lrs[arm]}
        out[arm] = {
            'backbone': [r['backbone'] for r in ar],
            'energy': [r['plain']['energy'] for r in ar], 'mmd': [r['plain']['mmd'] for r in ar],
            'energy_per_target': {t: [r['plain']['per_target'][t]['energy'] for r in ar]
                                  for t in ar[0]['plain']['per_target']},
            'val': [float(lanes[i]['best_val']) for i in range(3)],
            'selected_update': [int(lanes[i]['best_epoch']) + 1 for i in range(3)],
            'stopped_early': [bool(lanes[i]['stopped']) for i in range(3)],
            'final_update': int(fit['final_epoch']) + 1,
        }
        out[arm]['in_last_tenth'] = [u > 0.9 * U for u in out[arm]['selected_update']]
    out['fit'] = str(fit_dir)
    out['scores'] = str(scores)
    out['gpu'] = fit['environment'].get('gpu')
    out['fit_seconds'] = fit['seconds']
    out['patience'] = fit['patience']
    return out


def stage_readings(args):
    plan = read_json(args.plan)
    r9 = read_json(args.r9_results)['benches']
    budgets = READ_KEYS
    res = {'schema': 'output-adapter-budget-readings-v1', 'utc': utc(), 'plan_sha256': sha256_file(args.plan),
           'post_hoc': plan['post_hoc'], 'benches': {}, 'holm': {}, 'bootstrap_trigger': {}}
    runs = {b: {U: load_run(b, U) for U in budgets} for b in BENCHES}
    rerun = {b: load_run(b, '6000', ref='u7') for b in BENCHES}   # each arm's change is also read against the rerun
    res['gate'] = {b: {k: read_json(OAB / 'gate' / b / 'gate.json')[k] for k in ('pass', 'pass_bound', 'rule')}
                   for b in BENCHES}
    for b in BENCHES:
        cur = res['benches'][b] = {'lr': selected_lrs(b), 'budgets': {}, 'longer_minus_6000': {},
                                   'r9_bound': {m: r9[b]['contrasts'][f'{PT} - random']['hier'][m]
                                                for m in ('energy', 'mmd')}}
        for U in budgets:
            run = runs[b][U]
            cur['budgets'][str(U)] = {
                'pretrained_minus_random': {m: paired_t(np.subtract(run[PT][m], run[RND][m])) for m in ('energy', 'mmd')},
                'arms': {arm: {k: run[arm][k] for k in ('backbone', 'energy', 'mmd', 'val', 'selected_update',
                                                        'in_last_tenth', 'stopped_early', 'energy_per_target')}
                         for arm in (PT, RND)},
                'arm_means': {arm: {m: float(np.mean(run[arm][m])) for m in ('energy', 'mmd', 'val')}
                              for arm in (PT, RND)},
                'final_update': run[PT]['final_update'], 'gpu': run['gpu'], 'fit': run['fit'], 'scores': run['scores'],
                'fit_seconds': run['fit_seconds'], 'patience': run['patience']}
            if U != '6000':
                cur['longer_minus_6000'][str(U)] = {
                    ref: {arm: {m: paired_t(np.subtract(run[arm][m], base[arm][m])) for m in ('energy', 'mmd', 'val')}
                          for arm in (PT, RND)}
                    for ref, base in (('r9', runs[b]['6000']), ('u7_rerun', rerun[b]))}
        u7 = rerun[b]
        cur['u7_rerun_6000'] = {
            'pretrained_minus_random': {m: paired_t(np.subtract(u7[PT][m], u7[RND][m])) for m in ('energy', 'mmd')},
            'arms': {arm: {k: u7[arm][k] for k in ('energy', 'mmd', 'val', 'selected_update', 'in_last_tenth')}
                     for arm in (PT, RND)}, 'gpu': u7['gpu'], 'fit': u7['fit']}
    for U in budgets:
        for m in ('energy', 'mmd'):
            ps = {b: res['benches'][b]['budgets'][str(U)]['pretrained_minus_random'][m]['p_one_sided'] for b in BENCHES}
            res['holm'].setdefault(str(U), {})[m] = holm(ps)
    for b in BENCHES:     # the gap of each budget as a share of the 6,000 gap (seed means)
        g6 = res['benches'][b]['budgets']['6000']['pretrained_minus_random']['energy']['mean']
        res['benches'][b]['gap_ratio_to_6000'] = {
            key: res['benches'][b]['budgets'][key]['pretrained_minus_random']['energy']['mean'] / g6 for key in budgets}
    for b in BENCHES:     # the bootstrap rule on the primary 24,000 reading (no early stopping): a benchmark whose gap
        # is closer to 0 than half the main reading's gap, or whose interval contains 0, would get the training-cell
        # bootstrap at 24,000 (recorded here; the bootstrap itself is not part of this module)
        c = res['benches'][b]['budgets']['24000']['pretrained_minus_random']['energy']
        half = 0.5 * res['benches'][b]['r9_bound']['energy']['mean']
        res['bootstrap_trigger'][b] = {'mean_24000': c['mean'], 'half_r9': half, 'below_half': c['mean'] > half,
                                       'interval_contains_0': c['hi'] >= 0.0,
                                       'trigger': bool(c['mean'] > half or c['hi'] >= 0.0)}
    write_json(args.out, res)
    print(json.dumps({'holm': res['holm'], 'trigger': {b: v['trigger'] for b, v in res['bootstrap_trigger'].items()}},
                     indent=1))


def stage_values(args):
    """values.json for the figures: per study and budget the adapter's learning rate, selected updates, per-seed and
    per-target-time test scores of both arms, and pretrained minus random with its t interval and Holm p (arm keys:
    PT-SL-s2xe+ = the pretrained generator, R = the random generator)."""
    r = read_json(args.readings)
    out = {'schema': 'output-adapter-budget-values-v1', 'utc': utc(), 'source': str(args.readings),
           'plan_sha256': r['plan_sha256'],
           'post_hoc': r['post_hoc'], 'arm_names': {PT: 'pretrained generator, frozen', RND: 'random generator, frozen'},
           'interval': 'paired t over head seeds 0-2 (df 2), not the training-cell bootstrap of the main reading',
           'benches': {}}
    for b in BENCHES:
        rb = r['benches'][b]
        cur = out['benches'][b] = {'learning_rate': rb['lr'], 'r9_bound_bootstrap': rb['r9_bound'], 'budgets': {}}
        for U, x in rb['budgets'].items():
            cur['budgets'][U] = {
                'selected_updates': {a: x['arms'][a]['selected_update'] for a in (PT, RND)},
                'in_last_tenth': {a: x['arms'][a]['in_last_tenth'] for a in (PT, RND)},
                'per_seed': {a: {m: x['arms'][a][m] for m in ('energy', 'mmd', 'val')} for a in (PT, RND)},
                'per_target_energy_seed_mean': {a: {t: float(np.mean(v)) for t, v in x['arms'][a]['energy_per_target'].items()}
                                                for a in (PT, RND)},
                'pretrained_minus_random': {m: dict(x['pretrained_minus_random'][m], holm_p=r['holm'][U][m][b])
                                            for m in ('energy', 'mmd')}}
        cur['longer_minus_6000'] = rb['longer_minus_6000']
        cur['u7_rerun_6000'] = rb['u7_rerun_6000']
    write_json(args.out, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('job')
    p.add_argument('--bench', choices=BENCHES, required=True)
    p.add_argument('--variants', nargs='+', choices=list(VARIANTS), default=list(VARIANTS))
    p.set_defaults(func=stage_job)
    p = sub.add_parser('gate')
    p.add_argument('--bench', choices=BENCHES, nargs='+', default=list(BENCHES))
    p.set_defaults(func=stage_gate)
    p = sub.add_parser('readings')
    p.add_argument('--plan', required=True, help='design file of this check (its post_hoc note is copied)')
    p.add_argument('--r9-results', required=True, help='results.json of the main reading (output_adapter.py collect)')
    p.add_argument('--out', required=True)
    p.set_defaults(func=stage_readings)
    p = sub.add_parser('values')
    p.add_argument('--readings', required=True)
    p.add_argument('--out', required=True)
    p.set_defaults(func=stage_values)
    args = ap.parse_args()
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
