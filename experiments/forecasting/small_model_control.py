#!/usr/bin/env python3
"""The parameter-matched small model: the generator with a DiT of about 0.6M parameters, trained and scored with the
forecasting protocol.

It is the from-scratch control of the forecasting pipeline (41.3M parameters, 20,000 updates without early stopping)
with one change: the DiT is the core package's opt-in micro size (hidden 64, depth 3, one head; 575,428 parameters at
dimension 128, counted as the 41,259,332 of the from-scratch control: every parameter of the built model, all
trainable).  Everything else is the from-scratch control's command: random initialization, the energy fine-tuning
objective, 20,000 updates without early stopping, the validation-best checkpoint after warmup, the learning rate chosen
with seed 0 from {1e-4, 3e-4, 1e-3} by the lowest best validation energy, then seeds 1 and 2 at the chosen rate.

  plan --part select   CPU: the nine seed-0 selection runs from the from-scratch control's final commands (seed,
                       learning rate, output directory and --dit-size changed); writes plan-select.json
  plan --part final    CPU: seeds 1 and 2 at each benchmark's chosen rate (seed 0 = the selection run); writes
                       plan-final-<bench>.json
  train                GPU: the given plan runs side by side on one GPU (resume state per run, so an interrupted run
                       continues), then each finished run's test export (K = 8 samples per test source)
  select               CPU: the learning-rate selection rule of the forecasting pipeline's fine-tuning
  score                CPU: the small model at the cut of the forecasting pipeline's joint score
                       (joint/joint/<bench>.json, the tables behind the forecasting comparison); --gate first reproduces
                       the from-scratch control's rows of that score
  readings             CPU: the readings fixed before any small-model run was trained, from the small model's scores and
                       the joint tables

Paths: $CAPCTL (default: the work directory small_model_control); the forecasting pipeline's work directory is read
only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

WORK = paths.repo()
CAP = Path(os.environ.get('CAPCTL', str(paths.work('small_model_control'))))
DYN = Path(os.environ.get('S2XE_DYN', str(paths.work('forecasting'))))    # the forecasting pipeline, read only
REP_ROOT = DYN / 'space' / 'tier1ws' / 'reps' / 'n2nxe128'                 # the shared space's representation root
REP = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}
BENCHES = tuple(REP)
LR_GRID = ('1e-4', '3e-4', '1e-3')
ARM = 'E-S-s2xe-micro'                         # scoring label: it sets the arm's CRC32 cut tag
ES = 'E-S-s2xe'
SIZE = 'micro'
N_PARAMS = 575_428                             # the core package's test of the micro size checks this count
NOSTOP_DROP = ('--early-stopping-patience', '--early-stopping-min-delta')
NORMALIZE_DROP = ('--lambda-comp', '--two-pass-backward-rows')
# from-scratch selection runs that had reached the full budget under the command with early stopping, reused by the
# forecasting pipeline
NOSTOP_REUSED_SELECTION = {('veres', '1e-3'), ('zesta', '1e-3')}
STATE = 'resume_state.pt'
LABEL = 'temporal'                             # export label (folder name)
BASELINE_POOL = ('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm_reimplementation')   # the snapshot baselines
METRICS = ('energy', 'mmd', 'variance_ratio', 'w2')
# the readings of the readings stage: keys readings.<name>.{other, metrics, direction}
SETTINGS = paths.repo('configs', 'forecasting', 'small_model.json')


def log(msg):
    print(f'[small model control {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    tmp.replace(path)


def git_head(path):
    return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                          check=True).stdout.strip()


def child_env(cpu=False):
    from experiments.forecasting.finetune.recipes import child_env as recipe_child_env
    return recipe_child_env(REP_ROOT, cpu=cpu)


def option(argv, flag):
    return argv[argv.index(flag) + 1]


def set_option(argv, flag, value):
    if argv.count(flag) != 1:
        raise SystemExit(f'{flag} must appear exactly once')
    argv[argv.index(flag) + 1] = str(value)


def drop(argv, flags):
    out, i = [], 0
    while i < len(argv):
        if argv[i] in flags:
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out


def bound_plan(path_plan):
    """A plan file (the runs and their exact commands)."""
    return read_json(path_plan)


# ------------------------------------------------------------------------------------------------ plans


def es_plan(part):
    """A plan part of the forecasting pipeline's from-scratch control."""
    return bound_plan(DYN / 'finetune' / f'plan-{ES}-{part}.json')


def es_template(bench):
    """The from-scratch control's final command of the benchmark (seed 1), the template of every small-model run."""
    plan = es_plan(f'nsfinal-{bench}')
    entry = plan['jobs'][f'table1-{bench}-s1']
    return plan, list(entry['argv'])


def micro_argv(template, seed, lr, out_dir):
    a = list(template)
    if '--init-checkpoint' in a:
        raise SystemExit('the template is not the from-scratch command')
    if option(a, '--dit-size') != 'small':
        raise SystemExit('the template DiT is not small')
    set_option(a, '--dit-size', SIZE)
    set_option(a, '--seed', seed)
    set_option(a, '--lr', lr)
    set_option(a, '--output-dir', out_dir)
    if any(f in a for f in NOSTOP_DROP + NORMALIZE_DROP) or option(a, '--epochs') != '20000':
        raise SystemExit('the template is not the command without early stopping')
    return a


def options(argv):
    """flag -> values of a run_intermediate_eval command (argparse ignores the order of flags)."""
    i, out = argv.index('-m') + 2, {}
    while i < len(argv):
        j = i + 1
        while j < len(argv) and not argv[j].startswith('--'):
            j += 1
        if argv[i] in out:
            raise SystemExit(f'{argv[i]} appears twice')
        out[argv[i]] = tuple(argv[i + 1:j])
        i = j
    return out


def check_against_es_selection(bench, lr, argv):
    """The from-scratch control's seed-0 selection command at the same rate (without the early-stopping flags) must
    equal the small-model command in every flag but --dit-size and --output-dir."""
    part = 'select' if (bench, lr) in NOSTOP_REUSED_SELECTION else 'nsselect'
    es = options(drop(list(es_plan(part)['jobs'][f'select-{bench}-lr{lr}']['argv']), NOSTOP_DROP + NORMALIZE_DROP))
    mine = options(list(argv))
    diff = sorted(k for k in set(es) | set(mine) if es.get(k) != mine.get(k))
    if diff != ['--dit-size', '--output-dir'] or es['--dit-size'] != ('small',) or mine['--dit-size'] != (SIZE,):
        raise SystemExit(f'{bench} lr {lr}: the small-model command differs from the from-scratch {part} in {diff}')
    return {'es_part': part, 'differs_only_in': diff}


def entry(bench, seed, lr, run_root, kind):
    argv_tpl = es_template(bench)[1]
    run_dir = Path(run_root) / f'seed{seed}'
    jid = f'select-{bench}-lr{lr}' if kind == 'select' else f'final-{bench}-s{seed}'
    return {'id': jid, 'bench': bench, 'seed': seed, 'lr': lr, 'kind': kind,
            'argv': micro_argv(argv_tpl, seed, lr, run_dir), 'run_root': str(run_root), 'run_dir': str(run_dir),
            'export': str(CAP / 'exports' / bench), 'done': str(CAP / 'done' / f'{jid}.json'),
            'segments': str(CAP / 'segments' / f'{jid}.jsonl')}


def stage_plan(args):
    part = args.part if args.part == 'select' else f'final-{args.bench}'
    out = CAP / f'plan-{part}.json'
    if out.exists():
        raise SystemExit(f'{out} exists')
    code = {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')}
    jobs, checks, sources = {}, {}, {}
    for bench in (BENCHES if args.part == 'select' else (args.bench,)):
        plan, _ = es_template(bench)
        sources[bench] = {'plan': str(DYN / 'finetune' / f'plan-{ES}-nsfinal-{bench}.json'),
                          'sha256': sha(DYN / 'finetune' / f'plan-{ES}-nsfinal-{bench}.json'),
                          'es_code': plan['code'], 'view_sha256': plan['view_sha256']}
        if args.part == 'select':
            for lr in LR_GRID:
                e = entry(bench, 0, lr, CAP / 'runs' / bench / f'lr{lr}', 'select')
                checks[e['id']] = check_against_es_selection(bench, lr, e['argv'])
                jobs[e['id']] = e
        else:
            sel = read_json(CAP / 'selection' / f'{bench}.json')
            for seed in (1, 2):
                e = entry(bench, seed, sel['lr'], CAP / 'runs' / bench / 'final', 'final')
                jobs[e['id']] = e
            e0 = dict(read_json(CAP / f'plan-select.json')['jobs'][f'select-{bench}-lr{sel["lr"]}'])
            e0.update(id=f'final-{bench}-s0', kind='final', reuse_selection=True,
                      done=str(CAP / 'done' / f'final-{bench}-s0.json'))
            jobs[e0['id']] = e0
            checks[bench] = {'selection': str(CAP / 'selection' / f'{bench}.json'),
                             'selection_sha256': sha(CAP / 'selection' / f'{bench}.json'), 'lr': sel['lr']}
    plan = {'schema': 'small-model-control-plan-v1', 'part': part, 'created_utc': now(), 'arm': ARM, 'dit_size': SIZE,
            'n_params_expected': N_PARAMS, 'code': code, 'representation_root': str(REP_ROOT), 'sources': sources,
            'checks': checks, 'jobs': jobs,
            'scores_existing_at_binding': 'none (no small-model run has been exported or scored)'}
    write_json(out, plan)
    log(f'{out} written ({len(jobs)} runs)')


def plan_entry(jid):
    part = 'select' if jid.startswith('select-') else 'final-' + jid.split('-')[1]
    plan = bound_plan(CAP / f'plan-{part}.json')
    return plan, plan['jobs'][jid]


# ------------------------------------------------------------------------------------------------ GPU stages


def gpu_name():
    return subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.strip()


class GpuSampler:
    """nvidia-smi every 15 s: the largest total and per-process memory used on the job's GPU."""

    def __init__(self):
        self.peak_total, self.peak_proc, self.samples, self._stop = 0, 0, 0, threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            r = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                               capture_output=True, text=True).stdout.split('\n')
            used = [int(x.split(',')[1]) for x in r if x.strip() and x.split(',')[1].strip().isdigit()]
            if used:
                self.peak_total, self.peak_proc = max(self.peak_total, sum(used)), max(self.peak_proc, max(used))
            self.samples += 1
            self._stop.wait(15)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()

    def result(self):
        return {'peak_total_mib': self.peak_total, 'peak_process_mib': self.peak_proc, 'samples': self.samples}


def train_one(e, max_wall, code, gpu, job_tag):
    """The forecasting pipeline's segment logic for one fine-tuning run (resume state, wall-clock limit), then the
    export."""
    done, run_dir, seg_log = Path(e['done']), Path(e['run_dir']), Path(e['segments'])
    state = run_dir / STATE

    def note(**kw):
        seg_log.parent.mkdir(parents=True, exist_ok=True)
        with seg_log.open('a') as handle:
            handle.write(json.dumps({'utc': now(), 'job': os.environ.get('SLURM_JOB_ID'), 'tag': job_tag,
                                     'node': os.environ.get('SLURMD_NODENAME'), 'code': code, **kw}) + '\n')
    if done.exists():
        note(event='already_done')
        return {'id': e['id'], 'status': 'already done'}
    if not e.get('reuse_selection') and not (run_dir / 'results.json').is_file():
        fresh = not state.exists()
        if fresh and run_dir.exists() and any(run_dir.iterdir()):
            aside = run_dir.with_name(f'{run_dir.name}.interrupted-{int(time.time())}')
            run_dir.rename(aside)
            note(event='moved_aside', to=str(aside))
        run_dir.mkdir(parents=True, exist_ok=True)
        if fresh:
            write_json(run_dir / 'small-model-train.json', {'utc': now(), 'id': e['id'], 'argv': e['argv'],
                                                            'gpu': gpu, 'code': code})
        argv = list(e['argv']) + ['--resume-state', str(state), '--max-wall-minutes', str(max_wall)]
        started = time.time()
        with (run_dir.parent / f'{run_dir.name}.log').open('a') as handle:
            handle.write(f'===== {now()} job {os.environ.get("SLURM_JOB_ID")} on {gpu} '
                         f'{"fresh start" if fresh else "resume"} =====\n')
            handle.flush()
            rc = subprocess.run([sys.executable, *argv], cwd=WORK, env=child_env(), stdout=handle,
                                stderr=subprocess.STDOUT).returncode
        status = read_json(run_dir / f'{STATE}.json') if (run_dir / f'{STATE}.json').exists() else None
        finished = (run_dir / 'results.json').is_file()
        note(event='trained', returncode=rc, train_wall_s=round(time.time() - started, 1), fresh=fresh,
             finished=finished, gpu=gpu, next_update=None if status is None else status.get('next_update'))
        if rc:
            return {'id': e['id'], 'status': f'training failed (rc {rc})'}
        if not finished:
            return {'id': e['id'], 'status': f'stopped at update {None if status is None else status.get("next_update")}'}
        (run_dir / 'command.txt').write_text(shlex.join(str(a) for a in e['argv']) + '\n')
    res = read_json(run_dir / 'results.json')
    if int(res['n_params']) != N_PARAMS or res['cfg']['dit_size'] != SIZE:
        return {'id': e['id'], 'status': f'unexpected model: {res["n_params"]} parameters, {res["cfg"]["dit_size"]}'}
    exports = {}
    if e['kind'] == 'final':
        exports['full'] = export(e)
    events = [json.loads(x) for x in seg_log.read_text().splitlines()] if seg_log.exists() else []
    write_json(done, {'utc': now(), 'id': e['id'], 'exports': exports, 'gpu': gpu, 'n_params': res['n_params'],
                      'best_validation': res.get('best_validation'), 'epochs': res.get('epochs'),
                      'segments': [x for x in events if x.get('event') == 'trained'],
                      'slurm_job': os.environ.get('SLURM_JOB_ID'), 'code': code})
    note(event='exported' if exports else 'trained_only', exports=exports)
    return {'id': e['id'], 'status': 'done', 'exports': exports}


def export(e):
    """The forecasting pipeline's test export: raw K = 8 predictions of every test source at every target time from
    the validation-best checkpoint, written by the unified evaluator."""
    rep = REP_ROOT / REP[e['bench']]
    out, seed = Path(e['export']), e['seed']
    if (out / LABEL / f'seed{seed}' / 'predictions.npz').exists():
        return str(out)
    argv = [sys.executable, paths.repo('experiments', 'forecasting', 'unified_evaluator.py'),
            '--representations', rep / 'representations.npz',
            '--metadata', rep / 'metadata.tsv', '--seeds', str(seed), '--k-samples', '8', '--max-target', '20000',
            '--json-only', '--out', out / f'unused-seed{seed}.json', '--ours', f'{LABEL}={e["run_root"]}',
            '--export-predictions', out, '--device', 'cuda']
    out.mkdir(parents=True, exist_ok=True)
    with (out / f'export-seed{seed}.log').open('a') as handle:
        rc = subprocess.run([str(a) for a in argv], cwd=WORK, env=child_env(), stdout=handle,
                            stderr=subprocess.STDOUT).returncode
    if rc:
        raise SystemExit(f'export failed ({rc}); see {out}/export-seed{seed}.log')
    return str(out)


def check_runtime(plan):
    """The code version (recorded with every run) and the representation files, checked against the sha256 that the
    from-scratch control's plan recorded for each file."""
    code = {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')}
    for bench, src in plan['sources'].items():
        for name, digest in src['view_sha256'][REP[bench]].items():     # the control's plans: {view: {file: sha256}}
            if sha(REP_ROOT / REP[bench] / name) != digest:
                raise SystemExit(f'{bench} {name}: sha256 differs from the plan')
    return code


def stage_train(args):
    entries = [plan_entry(j) for j in args.ids]
    code = check_runtime(entries[0][0])
    gpu = gpu_name()
    tag = os.environ.get('SLURM_JOB_NAME', 'manual')
    with GpuSampler() as sampler, concurrent.futures.ThreadPoolExecutor(len(entries)) as pool:
        results = list(pool.map(lambda pe: train_one(pe[1], args.max_wall_minutes, code, gpu, tag), entries))
    rec = {'utc': now(), 'job': os.environ.get('SLURM_JOB_ID'), 'ids': args.ids, 'results': results,
           'gpu': gpu, 'gpu_memory': sampler.result()}
    write_json(CAP / 'jobs' / f'{os.environ.get("SLURM_JOB_ID", "manual")}.json', rec)
    log(json.dumps(rec))
    if any(r['status'] not in ('done', 'already done') for r in results):
        raise SystemExit('some runs did not finish; run the same ids again (each continues from its resume state)')


# ------------------------------------------------------------------------------------------------ CPU stages


def stage_select(args):
    """The learning-rate rule of the forecasting pipeline's fine-tuning: the lowest
    best_validation.best_validation_metric (val_energy_standardized_mean) among the three seed-0 runs; a run must have
    finished with finite losses or be named in --unselectable with a reason; no tie band, no extension, edge flagged."""
    import math
    out_path = CAP / 'selection' / f'{args.bench}.json'
    if out_path.exists():
        raise SystemExit(f'{out_path} exists')
    bad = dict(x.split('=', 1) for x in args.unselectable)
    runs = {}
    for lr in LR_GRID:
        _, e = plan_entry(f'select-{args.bench}-lr{lr}')
        res_path = Path(e['run_dir']) / 'results.json'
        if lr in bad:
            runs[lr] = {'selectable': False, 'reason': bad[lr], 'run_dir': e['run_dir']}
            continue
        if not res_path.exists() or not Path(e['done']).exists():
            raise SystemExit(f'{args.bench} lr {lr}: not finished')
        res = read_json(res_path)
        losses = [h['loss'] for h in res['train_history'] if 'loss' in h]
        value = (res.get('best_validation') or {}).get('best_validation_metric')
        finite = value is not None and math.isfinite(value) and all(math.isfinite(x) for x in losses)
        runs[lr] = {'selectable': bool(finite), 'best_validation_metric': value,
                    'validation_metric': (res.get('best_validation') or {}).get('validation_metric'),
                    'best_update': (res.get('best_validation') or {}).get('epoch'), 'logged_losses': len(losses),
                    'run_dir': e['run_dir'], 'results_sha256': sha(res_path), 'n_params': res['n_params'],
                    'stop_update': max(h['epoch'] for h in res['train_history'] if 'epoch' in h) + 1}
    ok = {lr: r for lr, r in runs.items() if r['selectable']}
    if not ok:
        raise SystemExit(f'{args.bench}: no selectable run')
    lr = min(ok, key=lambda k: ok[k]['best_validation_metric'])
    es_sel = read_json(DYN / 'finetune' / 'selection' / f'{ES}-{args.bench}.json')
    write_json(out_path, {'utc': now(), 'bench': args.bench, 'grid': list(LR_GRID), 'runs': runs, 'lr': lr,
                          'edge': lr in (LR_GRID[0], LR_GRID[-1]), 'rule': stage_select.__doc__,
                          'es_s2xe_selection': {'lr': es_sel['lr'],
                                                'best_validation_metric': {k: v.get('best_validation_metric')
                                                                           for k, v in es_sel['runs'].items()}}})
    log(f'{args.bench}: lr {lr} ' + json.dumps({k: v.get('best_validation_metric') for k, v in runs.items()}))


def scorer():
    from experiments.forecasting import unified_evaluator as etu
    return etu


def joint_paths(bench):
    return DYN / 'joint' / 'joint' / f'{bench}.json', DYN / 'joint' / 'inputs' / bench / 'sources.json'


def score_rows(bench, arm, pattern, n_cut, seeds=(0, 1, 2)):
    """The unified evaluator's second pass for one arm whose predictions.npz hold raw latents, at the joint score's
    n_scored per target time: the same fixed test target pool, train-split standardization, the cut tags target|t and
    arm|seed|t, compute_branchsbm_style_metrics (W2, MMD², skip W1), the variance ratio and the unbiased energy
    distance."""
    import pandas as pd
    import torch
    from cellworldmodel.benchmark.common_metrics import compute_branchsbm_style_metrics, energy_distance_unbiased
    etu = scorer()
    rep = REP_ROOT / REP[bench]
    z = np.load(rep / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(rep / 'metadata.tsv', sep='\t')
    times = sorted(float(t) for t in meta['time'].astype(float).unique())
    train_ids = np.where(meta['split'].astype(str).to_numpy() == 'train')[0]
    mu = z[train_ids].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train_ids].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    std = lambda a: ((a - mu) / sd).astype(np.float32)  # noqa: E731
    rows = []
    for t in times[1:]:
        n = n_cut[t]
        target = std(z[etu.target_pool(meta, t, 20000)])
        if target.shape[0] < n:
            raise SystemExit(f'{bench} t={t}: target pool smaller than the joint cut')
        target_cut = etu.subsample(target, n, f'target|{t}')
        target_var = float(target_cut.var(axis=0).sum())
        for seed in seeds:
            preds = np.load(Path(pattern.format(seed=seed)) / 'predictions.npz')
            cloud = std(preds[str(t)].astype(np.float32))
            if cloud.shape[0] < n:
                raise SystemExit(f'{arm} seed {seed} t={t}: cloud smaller than the joint cut')
            cut = etu.subsample(cloud, n, f'{arm}|{seed}|{t}')
            m = compute_branchsbm_style_metrics(torch.from_numpy(cut), torch.from_numpy(target_cut), seed=seed,
                                                skip_w1=True)
            rows.append({'arm': arm, 'seed': seed, 'target_time': float(t), 'n_scored': int(n),
                         'n_pred_available': int(cloud.shape[0]), 'w2': float(m['branchsbm_w2_full_mean']),
                         'mmd': float(m['branchsbm_mmd_full_mean']), 'w2_top2': float(m['branchsbm_w2_top2_mean']),
                         'variance_ratio': float(cut.var(axis=0).sum() / target_var),
                         'energy': energy_distance_unbiased(cut, target_cut)})
            log(f'{bench} {arm} seed{seed} t={t}: n={n} energy={rows[-1]["energy"]:.5f} mmd={rows[-1]["mmd"]:.5f}')
    return rows


def compare(rows, ref_rows):
    """The joint scoring's own verification: n_scored equal; energy, W2, W2 top-2 and the variance ratio within 1e-9;
    MMD² within relative 1e-3 (float32 kernel sums follow the number of CPU threads)."""
    ref = {(r['arm'], int(r['seed']), float(r['target_time'])): r for r in ref_rows}
    worst, worst_rel = {m: 0.0 for m in ('energy', 'w2', 'w2_top2', 'variance_ratio', 'mmd')}, 0.0
    for r in rows:
        o = ref[(r['arm'], int(r['seed']), float(r['target_time']))]
        if int(o['n_scored']) != int(r['n_scored']):
            raise SystemExit('n_scored differs')
        for m in worst:
            worst[m] = max(worst[m], abs(float(r[m]) - float(o[m])))
        if float(o['mmd']) != 0.0:
            worst_rel = max(worst_rel, abs(float(r['mmd']) - float(o['mmd'])) / abs(float(o['mmd'])))
    exact = max(v for m, v in worst.items() if m != 'mmd') <= 1e-9
    return {'rows': len(rows), 'max_abs_diff': worst, 'max_rel_diff_mmd': worst_rel,
            'status': ('reproduced' if exact and worst['mmd'] <= 1e-9 else
                       'reproduced (MMD² to float32 rounding)' if exact and worst_rel <= 1e-3 else 'NOT REPRODUCED')}


def stage_score(args):
    for bench in args.bench:
        jpath, spath = joint_paths(bench)
        joint, sources = read_json(jpath), read_json(spath)
        launch = read_json(jpath.with_suffix('.launch.json'))['argv']
        if option(launch, '--k-samples') != '8' or option(launch, '--max-target') != '20000' \
                or '--energy-distance' not in launch:
            raise SystemExit(f'{jpath}: not the expected joint call')
        n_cut = {float(r['target_time']): int(r['n_scored']) for r in joint['rows']}
        src = {'joint': str(jpath), 'joint_sha256': sha(jpath), 'sources': str(spath), 'sources_sha256': sha(spath),
               'n_scored_per_target': {str(k): v for k, v in sorted(n_cut.items())}}
        if args.gate:
            out = CAP / 'scores' / f'gate-{bench}.json'
            rows = score_rows(bench, ES, sources['arms'][ES]['pattern'], n_cut)
            res = {'utc': now(), 'bench': bench, 'arm': ES, **src,
                   'comparison': compare(rows, [r for r in joint['rows'] if r['arm'] == ES]), 'rows': rows}
            write_json(out, res)
            log(f'gate {bench}: {res["comparison"]["status"]} {json.dumps(res["comparison"]["max_abs_diff"])}')
            if res['comparison']['status'] == 'NOT REPRODUCED':
                raise SystemExit('gate failed')
            continue
        out = CAP / 'scores' / f'{bench}.json'
        if out.exists():
            raise SystemExit(f'{out} exists')
        if not (CAP / 'scores' / f'gate-{bench}.json').exists():
            raise SystemExit(f'run --gate for {bench} first')
        pattern = str(CAP / 'exports' / bench / LABEL / 'seed{seed}')
        inputs = {s: sha(Path(pattern.format(seed=s)) / 'predictions.npz') for s in (0, 1, 2)}
        rows = score_rows(bench, ARM, pattern, n_cut)
        write_json(out, {'utc': now(), 'bench': bench, 'arm': ARM, **src, 'predictions_sha256': inputs,
                         'code': {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')},
                         'rows': rows})
        log(f'{out} written')


def per_seed_of(rows, arm):
    return {s: {m: float(np.mean([r[m] for r in rows if r['arm'] == arm and int(r['seed']) == s])) for m in METRICS}
            for s in (0, 1, 2)}


def paired(d, direction):
    """Three-seed paired difference (as the forecasting pipeline's readings): t 95 % interval (df 2), one-sided p in
    the direction fixed before scoring ('lower': H1 mean < 0; 'higher': H1 mean > 0) and the two-sided p."""
    from scipy import stats
    d = np.asarray(d, dtype=float)
    m, sd, n = float(d.mean()), float(d.std(ddof=1)), len(d)
    se = sd / np.sqrt(n)
    h = float(stats.t.ppf(0.975, n - 1) * se)
    t = m / se if se > 0 else (-np.inf if m < 0 else np.inf)
    one = float(stats.t.cdf(t, n - 1)) if direction == 'lower' else float(stats.t.sf(t, n - 1))
    return {'mean': m, 'ci95': [m - h, m + h], 'per_seed': d.tolist(), 'direction': direction, 'p_one_sided': one,
            'p_two_sided': float(2 * min(stats.t.cdf(t, n - 1), stats.t.sf(t, n - 1))),
            'excludes_0': bool(m - h > 0 or m + h < 0)}


def stage_readings(args):
    """The readings fixed before any small-model run was trained (the 'readings' block of SETTINGS): each reading is
    the small model minus another arm (the best snapshot baseline per metric or the from-scratch control), paired over
    the three seeds, with its stated direction."""
    pre = read_json(SETTINGS)
    res = {'utc': now(), 'settings_sha256': sha(SETTINGS),
           'benches': {}}
    for bench in BENCHES:
        table = read_json(DYN / 'joint' / 'tables' / f'{bench}.json')
        score = read_json(CAP / 'scores' / f'{bench}.json')
        if score['joint_sha256'] != table['joint_score_sha256']:
            raise SystemExit(f'{bench}: the small-model score used another joint score than the table')
        ps = {a: {int(s): v for s, v in x.items()} for a, x in table['per_seed'].items()}
        ps[ARM] = per_seed_of(score['rows'], ARM)
        mean = {a: {m: float(np.mean([ps[a][s][m] for s in (0, 1, 2)])) for m in METRICS} for a in ps}
        pool = [b for b in BASELINE_POOL if b in ps]
        best = {m: min(pool, key=lambda b: mean[b][m]) for m in ('energy', 'mmd')}
        r = {'table': str(DYN / 'joint' / 'tables' / f'{bench}.json'),
             'table_sha256': sha(DYN / 'joint' / 'tables' / f'{bench}.json'), 'baseline_pool': pool,
             'best_baseline': best, 'mean': {a: mean[a] for a in [ARM, ES, *pool]},
             'per_seed': {a: ps[a] for a in [ARM, ES, *pool]}}
        for key, spec in pre['readings'].items():
            other = {'best': None, 'es': ES}[spec['other']]
            for m in spec['metrics']:
                o = best[m] if other is None else other
                r[f'{key}:{m}'] = {'other': o, **paired([ps[ARM][s][m] - ps[o][s][m] for s in (0, 1, 2)],
                                                         spec['direction'])}
        r['D1:best_over_micro_energy'] = mean[best['energy']]['energy'] / mean[ARM]['energy']
        r['D1:best_over_es_energy'] = mean[best['energy']]['energy'] / mean[ES]['energy']
        gap = mean[best['energy']]['energy'] - mean[ES]['energy']
        r['D2:share_of_gap_kept'] = (mean[best['energy']]['energy'] - mean[ARM]['energy']) / gap if gap else None
        r['D3:variance_ratio'] = {a: mean[a]['variance_ratio'] for a in [ARM, ES, *pool]}
        res['benches'][bench] = r
    write_json(CAP / 'readings.json', res)
    log(f'{CAP / "readings.json"} written')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--part', choices=['select', 'final'], required=True)
    p.add_argument('--bench', choices=BENCHES, help='--part final: the benchmark whose selection is made')
    p.set_defaults(func=stage_plan)
    p = sub.add_parser('train')
    p.add_argument('--ids', nargs='+', required=True)
    p.add_argument('--max-wall-minutes', type=float, required=True)
    p.set_defaults(func=stage_train)
    p = sub.add_parser('select')
    p.add_argument('--bench', choices=BENCHES, required=True)
    p.add_argument('--unselectable', nargs='*', default=[])
    p.set_defaults(func=stage_select)
    p = sub.add_parser('score')
    p.add_argument('--bench', nargs='+', choices=BENCHES, default=list(BENCHES))
    p.add_argument('--gate', action='store_true')
    p.set_defaults(func=stage_score)
    sub.add_parser('readings').set_defaults(func=stage_readings)
    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
