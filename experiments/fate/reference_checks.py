#!/usr/bin/env python3
"""Reference checks of the per-cell fate comparison and of the pretrained start of the forecasting fine-tunes.

Nothing below re-implements transport, projection, export or scoring: the fate pipeline (``experiments.fate.pipeline``)
and the forecasting pipeline (``experiments.forecasting.pipeline``) are used read only, and their functions are called.

Stages:
  e3           CPU: WOT (inductive) on LARRY (WOT (default)'s solver and draws, training day-2 sources only, test and
               validation sources from their 20 nearest training sources) and its per-cell fate scores against round 2
               and WOT (default); the stage runs ``experiments.fate.wot_inductive``'s e3
  e4-gpu       GPU: for each arm, time course and seed of the forecasting fine-tunes, the parameters before the first
               update (``experiments.fate.save_initial_parameters``), their K = 8 export with the unified evaluator, and
               the update-250 export of seed 0 again on the GPU type of this run
  e4-score     CPU: the fixed-budget scorer call of the forecasting pipeline on the 0-update exports; check on the
               stored update-250 exports; readings next to the stored 250-2,000-update scores
  e4-schedule  the executed learning-rate schedule of the fine-tunes and the checkpoint each stored budget export read
Workspace R: environment variable RBPREP_ROOT (default <work>/reference_checks).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head

R = Path(os.environ.get('RBPREP_ROOT', str(paths.work('reference_checks'))))
RECORD = paths.work('reference_checks', 'record')
SEEDS = (0, 1, 2)
ARMS = ('PT-SL-s2xe+', 'E-S-s2xe')                         # pretrained model, model trained from scratch (arm labels)


def log(msg):
    print(f'[reference-checks {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def FD():
    """The fate pipeline (read only: its workspace is the default one)."""
    return importlib.import_module('experiments.fate.pipeline')


def YD():
    """The forecasting pipeline (read only: its workspace is the default one)."""
    return importlib.import_module('experiments.forecasting.pipeline')


def env_record():
    out = {'utc': FD().now(), 'host': os.uname().nodename, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
           'slurm_job_name': os.environ.get('SLURM_JOB_NAME'), 'partition': os.environ.get('SLURM_JOB_PARTITION'),
           'runtime': str(paths.repo()), 'runtime_head': git_head(paths.repo()),
           'core_head': git_head(paths.repo('src', 'cellworldmodel')),
           'script_sha256': FD().sha(Path(__file__).resolve()), 'threads': os.environ.get('OMP_NUM_THREADS')}
    try:
        import torch
        out['torch'] = torch.__version__
        if torch.cuda.is_available():
            out['gpu'] = torch.cuda.get_device_name(0)
    except Exception:                                        # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------------------------------------ WOT (inductive)


def e3(threads):
    """WOT (inductive) lives in experiments.fate.wot_inductive; this stage delegates to it."""
    importlib.import_module('experiments.fate.wot_inductive').e3(threads)


# ------------------------------------------------------------------------------- parameters before the first update


def e4_entries():
    """(arm, bench, seed) -> the fine-tuning plan entry of the forecasting run (seed 0 = the learning-rate selection
    run), read only."""
    Y = YD()
    out = {}
    for arm in ARMS:
        for bench in Y.BENCHES:
            plan = Y.read_json(Y.FT / f'plan-{arm}-nsfinal-{bench}.json')
            for s in SEEDS:
                e = plan['jobs'][f'table1-{bench}-s{s}']
                if Path(e['run_root']) / f'seed{s}' != Path(e['run_dir']):
                    raise SystemExit(f'{arm} {bench} {s}: run_dir is not run_root/seed<s>')
                out[(arm, bench, s)] = e
    return out


def e4_paths(arm, bench, seed):
    base = R / 'e4'
    return {'init': base / 'init' / arm / bench / f'seed{seed}' / 'checkpoint_update_00000.pt',
            'init_out': base / 'init' / arm / bench / f'seed{seed}' / 'run',
            'u0': base / 'exports' / 'u0' / arm / bench, 'u250_here': base / 'exports' / 'u250-here' / arm / bench}


def export(entry, out, ckpt, log_path):
    """The fine-tuning recipes' prediction export, as the forecasting pipeline's ft_export, with the checkpoint given by
    path (the unified evaluator joins it to the run directory; an absolute path stays itself) and the output directory
    under R."""
    Y = YD()
    from experiments.forecasting.finetune.recipes import child_env
    rep = Path(entry['rep_root']) / Y.REP[entry['bench']]
    seed = entry['seed']
    if (out / Y.SCORE_LABEL / f'seed{seed}' / 'predictions.npz').exists():
        return
    argv = [sys.executable, '-m', 'experiments.forecasting.unified_evaluator', '--representations',
            rep / 'representations.npz',
            '--metadata', rep / 'metadata.tsv', '--seeds', str(seed), '--k-samples', '8', '--max-target', '20000',
            '--json-only', '--out', out / f'unused-seed{seed}.json', '--ours', f'{Y.SCORE_LABEL}={entry["run_root"]}',
            '--export-predictions', out, '--device', 'cuda', '--checkpoint-relative-path', ckpt]
    out.mkdir(parents=True, exist_ok=True)
    with open(log_path, 'a') as h:
        rc = subprocess.run([str(a) for a in argv], env=child_env(entry['rep_root']), stdout=h, stderr=subprocess.STDOUT,
                            cwd=str(paths.repo())).returncode
    if rc:
        raise SystemExit(f'export failed ({log_path})')


def init_gate(entry, dump_path):
    """Check of the saved parameters: they equal an independent rebuild from the run's results.json (set_model_seed +
    build_model, and the init checkpoint's shape-matched load for the pretrained arm), every tensor of the pretrained
    model.pt where it has one, and differ from the run's update-250 checkpoint."""
    import torch
    from cellworldmodel.benchmark.registry import build_model
    from cellworldmodel.training.checkpointing import load_shape_matched_checkpoint
    dump = torch.load(dump_path, map_location='cpu', weights_only=False)
    res = json.loads((Path(entry['run_dir']) / 'results.json').read_text())
    torch.manual_seed(entry['seed'])                     # run_intermediate_eval.set_model_seed
    model = build_model(dump['method'], int(dump['dim']), dict(res['cfg']), float(res['tau_init']))
    argv = entry['argv']
    out = {}
    if '--init-checkpoint' in argv:
        init = argv[argv.index('--init-checkpoint') + 1]
        ratio = float(argv[argv.index('--init-min-match-ratio') + 1])
        load_shape_matched_checkpoint(model, init, min_match_ratio=ratio)
        src = torch.load(init, map_location='cpu', weights_only=False)
        src = src.get('model_state_dict', src)
        same = [k for k, v in dump['model_state_dict'].items() if k in src and torch.equal(v, src[k].to(v.dtype))]
        out['tensors_equal_to_pretrained'] = f'{len(same)}/{len(dump["model_state_dict"])}'
    rebuilt = model.state_dict()
    out['rebuild_max_abs_diff'] = max(float((dump['model_state_dict'][k].double() - v.double()).abs().max())
                                      for k, v in rebuilt.items())
    out['rebuild_keys_equal'] = sorted(rebuilt) == sorted(dump['model_state_dict'])
    c250 = torch.load(Path(entry['run_dir']) / 'checkpoints' / 'checkpoint_epoch_00250.pt', map_location='cpu',
                      weights_only=False)['model_state_dict']
    out['u250_max_abs_diff'] = max(float((dump['model_state_dict'][k].double() - c250[k].double()).abs().max())
                                   for k in c250)
    out['pass'] = bool(out['rebuild_keys_equal'] and out['rebuild_max_abs_diff'] == 0.0 and out['u250_max_abs_diff'] > 0
                       and ('tensors_equal_to_pretrained' not in out
                            or out['tensors_equal_to_pretrained'].split('/')[0] == out['tensors_equal_to_pretrained'].split('/')[1]))
    return out


def e4_gpu(benches, arms, smoke=False):
    """The parameters before the first update of every run, their check and their exports.  smoke: the parameter dump
    and its check only, seed 1, CPU allowed, into R."""
    import torch
    if not smoke and not torch.cuda.is_available():
        raise SystemExit('e4-gpu needs a GPU')
    Y = YD()
    from experiments.forecasting.finetune.recipes import child_env
    entries = e4_entries()
    (R / 'e4' / 'logs').mkdir(parents=True, exist_ok=True)
    for arm in arms:
        for bench in benches:
            for s in ((1,) if smoke else SEEDS):
                e = entries[(arm, bench, s)]
                p = e4_paths(arm, bench, s)
                rec_path = p['init'].with_suffix('.json')
                rec = Y.read_json(rec_path) if rec_path.exists() else {}
                t0 = time.time()
                if not p['init'].exists():
                    train = json.loads((Path(e['run_dir']) / 's2xe-train.json').read_text())
                    argv = list(train['argv'])
                    if argv[:2] != ['-m', 'cellworldmodel.script.run_intermediate_eval'] or \
                            argv[argv.index('--output-dir') + 1] != e['run_dir']:
                        raise SystemExit(f'{arm} {bench} {s}: unexpected executed command')
                    same_as_plan = argv == list(e['argv'])
                    argv = argv[2:]
                    argv[argv.index('--output-dir') + 1] = str(p['init_out'])
                    p['init'].parent.mkdir(parents=True, exist_ok=True)
                    lp = R / 'e4' / 'logs' / f'init-{arm}-{bench}-s{s}.log'
                    with open(lp, 'w') as h:
                        rc = subprocess.run([sys.executable, '-m', 'experiments.fate.save_initial_parameters', p['init'],
                                             *argv],
                                            env=child_env(e['rep_root']), cwd=str(paths.repo()), stdout=h,
                                            stderr=subprocess.STDOUT).returncode
                    if rc or not p['init'].exists():
                        raise SystemExit(f'init dump failed ({lp})')
                    rec = {'utc': Y.now(), 'argv': argv, 'argv_equals_plan_entry': same_as_plan, 'run_dir': e['run_dir'],
                           'sha256': Y.sha(p['init']),
                           'dump_seconds': round(time.time() - t0, 1), 'environment': env_record()}
                    rec['gate'] = init_gate(e, p['init'])
                    Y.write_json(rec_path, rec)
                    log(f'{arm} {bench} s{s}: init dumped, check {rec["gate"]}')
                if not rec['gate']['pass']:
                    raise SystemExit(f'{arm} {bench} s{s}: init check failed {rec["gate"]}')
                if smoke:
                    continue
                export(e, p['u0'], p['init'], R / 'e4' / 'logs' / f'export-u0-{arm}-{bench}-s{s}.log')
                if s == 0:
                    export(e, p['u250_here'], Path('checkpoints/checkpoint_epoch_00250.pt'),
                           R / 'e4' / 'logs' / f'export-u250-{arm}-{bench}-s{s}.log')
                log(f'{arm} {bench} s{s}: exports done ({time.time() - t0:.0f}s)')


def e4_score_call(bench, patterns, out, seeds=SEEDS):
    """The forecasting pipeline's fixed-budget scorer call of the unified evaluator (the labels set the CRC32 cuts)."""
    Y = YD()
    rep = Y.pool_root() / Y.REP[bench]
    argv = [Y.PY, '-m', 'experiments.forecasting.unified_evaluator', '--representations', rep / 'representations.npz',
            '--metadata',
            rep / 'metadata.tsv', '--seeds', *map(str, seeds), '--k-samples', '8', '--max-target', '20000',
            '--energy-distance', '--device', 'cpu', '--json-only', '--out', out]
    for arm in ARMS:
        argv += ['--baseline', f'{arm}={patterns[arm]}']
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(Y.child_env('s2xe'), CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(Y.pool_root()),
               CWM_PAPER_BENCH_STANDARDIZE_METRICS='1')
    with open(out.with_suffix('.log'), 'w') as h:
        rc = subprocess.run([str(a) for a in argv], env=env, stdout=h, stderr=subprocess.STDOUT,
                            cwd=str(paths.repo())).returncode
    if rc:
        raise SystemExit(f'scoring failed ({out.with_suffix(".log")})')


def e4_score(benches, calls=None):
    """Scores of the 0-update exports next to the stored budget scores.  calls (subset of gate, u0, here): run only
    those scorer calls (LARRY's take about 1 h on 4 CPUs) and stop; without it every call is made or reused and the
    readings are written."""
    Y = YD()
    lab = Y.SCORE_LABEL
    if calls:
        for bench in benches:
            todo = {'gate': ({arm: Y.FT / arm / 'exports' / 'u250' / bench / lab / 'seed{seed}' for arm in ARMS},
                             R / 'e4' / 'scores' / f'{bench}-u250-stored-exports.json', SEEDS),
                    'u0': ({arm: e4_paths(arm, bench, 0)['u0'] / lab / 'seed{seed}' for arm in ARMS},
                           R / 'e4' / 'scores' / f'{bench}-u0.json', SEEDS),
                    'here': ({arm: e4_paths(arm, bench, 0)['u250_here'] / lab / 'seed{seed}' for arm in ARMS},
                             R / 'e4' / 'scores' / f'{bench}-u250-here-seed0.json', (0,))}
            for c in calls:
                pat, path, seeds = todo[c]
                if not path.exists():
                    e4_score_call(bench, pat, path, seeds=seeds)
                log(f'{bench} {c}: {path}')
        return
    out = {'utc': Y.now(), 'environment': env_record(), 'benches': {}}
    for bench in benches:
        b = {}
        # check: the call on the stored update-250 exports reproduces the stored scores
        stored_pat = {arm: Y.FT / arm / 'exports' / 'u250' / bench / lab / 'seed{seed}' for arm in ARMS}
        gpath = R / 'e4' / 'scores' / f'{bench}-u250-stored-exports.json'
        if not gpath.exists():
            e4_score_call(bench, stored_pat, gpath)
        mine, ref = Y.read_json(gpath)['rows'], Y.read_json(Y.FT / 'budget-scores' / f'{bench}-u250.json')['rows']
        key = lambda r: (r['arm'], int(r['seed']), float(r['target_time']))      # noqa: E731
        refd = {key(r): r for r in ref}
        b['gate_u250_max_abs_diff'] = max(abs(r[m] - refd[key(r)][m]) for r in mine for m in ('energy', 'mmd'))
        b['gate_u250_rows'] = [len(mine), len(ref)]
        # 0 updates
        u0 = R / 'e4' / 'scores' / f'{bench}-u0.json'
        if not u0.exists():
            e4_score_call(bench, {arm: e4_paths(arm, bench, 0)['u0'] / lab / 'seed{seed}' for arm in ARMS}, u0)
        a, c = Y.budget_per_seed(u0, 'PT-SL-s2xe+'), Y.budget_per_seed(u0, 'E-S-s2xe')
        ent = {'pt_per_seed': a, 'es_per_seed': c,
               'pt_mean': {m: float(np.mean([a[s][m] for s in SEEDS])) for m in ('energy', 'mmd')},
               'es_mean': {m: float(np.mean([c[s][m] for s in SEEDS])) for m in ('energy', 'mmd')}}
        for m in ('energy', 'mmd'):
            ent[f'pt-es:{m}'] = Y.paired([a[s][m] - c[s][m] for s in SEEDS])
        ent['ratio_es_over_pt'] = {m: ent['es_mean'][m] / ent['pt_mean'][m] for m in ('energy', 'mmd')}
        b['u0'] = ent
        # the stored budgets next to it
        b['stored'] = {}
        for u in Y.BUDGETS:
            pth = Y.FT / 'budget-scores' / f'{bench}-u{u}.json'
            aa, cc = Y.budget_per_seed(pth, 'PT-SL-s2xe+'), Y.budget_per_seed(pth, 'E-S-s2xe')
            pm = {m: float(np.mean([aa[s][m] for s in SEEDS])) for m in ('energy', 'mmd')}
            em = {m: float(np.mean([cc[s][m] for s in SEEDS])) for m in ('energy', 'mmd')}
            b['stored'][str(u)] = {'pt_mean': pm, 'es_mean': em, 'ratio_es_over_pt': {m: em[m] / pm[m] for m in pm},
                                   'pt-es:energy': Y.paired([aa[s]['energy'] - cc[s]['energy'] for s in SEEDS])}
        # GPU type: the update-250 export of seed 0 again on the GPU type of this run
        here = R / 'e4' / 'scores' / f'{bench}-u250-here-seed0.json'
        if not here.exists():
            e4_score_call(bench, {arm: e4_paths(arm, bench, 0)['u250_here'] / lab / 'seed{seed}' for arm in ARMS}, here,
                          seeds=(0,))
        gt = {}
        for arm in ARMS:
            with np.load(e4_paths(arm, bench, 0)['u250_here'] / lab / 'seed0' / 'predictions.npz') as x, \
                    np.load(Y.FT / arm / 'exports' / 'u250' / bench / lab / 'seed0' / 'predictions.npz') as y:
                gt[arm] = {'predictions_max_abs_diff': max(float(np.abs(x[k] - y[k]).max()) for k in y.files)}
            hs, st = Y.budget_per_seed(here, arm)[0], Y.budget_per_seed(Y.FT / 'budget-scores' / f'{bench}-u250.json', arm)[0]
            gt[arm].update({m: {'here': hs[m], 'stored': st[m], 'difference': hs[m] - st[m]} for m in ('energy', 'mmd')})
        b['gpu_type_u250_seed0'] = gt
        out['benches'][bench] = b
        log(f'{bench}: u0 ratio {ent["ratio_es_over_pt"]["energy"]:.2f}; check {b["gate_u250_max_abs_diff"]:.2e}')
    if sorted(benches) != sorted(Y.BENCHES):         # one time course per run; a run over all of them merges
        Y.write_json(R / 'e4' / f'e4-{"-".join(benches)}.json', out)
        return
    out['schedule'] = e4_schedule()
    Y.write_json(R / 'e4' / 'e4.json', out)
    Y.write_json(R / 'e4' / 'e4-readings.json', out)


def e4_schedule():
    """The executed schedule of the 18 runs (results.json cfg; the core build_scheduler's lr_lambda) and the snapshot
    facts (curve checkpoints in the run directories, the checkpoint each stored budget export read)."""
    Y = YD()
    entries = e4_entries()
    runs, snap = {}, {}
    for (arm, bench, s), e in entries.items():
        res = json.loads((Path(e['run_dir']) / 'results.json').read_text())
        cfg, epochs = res['cfg'], int(res['epochs'])
        warm = max(1, int(round(float(cfg.get('warmup_frac', 0.05)) * epochs)))
        runs[f'{arm}|{bench}|{s}'] = {'lr_schedule': cfg.get('lr_schedule'), 'warmup_frac': cfg.get('warmup_frac'),
                                      'epochs': epochs, 'lr': cfg.get('lr'), 'warmup_updates': warm,
                                      'curve_checkpoints': sorted(os.listdir(Path(e['run_dir']) / 'checkpoints'))}
        for u in Y.BUDGETS:
            sm = Y.FT / arm / 'exports' / f'u{u}' / bench / Y.SCORE_LABEL / f'seed{s}' / 'summary.json'
            snap[f'{arm}|{bench}|{s}|u{u}'] = json.loads(sm.read_text()).get('checkpoint') if sm.exists() else None
    warm = sorted({v['warmup_updates'] for v in runs.values()})
    epochs = sorted({v['epochs'] for v in runs.values()})

    def lam(step, w, total):
        if step < w:
            return (step + 1) / w
        return 0.5 * (1 + np.cos(np.pi * min(max((step - w) / max(1, total - w), 0.0), 1.0)))
    mult = {str(u): float(lam(u - 1, warm[0], epochs[0])) for u in (1, *Y.BUDGETS, warm[0], epochs[0])} if len(warm) == 1 else None
    cum = {str(u): float(sum(lam(k, warm[0], epochs[0]) for k in range(u))) for u in Y.BUDGETS} if len(warm) == 1 else None
    return {'runs': runs, 'warmup_updates': warm, 'epochs': epochs, 'lr_multiplier_at_update': mult,
            'cumulative_lr_multiplier': cum, 'budget_export_checkpoints': snap}


def main():
    ap = argparse.ArgumentParser(prog='python -m experiments.fate.reference_checks')
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('e3')
    p.add_argument('--threads', type=int, default=4)
    p = sub.add_parser('e4-gpu')
    p.add_argument('--bench', nargs='+', default=['weinreb', 'veres', 'zesta'])
    p.add_argument('--arm', nargs='+', default=list(ARMS))
    p.add_argument('--smoke', action='store_true')
    p = sub.add_parser('e4-score')
    p.add_argument('--bench', nargs='+', default=['weinreb', 'veres', 'zesta'])
    p.add_argument('--calls', nargs='+', choices=('gate', 'u0', 'here'), default=None)
    sub.add_parser('e4-schedule')
    a = ap.parse_args()
    if a.stage == 'e3':
        e3(a.threads)
    elif a.stage == 'e4-gpu':
        e4_gpu(a.bench, a.arm, a.smoke)
    elif a.stage == 'e4-score':
        e4_score(a.bench, a.calls)
    elif a.stage == 'e4-schedule':
        print(json.dumps(FD().clean(e4_schedule()), indent=1))


if __name__ == '__main__':
    main()
