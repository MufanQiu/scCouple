"""Snapshot baselines in a given representation space: PI-SDE and PRESCIENT runs, their checkpoint selection,
held-out-time exports and fate exports, and the joint scoring of a held-out time point.

This module is a library for the drivers that run the baselines in the shared space
(``experiments.forecasting.pipeline``, ``experiments.forecasting.further_time_courses``, ``experiments.fate.pipeline``
and ``experiments.forecasting.held_out_day4_rescore``). A driver adds or replaces a space in ``SPACES`` (and, for a
held-out fold, sets ``H``, ``HOLDOUT``, ``SOURCE``, ``views_dir`` and ``targets_path``) and then calls the functions
below. The snapshot-baseline pipeline (``experiments.baselines.snapshot_baselines_pipeline``, imported as ``P2``)
supplies the accepted baseline commands, the path substitution and its checks, with its globals pointed at the space
by ``use``.

Spaces defined here (each one a representation tree and an output tree; outputs under ``$EVALV3_ROOT``, default
``paths.work('sde_baselines')``); they refer to an earlier encoder space that this repository does not rebuild:
  h   held-out views of the earlier space's representations (one held-out time point per benchmark); the drivers
      replace it by a held-out view of the shared space
  o   the earlier space's representations at the observed times (read only)
  a   LARRY (Weinreb) in the earlier space adapted on its non-test cells without labels

What the drivers use:
  train_sde / rescue_sde / energy_select   PI-SDE and PRESCIENT: the accepted command with the space's paths, the
                 accepted validation selection and test export; a rescue selection over the checkpoints saved before a
                 divergence; the selection with the validation energy distance as the criterion
  stage_train / export / fate_export        every baseline of a space, the held-out export from the source time, and
                 64 samples per fate source at days 4 and 6
  stage_refs     the untrained references of a held-out time (replays of the neighbouring observed times, the McCann
                 midpoint of their exact OT assignment, the held-out time's training cells)
  stage_joint    one scoring run of a held-out time (the unified evaluator's cut, metrics and tags)
  stage_table    per-seed values, three-seed means, the best baseline per metric and paired t intervals
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zlib

import numpy as np

from experiments.common import paths
from experiments.common.io import array_sha, read_json

WORK = paths.repo()
E3 = Path(os.environ.get('EVALV3_ROOT', str(paths.work('sde_baselines'))))
# Held-out folds: EVALV3_FOLD=<bench>:<held-out time> works on one held-out time in its own tree and predicts it from
# the previous observed time (LARRY day 4 and ZESTA 18 hpf use the default tree and its trained runs); unset = the
# default tree with predictions from the earliest time
FOLD = os.environ.get('EVALV3_FOLD')
R6_FOLDS = {('weinreb', 4.0), ('zesta', 18.0)}
EXTRAPOLATION = {('veres', 7.0), ('zesta', 24.0),            # the last observed time, predicted from the previous one
                 ('weinreb', 6.0)}                            # LARRY day 6 from day 4
FOLD_BENCH, FOLD_TIME = (FOLD.split(':')[0], float(FOLD.split(':')[1])) if FOLD else (None, None)
H = E3 / 'heldout' if not FOLD or (FOLD_BENCH, FOLD_TIME) in R6_FOLDS else E3 / 'r19' / f'{FOLD_BENCH}-t{FOLD_TIME:g}'
SOURCE = 'previous' if FOLD else 'earliest'
S2X = paths.work('encoder/expanded_corpus')
S2X_CKPT = S2X / 'codec' / 'ckpt' / 's2x.pt'
# the snapshot-baseline pipeline reads its roots at import: point them at the held-out space; use() moves them per
# space
os.environ.setdefault('ENCV2_ROOT', str(H / 'encv2'))
os.environ.setdefault('CWM_BOTTLENECK_ROOT', str(H / 'encv2'))
os.environ.setdefault('CWM_TIER1_WORKSPACE', str(H / 'tier1ws'))

HOLDOUT = {FOLD_BENCH: FOLD_TIME} if FOLD else {'weinreb': 4.0, 'zesta': 18.0}
REP_NAME = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}
SEEDS = (0, 1, 2)


from experiments.baselines import snapshot_baselines_pipeline as P2  # noqa: E402 (after the environment defaults)
P2.CODECS.setdefault('s2x', ('n2nx128', S2X_CKPT, 's2x'))          # the earlier space
P2.CODECS.setdefault('s2xa', ('n2nx128a', S2X_CKPT, 's2xa'))       # LARRY in the adapted earlier space


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False, default=str) + '\n')
    tmp.replace(path)


def log(msg):
    print(f'[sde-baselines {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def environment():
    """Run record: time, host, Python, the Slurm job if any, the commits of this checkout and of its core package, and
    the GPU."""
    import platform
    out = {'utc': now(), 'host': platform.node(), 'python': sys.version.split()[0], 'executable': sys.executable,
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'partition': os.environ.get('SLURM_JOB_PARTITION'),
           'outer_commit': subprocess.run(['git', '-C', str(WORK), 'rev-parse', 'HEAD'], capture_output=True,
                                          text=True).stdout.strip(),
           'core_commit': subprocess.run(['git', '-C', str(WORK / 'src/cellworldmodel'), 'rev-parse', 'HEAD'],
                                         capture_output=True, text=True).stdout.strip()}
    try:
        import torch
        out['gpu'] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    except Exception:                                                  # noqa: BLE001 (record only)
        out['gpu'] = None
    return out


# ----------------------------------------------------------------------------------------------- spaces

SPACES = {
    'h': {'arm': 's2x', 't1ws': H / 'tier1ws', 'p2': H / 'encv2' / 'p2', 'benches': tuple(HOLDOUT),
          'what': 'held-out views of the earlier space (held-out folds with EVALV3_FOLD)'},
    'o': {'arm': 's2x', 't1ws': S2X / 'tier1ws', 'p2': E3 / 'observed' / 'encv2' / 'p2',
          'benches': ('weinreb', 'veres', 'zesta'), 'what': 'the earlier space, observed times; read only'},
    'a': {'arm': 's2xa', 't1ws': E3 / 's2xa' / 'tier1ws', 'p2': E3 / 's2xa' / 'encv2' / 'p2', 'benches': ('weinreb',),
          'what': 'LARRY in the adapted earlier space'},
}


def use(space):
    """Point the snapshot-baseline pipeline's roots at a space (its rep_root, split_dir and baseline_out read these
    globals)."""
    sp = SPACES[space]
    P2.T1WS = sp['t1ws']
    P2.P2 = sp['p2']
    return sp


def views_dir():
    return H / 'tier1ws' / 'reps' / 'n2nx128'


def targets_path(bench):
    return H / 'targets' / f'{bench}.npz'


def view_times(bench):
    import pandas as pd
    return sorted(float(t) for t in pd.read_csv(views_dir() / REP_NAME[bench] / 'metadata.tsv', sep='\t')['time'].unique())


def source_time(bench):
    """The default tree: the earliest observed time; a held-out fold: the observed time before the held-out one."""
    times = view_times(bench)
    return times[0] if SOURCE == 'earliest' else max(t for t in times if t < HOLDOUT[bench])


def from_suffix(bench):
    """'-from<t>' for outputs of the default tree predicted from a later time than the earliest (the ZESTA 18 hpf fold
    from 12 hpf); '' otherwise (every other fold has its own tree and one source time)."""
    ts = source_time(bench)
    return f'-from{ts:g}' if H == E3 / 'heldout' and ts != view_times(bench)[0] else ''


# ----------------------------------------------------------------------------------------------- views


def train_statistics(z, meta):
    """Train-split mean / std exactly as the split-data export (split_data_export.export_one) and the dataset adapter
    compute them."""
    train = np.where(meta['split'].astype(str).to_numpy() == 'train')[0]
    mean = z[train].mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mean, std


# ----------------------------------------------------------------------------------------------- training

KINDS = {'otcfm': 'otcfm-adj', 'otmfm': 'otmfm', 'pisde': 'pisde', 'prescient': 'prescient', 'wfrmfm': 'wfrmfm'}


def run_dir(space, framework, bench, seed):
    use(space)
    return P2.baseline_out(SPACES[space]['arm'], KINDS[framework], bench, seed)


def sde_argv(space, framework, bench, seed):
    """(argv, env, cwd, record) of one PI-SDE / PRESCIENT run: the accepted command (the snapshot-baseline pipeline's
    path mapping and checks) with the space's paths; in space h on LARRY and Veres the time-index fix.  The checkout
    root is added to PYTHONPATH so that the runners can import this repository's modules."""
    sp = use(space)
    arm = sp['arm']
    base = framework.split('-')[0]
    m, w = P2.manifest_worker(bench, seed, base)
    root = Path(w['root'])
    out = run_dir(space, framework, bench, seed)
    mapping = {str(Path(m['representation'])): str(P2.rep_root(arm) / P2.REP_NAME[bench]),
               str(Path(m['split_data'])): str(P2.split_dir(arm, bench)),
               str(Path(w['output_dir'])): str(out)}
    args = P2.substitute(w['runner_args'], mapping)
    left = [a for a in args if P2.foreign(a, arm)]
    if left:
        raise SystemExit(f'{framework} {bench} seed {seed}: unreplaced accepted paths {left}')
    if '--seed' in args and args[args.index('--seed') + 1] != str(seed):
        raise SystemExit(f'{framework} {bench} seed {seed}: --seed {args[args.index("--seed") + 1]}')
    entry = Path(w['entrypoint'])
    env = dict(os.environ, **m['environment'],
               PYTHONPATH=os.pathsep.join([str(root / 'src'), str(root)] + ([m['runtime_dependencies']['root']]
                                                                            if m.get('runtime_dependencies') else [])))
    edits, wrap = [], []
    if space == 'h' and bench in ('weinreb', 'veres'):     # the runners hard-code the time indices of all snapshots
        if base == 'pisde':                       # generic branch: the same effective config, train_t read off the data
            i = args.index('--benchmark')
            if args[i + 1] != bench:
                raise SystemExit('unexpected PI-SDE benchmark name')
            args[i + 1] = f'{bench}_heldout'
            edits.append(f'--benchmark {bench} -> {bench}_heldout (pisde_runner generic branch: config_Veres '
                         'template (LARRY: whose defaults differ from config_Weinreb only in device, out_dir, data, '
                         'data_path and train_t, all set by the runner; Veres: the same template); cfg.data is read only '
                         'by PI-SDE\'s unused evaluation.py; train_t = every snapshot after the source)')
        else:
            wrap.append('--train-all-later')
            edits.append(f'{bench}.py train_t -> every snapshot after the source, test_t = [] (sde_baseline_wrapper.py; '
                         'the accepted prescient_runner.py rule)')
    budget, cadence = dict(w['optimizer_budget']), w['checkpoint_cadence']
    if os.environ.get('EVALV3_SMOKE'):                       # code-path smoke only: tiny budgets on CPU (P2's smoke values)
        small = {'--train-epochs': '4', '--save-every': '2', '--evaluate-n': '64', '--ns': '16', '--pretrain_epochs': '2',
                 '--train_epochs': '4', '--save': '2'}
        args = [small.get(args[i - 1], a) if i else a for i, a in enumerate(args)]
        env['CUDA_VISIBLE_DEVICES'] = ''
        budget, cadence = {k: 4 for k in budget}, 2
    if wrap:
        argv = [m['python'], str(paths.repo('experiments', 'baselines', 'sde_baseline_wrapper.py')), '--framework', base,
                *wrap, '--output-dir', str(out), '--', str(entry), *args]
        if base == 'prescient':
            env.setdefault('PRESCIENT_ANALYSIS_SRC', str(paths.third_party('prescient-analysis', 'src')))
    else:
        argv = [m['python'], str(entry), *args]
    rec = {'manifest': str(P2.BASELINE_MANIFESTS[bench][seed]), 'manifest_sha256': sha(P2.BASELINE_MANIFESTS[bench][seed]),
           'framework': framework, 'root': str(root), 'entrypoint': str(entry),
           'accepted_args': w['runner_args'], 'args': args, 'argv': argv, 'path_mapping': mapping, 'edits': edits,
           'optimizer_budget': budget, 'checkpoint_cadence': cadence, 'smoke': bool(os.environ.get('EVALV3_SMOKE')),
           'space': space, 'environment_overrides': {k: env[k] for k in ('PRESCIENT_ANALYSIS_SRC',) if k in env}}
    return argv, env, root, rec, out


def trained(out, rec):
    """True when the run saved the checkpoint of its last planned epoch."""
    total = int(rec['optimizer_budget']['Adam'])
    return any((c.parent / f'train.epoch_{total:06d}.pt').exists() for c in out.rglob('config.pt'))


def train_sde(space, framework, bench, seed):
    """The snapshot-baseline pipeline's baseline run for PI-SDE / PRESCIENT with sde_argv: train (an interrupted run is
    moved aside and trained again), then the accepted validation selection and test export of
    select_sde_checkpoint.py."""
    import torch
    sp = use(space)
    arm = sp['arm']
    argv, env, root, rec, out = sde_argv(space, framework, bench, seed)
    pred = out / 'evaluation' / 'predictions.npz'
    if pred.exists():
        log(f'{pred} exists')
        return out
    if out.exists() and not trained(out, rec):
        dest = out.parent / f'attempt-{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}-seed{seed}'
        dest.mkdir()
        for p in [out, *(out.parent / f'seed{seed}{x}' for x in ('.log', '.launch.json', '-select.log'))]:
            if p.exists():
                shutil.move(str(p), str(dest / p.name))
        log(f'{out}: training did not finish; moved to {dest}, training again')
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out.parent / f'seed{seed}.launch.json', {'utc': now(), **rec, 'environment': environment()})
        P2.run_logged(argv, env, out.parent / f'seed{seed}.log', cwd=root)
    configs = list(out.rglob('config.pt'))
    if len(configs) != 1:
        raise SystemExit(f'{out}: expected one config.pt, found {len(configs)}')
    config_path = configs[0]
    config = torch.load(config_path, map_location='cpu', weights_only=False)
    cadence = int(rec['checkpoint_cadence'])
    total = int(rec['optimizer_budget']['Adam'])
    if config['seed'] != seed or config['train_epochs'] != total:
        raise SystemExit(f'{config_path}: seed {config["seed"]} epochs {config["train_epochs"]}')
    if not trained(out, rec):
        raise SystemExit(f'{out}: training stopped before its budget (diverged?)')
    steps = list(range(cadence, total + 1, cadence))
    reps_dir = P2.rep_root(arm) / P2.REP_NAME[bench]
    train_data = Path(config['data_path'])
    completion = out / 'source-training-completion.json'
    write_json(completion, {'framework': framework.split('-')[0], 'training_completed': True,
                            'effective_config': config,
                            'artifacts': [{'path': str(p), 'sha256': sha(p)} for p in sorted(out.rglob('*')) if p.is_file()],
                            'source_representations_sha256': sha(reps_dir / 'representations.npz'),
                            'source_metadata_sha256': sha(reps_dir / 'metadata.tsv'),
                            'train_data_path': str(train_data), 'train_data_sha256': sha(train_data),
                            'note': 'written by sde_baselines.train_sde with the fields the accepted drivers write'})
    sel = [argv[0], str(paths.repo('experiments', 'baselines', 'select_sde_checkpoint.py')),
           '--framework', framework.split('-')[0], '--config', str(config_path), '--representation-dir', str(reps_dir),
           '--validation-data', str(P2.split_dir(arm, bench) / 'val.pt'),
           '--test-data', str(P2.split_dir(arm, bench) / 'test.pt'), '--training-completion', str(completion),
           '--output-dir', str(out / 'evaluation'), '--validation-seed', '20260906', '--test-seed', '0',
           '--training-seed', str(seed), '--validation-cells', '512', '--validation-space', 'raw',
           '--checkpoint-steps', *map(str, steps)]
    if rec['smoke']:
        sel += ['--device', 'cpu']
    P2.run_logged(sel, env, out.parent / f'seed{seed}-select.log', cwd=root)
    return out


def rescue_sde(space, framework, bench, seed):
    """Secondary row for a PI-SDE / PRESCIENT seed whose training stopped by divergence (the snapshot-baseline
    pipeline's rescue rule with sde_argv's command): the accepted validation selection over the checkpoints saved before
    it stopped, into <run>/evaluation-partial, then (space h) the held-out export from that selection into
    <run>/heldout-partial.  The selection script only accepts a completion record with training_completed true; the
    record says the budget was not reached.  A run that reached its budget with nonfinite later checkpoints (the
    accepted selection refuses them) is rescued over the checkpoints before the first nonfinite one."""
    import torch
    sp = use(space)
    arm = sp['arm']
    argv, env, root, rec, out = sde_argv(space, framework, bench, seed)
    configs = list(out.rglob('config.pt'))
    if len(configs) != 1:
        raise SystemExit(f'{out}: expected one config.pt, found {len(configs)}')
    config = torch.load(configs[0], map_location='cpu', weights_only=False)
    steps = sorted(int(f.stem.split('_')[-1]) for f in configs[0].parent.glob('train.epoch_*.pt'))
    if not steps or config['seed'] != seed:
        raise SystemExit(f'{out}: no saved checkpoints or seed mismatch')
    nonfinite = []
    if trained(out, rec):          # the budget was reached: a rescue only if later checkpoints went nonfinite (the
        for st in steps:           # accepted selection refuses any nonfinite candidate), over the steps before them
            state = torch.load(configs[0].parent / f'train.epoch_{st:06d}.pt', map_location='cpu', weights_only=False)
            if not all(torch.isfinite(v).all() for v in state['model_state_dict'].values()):
                nonfinite.append(st)
        if not nonfinite:
            log(f'{out}: training finished with finite checkpoints; nothing to rescue')
            return
        steps = [st for st in steps if st < nonfinite[0]]
        if not steps:
            raise SystemExit(f'{out}: no finite checkpoint before step {nonfinite[0]}')
    reps_dir = P2.rep_root(arm) / P2.REP_NAME[bench]
    train_data = Path(config['data_path'])
    completion = out / 'source-training-completion-partial.json'
    if not (out / 'evaluation-partial' / 'predictions.npz').exists():
        write_json(completion, {'framework': framework.split('-')[0], 'training_completed': True, 'effective_config': config,
                                # the run's own files: not the evaluation / held-out outputs and not this record (by
                                # the path under the run directory: in space h the workspace path itself has 'heldout')
                                'artifacts': [{'path': str(p), 'sha256': sha(p)} for p in sorted(out.rglob('*'))
                                              if p.is_file() and not p.relative_to(out).parts[0].startswith(
                                                  ('evaluation', 'heldout', 'source-training-completion-partial'))],
                                'source_representations_sha256': sha(reps_dir / 'representations.npz'),
                                'source_metadata_sha256': sha(reps_dir / 'metadata.tsv'),
                                'train_data_path': str(train_data), 'train_data_sha256': sha(train_data),
                                'rescue': {'reached_budget': bool(nonfinite),
                                           'planned_epochs': int(rec['optimizer_budget']['Adam']),
                                           'saved_steps': steps, 'nonfinite_steps': nonfinite,
                                           'note': ('training reached its budget but the checkpoints from step '
                                                    f'{nonfinite[0]} on hold nonfinite weights; the candidates are the '
                                                    'earlier ones' if nonfinite else
                                                    'training stopped by divergence before its budget') +
                                                   '; training_completed is set only because the accepted selection '
                                                   'script requires it'}})
        sel = [argv[0], str(paths.repo('experiments', 'baselines', 'select_sde_checkpoint.py')),
               '--framework', framework.split('-')[0], '--config', str(configs[0]), '--representation-dir', str(reps_dir),
               '--validation-data', str(P2.split_dir(arm, bench) / 'val.pt'),
               '--test-data', str(P2.split_dir(arm, bench) / 'test.pt'), '--training-completion', str(completion),
               '--output-dir', str(out / 'evaluation-partial'), '--validation-seed', '20260906', '--test-seed', '0',
               '--training-seed', str(seed), '--validation-cells', '512', '--validation-space', 'raw',
               '--checkpoint-steps', *map(str, steps)]
        P2.run_logged(sel, env, out.parent / f'seed{seed}-select-partial.log', cwd=root)
    sfx = from_suffix(bench) if space == 'h' else ''
    if space == 'h' and not (out / f'heldout-partial{sfx}' / 'predictions.npz').exists():
        eargv, eenv, cwd = export_argv(space, framework, bench, seed, check=False)
        eargv[eargv.index('--out') + 1] = str(out / f'heldout-partial{sfx}' / 'predictions.npz')
        eargv += ['--evaluation', 'evaluation-partial']
        P2.run_logged(eargv, eenv, out.parent / f'seed{seed}-heldout-partial{sfx}-export.log', cwd=cwd)
    log(f'{framework} {bench} seed {seed}: rescue over steps {steps}')


def energy_select(space, framework, bench, seed, criterion='energy'):
    """select_checkpoint_by_energy.py on one PI-SDE / PRESCIENT run (the accepted selection with the validation energy
    distance as the criterion; criterion sinkhorn is the code check against the accepted selection.json), then in space
    h the held-out export of the selected checkpoint.  In space o the Sinkhorn-loss runs are the earlier space's (read
    only; outputs here)."""
    sp = use(space)
    arm = sp['arm']
    base = framework.split('-')[0]
    m, w = P2.manifest_worker(bench, seed, base)
    root = Path(w['root'])
    if space == 'o':
        run = X_P2 / 'baselines' / 's2x' / KINDS[framework] / bench / f'seed{seed}'
        out = E3 / 'observed' / 'energy-selection' / KINDS[framework] / bench / f'seed{seed}' / f'evaluation-{criterion}'
        split = X_P2 / 'split' / 's2x' / bench / f'{P2.REP_NAME[bench]}_scvi128'
    else:
        run = run_dir(space, framework, bench, seed)
        out = run / f'evaluation-{criterion}'
        split = P2.split_dir(arm, bench)
    if (out / 'predictions.npz').exists() and (space != 'h' or (run / f'heldout-energy{from_suffix(bench)}' /
                                                                  'predictions.npz').exists()):
        log(f'{out} exists')
        return
    configs = [c for c in run.rglob('config.pt') if 'attempt-' not in str(c)]
    if len(configs) != 1:
        raise SystemExit(f'{run}: expected one config.pt, found {len(configs)}')
    total, cadence = int(w['optimizer_budget']['Adam']), int(w['checkpoint_cadence'])
    if not (configs[0].parent / f'train.epoch_{total:06d}.pt').exists():
        log(f'{run}: training did not reach its budget (diverged); no energy selection for this seed')
        return
    env = dict(os.environ, **m['environment'],
               PYTHONPATH=os.pathsep.join([str(root / 'src'), str(root)] + ([m['runtime_dependencies']['root']]
                                                                            if m.get('runtime_dependencies') else [])))
    argv = [m['python'], str(paths.repo('experiments', 'baselines', 'select_checkpoint_by_energy.py')), '--framework',
            base, '--runtime-root', str(root),
            '--config', str(configs[0]), '--checkpoint-steps', *map(str, range(cadence, total + 1, cadence)),
            '--validation-data', str(split / 'val.pt'), '--test-data', str(split / 'test.pt'),
            '--representation-dir', str(P2.rep_root(arm) / P2.REP_NAME[bench]), '--output-dir', str(out),
            '--criterion', criterion]
    out.parent.mkdir(parents=True, exist_ok=True)
    if not (out / 'predictions.npz').exists():
        P2.run_logged(argv, env, out.parent / f'select-{criterion}.log', cwd=root)
    if space == 'h' and criterion == 'energy':
        sfx = from_suffix(bench)
        eargv, eenv, cwd = export_argv(space, framework, bench, seed, check=False)
        eargv[eargv.index('--out') + 1] = str(run / f'heldout-energy{sfx}' / 'predictions.npz')
        eargv += ['--evaluation', 'evaluation-energy']
        P2.run_logged(eargv, eenv, run.parent / f'seed{seed}-heldout-energy{sfx}-export.log', cwd=cwd)


def simple(space, framework, bench, seed):
    """OT-CFM (adjacent), WFR-MFM: the snapshot-baseline pipeline's simple_baseline; OT-MFM: its baseline (accepted
    commands)."""
    sp = use(space)
    if framework == 'otmfm':
        P2.baseline(sp['arm'], 'otmfm', bench, seed)
    else:
        P2.simple_baseline(sp['arm'], KINDS[framework], bench, seed)
    return run_dir(space, framework, bench, seed)


def export_argv(space, framework, bench, seed, check=True, view=None):
    """(argv, env, cwd) of the held-out export of one trained run in its own runtime."""
    use(space)
    out = run_dir(space, framework, bench, seed)
    view = view or views_dir() / REP_NAME[bench]
    common = ['--run-dir', str(out), '--view', str(view), '--t-source', str(source_time(bench)),
              '--t-heldout', str(HOLDOUT[bench]), '--out', str(out / f'heldout{from_suffix(bench)}' / 'predictions.npz')]
    if (bench, HOLDOUT[bench]) in EXTRAPOLATION:
        common.append('--extrapolate')
    if framework in ('otcfm', 'wfrmfm'):
        launch = read_json(out.parent / f'seed{seed}.launch.json')
        python, runner = launch['argv'][0], launch['argv'][1]
        cwd = Path(runner).parents[2] if framework == 'otcfm' else P2.WFR_ROOT
        runner = Path(runner) if Path(runner).is_absolute() else cwd / runner
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONPATH=f'{cwd / "src"}:{cwd}')
        argv = [python, str(paths.repo('experiments', 'baselines', 'held_out_export.py')), '--framework', framework,
                '--runner', str(runner), *common]
        if framework == 'wfrmfm':
            argv += ['--device', 'cpu']
    else:
        base = framework.split('-')[0]
        m, w = P2.manifest_worker(bench, seed, base)
        cwd = Path(w['root'])
        env = dict(os.environ, **m['environment'],
                   PYTHONPATH=os.pathsep.join([str(cwd / 'src'), str(cwd)] + ([m['runtime_dependencies']['root']]
                                                                              if m.get('runtime_dependencies') else [])))
        if framework == 'otmfm':
            argv = [m['python'], str(paths.repo('experiments', 'baselines', 'held_out_export.py')), '--framework',
                    'otmfm', '--runner', str(w['entrypoint']), *common]
        else:
            argv = [m['python'], str(paths.repo('experiments', 'baselines', 'held_out_export.py')), '--framework', base,
                    '--runtime-root', str(cwd), '--targets', str(targets_path(bench)), *common]
            if check:
                argv += ['--check-test', str(P2.split_dir(SPACES[space]['arm'], bench) / 'test.pt')]
    if check:
        argv.append('--check')
    return argv, env, cwd


def export(space, framework, bench, seed):
    out = run_dir(space, framework, bench, seed) / f'heldout{from_suffix(bench)}' / 'predictions.npz'
    if out.exists():
        log(f'{out} exists')
        return
    argv, env, cwd = export_argv(space, framework, bench, seed)
    P2.run_logged(argv, env, out.parent.parent.parent / f'seed{seed}-heldout{from_suffix(bench)}-export.log', cwd=cwd)
    rec = read_json(out.parent / 'export.json')
    worst = max(rec.get('check_observed_max_abs_diff', {}).values(), default=0.0)
    log(f'{framework} {bench} seed {seed}: held-out export {rec["shape"]}, observed re-export max |diff| {worst:.3g}')


def stage_train(space, framework, bench, seeds):
    """Every seed of one framework on one benchmark in a space (PI-SDE / PRESCIENT by train_sde, the others by the
    snapshot-baseline pipeline), then in space h the held-out export and in space a the fate export."""
    failed = []
    for s in seeds:
        try:                                                       # one seed's failure does not stop the others
            if framework in ('pisde', 'prescient'):
                train_sde(space, framework, bench, s)
            else:
                simple(space, framework, bench, s)
            if space == 'h':
                export(space, framework, bench, s)
            if space == 'a':
                fate_export(space, framework, bench, s)
        except (SystemExit, RuntimeError, OSError, subprocess.CalledProcessError) as e:
            failed.append(f'{framework} {bench} seed {s}: {e}')
            log(f'FAILED {failed[-1]}')
    if failed:
        raise SystemExit('failed: ' + '; '.join(failed))


# ----------------------------------------------------------------------------------------------- references

OT_CAP = 10_000


def neighbours(bench):
    import pandas as pd
    meta = pd.read_csv(views_dir() / REP_NAME[bench] / 'metadata.tsv', sep='\t')
    times = sorted(float(t) for t in meta['time'].astype(float).unique())
    h = HOLDOUT[bench]
    later = [t for t in times if t > h]
    return times, max(t for t in times if t < h), (min(later) if later else None)    # None: an extrapolation fold


def stage_refs(bench):
    """Untrained references in the view's training cells: replay of the previous and of the next observed time; the
    McCann (displacement) interpolation of the two at s = (t_h - t_prev) / (t_next - t_prev) through the exact OT
    assignment of equal-size subsamples (squared Euclidean cost in the scoring coordinates = view-train-standardized;
    each pool subsampled without replacement to min(n_prev, n_next, 10,000) with a CRC32-seeded generator); the held-out
    time's own training cells (real-cell reference)."""
    import pandas as pd
    from scipy.optimize import linear_sum_assignment
    out = H / 'refs' / f'{bench}.npz'
    if out.exists():
        raise SystemExit(f'{out} exists')
    out.parent.mkdir(parents=True, exist_ok=True)
    view = views_dir() / REP_NAME[bench]
    z = np.load(view / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(view / 'metadata.tsv', sep='\t')
    mu, sd = train_statistics(z, meta)
    times, tp, tn = neighbours(bench)
    h = HOLDOUT[bench]
    tvec, split = meta['time'].astype(float).to_numpy(), meta['split'].astype(str).to_numpy()
    prev = np.flatnonzero(np.isclose(tvec, tp) & (split == 'train'))
    with np.load(targets_path(bench)) as t:
        real = t['train'].astype(np.float32)
    if tn is None:                                   # extrapolation: the replay of the previous time and real cells only
        np.savez_compressed(out, replay_prev=z[prev], real_cells=real, replay_prev_rows=prev)
        write_json(out.with_suffix('.json'), {'utc': now(), 'bench': bench, 'holdout_time': h, 'previous_time': tp,
                                              'next_time': None, 'replay_prev': {'time': tp, 'n': int(len(prev))},
                                              'real_cells': {'time': h, 'n': int(len(real))},
                                              'note': 'extrapolation fold: no later observed time, so no replay of '
                                                      'the next time and no OT midpoint', 'file': str(out),
                                              'sha256': sha(out), 'environment': environment()})
        log(f'{bench}: refs written (extrapolation: {len(prev)} replay cells, {len(real)} real cells)')
        return
    nxt = np.flatnonzero(np.isclose(tvec, tn) & (split == 'train'))
    n = min(len(prev), len(nxt), OT_CAP)
    pick = lambda ids, tag: np.sort(np.random.default_rng(zlib.crc32(tag.encode())).choice(ids, n, replace=False)) \
        if len(ids) > n else ids                                     # noqa: E731
    # the tags seed the subsampling (CRC32): they are part of the method and stay as they are
    a_ids, b_ids = pick(prev, f'eval-v3-ot|{bench}|prev'), pick(nxt, f'eval-v3-ot|{bench}|next')
    a = ((z[a_ids] - mu) / sd).astype(np.float64)
    b = ((z[b_ids] - mu) / sd).astype(np.float64)
    started = time.time()
    cost = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * a @ b.T
    np.maximum(cost, 0.0, out=cost)
    rows, cols = linear_sum_assignment(cost)
    s = (h - tp) / (tn - tp)
    mid_std = (1.0 - s) * a[rows] + s * b[cols]
    mid = (mid_std * sd.astype(np.float64) + mu.astype(np.float64)).astype(np.float32)   # raw coordinates
    np.savez_compressed(out, replay_prev=z[prev], replay_next=z[nxt], ot_midpoint=mid, real_cells=real,
                        replay_prev_rows=prev, replay_next_rows=nxt, ot_prev_rows=a_ids[rows], ot_next_rows=b_ids[cols])
    rec = {'utc': now(), 'bench': bench, 'holdout_time': h, 'previous_time': tp, 'next_time': tn, 'fraction_s': s,
           'replay_prev': {'time': tp, 'n': int(len(prev)), 'cells': 'view training cells'},
           'replay_next': {'time': tn, 'n': int(len(nxt)), 'cells': 'view training cells'},
           'ot_midpoint': {'n_pairs': int(len(rows)), 'subsample_n': int(n), 'cap': OT_CAP,
                           'cost': 'squared Euclidean in view-train-standardized coordinates',
                           'solver': 'scipy.optimize.linear_sum_assignment (exact assignment)',
                           'mean_squared_cost': float(cost[rows, cols].mean()), 'seconds': time.time() - started,
                           'interpolation': f'(1 - s) x_prev + s x_next, s = {s}'},
           'real_cells': {'time': h, 'n': int(len(real)), 'cells': 'training cells of the held-out time (no model saw them)'},
           'file': str(out), 'sha256': sha(out), 'environment': environment()}
    write_json(out.with_suffix('.json'), rec)
    log(f'{bench}: refs written ({len(prev)} / {len(nxt)} replay cells, {len(rows)} OT midpoints, {len(real)} real cells)')


# ----------------------------------------------------------------------------------------------- joint scoring

BASELINES = {'weinreb': ('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm'),
             'veres': ('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm'),
             'zesta': ('otcfm', 'otmfm', 'pisde', 'prescient', 'stories')}
REFS = ('replay_prev', 'replay_next', 'ot_midpoint', 'real_cells')
NAMES = {'otcfm': 'OT-CFM (adjacent)', 'otmfm': 'OT-MFM', 'pisde': 'PI-SDE', 'prescient': 'PRESCIENT (uniform)',
         'wfrmfm': 'WFR-MFM', 'stories': 'STORIES', 'replay_prev': 'replay of the previous observed time',
         'replay_next': 'replay of the next observed time', 'ot_midpoint': 'OT midpoint (McCann interpolation)',
         'real_cells': 'real cells (training cells of the held-out time)'}
NAMES.update({**{f'{b}-rescue': f'{NAMES[b]}, rescue: selection before divergence (secondary)'
                 for b in ('pisde', 'prescient', 'stories')},
              **{f'{b}@E': f'{NAMES[b]}, energy-based selection (secondary)'
                 for b in ('pisde', 'prescient')}})
METRICS = ('energy', 'mmd', 'variance_ratio', 'w2')


def heldout_prediction(bench, arm, seed):
    """Path of an arm-seed held-out prediction file (key str(t_h), raw coordinates), or None.  A rescue arm takes a
    seed's rescued file where the seed diverged and its regular file otherwise (the snapshot-baseline pipeline's rescue
    variant).  Arms that are not baselines or references are read from H/method-arms<suffix>.json, which the driver
    writes."""
    sfx = from_suffix(bench)
    if arm == 'stories':
        return H / 'stories' / 'zesta' / f'runs{sfx}' / f'seed{seed}' / 'predictions.npz'
    if arm == 'stories-rescue':
        r = H / 'stories' / 'zesta' / f'runs-rescue{sfx}' / f'seed{seed}' / 'predictions.npz'
        return r if r.exists() else heldout_prediction(bench, 'stories', seed)
    if arm.endswith('@E') and arm[:-2] in KINDS:
        return run_dir('h', arm[:-2], bench, seed) / f'heldout-energy{sfx}' / 'predictions.npz'
    if arm.endswith('-rescue') and arm[:-len('-rescue')] in KINDS:
        base = arm[:-len('-rescue')]
        r = run_dir('h', base, bench, seed) / f'heldout-partial{sfx}' / 'predictions.npz'
        return r if r.exists() else heldout_prediction(bench, base, seed)
    if arm in KINDS:
        return run_dir('h', arm, bench, seed) / f'heldout{sfx}' / 'predictions.npz'
    extra = read_json(H / f'method-arms{sfx}.json') if (H / f'method-arms{sfx}.json').exists() else {}
    pattern = (extra.get(bench) or {}).get(arm)
    if isinstance(pattern, dict):                              # explicit per-seed files
        return Path(pattern[str(seed)]) if str(seed) in pattern else None
    return Path(pattern.format(seed=seed)) / 'predictions.npz' if pattern else None


def source_rows(bench):
    """(view rows, parent rows) of the view's test cells at the source time: the cells every held-out export starts from."""
    import pandas as pd
    view = views_dir() / REP_NAME[bench]
    meta = pd.read_csv(view / 'metadata.tsv', sep='\t')
    rows = np.flatnonzero(np.isclose(meta['time'].astype(float).to_numpy(), source_time(bench))
                          & (meta['split'].astype(str).to_numpy() == 'test'))
    return rows, np.load(view / 'parent_row_ids.npz')['parent_row_ids'][rows]


def _row_metrics(cut, target_cut, seed):
    """compute_branchsbm_style_metrics (W2, biased MMD^2; the BranchSBM protocol with the seed) and the unbiased energy
    distance of one cut cloud against the cut target (one process per row when workers > 1; torch threads 1)."""
    import torch
    from cellworldmodel.benchmark.common_metrics import compute_branchsbm_style_metrics, energy_distance_unbiased
    torch.set_num_threads(1)
    m = compute_branchsbm_style_metrics(torch.from_numpy(cut), torch.from_numpy(target_cut), seed=seed, skip_w1=True)
    return {'w2': float(m['branchsbm_w2_full_mean']), 'mmd': float(m['branchsbm_mmd_full_mean']),
            'energy': float(energy_distance_unbiased(cut, target_cut))}


def stage_joint(bench, tag='', allow_missing=False, workers=1):
    """One scoring run of a held-out time: every arm-seed cloud and the target in view-train-standardized
    coordinates, every cloud and the target cut to the smallest size with the unified evaluator's CRC32 tags
    ('<arm>|<seed>|<t>', 'target|<t>'), W2 and biased MMD^2 by compute_branchsbm_style_metrics (the BranchSBM protocol,
    MMD^2 = branchsbm_mmd2_biased_fixed_sigma), the unbiased energy distance and the variance ratio."""
    import pandas as pd
    import torch
    from experiments.forecasting.unified_evaluator import subsample
    from cellworldmodel.benchmark.common_metrics import compute_branchsbm_style_metrics, energy_distance_unbiased
    sfx = from_suffix(bench)
    out = H / 'joint' / f'{bench}{sfx}{"-" + tag if tag else ""}.json'
    if out.exists():
        raise SystemExit(f'{out} exists')
    view = views_dir() / REP_NAME[bench]
    z = np.load(view / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(view / 'metadata.tsv', sep='\t')
    mu, sd = train_statistics(z, meta)
    std = lambda a: ((a - mu) / sd).astype(np.float32)               # noqa: E731
    t = HOLDOUT[bench]
    with np.load(targets_path(bench)) as arc:
        target = std(arc['test'].astype(np.float32))
    refs = np.load(H / 'refs' / f'{bench}.npz')
    mpath = H / f'method-arms{sfx}.json'
    extra = read_json(mpath).get(bench, {}) if mpath.exists() else {}
    rescues = [f'{b}-rescue' for b in BASELINES[bench]
               if any((run_dir('h', b, bench, s) / f'heldout-partial{sfx}').exists() for s in SEEDS if b in KINDS)
               or (b == 'stories' and (H / 'stories' / 'zesta' / f'runs-rescue{sfx}').exists())]
    esel = [] if FOLD else [f'{f}@E' for f in ('pisde', 'prescient')        # energy selection: default tree only
                            if all((run_dir('h', f, bench, s) / 'heldout-energy' / 'predictions.npz').exists()
                                   for s in SEEDS)]
    arms = [*extra, *BASELINES[bench], *rescues, *esel, *[r for r in REFS if r in refs.files]]
    clouds, inputs, missing = {}, {}, []
    for a in arms:
        if a in REFS:
            for s in SEEDS:                                                # three draws by the cut tag
                clouds[(a, s)] = std(refs[a].astype(np.float32))
            inputs[a] = {'file': str(H / 'refs' / f'{bench}.npz'), 'sha256': sha(H / 'refs' / f'{bench}.npz')}
            continue
        paths = {s: heldout_prediction(bench, a, s) for s in SEEDS}
        if not all(p is not None and p.exists() for p in paths.values()):
            missing.append(a)
            continue
        for s, p in paths.items():
            with np.load(p) as arc:
                cloud = arc[str(float(t))].astype(np.float32)
            if not np.isfinite(cloud).all():
                raise SystemExit(f'{p}: nonfinite prediction')
            clouds[(a, s)] = std(cloud)
        inputs[a] = {str(s): {'file': str(p), 'sha256': sha(p)} for s, p in paths.items()}
    if missing and not allow_missing:
        raise SystemExit(f'arms without all three held-out exports: {missing} (--allow-missing scores the rest)')
    n_cut = min([c.shape[0] for c in clouds.values()] + [target.shape[0]])
    target_cut = subsample(target, n_cut, f'target|{t}')
    target_var = float(target_cut.var(axis=0).sum())
    jobs = [((a, s), subsample(cloud, n_cut, f'{a}|{s}|{t}'), int(len(cloud))) for (a, s), cloud in clouds.items()]
    if workers > 1:                                            # rows are independent: the same values in any order
        import multiprocessing as mp
        with mp.get_context('fork').Pool(workers) as pool:
            metrics = pool.starmap(_row_metrics, [(cut, target_cut, s) for (_, s), cut, _ in jobs])
    else:
        metrics = [_row_metrics(cut, target_cut, s) for (_, s), cut, _ in jobs]
    rows = []
    for ((a, s), cut, n_avail), m in zip(jobs, metrics):
        rows.append({'arm': a, 'seed': s, 'target_time': t, 'n_scored': int(n_cut), 'n_pred_available': n_avail,
                     **m, 'variance_ratio': float(cut.var(axis=0).sum() / target_var)})
        log(f'{bench} {a} seed {s}: n {n_cut} E {rows[-1]["energy"]:.4f} MMD {rows[-1]["mmd"]:.5f} '
            f'VR {rows[-1]["variance_ratio"]:.3f} W2 {rows[-1]["w2"]:.4f}')
    write_json(out, {'utc': now(), 'bench': bench, 'holdout_time': t, 'source_time': source_time(bench), 'view': str(view),
                     'coordinates': 'view-train-standardized (the held-out time never enters the statistics)',
                     'target': {'file': str(targets_path(bench)), 'sha256': sha(targets_path(bench)),
                                'n': int(target.shape[0]), 'cut_sha256': array_sha(target_cut)},
                     'n_scored': int(n_cut), 'arms': [a for a in arms if a not in missing], 'missing': missing,
                     'inputs': inputs, 'rows': rows,
                     'metrics': {'energy': 'energy_distance_unbiased (U statistic)',
                                 'mmd': 'MMD^2, biased V statistic: branchsbm_mmd2_biased_fixed_sigma, '
                                        'sigma (0.01, 0.1, 1, 10, 100) summed, mean over 5 BranchSBM trials',
                                 'w2': 'exact W2 on all dimensions (BranchSBM protocol, mean over 5 trials)',
                                 'variance_ratio': 'total variance of the cut prediction / of the cut target'},
                     'environment': environment()})
    log(f'{out} written')


def t_interval(d):
    """Mean and t 95% interval of paired per-seed differences (the same function as joint_scoring_inputs.t_interval)."""
    from scipy import stats
    d = np.asarray(d, dtype=float)
    m = float(d.mean())
    if len(d) < 2:
        return {'mean': m, 'ci95': None, 'per_seed': d.tolist(), 'established': False}
    h = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d)))
    ci = [m - h, m + h]
    same_sign = bool(np.all(d > 0) or np.all(d < 0))
    return {'mean': m, 'ci95': ci, 'per_seed': d.tolist(), 'established': bool(same_sign and (ci[0] > 0 or ci[1] < 0))}


def loss(metric, value):
    return abs(1.0 - value) if metric == 'variance_ratio' else value


EXTRA_METRICS = ('mmd_u', 'c2st', 'comp_tv', 'comp_tv_true')        # optional metrics on the same cuts


def load_extra(joint_path):
    """Rows of further metrics (unbiased MMD^2, a classifier two-sample test, composition distances) computed on the
    same cuts as a joint run, from <joint>.extra.json next to it, or None when that file does not exist (this
    repository does not write it)."""
    p = Path(joint_path).with_suffix('.extra.json')
    return read_json(p) if p.exists() else None


def build_table(rows, arms, baselines, refs=(), real='real_cells', variant_of=None, pairs=(), extra=None):
    """Per-seed values (mean over target times within a seed), three-seed summaries, the best baseline per metric, paired
    t intervals of every other arm against it and against each reference, each arm of variant_of against its base arm
    (energy_variant_minus_sinkhorn, empty without variant_of), ranks, and the contraction flag.  With extra
    (load_extra), the further metrics of the same cuts join the per-row metrics (every row must have them)."""
    variant_of = variant_of or {}
    metrics = list(METRICS)
    if extra:
        index = {(r['arm'], int(r['seed']), float(r['target_time'])): r for r in extra['rows']}
        key = lambda r: (r['arm'], int(r['seed']), float(r['target_time']))  # noqa: E731
        rows = [dict(r, **{m: index[key(r)][m] for m in EXTRA_METRICS if m in index.get(key(r), {})}) for r in rows
                if r['arm'] in arms]
        metrics += [m for m in EXTRA_METRICS if all(r.get(m) is not None for r in rows)]
    per_seed = {a: {s: {m: float(np.mean([r[m] for r in rows if r['arm'] == a and int(r['seed']) == s]))
                        for m in metrics} for s in SEEDS} for a in arms}
    summary = {a: {m: {'mean': float(np.mean([per_seed[a][s][m] for s in SEEDS])),
                       'sd': float(np.std([per_seed[a][s][m] for s in SEEDS], ddof=1)),
                       'per_seed': [per_seed[a][s][m] for s in SEEDS]} for m in metrics} for a in arms}
    present = [b for b in baselines if b in arms]
    best = {m: min(present, key=lambda b: loss(m, summary[b][m]['mean'])) for m in metrics} if present else {}
    diff = lambda a, b, m: t_interval([loss(m, per_seed[a][s][m]) - loss(m, per_seed[b][s][m]) for s in SEEDS])  # noqa: E731
    contrasts = {a: {m: {'best_baseline': best[m], **diff(a, best[m], m)} for m in metrics}
                 for a in arms if a not in present and a != real and best}
    vs_refs = {a: {r: {m: diff(a, r, m) for m in metrics} for r in refs if r in arms}
               for a in arms if a not in refs and a != real}
    variants = {v: {m: diff(v, b, m) for m in metrics} for v, b in variant_of.items() if v in arms and b in arms}
    extra_pairs = {f'{a} - {b}': {m: diff(a, b, m) for m in metrics} for a, b in pairs if a in arms and b in arms}
    ranks = {m: {a: i + 1 for i, a in enumerate(sorted([x for x in arms if x != real],
                                                         key=lambda x: loss(m, summary[x][m]['mean'])))} for m in metrics}
    rs = summary.get(real)
    contracted = {a: bool(rs and summary[a]['w2']['mean'] < rs['w2']['mean'] and summary[a]['variance_ratio']['mean'] < 1.0)
                  for a in arms if a != real}
    return {'per_seed': per_seed, 'summary': summary, 'best_baseline': best, 'contrasts_vs_best_baseline': contrasts,
            'contrasts_vs_references': vs_refs, 'energy_variant_minus_sinkhorn': variants, 'pairs': extra_pairs,
            'ranks': ranks, 'metrics': metrics,
            'w2_below_real_cells_with_vr_below_1': contracted,
            'rules': ('lower is better for energy, MMD^2, W2 and |1 - VR|; per seed the mean over target times; paired '
                      'per-seed differences (references: the seed is the draw of the cut), t 95% interval (2 df); '
                      'established = the interval excludes 0 and the three seeds agree in sign')}


# extra paired contrasts of every table: energy-selected rows against the Sinkhorn-selected ones (a driver appends its
# own pairs)
R8SEL_PAIRS = [('pisde@E', 'pisde'), ('prescient@E', 'prescient')]


def stage_table(bench, tag=''):
    """The table of one joint run: H/tables/<bench><suffix>[-<tag>].json and .md (the schema name is the one the
    published fold tables carry)."""
    name = f'{bench}{from_suffix(bench)}{"-" + tag if tag else ""}'
    res = read_json(H / 'joint' / f'{name}.json')
    arms = res['arms']
    t = build_table(res['rows'], arms, BASELINES[bench], refs=('replay_prev', 'replay_next', 'ot_midpoint'),
                    pairs=R8SEL_PAIRS, extra=load_extra(H / 'joint' / f'{name}.json'))
    table = {'schema': 'eval-v3-heldout-table-v1', 'utc': now(), 'bench': bench, 'holdout_time': res['holdout_time'],
             'source_time': res.get('source_time'), 'fold': FOLD,
             'joint_score': str(H / 'joint' / f'{name}.json'), 'joint_score_sha256': sha(H / 'joint' / f'{name}.json'),
             'n_scored': res['n_scored'], 'arms': arms, 'missing': res['missing'],
             'names': {a: NAMES.get(a, a) for a in arms}, **t}
    write_json(H / 'tables' / f'{name}.json', table)
    (H / 'tables' / f'{name}.md').write_text(markdown(table, f'Held-out {bench} t = {res["holdout_time"]:g} '
                                                              f'(n scored {res["n_scored"]})') + '\n')
    print(markdown(table, name))


# the earlier space's baseline tree (energy_select in space o reads its Sinkhorn-loss runs)
X_P2 = S2X / 'encv2' / 'p2'


def fmt(x, digits=4):
    return '—' if x is None else f'{x:.{digits}f}'


def markdown(t, title):
    L = [f'{title}; mean ± SD over seeds / draws', '',
         '| arm | energy | MMD² (V) | variance ratio | W2 | Δ energy vs best baseline [95%] | Δ MMD² vs best baseline [95%] |',
         '|---|---:|---:|---:|---:|---|---|']

    def cell(a, m, d):
        c = t['contrasts_vs_best_baseline'].get(a, {}).get(m)
        if c and c.get('ci95'):
            return f'{c["mean"]:+.{d}f} [{c["ci95"][0]:+.{d}f}, {c["ci95"][1]:+.{d}f}]{" *" if c["established"] else ""}'
        return 'best' if t['best_baseline'].get(m) == a else ''
    for a in t['arms']:
        s = t['summary'][a]
        L.append(f'| {t["names"][a]} | {fmt(s["energy"]["mean"])} ± {fmt(s["energy"]["sd"])} | '
                 f'{fmt(s["mmd"]["mean"], 5)} ± {fmt(s["mmd"]["sd"], 5)} | {fmt(s["variance_ratio"]["mean"], 3)} | '
                 f'{fmt(s["w2"]["mean"])} ± {fmt(s["w2"]["sd"])} | {cell(a, "energy", 4)} | {cell(a, "mmd", 5)} |')
    L += ['', 'Best baseline per metric: ' + ', '.join(f'{m} {b}' for m, b in t['best_baseline'].items()) + '.',
          'MMD² is the biased V statistic (branchsbm_mmd2_biased_fixed_sigma); energy is the unbiased U statistic; '
          '* = established (interval excludes 0, seeds agree).']
    return '\n'.join(L)


# ----------------------------------------------------------------------------------------------- fate exports

S2XA_REP = SPACES['a']['t1ws'] / 'reps' / 'n2nx128a' / 'weinreb'
FATE_ROWS = E3 / 's2xa' / 'fate-rows.npz'
K_FATE = 64


def ps2():
    """The per-source objective module (experiments.fate.per_source_objective): metadata, fate sources, classifier,
    counts and the fate scorer (read only)."""
    from experiments.fate import per_source_objective
    return per_source_objective


def fate_export(space, framework, bench, seed):
    """K = 64 samples per fate source at days 4 and 6 from a trained run, from the representation directory S2XA_REP
    and the fate source rows FATE_ROWS (held_out_export.py --fate64; the fate driver points both at its own files)."""
    out = run_dir(space, framework, bench, seed) / 'fate64' / 'fate64.npz'
    if out.exists():
        log(f'{out} exists')
        return
    argv, env, cwd = export_argv(space, framework, bench, seed, check=False, view=S2XA_REP)
    i = argv.index('--out')
    argv[i + 1] = str(out)
    for flag in ('--t-heldout', '--t-source'):
        j = argv.index(flag)
        del argv[j:j + 2]
    if '--targets' in argv:
        j = argv.index('--targets')
        del argv[j:j + 2]
    argv += ['--fate64', str(FATE_ROWS), '--times', '4', '6', '--k', str(K_FATE), '--t-source', '2', '--t-heldout', '4']
    P2.run_logged(argv, env, out.parent.parent.parent / f'seed{seed}-fate64-export.log', cwd=cwd)
    log(f'{framework} seed {seed}: fate64 export {read_json(out.parent / "export.json")["n_sources"]}')


class S2xaClassifier:
    """The per-source objective's fate classifier in the space of S2XA_REP: KNeighborsClassifier(20) on the atlas_main
    cells' fine annotations in train-split z-scored coordinates (the fate driver builds its own instance through
    __new__ with its reference set)."""

    def __init__(self, threads):
        from sklearn.neighbors import KNeighborsClassifier
        S = ps2()
        cf = S.M()['cf']
        meta = S.metadata()
        split = meta['split'].astype(str).to_numpy()
        names = meta['cell_type'].astype(str).to_numpy()
        z = np.load(S2XA_REP / 'representations.npz')['scvi128'].astype(np.float32)
        self.mu, self.sd = S.standardization(z, split)
        with np.load(S.CF_EVALSET) as ev:
            rows = ev['atlas_main']
        zs = ((z - self.mu) / self.sd).astype(np.float32)
        self.model = KNeighborsClassifier(n_neighbors=cf.N_CLASSIFIER, n_jobs=threads).fit(zs[rows], names[rows])
        self.index = {name: i for i, name in enumerate(cf.CELLTYPES)}

    def labels(self, raw):
        standardized = ((raw - self.mu) / self.sd).astype(np.float32)
        out = np.empty(len(standardized), dtype=np.int8)
        for i in range(0, len(standardized), 200_000):
            out[i:i + 200_000] = [self.index[n] for n in self.model.predict(standardized[i:i + 200_000])]
        return out


def branch_share(counts):
    """Share of sources whose K samples fall in two or more of the six fate classes."""
    return float(((counts > 0).sum(axis=1) >= 2).mean())


