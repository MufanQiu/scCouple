"""The accepted commands of the snapshot baselines of the forecasting comparison.

Each snapshot baseline (OT-CFM with adjacent time pairing, OT-MFM, WFR-MFM, PI-SDE, PRESCIENT) was first run with fixed
settings on LARRY (``weinreb``), Veres and ZESTA in the scVI-128 space of the earlier benchmark, three seeds each, and
those commands were accepted as the baselines' settings (Supplementary Table 2). In every other encoder space the same
command is run again with only three things replaced: the representation, the baseline split data and the output
directory. This module holds the accepted commands explicitly, one argument list per framework, so that the replacement
is a plain path mapping (``snapshot_baselines_pipeline.substitute``).

How the commands are written here:

* The arguments of a framework are identical across the three studies and the three seeds except for the seed, the
  three paths and, for PI-SDE, the study name the runner expects; ``ARGS`` keeps one list per framework with the
  fields ``{representation}``, ``{split_data}``, ``{output_dir}``, ``{seed}`` and ``{benchmark}``.
* The accepted runs read and wrote their files under ``paths.work('earlier_runs')``. Those locations appear only as
  placeholders: the callers map them to the space's representation, split data and output directory, and they reject a
  command in which any of them is left (``snapshot_baselines_pipeline.foreign``). No file under them is read.
* The scripts are this repository's runners (``experiments/baselines/*_runner.py``) and, for PRESCIENT on LARRY and
  Veres, the authors' analysis scripts (``paths.third_party('prescient-analysis', 'src', '<study>.py')``).
* PRESCIENT on ZESTA keeps its accepted learning rate 0.005 here; the forecasting driver applies the one recorded
  edit (0.0025 for every ZESTA PRESCIENT run) as its own framework variant.

Interface used by ``experiments.baselines.snapshot_baselines_pipeline`` (``manifest_worker``, ``adjacent_argv``,
``wfr_argv``), ``experiments.baselines.sde_baselines`` and the forecasting drivers:

  manifest(study, seed)        the accepted manifest of the PI-SDE, PRESCIENT and OT-MFM runs of a study and seed
  otcfm_adjacent(study, seed)  the accepted OT-CFM command (adjacent time pairing)
  wfrmfm(study, seed)          the accepted command of the WFR-MFM reimplementation (LARRY and Veres; ZESTA reuses the
                               Veres command, see experiments.forecasting.pipeline.wfr_zesta_argv)
  ACCEPTED_FILE                this file; launch records store its path and sha256 as the source of the command
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

from experiments.common import paths

ACCEPTED_FILE = Path(__file__).resolve()

# placeholder locations of the accepted runs; the first three equal the constants of the same names in
# experiments.baselines.snapshot_baselines_pipeline (BASE, SCVI_REPS, ADJ_RUNS, WFR_RUNS), which the path mapping uses
EARLIER = paths.work('earlier_runs')
SCVI_REPS = EARLIER / 'matched_preprocessing_v1/representations'
ADJ_RUNS = EARLIER / 'perf0910_baselines-intervention_v1/adjacent'
WFR_RUNS = EARLIER / 'perf0910_onestep-baseline_v1/runs'
ACCEPTED_RUNS = EARLIER / 'accepted_baselines'

STUDIES = ('weinreb', 'veres', 'zesta')
SEEDS = (0, 1, 2)
REP_NAME = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}
PISDE_BENCHMARK = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}

# environment of the accepted PI-SDE, PRESCIENT and OT-MFM runs; PRESCIENT on ZESTA (the generic driver) also needs the
# location of the authors' analysis code
ENVIRONMENT = {'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1',
               'TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD': '1'}
# two small packages PI-SDE needs (boltons 23.0.0, trampoline 0.1.2), installed into this directory and put on
# PYTHONPATH by the callers (see baselines/README.md)
RUNTIME_DEPENDENCIES = 'baseline-dependencies'

ARGS = {
    'pisde':
    ['--benchmark', '{benchmark}', '--space', 'scvi128', '--data-path', '{split_data}/train.pt', '--output-dir',
     '{output_dir}', '--seed', '{seed}', '--device', '0', '--train-epochs', '3000', '--save-every', '500',
     '--train-batch', '0.1', '--lr', '0.005', '--train-lambda', '0.5', '--hidden-dim', '400', '--sinkhorn-blur',
     '0.1', '--sinkhorn-scaling', '0.7', '--evaluate-n', '4000', '--ns', '1000'],
    'prescient':
    ['--task', 'fate', '--train', '--data_dir', '{split_data}', '--weight_path', '{split_data}/uniform_weights.pt',
     '--out_dir', '{output_dir}', '--seed', '{seed}', '--device', '0', '--pretrain_epochs', '500', '--train_epochs',
     '2500', '--save', '100', '--train_batch', '0.1', '--train_clip', '0.1', '--train_sd', '0.1', '--train_dt', '0.1',
     '--train_tau', '1e-6', '--train_lr', '0.005', '--k_dim', '400', '--layers', '2'],
    'otmfm':
    ['--alpha-metric', '1.0', '--batch-size', '64', '--device', 'cuda', '--early-stopping-patience', '10',
     '--eval-batch-size', '512', '--eval-every', '500', '--flow-depth', '3', '--flow-lr', '0.001', '--flow-steps',
     '10000', '--flow-width', '256', '--gamma', '0.2', '--geopath-depth', '3', '--geopath-lr', '0.001',
     '--geopath-steps', '2000', '--geopath-width', '256', '--grad-clip', '1.0', '--log-every', '100', '--metadata',
     '{representation}/metadata.tsv', '--output-dir', '{output_dir}', '--representations',
     '{representation}/representations.npz', '--rho', '0.001', '--seed', '{seed}', '--sigma', '0.1', '--solver-steps',
     '40', '--space', 'scvi128', '--validation-cells', '512', '--weight-decay', '1e-05', '--validation-seed',
     '20260906', '--validation-space', 'raw'],
    'otcfm':
    ['--batch-size', '128', '--device', 'cuda', '--early-stopping-patience', '10', '--eval-batch-size', '512',
     '--eval-every', '500', '--grad-clip', '1.0', '--log-every', '100', '--lr', '0.001', '--max-steps', '10000',
     '--metadata', '{representation}/metadata.tsv', '--output-dir', '{output_dir}', '--representations',
     '{representation}/representations.npz', '--seed', '{seed}', '--sigma', '0.1', '--solver-steps', '40', '--space',
     'scvi128', '--validation-cells', '512', '--weight-decay', '1e-05', '--width', '256', '--validation-seed',
     '20260906', '--validation-space', 'raw', '--time-pairing', 'adjacent'],
    'wfrmfm':
    ['--representations', '{representation}/representations.npz', '--metadata', '{representation}/metadata.tsv',
     '--output-dir', '{output_dir}', '--seed', '{seed}', '--device', 'cpu', '--width', '256', '--depth', '5',
     '--max-steps', '10000', '--batch-size', '128', '--ot-batch-size', '1024', '--lr', '0.001', '--sigma', '0.1',
     '--delta', '15', '--p-diff', '0.6', '--growth-weight', '50', '--eval-every', '500', '--validation-cells', '512',
     '--validation-seed', '20260906', '--early-stopping-patience', '10'],
}

# optimizer steps of the accepted runs and the interval of their saved checkpoints (the candidates of the validation
# selection of PI-SDE and PRESCIENT)
OPTIMIZER_BUDGET = {'pisde': {'Adam': 3000}, 'prescient': {'SGD': 500, 'Adam': 2500},
                    'otmfm': {'Adam': 2000, 'AdamW': 10000}}
CHECKPOINT_CADENCE = {'pisde': 500, 'prescient': 100, 'otmfm': 500}


def _fill(template, **values):
    return [a.format(**values) for a in template]


def _check(bench, seed):
    if bench not in STUDIES or seed not in SEEDS:
        raise KeyError(f'no accepted baseline command for study {bench!r}, seed {seed!r}')


def entrypoint(framework, bench):
    """The script of an accepted PI-SDE, PRESCIENT or OT-MFM run."""
    if framework == 'pisde':
        return paths.repo('experiments', 'baselines', 'pisde_runner.py')
    if framework == 'otmfm':
        return paths.repo('experiments', 'baselines', 'otmfm_runner.py')
    if framework == 'prescient':
        if bench == 'zesta':                      # the authors' analysis code covers LARRY and Veres only
            return paths.repo('experiments', 'baselines', 'prescient_runner.py')
        return paths.third_party('prescient-analysis', 'src', f'{bench}.py')
    raise KeyError(f'no accepted manifest entry for framework {framework!r}')


def manifest(bench, seed):
    """The accepted manifest of a study and seed: interpreter, environment, the placeholder locations of the
    representation and the split data, and one worker per framework (PI-SDE, PRESCIENT, OT-MFM) with its script,
    arguments, placeholder output directory, optimizer budget and checkpoint interval."""
    _check(bench, seed)
    rep = str(SCVI_REPS / REP_NAME[bench])
    split_data = str(ACCEPTED_RUNS / bench / f'seed{seed}' / 'split_data' / f'{REP_NAME[bench]}_scvi128')
    environment = dict(ENVIRONMENT)
    if bench == 'zesta':
        environment['PRESCIENT_ANALYSIS_SRC'] = str(paths.third_party('prescient-analysis', 'src'))
    workers = []
    for framework in ('pisde', 'prescient', 'otmfm'):
        out = str(ACCEPTED_RUNS / bench / f'seed{seed}' / 'runs' / framework)
        workers.append({'framework': framework, 'root': str(paths.repo()),
                        'entrypoint': str(entrypoint(framework, bench)),
                        'runner_args': _fill(ARGS[framework], representation=rep, split_data=split_data,
                                             output_dir=out, seed=seed, benchmark=PISDE_BENCHMARK[bench]),
                        'output_dir': out, 'optimizer_budget': dict(OPTIMIZER_BUDGET[framework]),
                        'checkpoint_cadence': CHECKPOINT_CADENCE[framework]})
    return {'python': sys.executable, 'environment': environment,
            'runtime_dependencies': {'root': str(paths.third_party(RUNTIME_DEPENDENCIES))},
            'representation': rep, 'split_data': split_data, 'workers': workers}


def otcfm_adjacent(bench, seed):
    """The accepted OT-CFM command (adjacent time pairing) of a study and seed."""
    _check(bench, seed)
    out = str(ADJ_RUNS / bench / f'seed{seed}')
    return [sys.executable, str(paths.repo('experiments', 'baselines', 'otcfm_runner.py')),
            *_fill(ARGS['otcfm'], representation=str(SCVI_REPS / REP_NAME[bench]), output_dir=out, seed=seed)]


def wfrmfm(bench, seed):
    """The accepted command of the WFR-MFM reimplementation (CPU) of LARRY or Veres and a seed. It runs in the
    environment of WFR-FM (CW_WFRMFM_PYTHON) from the repository root, so the script path is relative."""
    if bench not in ('weinreb', 'veres'):
        raise KeyError(f'the accepted WFR-MFM commands are those of LARRY and Veres, not {bench!r}')
    _check(bench, seed)
    out = str(WFR_RUNS / bench / f'seed{seed}')
    return [os.environ.get('CW_WFRMFM_PYTHON', sys.executable), 'experiments/baselines/wfrmfm_runner.py',
            *_fill(ARGS['wfrmfm'], representation=str(SCVI_REPS / REP_NAME[bench]), output_dir=out, seed=seed)]
