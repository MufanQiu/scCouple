"""The accepted pretraining and fine-tuning commands of the population-forecasting experiments.

The forecasting experiments in the shared space start from commands that were fixed earlier, in the earlier encoder
space: one temporal pretraining command and, for each of the two models (the pretrained model and the model trained
from scratch), one fine-tuning command per study and seed. The forecasting driver (``experiments.forecasting.pipeline``,
stages ``pretrain-plan`` and ``finetune-plan``) takes these commands and changes only what its plans record: the latent
cache and the output directory of the pretraining, and the output directory, the representation root and, for the
pretrained model, the initial checkpoint of each fine-tune (then the learning-rate selection, the full budget without
early stopping and the budget checkpoints, as the driver describes). This module holds the accepted commands
explicitly, reconstructed from the plans the driver bound in the research runs (every accepted command recorded there
is reproduced exactly, with this repository's paths).

How the commands are written here:

* The pretraining command starts with the interpreter (``sys.executable``) and reads the corpus configuration
  ``configs/dynamics_pretraining.yaml`` relative to the repository root (the working directory of the driver's jobs).
* The fine-tuning commands start at ``-m`` (the driver puts the interpreter in front). The arguments of a study are the
  same for the three seeds apart from ``--seed`` and the output directory; ``FINETUNING`` keeps one list per accepted
  run and study with the fields ``{seed}``, ``{output_dir}`` and, for the pretrained model, ``{init_checkpoint}``.
* The accepted runs read and wrote their files under ``paths.work('earlier_runs', 'perf1002_pretrain-v1')`` (``PRETRAIN_V1``,
  the same value as ``PRETRAIN_V1`` of the driver). The catalog and the transition index of the pretraining corpus are
  read there; the accepted latent cache, the output directories and the initial checkpoint of the fine-tunes are
  placeholders that the driver replaces (it checks that the initial checkpoint is the accepted one before replacing
  it).

Interface used by ``experiments.forecasting.pipeline``:

  pretraining_plan()                the accepted pretraining command and its launch settings ({'command', 'launch'})
  finetuning_command(run, job)      the accepted fine-tuning command of a job 'table1-<study>-s<seed>' of an accepted run
                                    ('a3x-es-s2x': the model trained from scratch, 'a3x-ptslp-s2x': the pretrained
                                    model), from '-m' on
  finetuning_rep_root(run)          the representation root of the accepted run (recorded in the plans' edits only)
  ACCEPTED_FILE                     this file; plans record its path and sha256 as the source of the commands
"""
from __future__ import annotations

from pathlib import Path
import sys

from experiments.common import paths

ACCEPTED_FILE = Path(__file__).resolve()

PRETRAIN_V1 = paths.work('earlier_runs', 'perf1002_pretrain-v1')       # = experiments.forecasting.pipeline.PRETRAIN_V1
STAGE2_X2 = PRETRAIN_V1 / 'a3x' / 'stage2_x2'                          # catalog, transition index, latent cache
PT_SOURCE = PRETRAIN_V1 / 'pretrain' / 'PT-SL-s2xp'                    # = experiments.forecasting.pipeline.PT_SOURCE
A3X_RUNS = PRETRAIN_V1 / 'runs'                                        # = experiments.forecasting.pipeline.A3X_RUNS
REP_ROOT = paths.work('earlier_runs', 'shared_space_pretraining', 'reps', 'n2nx128')        # representation root of the accepted fine-tunes

STUDIES = ('weinreb', 'veres', 'zesta')
SEEDS = (0, 1, 2)
RUNS = ('a3x-es-s2x', 'a3x-ptslp-s2x')
PRETRAINED_RUN = 'a3x-ptslp-s2x'                                       # the run that starts from the pretrained model

# launch settings of the accepted pretraining (torchrun processes per node; data parallel on two GPUs)
PRETRAINING_LAUNCH = {'nproc_per_node': 2}


def pretraining_plan():
    """The accepted temporal pretraining command (28,400 updates, batch 1,024 x K 8, AdamW lr 3e-4, seed 0, energy
    objective, transitions up to 19 time units apart, data parallel, resumable checkpoints every 2,000 updates) and its
    launch settings."""
    command = [sys.executable, '-m', 'cellworldmodel.script.run_foundation', 'train-foundation-dynamics',
               '--config', 'configs/dynamics_pretraining.yaml',
               '--catalog-dir', str(STAGE2_X2 / 'catalog_x2'),
               '--output-dir', str(PT_SOURCE / 'dyn_steps28400'),
               '--name', 'dyn_steps28400', '--objective', 'temporal_dynamics',
               '--experiment', 'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw', '--dit-size', 'small',
               '--max-steps', '28400', '--batch-size', '1024', '--k-samples', '8', '--lr', '0.0003',
               '--checkpoint-every-steps', '2000', '--log-every', '100', '--seed', '0',
               '--latent-cache-dir', str(STAGE2_X2 / 'cache_x2'),
               '--transition-index-dir', str(STAGE2_X2 / 'transitions_x2'),
               '--transport-objective', 'energy', '--resumable-checkpoints', '--data-parallel',
               '--max-transition-delta', '19']
    return {'command': command, 'launch': dict(PRETRAINING_LAUNCH)}


# accepted fine-tuning arguments per run and study (from '-m' on)
FINETUNING = {
    'a3x-es-s2x': {
        'weinreb':
        ['-m', 'cellworldmodel.script.run_intermediate_eval', '--experiment',
         'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw', '--dataset', 'paper_weinreb_scvi128',
         '--seed', '{seed}', '--split-seed', '42', '--epochs', '20000', '--lr', '3e-4', '--dit-size', 'small',
         '--wdit-time-delta-scale', '19', '--wdit-curl-time-delta-scale', '19', '--output-dir', '{output_dir}',
         '--save-checkpoint', '--val-every', '100', '--validation-metric', 'val_energy_standardized_mean',
         '--validation-source-subsample', '512', '--validation-max-target', '1024', '--validation-max-preds', '1024',
         '--early-stopping-patience', '2000', '--early-stopping-min-delta', '9e-06', '--log-every', '100',
         '--transport-objective', 'energy', '--transport-blur', '0.05', '--selection-after-warmup',
         '--skip-intermediate-eval'],
        'veres':
        ['-m', 'cellworldmodel.script.run_intermediate_eval', '--experiment',
         'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw', '--dataset', 'paper_veres_scvi128',
         '--seed', '{seed}', '--split-seed', '42', '--epochs', '20000', '--lr', '1e-4', '--batch-size', '512', '--K',
         '8', '--dit-size', 'small', '--wdit-time-delta-scale', '19', '--wdit-curl-time-delta-scale', '19',
         '--output-dir', '{output_dir}', '--save-checkpoint', '--val-every', '100', '--validation-metric',
         'val_energy_standardized_mean', '--validation-source-subsample', '512', '--validation-max-target', '1024',
         '--validation-max-preds', '1024', '--early-stopping-patience', '2000', '--early-stopping-min-delta', '9e-06',
         '--log-every', '100', '--transport-objective', 'energy', '--transport-blur', '0.05', '--lambda-comp', '0',
         '--selection-after-warmup', '--skip-intermediate-eval'],
        'zesta':
        ['-m', 'cellworldmodel.script.run_intermediate_eval', '--experiment',
         'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw', '--dataset', 'paper_native_zestaspatial',
         '--seed', '{seed}', '--split-seed', '42', '--epochs', '20000', '--lr', '3e-4', '--batch-size', '512', '--K',
         '8', '--dit-size', 'small', '--wdit-time-delta-scale', '19', '--wdit-curl-time-delta-scale', '19',
         '--output-dir', '{output_dir}', '--save-checkpoint', '--val-every', '100', '--validation-metric',
         'val_energy_standardized_mean', '--validation-source-subsample', '512', '--validation-max-target', '1024',
         '--validation-max-preds', '1024', '--early-stopping-patience', '2000', '--early-stopping-min-delta', '9e-06',
         '--log-every', '100', '--transport-objective', 'energy', '--transport-blur', '0.05',
         '--selection-after-warmup', '--skip-intermediate-eval'],
    },
    'a3x-ptslp-s2x': {
        'weinreb':
        ['-m', 'cellworldmodel.script.run_intermediate_eval', '--experiment',
         'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw', '--dataset', 'paper_weinreb_scvi128',
         '--seed', '{seed}', '--split-seed', '42', '--epochs', '20000', '--lr', '3e-4', '--dit-size', 'small',
         '--wdit-time-delta-scale', '19', '--wdit-curl-time-delta-scale', '19', '--init-checkpoint',
         '{init_checkpoint}', '--init-min-match-ratio', '1.0', '--output-dir', '{output_dir}', '--save-checkpoint',
         '--val-every', '100', '--validation-metric', 'val_energy_standardized_mean', '--validation-source-subsample',
         '512', '--validation-max-target', '1024', '--validation-max-preds', '1024', '--early-stopping-patience',
         '2000', '--early-stopping-min-delta', '9e-06', '--log-every', '100', '--transport-objective', 'energy',
         '--transport-blur', '0.05', '--selection-after-warmup', '--skip-intermediate-eval'],
        'veres':
        ['-m', 'cellworldmodel.script.run_intermediate_eval', '--experiment',
         'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw', '--dataset', 'paper_veres_scvi128',
         '--seed', '{seed}', '--split-seed', '42', '--epochs', '20000', '--lr', '3e-4', '--batch-size', '512', '--K',
         '8', '--dit-size', 'small', '--wdit-time-delta-scale', '19', '--wdit-curl-time-delta-scale', '19',
         '--init-checkpoint', '{init_checkpoint}', '--init-min-match-ratio', '1.0', '--output-dir', '{output_dir}',
         '--save-checkpoint', '--val-every', '100', '--validation-metric', 'val_energy_standardized_mean',
         '--validation-source-subsample', '512', '--validation-max-target', '1024', '--validation-max-preds', '1024',
         '--early-stopping-patience', '2000', '--early-stopping-min-delta', '9e-06', '--log-every', '100',
         '--transport-objective', 'energy', '--transport-blur', '0.05', '--selection-after-warmup',
         '--skip-intermediate-eval'],
        'zesta':
        ['-m', 'cellworldmodel.script.run_intermediate_eval', '--experiment',
         'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw', '--dataset', 'paper_native_zestaspatial',
         '--seed', '{seed}', '--split-seed', '42', '--epochs', '20000', '--lr', '1e-4', '--batch-size', '512', '--K',
         '8', '--dit-size', 'small', '--wdit-time-delta-scale', '19', '--wdit-curl-time-delta-scale', '19',
         '--init-checkpoint', '{init_checkpoint}', '--init-min-match-ratio', '1.0', '--output-dir', '{output_dir}',
         '--save-checkpoint', '--val-every', '100', '--validation-metric', 'val_energy_standardized_mean',
         '--validation-source-subsample', '512', '--validation-max-target', '1024', '--validation-max-preds', '1024',
         '--early-stopping-patience', '2000', '--early-stopping-min-delta', '9e-06', '--log-every', '100',
         '--transport-objective', 'energy', '--transport-blur', '0.05', '--lambda-comp', '0.3',
         '--skip-intermediate-eval', '--selection-after-warmup', '--two-pass-backward-rows', '2048'],
    },
}


def _parse_job(job):
    """('weinreb', 0) from 'table1-weinreb-s0'."""
    kind, bench, seed = job.split('-')
    if kind != 'table1' or bench not in STUDIES or not seed.startswith('s') or int(seed[1:]) not in SEEDS:
        raise KeyError(f'no accepted fine-tuning command for job {job!r}')
    return bench, int(seed[1:])


def finetuning_command(run, job):
    """The accepted fine-tuning command of one job of an accepted run, from '-m' on."""
    if run not in RUNS:
        raise KeyError(f'no accepted fine-tuning run {run!r}')
    bench, seed = _parse_job(job)
    values = {'seed': seed, 'output_dir': str(A3X_RUNS / run / 'runs' / 'table1' / bench / f'seed{seed}')}
    if run == PRETRAINED_RUN:
        values['init_checkpoint'] = str(PT_SOURCE / 'dyn_steps28400' / 'model.pt')
    return [a.format(**values) for a in FINETUNING[run][bench]]


def finetuning_rep_root(run):
    """The representation root of an accepted run (both runs read the earlier space's representations)."""
    if run not in RUNS:
        raise KeyError(f'no accepted fine-tuning run {run!r}')
    return str(REP_ROOT)
