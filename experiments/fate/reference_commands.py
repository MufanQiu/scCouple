"""The executed commands of the reference runs from which the fate training commands are built and against which they
are checked.

Two kinds of reference runs (``SETS``):

* Runs of earlier studies that this repository does not regenerate. The energy-objective runs e1: every per-cell fate
  training command starts from the command of the run of the same seed (``experiments.fate.per_source_objective``,
  ``e1_command``). The self-coupling core's runs in the adapted LARRY spaces (s2xa; s2xa26, without day 4; s1xa, with
  the count-VAE encoder): the fate pipeline repeats the command of each arm in its own space and checks its chains
  against it (``experiments.fate.pipeline``, ``wf_command`` and ``expected_argv``). The preparation step
  (``scripts/prepare_work.py``) writes these in group fate_commands.
* Runs of the fate pipeline whose commands the self-coupling modules repeat with their own output directory, tables
  and lambda, and check against (``reference_command`` and ``check_recipe`` in ``experiments.self_coupling``'s
  ``rounds_larry``, ``rounds_celltag_multi`` and ``ablations``): the lambda-3 chain (W/lam/L3), the CellTag-multi chain
  (C, rounds 1 and 2), the chains without day 4 (W26) and with the count-VAE encoder (W1), and the pretrained-start
  chain (W/pt/PT). The fate pipeline does not train the rounds of W26, W1 and W/pt/PT that these commands describe; a
  run of the other two chains writes their files itself. The preparation step writes them only on request (group
  fate_run_commands), for a work root on which those chains are not trained: the fate pipeline's jobs refuse an
  existing run directory.

Every token is held here as the runs executed it. The paths are under the work root, at the locations the readers use:
the energy runs under ``paths.work('earlier_runs', 'noise2noise_energy')``, the core's runs and tables under
``paths.work('self_coupling_core')``, the fate pipeline's runs and tables under ``paths.work('fate')``, and the
pretrained dynamics model where the forecasting pipeline writes it (``paths.work('forecasting')``) and the preparation
step registers it as the start of the pretrained-start chain (``fate/W/pt/PT/init.json``, which holds the resolved
path, as the pipeline's pt-register stage writes it).

Every command is RUN_ARGS followed by the arm's own arguments (ARMS). The three seeds of an arm differ only in --seed,
--output-dir and the seed's table.
"""
from __future__ import annotations

from pathlib import Path
import shlex

from experiments.common import paths

MODULE = 'cellworldmodel.script.run_intermediate_eval'
SEEDS = (0, 1, 2)
DETERMINISTIC = 'g2a_m10_wdit_time2vecu_lowfreqcurl_uncertainty_adamw'          # e1 and the deterministic landscape
STOCHASTIC = 'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw'   # every other arm
# the arguments of every reference run after '-m <MODULE>'; {experiment}, {dataset}, {seed}, {output_dir} and
# {objective} are filled per run
RUN_ARGS = (
    '--experiment', '{experiment}', '--dataset', '{dataset}', '--seed', '{seed}', '--split-seed', '42',
    '--epochs', '20000', '--lr', '3e-4', '--dit-size', 'small', '--wdit-time-delta-scale', '19',
    '--wdit-curl-time-delta-scale', '19', '--output-dir', '{output_dir}', '--save-checkpoint', '--val-every', '100',
    '--validation-metric', 'val_energy_standardized_mean', '--validation-source-subsample', '512',
    '--validation-max-target', '1024', '--validation-max-preds', '1024', '--early-stopping-patience', '2000',
    '--early-stopping-min-delta', '9e-06', '--log-every', '100', '--transport-objective', '{objective}',
    '--transport-blur', '0.05', '--selection-after-warmup',
)
PSRC = ('--lambda-psrc', '{lam}', '--psrc-targets', '{targets}')          # the per-source term and its table
INIT = ('--init-checkpoint', '{init}', '--init-min-match-ratio', '1.0')   # the start from the pretrained model
# arm -> (--experiment, --transport-objective, the arm's arguments after RUN_ARGS)
ARMS = {
    'e1': (DETERMINISTIC, 'energy', ()),
    'L-e': (STOCHASTIC, 'energy', ()),
    'D1-r1': (STOCHASTIC, 'energy', PSRC),
    'D1-r1-det': (DETERMINISTIC, 'energy', PSRC),
    'D1-r1-sink': (STOCHASTIC, 'sinkhorn_divergence', PSRC),
    'D1-r1-nocurl': (STOCHASTIC, 'energy', ('--wdit-disable-curl',) + PSRC),
    'D1-r1-perm': (STOCHASTIC, 'energy', PSRC + ('--psrc-permute',)),
    'D1-r2': (STOCHASTIC, 'energy', PSRC),
    'D1-r2-perm': (STOCHASTIC, 'energy', PSRC + ('--psrc-permute',)),
    'D2-r1': (STOCHASTIC, 'energy', PSRC),
    'D2-r1-perm': (STOCHASTIC, 'energy', PSRC + ('--psrc-permute',)),
    'D1-26': (STOCHASTIC, 'energy', PSRC),
    'D1-C': (STOCHASTIC, 'energy', PSRC),
    'PT-r1': (STOCHASTIC, 'energy', PSRC + INIT),
    'PT-r2': (STOCHASTIC, 'energy', PSRC + INIT),
}
EN2N, CORE, FATE = ('earlier_runs', 'noise2noise_energy'), ('self_coupling_core',), ('fate',)
# the pretrained dynamics model of the pretrained-start chain, under the work root
PT_START = ('forecasting', 'pretrain', 'PT-SL-s2xe+', 'dyn_steps28400', 'model.pt')
# run set -> (workspace under the work root, the set's directory in it (its runs are <directory>/runs/<arm>/seed<s>),
#             --dataset, --lambda-psrc, {arm read by the code: its --psrc-targets table in the workspace, or None})
SETS = {
    'e1': (EN2N, '', 'paper_native_weinrebn2n', None, {'e1': None}),
    's2xa': (CORE, 's2xa', 'paper_native_weinrebs2xa', '1', {
        'L-e': None,
        'D1-r1': 's2xa/tables/D1-r1-s{seed}.npz',
        'D1-r1-det': 's2xa/tables/D1-r1-s{seed}.npz',
        'D1-r1-sink': 's2xa/tables/D1-r1-s{seed}.npz',
        'D1-r1-nocurl': 's2xa/tables/D1-r1-s{seed}.npz',
        'D1-r1-perm': 's2xa/tables/D1-r1-s{seed}.npz',
        'D1-r2': 's2xa/tables/D1-r2-s{seed}.npz',
        'D1-r2-perm': 's2xa/tables/D1-r2-s{seed}.npz',
        'D2-r1': 's2xa/tables/D2-r1-s{seed}.npz',
        'D2-r1-perm': 's2xa/tables/D2-r1-s{seed}.npz'}),
    's2xa26': (CORE, 's2xa26', 'paper_native_weinrebs2xa26', '1', {
        'L-e': None,
        'D1-26': 's2xa26/tables/D1d-r1-s{seed}.npz'}),
    's1xa': (CORE, 's1xa', 'paper_native_weinrebs1xa', '1', {
        'L-e': None,
        'D1-r1': 's1xa/tables/D1-r1-s{seed}.npz'}),
    'L3': (FATE, 'W/lam/L3', 'paper_native_weinrebs2xex', '3', {      # round-1 tables: the main chain's (W/tables)
        'D1-r1': 'W/tables/D1-r1-s{seed}.npz',
        'D1-r1-det': 'W/tables/D1-r1-s{seed}.npz',
        'D1-r1-sink': 'W/tables/D1-r1-s{seed}.npz',
        'D1-r1-nocurl': 'W/tables/D1-r1-s{seed}.npz',
        'D1-r1-perm': 'W/tables/D1-r1-s{seed}.npz',
        'D2-r1': 'W/tables/D2-r1-s{seed}.npz',
        'D1-r2': 'W/lam/L3/tables/D1-r2-s{seed}.npz',
        'D1-r2-perm': 'W/lam/L3/tables/D1-r2-s{seed}.npz'}),
    'C': (FATE, 'C', 'paper_native_celltags2xe', '1', {
        'D1-C': 'C/tables/D1C-r1-s{seed}.npz'}),
    'C-r2': (FATE, 'C/r2', 'paper_native_celltags2xe', '1', {
        'D1-C': 'C/r2/tables/D1C-r1-s{seed}.npz'}),
    'W26': (FATE, 'W26', 'paper_native_weinrebs2xex26', '3', {
        'D1-26': 'W26/tables/D1d-r1-s{seed}.npz'}),
    'W1': (FATE, 'W1', 'paper_native_weinrebs1xex', '3', {
        'D1-r1': 'W1/tables/D1-r1-s{seed}.npz'}),
    'PT': (FATE, 'W/pt/PT', 'paper_native_weinrebs2xex', '3', {
        'PT-r1': 'W/pt/PT/tables/D1-r1-s{seed}.npz',
        'PT-r2': 'W/pt/PT/tables/D1-r2-s{seed}.npz'}),
}
EARLIER_SETS = ('e1', 's2xa', 's2xa26', 's1xa')          # preparation group fate_commands
FATE_RUN_SETS = ('L3', 'C', 'C-r2', 'W26', 'W1', 'PT')   # preparation group fate_run_commands


def runs(sets):
    """(set, arm, seed) of every reference run of the given sets."""
    return [(s, arm, seed) for s in sets for arm in SETS[s][4] for seed in SEEDS]


def run_dir(set_: str, arm: str, seed: int) -> Path:
    """The reference run's directory; its command.txt is the file the readers name."""
    workspace, directory = SETS[set_][:2]
    return paths.work(*workspace) / directory / 'runs' / arm / f'seed{seed}'


def pt_start() -> Path:
    return paths.work(*PT_START).resolve()


def argv(set_: str, arm: str, seed: int) -> list[str]:
    """The reference run's arguments after '-m <MODULE>'."""
    workspace, _, dataset, lam, tables = SETS[set_]
    experiment, objective, own = ARMS[arm]
    table = tables[arm]
    if ('{targets}' in own) != (table is not None):
        raise ValueError(f'{set_} {arm}: a table for an arm without the per-source term, or none for an arm with it')
    values = {'experiment': experiment, 'dataset': dataset, 'seed': seed, 'output_dir': run_dir(set_, arm, seed),
              'objective': objective, 'lam': lam, 'init': pt_start() if '{init}' in own else None,
              'targets': None if table is None else paths.work(*workspace) / table.format(seed=seed)}
    return [a.format(**values) for a in RUN_ARGS + own]


def command_text(set_: str, arm: str, seed: int) -> str:
    """command.txt of the reference run: the command line as the run wrote it, with a final newline."""
    return shlex.join(['python', '-m', MODULE, *argv(set_, arm, seed)]) + '\n'


def e1_run_dir(seed: int) -> Path:
    """The energy reference run's directory (its command.txt is what experiments.fate.per_source_objective.e1_command
    names)."""
    return run_dir('e1', 'e1', seed)


def e1_argv(seed: int) -> list[str]:
    return argv('e1', 'e1', seed)


def e1_command_text(seed: int) -> str:
    return command_text('e1', 'e1', seed)
