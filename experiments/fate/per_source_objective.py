"""Training with a source-level objective term, chained WOT targets, the cell-type classifier and the summaries that the
fate pipeline and the self-coupling core reuse.

The generator is trained on LARRY in the Noise2Noise space with the energy objective, optionally plus a term that
scores each source's samples against a target conditional distribution of that source. The stochastic-landscape
architecture uses either the energy objective alone or a minibatch-OT target. The default architecture uses
precomputed chained targets at lambda = 0.3 or the selected lambda.

Each arm's command is the executed command of the energy-objective reference run of the seed with the output directory,
the experiment and the term's flags changed (``arm_argv``).  ``train`` runs it in this process through the core's
``cellworldmodel.script.run_intermediate_eval``; ``export`` writes the samples of each source (K = 64 per test and
validation source at days 4 and 6), the population samples (K = 8 per test-split day-2 cell), the criterion samples and
the zero-noise predictions.

Helpers reused by other modules: the fate and population sources (``fate_sources``, ``pop_sources``), the KNN(20)
cell-type classifier in any space (``Classifier``), counts, label files and per-seed calibrated rows (``counts6``,
``labels_npz``, ``row_arrays``, ``seed_rows``), the WOT chain on cells (``wot_step``, ``wot_chain``, ``fates``), the
seed-mean summary of the calibrated information gain (``summarize``), dispersion measures of the class compositions of
the sources (``composition_measures``, ``agreement``, ``within_share``) and the energy distance of each source's
samples to its target conditional.

Outputs go under $CWM_PSRC2_ROOT (default: this module's work directory): out/, runs/, exports/, labels/.  Every other
input is read only.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import platform
import runpy
import shlex
import subprocess
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

WORK = paths.repo()                                 # this repository (recorded with the outputs)
ROOT = Path(os.environ.get('CWM_PSRC2_ROOT', str(paths.work('fate', 'per_source_objective'))))
OUT, RUNS, EXPORTS, LABELS = (ROOT / d for d in ('out', 'runs', 'exports', 'labels'))
R1 = paths.work('earlier_runs', 'source_term_first_round')   # first round of the term (read only): P1, P0, OT-mb
R1_OUT, R1_RUNS, R1_EXPORTS, R1_LABELS = (R1 / d for d in ('out', 'runs', 'exports', 'labels'))
EN2N = paths.work('earlier_runs', 'noise2noise_energy')     # energy-objective reference runs (read only)
EN2N_OUT, EN2N_LABELS, EN2N_RUNS, EN2N_EXPORTS = (EN2N / d for d in ('out', 'labels', 'runs', 'exports'))
PREV = paths.work('earlier_runs', 'noise2noise_sinkhorn')   # Noise2Noise space and Sinkhorn reference runs (read only)
PREV_OUT, PREV_LABELS = PREV / 'out', PREV / 'labels'
DIAG_ROOT = paths.work('fate', 'ot_fate_baseline')
DIAG_OUT = DIAG_ROOT / 'out'
REP_W = paths.work('earlier_runs', 'matched_preprocessing_v1') / 'representations/weinreb'
N2N_NAME = 'weinrebn2n'
REP_ROOT = {'scvi': paths.work('earlier_runs', 'matched_preprocessing_v1') / 'representations', 'n2n': PREV / 'reps'}
REP_DIR = {'scvi': REP_W, 'n2n': PREV / 'reps' / N2N_NAME}
DATASET = {'scvi': 'paper_weinreb_scvi128', 'n2n': f'paper_native_{N2N_NAME}'}
CF_EVALSET = paths.work('fate', 'clone_fate_metrics') / 'evalset.npz'        # first-round key: 939 test sources
EF_VAL = paths.work('fate', 'clone_fate_calibration') / 'evalset-val.npz'   # 342 validation sources (calibration)
META_SHA = 'f1346bd1e4c5dd33acdb0bc68c8e5f3bbbc1eff9c731f89390e12c8b16b682d4'
SCVI_SHA = '150c52146ed987ac7bf83ff849e2126c763df2d90e42b5c2a5be7f7ebc4d618c'
N2N_SHA = '5385ee48cb22933196de5149fba796b905f86f92fb03c2a9350451588b02bdb9'   # build.json of the Noise2Noise reps
SEEDS = (0, 1, 2)
SOURCE_TIME, ENDPOINTS = 2.0, (4.0, 6.0)
K, K_POP, SOURCE_CHUNK = 64, 8, 8
E1_EXPERIMENT = 'g2a_m10_wdit_time2vecu_lowfreqcurl_uncertainty_adamw'
STOCHLAND_EXPERIMENT = 'g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw'   # stochastic landscape
OT_FLAGS = ('--psrc-ot-epsilon', '0.05', '--psrc-ot-reg-m', '1', '50', '--psrc-ot-coordinates', 'raw')   # first round
ARMS = ('L-e', 'D-W', 'L-M')
STOCHLAND_ARMS = ('L-e', 'L-M')
D_W_LAMBDA = 0.3                                    # first round's selected lambda: D-W - P1 is a target-only contrast
TARGETS = OUT / 'targets.npz'
CRIT_SEED, CRIT_N = 20261001, 1024                  # criterion sources: validation-split day-2 cells (first round)
WOT_DRAW_SEEDS = (20260924, 20260925)               # the clone fate diagnostics' SEED, SEED + 1 (day-4 / day-6 draws)
WOT_DRAWS = 12000


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value, exist_ok=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not exist_ok and path.exists():
        raise SystemExit(f'{path} exists')
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def log(msg):
    print(f'[source objective {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def git_head(path):
    try:
        return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def env():
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'slurm_job_name': os.environ.get('SLURM_JOB_NAME'),
           'threads': os.environ.get('OMP_NUM_THREADS'), 'runtime': str(WORK), 'runtime_head': git_head(WORK),
           'core_head': git_head(WORK / 'src' / 'cellworldmodel'), 'script_sha256': sha(Path(__file__).resolve())}
    for mod in ('scipy', 'sklearn', 'ot', 'torch', 'pandas'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # noqa: BLE001
            out[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            out['gpu'] = torch.cuda.get_device_name(0)
    except Exception:                                        # noqa: BLE001
        pass
    return out


def evaluator():
    """The unified forecasting evaluator (load_our_model, selected_checkpoint, predict, target_pool, subsample)."""
    return importlib.import_module('experiments.forecasting.unified_evaluator')


def metadata():
    import pandas as pd
    path = REP_W / 'metadata.tsv'
    return pd.read_csv(path, sep='\t')


_REP = {}


def rep_array(space):
    """Raw model representation of every cell in a space (the adapter's 'scvi128' key of the space's directory)."""
    if space in _REP:
        return _REP[space]
    path = REP_DIR[space] / 'representations.npz'
    expected = SCVI_SHA if space == 'scvi' else N2N_SHA
    if sha(path) != expected:
        raise SystemExit(f'{path} changed')
    if space == 'n2n' and read_json(REP_DIR['n2n'] / 'build.json')['representations_sha256'] != N2N_SHA:
        raise SystemExit('build.json of the Noise2Noise representations changed')
    with np.load(path) as z:
        _REP[space] = z['scvi128'].astype(np.float32)
    return _REP[space]


def standardization(z, split):
    """The statistics of the unified evaluator and the clone fate metrics: train rows, std floored at 1e-6, float32."""
    train = np.where(split == 'train')[0]
    mu = z[train].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mu, sd


def lam_tag(lam):
    return f'l{float(lam):g}'


def run_name(arm, lam):
    """The arm without the term has no lambda; every arm with the term is named by arm and lambda (D-W-l0.3)."""
    return arm if arm == 'L-e' else f'{arm}-{lam_tag(lam)}'


def register_n2n_dataset():
    """Register the Noise2Noise space's dataset as a copy of the scVI dataset's configuration (at run time; the core
    package is unchanged)."""
    from cellworldmodel.benchmark import configs
    name = DATASET['n2n']
    configs.DATASET_CONFIGS[name] = dict(configs.DATASET_CONFIGS['paper_weinreb_scvi128'])
    configs.DEFAULT_PCS[name] = 50
    return dict(configs.DATASET_CONFIGS[name])


def module_args(cmd_text):
    cmd = shlex.split(cmd_text)
    i = cmd.index('-m')
    if cmd[i + 1] != 'cellworldmodel.script.run_intermediate_eval':
        raise SystemExit(f'unexpected command {cmd[:i + 2]}')
    return cmd[i + 2:]


def e1_command(seed):
    return EN2N_RUNS / 'e1' / f'seed{seed}' / 'command.txt'


def e1_args(seed):
    return module_args(e1_command(seed).read_text())


def setv(args, flag, value, expect=None):
    i = args.index(flag)
    if expect is not None and args[i + 1] != expect:
        raise SystemExit(f'the reference command has {flag} {args[i + 1]}, expected {expect}')
    args[i + 1] = str(value)


def arm_argv(arm, lam, seed, out_dir, smoke=False):
    """The executed command of the seed's energy-objective reference run with --output-dir changed; the
    stochastic-landscape arms change --experiment to the stochastic-landscape experiment; the arms with the term append
    its flags."""
    if arm not in ARMS:
        raise SystemExit(f'unknown arm {arm}')
    args = e1_args(seed)
    for flag, value in (('--dataset', DATASET['n2n']), ('--seed', str(seed)), ('--transport-objective', 'energy'),
                        ('--validation-metric', 'val_energy_standardized_mean'), ('--experiment', E1_EXPERIMENT)):
        if args[args.index(flag) + 1] != value:
            raise SystemExit(f'reference command: {flag} is not {value}')
    if any(a.startswith('--lambda-psrc') or a.startswith('--psrc') for a in args):
        raise SystemExit("the reference command already has the term's flags")
    setv(args, '--output-dir', out_dir)
    if arm in STOCHLAND_ARMS:
        setv(args, '--experiment', STOCHLAND_EXPERIMENT, E1_EXPERIMENT)
    if arm == 'D-W':
        args += ['--lambda-psrc', f'{float(lam):g}', '--psrc-targets', str(TARGETS)]
    if arm == 'L-M':
        args += ['--lambda-psrc', f'{float(lam):g}', *OT_FLAGS]
    if smoke:
        setv(args, '--epochs', 2)
        setv(args, '--val-every', 1)
        args.append('--skip-intermediate-eval')
    return args


def without(args, flag, n=1):
    i = args.index(flag)
    return args[:i] + args[i + 1 + n:]


def arm_environment():
    os.environ['CWM_PAPER_BENCH_STANDARDIZE_METRICS'] = '1'
    os.environ['CWM_PAPER_BENCH_REPRESENTATION_ROOT'] = str(REP_ROOT['n2n'])
    os.environ['WANDB_MODE'] = 'disabled'
    cfg = register_n2n_dataset()
    return {'CWM_PAPER_BENCH_STANDARDIZE_METRICS': '1', 'CWM_PAPER_BENCH_REPRESENTATION_ROOT': str(REP_ROOT['n2n']),
            'registered_dataset_config': cfg}


def run_training(argv, out_dir, record):
    info = arm_environment()
    Path(out_dir).mkdir(parents=True, exist_ok=False)
    import cellworldmodel
    write_json(Path(out_dir) / 'launch.json', {'utc': now(), **record, 'argv': argv, **info,
                                               'cellworldmodel_file': cellworldmodel.__file__, 'environment': env()})
    (Path(out_dir) / 'command.txt').write_text(shlex.join(['python', '-m', 'cellworldmodel.script.run_intermediate_eval',
                                                            *argv]) + '\n')
    log(f'train {record}: {shlex.join(argv)}')
    started = time.time()
    saved = sys.argv
    sys.argv = ['cellworldmodel.script.run_intermediate_eval', *argv]
    try:
        runpy.run_module('cellworldmodel.script.run_intermediate_eval', run_name='__main__')
    finally:
        sys.argv = saved
    log(f'train done in {time.time() - started:.0f}s')
    return time.time() - started


def train(arm, lam, seed, out_dir, smoke=False, epochs=None):
    argv = arm_argv(arm, lam, seed, out_dir, smoke)
    if epochs is not None:                      # the short multimodality check only
        setv(argv, '--epochs', epochs)
    return run_training(argv, out_dir, {'arm': arm, 'lambda': lam, 'seed': seed, 'smoke': smoke, 'epochs': epochs,
                                        'e1_command': str(e1_command(seed)), 'e1_command_sha256': sha(e1_command(seed)),
                                        'targets_sha256': read_json(TARGETS.with_suffix('.json'))['sha256']
                                        if arm == 'D-W' else None})


def fate_sources():
    with np.load(CF_EVALSET) as ev:
        test_rows = ev['source_rows'].astype(np.int64)
    with np.load(EF_VAL) as ev:
        val_rows = ev['source_rows'].astype(np.int64)
    return test_rows, val_rows


def pop_sources(meta):
    """As the unified evaluator: every test-split day-2 cell."""
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    return np.where(np.isclose(t, SOURCE_TIME) & (split == 'test'))[0]


def crit_rows(meta):
    """Criterion sources: CRIT_N validation-split day-2 cells drawn by default_rng(CRIT_SEED) (no lineage)."""
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    pool = np.where(np.isclose(t, SOURCE_TIME) & (split == 'val'))[0]
    return np.sort(np.random.default_rng(CRIT_SEED).choice(pool, CRIT_N, replace=False))


def noise_parameters(model):
    """alpha(Delta) of the time gating and the additive noise scale sigma of the Waddington-DiT residual."""
    import torch
    out = {'class': type(model).__name__, 'stochastic_landscape': bool(getattr(model, 'stochastic_landscape', False)),
           'curl_update': getattr(model, 'curl_update', None)}
    with torch.no_grad():
        dev = next(model.parameters()).device
        out['alpha'] = {f'{d:g}': float(model.alpha_gate(torch.tensor([float(d)], device=dev)).item()) for d in (2.0, 4.0)}
        out['sigma'] = model.sigma.detach().cpu().numpy().astype(np.float64).tolist()
    return out


def crit_export(run_dir, out_dir, seed, device, smoke=False):
    """Criterion samples (K = 64 at days 4 and 6 for the criterion sources), zero-noise predictions mu of the criterion
    and test sources, and the noise parameters; prediction seed = training seed."""
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = evaluator()
    z = rep_array('n2n')
    meta = metadata()
    ckpt = ET.selected_checkpoint(Path(run_dir))
    model, results = ET.load_our_model(Path(run_dir), z.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=SOURCE_CHUNK).eval()
    zero = ScaledNoiseGenerator(model, 0.0, source_chunk=SOURCE_CHUNK).eval()
    rows = crit_rows(meta)
    test_rows, _ = fate_sources()
    k = K
    if smoke:
        rows, test_rows, k = rows[:16], test_rows[:8], 4
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    crit = {f'crit_t{int(T)}': ET.predict(wrapped, z[rows], T - SOURCE_TIME, k, device, int(seed)) for T in ENDPOINTS}
    np.savez(out_dir / 'crit64.npz', crit_rows=rows, **crit)
    mu = {}
    for kind, r in (('crit', rows), ('test', test_rows)):
        for T in ENDPOINTS:
            mu[f'{kind}_t{int(T)}'] = ET.predict(zero, z[r], T - SOURCE_TIME, 1, device, int(seed))
    np.savez(out_dir / 'mu.npz', crit_rows=rows, test_rows=test_rows, **mu)
    for name, arrays in (('crit64', crit), ('mu', mu)):
        for key, value in arrays.items():
            if value.ndim != 2 or value.shape[1] != z.shape[1] or not np.isfinite(value).all():
                raise SystemExit(f'{name}/{key}: bad prediction {value.shape}')
    rec = {'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'best_validation': results.get('best_validation'),
           'k_crit': k, 'n_crit': int(len(rows)), 'noise': noise_parameters(model),
           'crit_sha256': {'crit64': sha(out_dir / 'crit64.npz'), 'mu': sha(out_dir / 'mu.npz')},
           'crit_seconds': time.time() - started}
    return rec


def export(arm, lam, seed, run_dir, out_dir, device, smoke=False):
    """Samples of each source (K = 64, test 939 + validation 342, both endpoints, ScaledNoiseGenerator(1, chunk 8));
    population samples (K = 8, every test day-2 cell, unwrapped model); the criterion and noise exports; prediction seed
    = training seed."""
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = evaluator()
    z = rep_array('n2n')
    meta = metadata()
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    ckpt = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, z.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=SOURCE_CHUNK).eval()
    test_rows, val_rows = fate_sources()
    pop_rows = pop_sources(meta)
    k, k_pop = K, K_POP
    if smoke:
        test_rows, val_rows, pop_rows, k, k_pop = test_rows[:16], val_rows[:8], pop_rows[:16], 4, 2
    out_dir.mkdir(parents=True, exist_ok=False)
    timing = {}
    started = time.time()
    fate = {}
    for kind, rows in (('test', test_rows), ('val', val_rows)):
        for T in ENDPOINTS:
            fate[f'{kind}_t{int(T)}'] = ET.predict(wrapped, z[rows], T - SOURCE_TIME, k, device, int(seed))
    np.savez(out_dir / 'fate64.npz', test_rows=test_rows, val_rows=val_rows, **fate)
    timing['fate64'] = time.time() - started
    started = time.time()
    pop = {str(T): ET.predict(model, z[pop_rows], T - SOURCE_TIME, k_pop, device, int(seed)) for T in ENDPOINTS}
    np.savez(out_dir / 'pop8.npz', source_rows=pop_rows, **pop)
    timing['pop8'] = time.time() - started
    for name, arrays in (('fate64', fate), ('pop8', pop)):
        for key, value in arrays.items():
            if value.ndim != 2 or value.shape[1] != z.shape[1] or not np.isfinite(value).all():
                raise SystemExit(f'{name}/{key}: bad prediction {value.shape}')
    crit = crit_export(run_dir, out_dir, seed, device, smoke)
    timing['crit'] = crit.pop('crit_seconds')
    write_json(out_dir / 'summary.json', {
        'utc': now(), 'arm': arm, 'lambda': lam, 'space': 'n2n', 'seed': seed, 'smoke': smoke, 'run_dir': str(run_dir),
        'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'best_validation': results.get('best_validation'),
        'dim': int(z.shape[1]), 'k': {'fate64': k, 'pop8': k_pop, 'crit64': crit['k_crit']}, 'prediction_seed': int(seed),
        'n_sources': {'test': int(len(test_rows)), 'val': int(len(val_rows)), 'pop': int(len(pop_rows)),
                      'crit': crit['n_crit']},
        'layout': 'raw model coordinates; (n_sources * K, dim), source-major (row i*K + j)',
        'wrapper': {'fate64': f'ScaledNoiseGenerator(1.0, source_chunk={SOURCE_CHUNK})', 'pop8': 'none (as eval_table1_unified)',
                    'crit64': f'ScaledNoiseGenerator(1.0, source_chunk={SOURCE_CHUNK})',
                    'mu': f'ScaledNoiseGenerator(0.0, source_chunk={SOURCE_CHUNK}), K = 1'},
        'noise': crit['noise'],
        'sha256': {**{name: sha(out_dir / f'{name}.npz') for name in ('fate64', 'pop8')}, **crit['crit_sha256']},
        'seconds': timing, 'environment': env()})
    log(f'export {arm} {lam} seed {seed} done {timing}')


SMOKE_SIZES = (('--validation-source-subsample', '64', '512'), ('--validation-max-target', '128', '1024'),
               ('--validation-max-preds', '128', '1024'))
SMOKE_BATCH = 64     # the stochastic landscape at batch 512 needs ~70 GB; the smoke checks the path, not the scale


def smoke(arm):
    import torch
    base = ROOT / 'scratch' / f'smoke-{arm}-{time.strftime("%H%M%S")}'
    lam = None if arm == 'L-e' else 1.0
    argv = arm_argv(arm, lam, 0, str(base / 'run'), smoke=True)
    for flag, value, expect in SMOKE_SIZES:
        setv(argv, flag, value, expect)
    argv += ['--batch-size', str(SMOKE_BATCH)]
    seconds = run_training(argv, base / 'run', {'smoke': arm, 'lambda': lam})
    export(arm, lam, 0, base / 'run', base / 'export', torch.device('cpu'), smoke=True)
    res = read_json(base / 'run' / 'results.json')
    ref = read_json(EN2N_RUNS / 'e1' / 'seed0' / 'results.json')
    keys = sorted(set(res['cfg']) | set(ref['cfg']))
    cfg_diff = {k: [ref['cfg'].get(k, '<absent>'), res['cfg'].get(k, '<absent>')] for k in keys
                if ref['cfg'].get(k, '<absent>') != res['cfg'].get(k, '<absent>')}
    expected = {'epochs', 'batch_size', 'val_every'}            # the smoke's own sizes
    if arm in STOCHLAND_ARMS:
        expected.add('wdit_stochastic_landscape')
    if arm == 'D-W':
        expected |= {'lambda_psrc', 'psrc_targets', 'psrc_permute'}
    if arm == 'L-M':
        expected |= {'lambda_psrc', 'psrc_ot_epsilon', 'psrc_ot_reg_m', 'psrc_ot_coordinates', 'psrc_ot_max_iters',
                     'psrc_ot_tolerance', 'psrc_permute'}
    unexpected = sorted(set(cfg_diff) - expected - {k for k in cfg_diff if k.startswith('validation')})
    steps = [h for h in res['train_history'] if isinstance(h, dict) and 'event' not in h]
    write_json(base / 'smoke.json', {'utc': now(), 'arm': arm, 'train_seconds': seconds, 'cfg': res['cfg'],
                                     'cfg_diff_vs_e1_seed0 [e1, this]': cfg_diff, 'unexpected_cfg_keys': unexpected,
                                     'n_params': res['n_params'], 'dataset': res['dataset'],
                                     'representation_dir': res.get('representation_dir'), 'first_steps': steps,
                                     'environment': env()})
    log(f'smoke {arm}: {base}; cfg differences vs the reference run: {sorted(cfg_diff)}; unexpected {unexpected}')
    if unexpected:
        raise SystemExit(f'smoke {arm}: unexpected cfg keys {unexpected}')


def selection():
    s = read_json(OUT / 'selection-binding.json')
    if sha(OUT / 'selection.json') != s['selection_sha256']:
        raise SystemExit('selection.json differs from the digest recorded with it')
    return read_json(OUT / 'selection.json')


_D = {}


def D():
    """The OT fate baseline module (its scorer: weinreb_context / weinreb_val / weinreb_calibrated / ot_arrays)."""
    if 'm' not in _D:
        _D['m'] = importlib.import_module('experiments.fate.ot_fate_baseline')
    return _D['m']


def M():
    return D().mods()


def limit_threads(n):
    from threadpoolctl import threadpool_limits
    try:
        import torch
        torch.set_num_threads(max(1, n))
    except Exception:                                        # noqa: BLE001
        pass
    return threadpool_limits(limits=n)


class Classifier:
    """The clone fate metrics' classifier (atlas 'main') in any space: KNeighborsClassifier(20) on the atlas_main
    cells' fine annotations, in the given space z-scored with the train-split statistics."""

    def __init__(self, space, threads):
        from sklearn.neighbors import KNeighborsClassifier
        cf = M()['cf']
        meta = metadata()
        split = meta['split'].astype(str).to_numpy()
        names = meta['cell_type'].astype(str).to_numpy()
        z = rep_array(space)
        self.mu, self.sd = standardization(z, split)
        if space == 'scvi':
            mu, sd = cf.standardization(z, split)
            if not (np.array_equal(mu, self.mu) and np.array_equal(sd, self.sd)):
                raise SystemExit('scVI standardization differs from the clone fate metrics')
        with np.load(CF_EVALSET) as ev:
            rows = ev['atlas_main']
        zs = ((z - self.mu) / self.sd).astype(np.float32)
        self.model = KNeighborsClassifier(n_neighbors=cf.N_CLASSIFIER, n_jobs=threads).fit(zs[rows], names[rows])
        self.index = {name: i for i, name in enumerate(cf.CELLTYPES)}
        self.space = space

    def labels(self, raw):
        standardized = ((raw - self.mu) / self.sd).astype(np.float32)
        out = np.empty(len(standardized), dtype=np.int8)
        for i in range(0, len(standardized), 200_000):
            predicted = self.model.predict(standardized[i:i + 200_000])
            out[i:i + 200_000] = [self.index[name] for name in predicted]
        return out


def within_share(raw, k, mu, sd):
    cloud = ((raw - mu) / sd).astype(np.float64)
    total = float(cloud.var(axis=0).sum())
    within = float(cloud.reshape(-1, k, cloud.shape[1]).var(axis=1).mean(axis=0).sum())
    return {'total_variance': total, 'within_source_variance': within, 'within_fraction': within / total if total else 0.0}


def lam_star():
    return float(selection()['lambda_star']) if (OUT / 'selection-binding.json').exists() else None


def p_runs():
    """Run keys of the population and default-architecture arms, plus the rows at the selected lambda."""
    out = [('L-e', f'L-e-s{s}') for s in SEEDS] + [('D-W', f'{run_name("D-W", D_W_LAMBDA)}-s{s}') for s in SEEDS]
    lam = lam_star()
    if lam is not None:
        out += [('L-M', f'{run_name("L-M", lam)}-s{s}') for s in SEEDS]
        if lam != D_W_LAMBDA:
            out += [('D-W*', f'{run_name("D-W", lam)}-s{s}') for s in SEEDS]
    return out


def counts6(labels, k):
    return M()['ef'].counts_of(labels, k)


def labels_npz(path):
    rec = read_json(Path(path).with_suffix('.json'))
    if sha(path) != rec['labels_sha256']:
        raise SystemExit(f'{path}: labels changed')
    with np.load(path) as z:
        return {key: z[key] for key in z.files}


def row_keys(name):
    """Seed -> label file of a sampled row (new rows: only once their run key is listed by p_runs)."""
    if name == 'e1':
        return {s: EN2N_LABELS / f'e1-s{s}.npz' for s in SEEDS}
    if name == 'b':
        return {s: PREV_LABELS / f'b-s{s}.npz' for s in SEEDS}
    if name in ('P1', 'P0'):                       # first round at its lambda* = 0.3
        return {s: R1_LABELS / f'{name}-l0.3-s{s}.npz' for s in SEEDS}
    keys = [key for row, key in p_runs() if row == name]
    if not keys and name not in ROWS_NEW:
        raise SystemExit(f'unknown row {name}')
    return {int(key.rsplit('-s', 1)[1]): LABELS / f'{key}.npz' for key in keys}


def row_arrays(name, seed):
    """Class fractions of a sampled row on the 939 test and 342 validation sources (keys test_t4 ... val_t6)."""
    lab = labels_npz(row_keys(name)[seed])
    return {k: counts6(lab[k], K) / K for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


def seed_rows(name, T):
    Dm = D()
    return [(seed, Dm.weinreb_calibrated(row_arrays(name, seed), name, T, 'first'))
            for seed, path in row_keys(name).items() if path.exists()]


def onehot6(labels):
    n = len(M()['cf'].CLASSES)
    out = np.zeros((len(labels), n))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def wot_step(X, src, dst, g, params):
    """One WOT step of the clone fate diagnostics' wot: source masses exp(2 g) normalized, uniform target masses, the
    diagnostics' solver (cost = ot.dist / median, POT sinkhorn_unbalanced)."""
    import ot
    a = np.exp(2.0 * g[src])
    a /= a.sum()
    b = np.full(len(dst), 1.0 / len(dst))
    plan_, info = M()['diag'].sinkhorn(a, b, ot.dist(X[src], X[dst]), params)
    if not (plan_.sum(1) > 0).all():
        raise SystemExit('a coupling row lost all mass (kernel underflow)')
    return plan_, info


def wot_chain(X, src, d4, d6, g, params, pi46=None):
    """The clone fate diagnostics' wot at the cell level: cond_24 = rownorm(pi_24) over the day-4 draws, cond_26 =
    rownorm(pi_24) pi_46 normalized per source over the day-6 draws (pi_46's row masses carry the day-4 growth)."""
    pi24, info24 = wot_step(X, src, d4, g, params)
    info46 = None
    if pi46 is None:
        pi46, info46 = wot_step(X, d4, d6, g, params)
    t24 = pi24 / pi24.sum(1, keepdims=True)
    desc = t24 @ pi46
    return {'cond_24': t24, 'cond_26': desc / desc.sum(1, keepdims=True), 'pi46': pi46,
            'info': {'step_24': info24, 'step_46': info46}}


def fates(chain, coarse, d4, d6):
    f4 = chain['cond_24'] @ onehot6(coarse[d4])
    f6 = chain['cond_26'] @ onehot6(coarse[d6])
    return f4, f6 / f6.sum(1, keepdims=True)


def conditional_summary(cond, coarse_targets):
    comp = cond @ onehot6(coarse_targets)
    with np.errstate(divide='ignore', invalid='ignore'):
        ent = -np.where(cond > 0, cond * np.log(cond), 0.0).sum(1)
    q = lambda v: [float(np.quantile(v, x)) for x in (0.05, 0.5, 0.95)]      # noqa: E731
    return {'effective_targets_p5_p50_p95': q(np.exp(ent)), 'max_weight_p5_p50_p95': q(cond.max(1)),
            'class_composition_entropy_mean': float(entropy(comp).mean()),
            'pooled_class_composition': comp.mean(0).tolist()}


def energy_distance_per_source(samples, targets, cond, self_term, sd, chunk=32):
    """D(i) = 2 E|X - Y| - E|X - X'| - E|Y - Y'| per source (unbiased within-sample term), Noise2Noise z-scores."""
    import torch
    from cellworldmodel.training.source_ot import source_energy_score
    k = samples.shape[0] // cond.shape[0]
    x = torch.from_numpy(samples.reshape(cond.shape[0], k, -1))
    y = torch.from_numpy(targets)
    std = torch.from_numpy(sd.reshape(-1).astype(np.float64))
    w = torch.from_numpy(cond)
    es = torch.cat([source_energy_score(x[i:i + chunk], y, w[i:i + chunk], std) for i in range(0, len(w), chunk)])
    return 2.0 * es.numpy() - 2.0 * self_term


ROWS_NEW = ('L-e', 'D-W', 'D-W*', 'L-M')


def summarize(per, c):
    cf, calib = M()['cf'], M()['calib']
    s_raw = np.mean([r['s_raw'] for _, r in per], 0)
    s_cal = np.mean([r['s_cal'] for _, r in per], 0)
    phats = [r['phat'] for _, r in per]
    rng = np.random.default_rng(20260927)
    perms = [rng.permutation(len(c['q'])) for _ in range(1000)]
    perm = calib.permutation_value(c['q'], phats, c['g'], c['per'], perms)
    source_boot = c['weights'][:, c['pos']]
    mean_phat = np.mean(phats, 0)
    class_r = {}
    for k in range(c['q'].shape[1]):
        x = mean_phat[:, k]
        if np.std(x) == 0 or np.std(c['q'][:, k]) == 0:
            class_r[M()['cf'].CLASSES[k]] = None
            continue
        bt = cf.weighted_pearson(x, c['q'][:, k], source_boot)
        class_r[cf.CLASSES[k]] = {'estimate': float(cf.weighted_pearson(x, c['q'][:, k], np.ones(len(x)))[0]),
                                  'ci95': [float(np.nanquantile(bt, 0.025)), float(np.nanquantile(bt, 0.975))]}
    return {'seeds': [s for s, _ in per],
            'uncal': cf.paired_clone_test(c['g'] - s_raw, c['weights']),
            'cal': cf.paired_clone_test(c['g'] - s_cal, c['weights']),
            'per_seed': [{'seed': s, 'uncal': r['uncal'], 'cal': r['cal'], 'tb': r['tb'],
                          'val_log_score': r['val_log_score']} for s, r in per],
            'assignment_value': perm['assignment_value'], 'p_informative': perm['p_informative'],
            'p_anti_informative': perm['p_anti_informative'], 'class_r': class_r,
            'pooled_pred_clone_mean': D().clone_mean(mean_phat, c['pos'], c['n']),
            'pooled_cal_clone_mean': D().clone_mean(np.mean([r['pcal'] for _, r in per], 0), c['pos'], c['n'])}, \
        {'uncal': s_raw, 'cal': s_cal}


def entropy(p):
    p = np.asarray(p, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(1)


def composition_measures(arr, cal=None):
    """Dispersion measures of the class compositions of the sources (n, 6) from K = 64 samples or a distribution row."""
    ordered = np.sort(arr, 1)
    out = {'single_class_fraction': float((arr.max(1) >= 1.0 - 1e-12).mean()),
           'span2_fraction': float(((arr > 1e-12).sum(1) >= 2).mean()),
           'second_class_ge4_fraction': float((ordered[:, -2] >= 4.0 / K - 1e-12).mean()),
           'entropy_mean': float(entropy(arr).mean()), 'entropy_median': float(np.median(entropy(arr))),
           'classes_present_mean': float((arr > 1e-12).sum(1).mean())}
    if cal is not None:
        out['entropy_calibrated_mean'] = float(entropy(cal).mean())
    return out


def agreement(arr, comp):
    from scipy.stats import spearmanr
    ea, ec = entropy(arr), entropy(comp)
    return {'tv_mean': float(0.5 * np.abs(arr - comp).sum(1).mean()),
            'argmax_agreement': float((arr.argmax(1) == comp.argmax(1)).mean()),
            'spearman_entropy': float(spearmanr(ea, ec).correlation) if ea.std() > 0 and ec.std() > 0 else None}
