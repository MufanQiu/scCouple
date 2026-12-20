#!/usr/bin/env python3
"""Self-coupling core: per-source fate targets built from the model's own samples instead of a fixed transport plan.

The training objective of the model has a per-source term (the core package's ``--psrc-targets`` table with weight
``--lambda-psrc``): for every training source cell, the energy score of the model's K = 8 samples is computed against a
conditional distribution over observed later cells.  This module builds those tables, trains the arms and reads them.
The tables are built from a trained model's own K = 64 samples per training source, in raw model coordinates:

  D1  model-derived transport, i.e. a Schroedinger bridge whose reference process is the model.  The kernel of source i
      over the observed target cells is the Gaussian kernel density of its samples,
      K_ij = 1/K sum_k exp(-|yhat_ik - y_j|^2 / (eps m)), eps = 0.05, m = the median squared distance between the
      sample-0 predictions and the step's targets (WOT's cost normalization measured at the predicted positions).  The
      plan is WOT's unbalanced Sinkhorn on that kernel (POT sinkhorn_unbalanced, reg 0.05, reg_m (1, 50), source masses
      exp(2 g) with the KEGG growth rates, uniform targets), chained 2 -> 4 -> 6 over the same 12,000-cell draws as WOT.
      WOT itself is the special case yhat_ik = x_i.  Round 1 is built from the population-trained model of the same
      seed, round 2 from the round-1 model.
  D2  comparison design without a transport plan: each sample is projected onto the observed target cells by soft
      nearest neighbours (softmax over j of the same kernel) and the K projections are averaged; day 2 -> 6 projects the
      day-4 samples onto the day-4 draws and rolls on with the model's own day-6 samples from those cells.

Arms (``ARMS``): the population objective alone; D1 and D2 rounds, each with a permuted-target control;
the pretrained model fine-tuned with the round-1 objective; and one-component ablations of the round-1 student
(deterministic landscape, Sinkhorn objective, potential only, no day-4 cells).

Functions called by the other modules (they load this module, point it at their workspace and space, and call these):
  wot_stage             WOT tables of the training sources, the validation criterion conditionals and the WOT rows
  tables_stage          D1 (round 1 also D2) tables of one seed from its source model, teacher rows, identity check
  tables_direct_stage   the direct day 2 -> 6 D1 table of the view without day-4 cells
  job                   train one arm and seed, then export its samples in the same process
  classify              cell-type labels of every export's samples
  fit                   lineage-free fit criteria on the validation criterion sources
  cycle_stage           cell-cycle score of every cell
  smoke, smoke_table    two-update CPU run of an arm and a uniform table for it

The workspace is $CWM_WOTFREE_ROOT (default ``paths.work('self_coupling_core')``) with one subdirectory per space
($CWM_WOTFREE_SPACE); everything outside it is only read.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import runpy
import shlex
import sys
import time

import numpy as np

from experiments.common import paths

HERE = Path(__file__).resolve().parent
WORK = paths.repo()                                   # this repository (recorded with the outputs)
ROOT = Path(os.environ.get('CWM_WOTFREE_ROOT', str(paths.work('self_coupling_core'))))
SPACE = os.environ.get('CWM_WOTFREE_SPACE', 's2a')
SROOT = ROOT / SPACE                                  # one workspace per space
OUT, RUNS, EXPORTS, LABELS, TABLES = (SROOT / d for d in ('out', 'runs', 'exports', 'labels', 'tables'))
TEACHERS, CRITERIA = OUT / 'teachers', OUT / 'criteria'


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The per-source objective study (recipe, per-source machinery, scorer helpers, context rows) and the pretrained
# adaptation study (the development space's export and its rows) are read only.  Their workspaces are their module
# defaults; nothing here writes into them.
for _var in ('CWM_PSRC2_ROOT', 'CWM_PA_ROOT'):
    if _var in os.environ:
        raise SystemExit(f'{_var} must be unset: the earlier studies are read from their own workspaces')
from experiments.fate import per_source_objective as P2                            # noqa: E402
from experiments.fate import pretrained_dynamics_adaptation as PA                  # noqa: E402
PSRC2, PADAPT = P2.ROOT, PA.ROOT

SPACE_CFG = {
    's2a': {
        'role': 'development (engineering and debugging; not part of the conclusions)',
        'label': ('development space: the count-splitting Noise2Noise encoder of the first corpus adapted without labels '
                  'for 1,000 steps to the 88,390 LARRY atlas_main cells (seed 0); 128-d raw coordinates'),
        'rep_dir': PADAPT / 'reps' / 'weinrebs2a', 'rep_root': PADAPT / 'reps', 'dataset': 'paper_native_weinrebs2a',
        'pcs': 128, 'sha256': 'ac1a307c6c5ec006d81aa025a4076feeccc5076f6ec7ac109302df332fb8fb82',
        'wot_reference': paths.work('encoder/base_codec', 'out', 'e1', 'ot', 'W', 's2a__wot.npz'),
    },
}


def s2xa_cfg():
    """Configuration of the main LARRY space: the count-splitting encoder trained on the expanded corpus and adapted
    without labels to the non-test LARRY cells.  The reps stage writes its representation directory (rep_dir
    below); the representations' digest is read from its build.json once it exists."""
    rep_dir = ROOT / 's2xa' / 'reps' / 'weinrebs2xa'
    build = read_json_plain(rep_dir / 'build.json') if (rep_dir / 'build.json').exists() else {}
    return {'role': 'final (every three-seed comparison of the conclusions)',
            'label': ('the count-splitting encoder trained on the expanded corpus (the 2M-cell corpus plus the permitted '
                      'scLTdb datasets), adapted without labels to the non-test LARRY cells; ' + str(rep_dir)),
            'rep_dir': rep_dir, 'rep_root': rep_dir.parent, 'dataset': 'paper_native_weinrebs2xa', 'pcs': 128,
            'sha256': build.get('representations_sha256'), 'wot_reference': None}


CODEC_REF = paths.work('encoder/base_codec')        # reference codec workspace: its LARRY target pack is in benchmark order


def reps_stage(latent, encode, codec_root, note):
    """Write SROOT/reps/weinreb<space> from an encoder latent of every LARRY cell: the representations, a copy of the
    metadata, the training-cell standardization, a manifest and build.json.  Before writing it checks that the codec's
    target pack equals the reference codec workspace's (pack.json and fit digests byte-equal; that pack's cell order
    was verified against the benchmark order) and that the latent's sha256 matches its encode record."""
    import shutil
    rep_dir = SPACE_CFG[SPACE]['rep_dir']
    if (rep_dir / 'build.json').exists():
        raise SystemExit(f'{rep_dir} exists')
    gates = {}
    for name in ('pack.json', 'fit_digests.json'):
        a, b = Path(codec_root) / 'data' / 'targets' / name, CODEC_REF / 'data' / 'targets' / name
        gates[name] = {'codec': sha(a), 'stage1_codec': sha(b), 'equal': sha(a) == sha(b)}
    rec = read_json(encode)
    if sha(latent) != rec['latent']['W']['npz_sha256']:
        raise SystemExit(f'{latent} differs from its encode record')
    gates['latent_sha256_matches_encode_record'] = True
    if not all(v['equal'] for k, v in gates.items() if isinstance(v, dict)):
        raise SystemExit(f'target pack differs from the reference codec workspace: {gates}')
    meta_path = P2.REP_W / 'metadata.tsv'
    if sha(meta_path) != META_SHA:
        raise SystemExit('Weinreb metadata changed')
    meta = metadata()
    split = meta['split'].astype(str).to_numpy()
    with np.load(latent) as z:
        Z = z['z'].astype(np.float32)
    if Z.shape != (len(meta), 128) or not np.isfinite(Z).all():
        raise SystemExit(f'unexpected latent array {Z.shape}')
    mu, sd = standardization(Z, split)
    train = split == 'train'
    rep_dir.mkdir(parents=True, exist_ok=False)
    np.savez(rep_dir / 'representations.npz', scvi128=Z)
    shutil.copyfile(meta_path, rep_dir / 'metadata.tsv')
    np.savez(rep_dir / 'metric_standardization.npz', mean=mu[0], std=sd[0])
    scale = {f'{SPACE}_train_per_dim_std': {'min': float(Z[train].std(0).min()), 'median': float(np.median(Z[train].std(0))),
                                            'max': float(Z[train].std(0).max())},
             f'{SPACE}_train_total_variance': float(Z[train].var(0).sum())}
    encoder = {'vae_checkpoint': rec['checkpoint'], 'vae_sha256': rec['checkpoint_sha256'],
               'gene_vocab': str(PA.CATALOG / 'gene_vocab.parquet'), 'gene_vocab_sha256': PA.VOCAB_SHA, 'n_vocab_genes': PA.N_VOCAB}
    if sha(PA.CATALOG / 'gene_vocab.parquet') != PA.VOCAB_SHA:
        raise SystemExit('gene vocabulary changed')
    manifest = {'dataset': f'weinreb{SPACE}', 'n_cells': int(len(meta)), 'dim': 128,
                'representation_note': ('Weinreb (GSE140802 in vitro) cells in the benchmark order, metadata and splits of '
                                        'matched_preprocessing_v1/representations/weinreb; coordinates: ' + note +
                                        '. The array key "scvi128" is the adapter\'s fixed name.'),
                'encoder': encoder, 'codec_encoder': {'checkpoint': rec['checkpoint'], 'checkpoint_sha256': rec['checkpoint_sha256'],
                                                      'arm': rec.get('arm'), 'kind': rec.get('kind'),
                                                      'adapt_target': rec.get('adapt_target'), 'latent_source': str(latent),
                                                      'latent_source_sha256': rec['latent']['W']['npz_sha256'],
                                                      'encode_record': str(encode), 'encode_record_sha256': sha(encode)},
                'metadata': {'source': str(meta_path), 'sha256': META_SHA}, 'scale': scale, 'order_gates': gates}
    write_json(rep_dir / 'split_manifest.json', manifest)
    write_json(rep_dir / 'build.json', {'utc': now(), 'representations_sha256': sha(rep_dir / 'representations.npz'),
                                        'metadata_sha256': sha(rep_dir / 'metadata.tsv'),
                                        'metric_standardization_sha256': sha(rep_dir / 'metric_standardization.npz'),
                                        'dim': 128, 'environment': env(), **scale})
    log(f'reps built: {rep_dir} {scale}')


def read_json_plain(path):
    return json.loads(Path(path).read_text())


def s1xa_cfg():
    """Configuration of the reconstruction-encoder ablation space: a count VAE (negative-binomial reconstruction)
    trained on the same expanded corpus and adapted to the LARRY fit cells with the same recipe."""
    rep_dir = ROOT / 's1xa' / 'reps' / 'weinrebs1xa'
    build = read_json_plain(rep_dir / 'build.json') if (rep_dir / 'build.json').exists() else {}
    return {'role': 'ablation: reconstruction encoder',
            'label': ('the count VAE (negative-binomial reconstruction, scVI ELBO) trained on the expanded corpus '
                      'and adapted without labels to the LARRY fit cells; ' + str(rep_dir)),
            'rep_dir': rep_dir, 'rep_root': rep_dir.parent, 'dataset': 'paper_native_weinrebs1xa', 'pcs': 128,
            'sha256': build.get('representations_sha256'), 'wot_reference': None}


def s2xa26_cfg():
    """View of the main space without the day-4 cells (training sees only day 2 -> day 6 pairs); exports, the
    classifier and the scores read the full space's coordinates (identical for every kept cell)."""
    rep_dir = ROOT / 's2xa26' / 'reps' / 'weinrebs2xa26'
    build = read_json_plain(rep_dir / 'build.json') if (rep_dir / 'build.json').exists() else {}
    return {'role': 'ablation: no day-4 intermediate',
            'label': 'the main space without its day-4 cells (training view; coordinates of the main space); ' + str(rep_dir),
            'rep_dir': rep_dir, 'rep_root': rep_dir.parent, 'dataset': 'paper_native_weinrebs2xa26', 'pcs': 128,
            'sha256': build.get('representations_sha256'), 'metadata_sha256': build.get('metadata_sha256'),
            'coords': s2xa_cfg(), 'kept_rows': rep_dir / 'kept_rows.npy', 'wot_reference': None}


def s2xac_cfg():
    """Configuration of the CellTag-multi space: the same encoder adapted without labels to the non-test CellTag-multi
    fit cells, its latents in the export order of the CellTag-multi system; the dataset config is a run-time copy of
    paper_native_celltagiep's (see celltag_multi.py)."""
    rep_dir = ROOT / 's2xaC' / 'reps' / 'celltags2xa'
    build = read_json_plain(rep_dir / 'build.json') if (rep_dir / 'build.json').exists() else {}
    return {'role': 'CellTag-multi day-21 per-source fate',
            'label': ('the expanded-corpus encoder adapted without labels to the CellTag-multi fit cells; '
                      + str(rep_dir)),
            'rep_dir': rep_dir, 'rep_root': rep_dir.parent, 'dataset': 'paper_native_celltags2xa', 'pcs': 128,
            'config_of': 'paper_native_celltagiep', 'system': 'C', 'sha256': build.get('representations_sha256'),
            'wot_reference': None}


def s2xab_cfg():
    """Configuration of a held-out reprogramming system (Biddy et al. 2018, days 12-28) adapted in the same way; the
    stages that build it are not part of this repository."""
    rep_dir = ROOT / 's2xaB' / 'reps' / 'biddys2xa'
    build = read_json_plain(rep_dir / 'build.json') if (rep_dir / 'build.json').exists() else {}
    return {'role': 'held-out system (Biddy et al. 2018)',
            'label': 'the expanded-corpus encoder adapted without labels to Biddy et al. 2018 (days 12-28); ' + str(rep_dir),
            'rep_dir': rep_dir, 'rep_root': rep_dir.parent, 'dataset': 'paper_native_biddys2xa', 'pcs': 128,
            'config_of': 'paper_native_celltagiep', 'system': 'Biddy', 'sha256': build.get('representations_sha256'),
            'wot_reference': None}


def s2xax_cfg():
    """View of the main space whose training and validation pools leave out every cell of the test clones (every clone
    with a test-split day-2 cell); the test-split cells and the validation day-2 sources stay (exports and
    calibration).  The tables and the WOT training table draw their sources and targets from the view
    ('pools_in_view'); exports, the classifier and the scores read the full space's coordinates (identical for every
    kept cell)."""
    rep_dir = ROOT / 's2xaX' / 'reps' / 'weinrebs2xax'
    build = read_json_plain(rep_dir / 'build.json') if (rep_dir / 'build.json').exists() else {}
    return {'role': 'robustness: every training pool without the cells of the test clones',
            'label': 'the main space without the train / validation cells of the test clones (training view; coordinates '
                     'of the main space); ' + str(rep_dir),
            'rep_dir': rep_dir, 'rep_root': rep_dir.parent, 'dataset': 'paper_native_weinrebs2xax', 'pcs': 128,
            'sha256': build.get('representations_sha256'), 'metadata_sha256': build.get('metadata_sha256'),
            'coords': s2xa_cfg(), 'kept_rows': rep_dir / 'kept_rows.npy', 'pools_in_view': True, 'wot_reference': None}


ADDENDUM_SPACES = ('s1xa', 's2xa26', 's2xaC', 's2xaB')
R24A_SPACES = ('s2xaX',)
if SPACE == 's2xaX':
    SPACE_CFG['s2xaX'] = s2xax_cfg()
if SPACE == 's2xa':
    SPACE_CFG['s2xa'] = s2xa_cfg()
if SPACE == 's1xa':
    SPACE_CFG['s1xa'] = s1xa_cfg()
if SPACE == 's2xa26':
    SPACE_CFG['s2xa26'] = s2xa26_cfg()
if SPACE == 's2xaC':
    SPACE_CFG['s2xaC'] = s2xac_cfg()
if SPACE == 's2xaB':
    SPACE_CFG['s2xaB'] = s2xab_cfg()
if SPACE not in SPACE_CFG:
    raise SystemExit(f'unknown space {SPACE}')
# Commit of the core package and job-name prefix of the original runs: not checked here; other modules set their own.
CORE_COMMIT = '99d5dfb99e2e8a61b71e0bcdfef3d7288f296f1a'
JOB_PREFIX = 'self-coupling-'
SEEDS = (0, 1, 2)
LAMBDA = 1.0
K, K_POP, K_TABLE, SOURCE_CHUNK = 64, 8, 64, 8
SOURCE_TIME, ENDPOINTS = 2.0, (4.0, 6.0)
STOCHLAND_EXPERIMENT = P2.STOCHLAND_EXPERIMENT
WOT_DRAW_SEEDS, WOT_DRAWS = P2.WOT_DRAW_SEEDS, P2.WOT_DRAWS
META_SHA = P2.META_SHA
PRED_SEED = 20261004                                 # table predictions: PRED_SEED + 1000 round + 10 seed + step
# the pretrained model's checkpoint, recorded before the pretrained arm is trained
PT_SL_RECORD = OUT / 'ptsl-s2.json'

ARMS = {    # name: (design, round, permute); D1/D2 rounds name their tables; FT initializes from a checkpoint
    'L-e': ('none', None, False),
    'D1-r1': ('D1', 1, False), 'D1-r1-perm': ('D1', 1, True), 'D2-r1': ('D2', 1, False), 'D2-r1-perm': ('D2', 1, True),
    'D1-r2': ('D1', 2, False), 'D1-r2-perm': ('D1', 2, True),
    'FT-D1-r1': ('D1', 1, False),
    'D1-r1-dev': ('D1', 1, False), 'D2-r1-dev': ('D2', 1, False),     # development: stopped after DEV_UPDATES
    # the round-1 tables with one component of the student changed
    'D1-r1-det': ('D1', 1, False), 'D1-r1-sink': ('D1', 1, False),
    'D1-26': ('D1d', 1, False),                                       # in the view without day-4 cells only
    'D1-r1-nocurl': ('D1', 1, False),                                 # potential only, S = 0
}
DEV_UPDATES = 3000


# ------------------------------------------------------------------------------------------------ helpers

now, sha, clean, write_json, read_json, git_head = P2.now, P2.sha, P2.clean, P2.write_json, P2.read_json, P2.git_head


def log(msg):
    print(f'[self-coupling {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def env():
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'slurm_job_name': os.environ.get('SLURM_JOB_NAME'),
           'slurm_partition': os.environ.get('SLURM_JOB_PARTITION'), 'threads': os.environ.get('OMP_NUM_THREADS'),
           'runtime': str(WORK), 'runtime_head': git_head(WORK), 'core_head': git_head(WORK / 'src' / 'cellworldmodel'),
           'script_sha256': sha(Path(__file__).resolve()), 'space': SPACE}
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


metadata, standardization, limit_threads = P2.metadata, P2.standardization, P2.limit_threads
fate_sources, pop_sources, crit_rows = P2.fate_sources, P2.pop_sources, P2.crit_rows
D, M, evaluator = P2.D, P2.M, P2.evaluator

_REP = {}


def rep_array():
    """Raw model coordinates of every LARRY cell in the space (the 'scvi128' key of its representation directory)."""
    if 'z' in _REP:
        return _REP['z']
    cfg = SPACE_CFG[SPACE].get('coords', SPACE_CFG[SPACE])   # a training view reads its full space's coordinates
    path = cfg['rep_dir'] / 'representations.npz'
    if sha(path) != cfg['sha256'] or read_json(cfg['rep_dir'] / 'build.json')['representations_sha256'] != cfg['sha256']:
        raise SystemExit(f'{path} changed')
    if read_json(cfg['rep_dir'] / 'build.json')['metadata_sha256'] != META_SHA:
        raise SystemExit('the space was built on other metadata')
    with np.load(path) as z:
        _REP['z'] = z['scvi128'].astype(np.float32)
    return _REP['z']


def train_std():
    split = metadata()['split'].astype(str).to_numpy()
    return standardization(rep_array(), split)


def pool_keep(n):
    """Rows that may enter a training pool (sources and targets of the tables and of the WOT table): every row, or in
    a view whose pools follow the view only its kept rows."""
    keep = np.ones(n, dtype=bool)
    if SPACE_CFG[SPACE].get('pools_in_view'):
        keep[:] = False
        keep[np.load(SPACE_CFG[SPACE]['kept_rows'])] = True
    return keep


def arm_environment():
    """Register the space's dataset as a copy of paper_weinreb_scvi128's dataset config (CellTag-multi:
    paper_native_celltagiep's) with the space's representation root; the core package itself is unchanged."""
    from cellworldmodel.benchmark import configs
    cfg = SPACE_CFG[SPACE]
    os.environ['CWM_PAPER_BENCH_STANDARDIZE_METRICS'] = '1'
    os.environ['CWM_PAPER_BENCH_REPRESENTATION_ROOT'] = str(cfg['rep_root'])
    os.environ['WANDB_MODE'] = 'disabled'
    configs.DATASET_CONFIGS[cfg['dataset']] = dict(configs.DATASET_CONFIGS[cfg.get('config_of', 'paper_weinreb_scvi128')])
    configs.DEFAULT_PCS[cfg['dataset']] = cfg['pcs']
    return {'CWM_PAPER_BENCH_STANDARDIZE_METRICS': '1', 'CWM_PAPER_BENCH_REPRESENTATION_ROOT': str(cfg['rep_root']),
            'registered_dataset_config': dict(configs.DATASET_CONFIGS[cfg['dataset']]), 'pcs': cfg['pcs']}


def cuda_device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ------------------------------------------------------------------------------------------------ arms and commands

def wot_table():
    return TABLES / 'WOT.npz'


def table_path(design, round_, seed):
    return TABLES / f'{design}-r{round_}-s{seed}.npz'


def source_run(round_, seed):
    """The model whose samples build round r's tables: the population-trained model for round 1 and the round-1 model
    for round 2, both of the same seed."""
    return RUNS / ('L-e' if round_ == 1 else 'D1-r1') / f'seed{seed}'


def ptsl_checkpoint():
    """The pretrained model's checkpoint as recorded in PT_SL_RECORD (sha256 checked); None before it exists."""
    if not PT_SL_RECORD.exists():
        return None
    rec = read_json(PT_SL_RECORD)
    if sha(rec['path']) != rec['sha256']:
        raise SystemExit(f'{rec["path"]} differs from {PT_SL_RECORD}')
    return Path(rec['path'])


def init_checkpoint(arm, seed):
    if arm == 'FT-D1-r1':
        return ptsl_checkpoint() or Path('<pretrained checkpoint, recorded in PT_SL_RECORD>')
    return None


def base_argv(seed, out_dir, smoke=False):
    """The population-objective training command of the seed (the per-source study's command with the
    stochastic-landscape experiment) with --dataset set to the space's dataset."""
    args = P2.arm_argv('L-e', None, seed, str(out_dir), smoke=smoke)
    P2.setv(args, '--dataset', SPACE_CFG[SPACE]['dataset'], P2.DATASET['n2n'])
    return args


def arm_tail(arm, seed):
    design, round_, permute = ARMS[arm]
    tail = []
    if design != 'none':
        tail += ['--lambda-psrc', f'{LAMBDA:g}', '--psrc-targets', str(table_path(design, round_, seed))]
        if permute:
            tail.append('--psrc-permute')
    init = init_checkpoint(arm, seed)
    if init is not None:
        tail += ['--init-checkpoint', str(init), '--init-min-match-ratio', '1.0']
    if arm.endswith('-dev'):
        tail += ['--stop-after-update', str(DEV_UPDATES)]
    return tail


def arm_argv(arm, seed, out_dir, smoke=False):
    if arm not in ARMS:
        raise SystemExit(f'unknown arm {arm}')
    args = base_argv(seed, out_dir, smoke)
    if arm == 'D1-r1-det':                                  # W_eps = 0: the default (deterministic) Waddington-DiT
        P2.setv(args, '--experiment', P2.E1_EXPERIMENT, STOCHLAND_EXPERIMENT)
    if arm == 'D1-r1-sink':                                 # the Sinkhorn transport objective
        P2.setv(args, '--transport-objective', 'sinkhorn_divergence', 'energy')
    if arm == 'D1-r1-nocurl':                               # -grad U + sigma eps (S = 0)
        args = args + ['--wdit-disable-curl']
    return args + arm_tail(arm, seed)


# ------------------------------------------------------------------------------------------------ training and export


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


def noise_parameters(model):
    return P2.noise_parameters(model)


def crit_export(model, out_dir, seed, device, smoke=False):
    """Criterion samples (K = 64 at days 4 and 6 for the 1,024 validation criterion sources) and zero-noise predictions
    of the criterion and test sources; the prediction seed is the training seed."""
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = evaluator()
    z = rep_array()
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=SOURCE_CHUNK).eval()
    zero = ScaledNoiseGenerator(model, 0.0, source_chunk=SOURCE_CHUNK).eval()
    rows = crit_rows(metadata())
    test_rows, _ = fate_sources()
    k = K
    if smoke:
        rows, test_rows, k = rows[:16], test_rows[:8], 4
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
    return {'k_crit': k, 'n_crit': int(len(rows)), 'crit_seconds': time.time() - started,
            'crit_sha256': {'crit64': sha(out_dir / 'crit64.npz'), 'mu': sha(out_dir / 'mu.npz')}}


def export(arm, seed, run_dir, out_dir, device, smoke=False):
    """Samples of a trained run in the space: per source K = 64 at days 4 and 6 for the 939 test and 342 validation
    sources (ScaledNoiseGenerator(1, chunk 8)); population samples K = 8 for every test day-2 cell (unwrapped model);
    criterion samples and zero-noise predictions; noise parameters.  The prediction seed is the training seed."""
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = evaluator()
    z = rep_array()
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
    crit = crit_export(model, out_dir, seed, device, smoke)
    timing['crit'] = crit.pop('crit_seconds')
    write_json(out_dir / 'summary.json', {
        'utc': now(), 'arm': arm, 'space': SPACE, 'seed': seed, 'smoke': smoke, 'run_dir': str(run_dir),
        'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'best_validation': results.get('best_validation'),
        'dim': int(z.shape[1]), 'k': {'fate64': k, 'pop8': k_pop, 'crit64': crit['k_crit']}, 'prediction_seed': int(seed),
        'n_sources': {'test': int(len(test_rows)), 'val': int(len(val_rows)), 'pop': int(len(pop_rows)),
                      'crit': crit['n_crit']},
        'layout': 'raw model coordinates; (n_sources * K, dim), source-major (row i*K + j)',
        'noise': noise_parameters(model),
        'sha256': {**{name: sha(out_dir / f'{name}.npz') for name in ('fate64', 'pop8')}, **crit['crit_sha256']},
        'seconds': timing, 'environment': env()})
    log(f'export {arm} seed {seed} done {timing}')


def gpu_checks():
    """The CUDA device of a GPU stage."""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('the GPU stages need a CUDA device')
    return torch.device('cuda')


def table_record(path):
    rec = read_json(Path(path).with_suffix('.json'))
    if sha(path) != rec['sha256']:
        raise SystemExit(f'{path} differs from its record')
    return rec


def job(arm, seed):
    device = gpu_checks()
    bound()
    design, round_, _ = ARMS[arm]
    record = {'arm': arm, 'seed': seed, 'design': design, 'round': round_, 'space': SPACE, 'lambda': LAMBDA}
    if design != 'none':
        record['table'] = str(table_path(design, round_, seed))
        record['table_sha256'] = table_record(table_path(design, round_, seed))['sha256']
    init = init_checkpoint(arm, seed)
    if init is not None:
        if arm == 'FT-D1-r1' and ptsl_checkpoint() is None:
            raise SystemExit('the pretrained checkpoint is not recorded yet (PT_SL_RECORD)')
        if not Path(init).exists():
            raise SystemExit(f'{init} does not exist')
        record['init_checkpoint'], record['init_sha256'] = str(init), sha(init)
    run_dir, out_dir = RUNS / arm / f'seed{seed}', EXPORTS / f'{arm}-s{seed}'
    if out_dir.exists() or run_dir.exists():
        raise SystemExit(f'{run_dir} or {out_dir} exists')
    run_training(arm_argv(arm, seed, run_dir), run_dir, record)
    export(arm, seed, run_dir, out_dir, device)


# ------------------------------------------------------------------------------------------------ WOT tables (CPU)


def wot_reference_arrays(X, ctx, vctx, g, params):
    """The reference WOT compositions of the space: a stored coupling where the space has one (read only, sha256
    checked), otherwise the fate diagnostics' own WOT code (diag.wot with the context's coordinates replaced) run
    here."""
    import copy
    path = SPACE_CFG[SPACE]['wot_reference']
    if path is not None:
        rec = read_json(path.with_suffix('.json'))
        if sha(path) != rec['npz_sha256']:
            raise SystemExit(f'{path} changed')
        with np.load(path) as z:
            return {k: z[k] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}, str(path)
    diag = M()['diag']
    c, v = copy.copy(ctx), copy.copy(vctx)
    c.zs, v.zs = X, X
    test, _ = diag.wot(c, g, diag.SEED, diag.SEED + 1, params)
    val, _ = diag.wot(v, g, diag.SEED, diag.SEED + 1, params)
    return {'test_t4': test['t4'], 'test_t6': test['t6'], 'val_t4': val['t4'], 'val_t6': val['t6']}, \
        'clone_0924_fate_diag.wot on the space (diagnosis code, ot_one convention)'


def wot_stage(threads):
    """WOT targets in the space: the WOT tables of the training sources (TABLES/WOT.npz), the validation criterion
    conditionals (OUT/criterion-wot.npz), the WOT rows of the training-table pipeline on the test and validation
    sources (OUT/wot-tr.npz) and the WOT rows on the fate diagnostics' contexts (OUT/wot-diag.npz).  It first checks
    that this code on the diagnostics' contexts reproduces the space's reference WOT compositions."""
    import torch
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, conditional_self_term, transition_key
    if wot_table().exists():
        raise SystemExit(f'{wot_table()} exists')
    OUT.mkdir(parents=True, exist_ok=True)               # a new space has no OUT before this stage
    started = time.time()
    with limit_threads(threads):
        mods = M()
        diag, ef = mods['diag'], mods['ef']
        params = diag.PARAMETERS['wot']
        ctx = diag.Context()
        g = ctx.growth()
        evs = ef.load_evalsets()[0]
        vctx = ef.val_context(ctx, evs)
        X = rep_array().astype(np.float64)
        meta = metadata()
        t = meta['time'].astype(float).to_numpy()
        split = meta['split'].astype(str).to_numpy()
        coarse = ctx.coarse
        info = {'utc': now(), 'space': SPACE, 'parameters': params, 'draw_seeds': list(WOT_DRAW_SEEDS), 'n_draws': WOT_DRAWS}
        # check: this code on the diagnostics' contexts reproduces the reference WOT compositions of the space
        saved, reference = wot_reference_arrays(X, ctx, vctx, g, params)
        gt, diag_rows = {}, {}
        for kind, c in (('test', ctx), ('val', vctx)):
            d4 = np.sort(np.random.default_rng(WOT_DRAW_SEEDS[0]).choice(c.pool4, WOT_DRAWS, replace=False))
            d6 = np.sort(np.random.default_rng(WOT_DRAW_SEEDS[1]).choice(c.pool6, WOT_DRAWS, replace=False))
            f4, f6 = P2.fates(P2.wot_chain(X, c.test_rows, d4, d6, g, params), coarse, d4, d6)
            diag_rows[f'{kind}_t4'], diag_rows[f'{kind}_t6'] = f4[c.source_pos], f6[c.source_pos]
            gt[kind] = max(float(np.abs(f4[c.source_pos] - saved[f'{kind}_t4']).max()),
                           float(np.abs(f6[c.source_pos] - saved[f'{kind}_t6']).max()))
            log(f'reference WOT check {kind}: max abs diff {gt[kind]:.2e}')
        info['GT_wot'] = {'reference': reference, 'max_abs_diff': gt,
                          'pass': all(v <= 1e-12 for v in gt.values())}
        if not info['GT_wot']['pass']:
            raise SystemExit(f'reference WOT check failed: {gt}')
        np.savez(OUT / 'wot-diag.npz', **diag_rows)
        info['wot_diag_sha256'] = sha(OUT / 'wot-diag.npz')
        # training tables: every training-split cell (no clone-based exclusion), or the view's kept cells (pool_keep)
        keep = pool_keep(len(t))
        pool4 = np.where(np.isclose(t, 4.0) & (split == 'train') & keep)[0]
        pool6 = np.where(np.isclose(t, 6.0) & (split == 'train') & keep)[0]
        src2 = np.where(np.isclose(t, SOURCE_TIME) & (split == 'train') & keep)[0]
        d4 = np.sort(np.random.default_rng(WOT_DRAW_SEEDS[0]).choice(pool4, WOT_DRAWS, replace=False))
        d6 = np.sort(np.random.default_rng(WOT_DRAW_SEEDS[1]).choice(pool6, WOT_DRAWS, replace=False))
        if not (np.isfinite(g[src2]).all() and np.isfinite(g[pool4]).all()):
            raise SystemExit('growth is missing for some training cell')
        chain = P2.wot_chain(X, src2, d4, d6, g, params)
        log(f'training chain done {time.time() - started:.0f}s')
        pi46f, info46f = P2.wot_step(X, pool4, d6, g, params)
        cond46 = pi46f / pi46f.sum(1, keepdims=True)
        del pi46f
        tables = {transition_key(2.0, 4.0): (src2, d4, chain['cond_24']), transition_key(2.0, 6.0): (src2, d6, chain['cond_26']),
                  transition_key(4.0, 6.0): (pool4, d6, cond46)}
        info['tables'] = {key: {'n_sources': int(len(s)), 'n_targets': int(len(tg)),
                                **P2.conditional_summary(cond, coarse[tg])} for key, (s, tg, cond) in tables.items()}
        info['steps'] = {'2_4': chain['info']['step_24'], '4_6_chain': chain['info']['step_46'], '4_6_day4_sources': info46f}
        info['rows_sha256'] = {'d4': hashlib.sha256(d4.tobytes()).hexdigest(), 'd6': hashlib.sha256(d6.tobytes()).hexdigest(),
                               'src2': hashlib.sha256(src2.tobytes()).hexdigest(), 'src4': hashlib.sha256(pool4.tobytes()).hexdigest()}
        write_table(wot_table(), tables, TARGETS_SCHEMA)
        del cond46
        log(f'WOT table written {time.time() - started:.0f}s')
        # criterion: all validation day-2 sources, the same draws and pi_46
        vsrc = np.where(np.isclose(t, SOURCE_TIME) & (split == 'val'))[0]
        if not np.array_equal(vsrc, vctx.test_rows):
            raise SystemExit('validation day-2 rows differ from the validation context of the fate diagnostics')
        vchain = P2.wot_chain(X, vsrc, d4, d6, g, params, pi46=chain['pi46'])
        rows = crit_rows(meta)
        pos = np.searchsorted(vsrc, rows)
        if not np.array_equal(vsrc[pos], rows):
            raise SystemExit('criterion rows are not validation day-2 cells')
        z = rep_array()
        sd = train_std()[1]
        crit = {'crit_rows': rows, 'targets_t4': d4, 'targets_t6': d6}
        for tag, cond, tg in (('t4', vchain['cond_24'][pos], d4), ('t6', vchain['cond_26'][pos], d6)):
            crit[f'cond_{tag}'] = cond
            crit[f'self_{tag}'] = conditional_self_term(torch.from_numpy(z[tg]), torch.from_numpy(cond),
                                                        torch.from_numpy(sd.reshape(-1))).numpy()
            crit[f'composition_{tag}'] = cond @ P2.onehot6(coarse[tg])
        np.savez(OUT / 'criterion-wot.npz', **crit)
        info['criterion'] = {'n_criterion': int(len(rows)), 'sha256': sha(OUT / 'criterion-wot.npz')}
        tchain = P2.wot_chain(X, ctx.test_rows, d4, d6, g, params, pi46=chain['pi46'])
        tf4, tf6 = P2.fates(tchain, coarse, d4, d6)
        vf4, vf6 = P2.fates(vchain, coarse, d4, d6)
        np.savez(OUT / 'wot-tr.npz', test_t4=tf4[ctx.source_pos], test_t6=tf6[ctx.source_pos],
                 val_t4=vf4[vctx.source_pos], val_t6=vf6[vctx.source_pos])
        info['wot_tr_sha256'] = sha(OUT / 'wot-tr.npz')
    info['seconds'] = time.time() - started
    info['sha256'] = table_record(wot_table())['sha256']
    info['environment'] = env()
    write_json(OUT / 'wot.json', info)
    log(f'wot stage done {info["seconds"]:.0f}s')


def write_table(path, tables, schema, extra=None):
    """A psrc-targets-v1 table (read by the core package's load_source_targets): dense float32 conditionals over rows
    of training cells, with a JSON record next to it."""
    cfg = SPACE_CFG[SPACE]
    archive = {'schema': np.array(schema), 'metadata_sha256': np.array(cfg.get('metadata_sha256') or META_SHA),
               'representations_sha256': np.array(cfg['sha256']), 'transitions': np.array(list(tables))}
    to_view = view_index if 'kept_rows' in cfg else (lambda r: r)
    summary = {}
    for key, (src, tgt, cond) in tables.items():
        cond32 = np.ascontiguousarray(cond, dtype=np.float32)
        sums = cond32.astype(np.float64).sum(1)
        if not (np.isfinite(cond32).all() and (cond32 >= 0).all() and np.abs(sums - 1.0).max() <= 1e-4):
            raise SystemExit(f'{path}: {key} rows are not finite non-negative distributions')
        archive[f'{key}__source_rows'] = to_view(np.asarray(src, dtype=np.int64))
        archive[f'{key}__target_rows'] = to_view(np.asarray(tgt, dtype=np.int64))
        archive[f'{key}__conditional'] = cond32
        summary[key] = {'n_sources': int(len(src)), 'n_targets': int(len(tgt)), 'row_sum_max_dev': float(np.abs(sums - 1).max())}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    with open(tmp, 'wb') as f:
        np.savez(f, **archive)
    digest_ = sha(tmp)
    os.replace(tmp, path)
    write_json(path.with_suffix('.json'), {'utc': now(), 'path': str(path), 'sha256': digest_, 'schema': schema,
                                           'space': SPACE, 'tables': summary, **(extra or {}), 'environment': env()})
    return digest_


# ------------------------------------------------------------------------------------------------ model-derived tables


def view_index(rows):
    """Full LARRY metadata rows -> rows of the training view (every row must be kept)."""
    kept = np.load(SPACE_CFG[SPACE]['kept_rows'])
    pos = np.searchsorted(kept, rows)
    if not (pos < len(kept)).all() or not np.array_equal(kept[np.minimum(pos, len(kept) - 1)], rows):
        raise SystemExit('a row is not in the view')
    return pos.astype(np.int64)


def sqdist(x, y):
    """ot.dist(x, y): POT's euclidean_distances(squared=True) in the same operation order, float64."""
    import torch
    c = -2.0 * (x @ y.T)
    c += (x * x).sum(1)[:, None]
    c += (y * y).sum(1)[None, :]
    return torch.clamp(c, min=0.0)


def exact_median(values):
    """np.median of a flat tensor (mean of the two middle values for an even count)."""
    import torch
    flat = values.reshape(-1)
    n = flat.numel()
    s = torch.sort(flat).values
    return float(s[n // 2]) if n % 2 else float(0.5 * (s[n // 2 - 1] + s[n // 2]))


def model_kernels(samples, k, targets, eps, chunk=96):
    """For n sources with k predicted samples each (samples (n k, d)) and m observed target cells: the median m0 of the
    squared distances of the sample-0 predictions to the targets (WOT's cost normalization at the predicted positions), the
    log kernel density log K_ij = log 1/k sum_k exp(-|yhat_ik - y_j|^2 / (eps m0)) (D1) and the log soft-nearest-neighbour
    projection log Q_ij = log 1/k sum_k softmax_j(-|yhat_ik - y_j|^2 / (eps m0)) (D2), float64 (n, m)."""
    import torch
    n = samples.shape[0] // k
    m = targets.shape[0]
    s3 = samples.reshape(n, k, -1)
    med = exact_median(sqdist(s3[:, 0], targets))
    scale = 1.0 / (eps * med)
    logk = torch.empty((n, m), dtype=torch.float64, device=samples.device)
    logq = torch.empty((n, m), dtype=torch.float64, device=samples.device)
    lk = float(np.log(k))
    for s in range(0, n, chunk):
        x = s3[s:s + chunk].reshape(-1, samples.shape[1])
        c = x.shape[0] // k
        e = (sqdist(x, targets) * (-scale)).reshape(c, k, m)
        logk[s:s + c] = torch.logsumexp(e, 1) - lk
        logq[s:s + c] = torch.logsumexp(e - torch.logsumexp(e, 2, keepdim=True), 1) - lk
    return logk, logq, med


def sinkhorn_kernel(a, b, logkernel, params):
    """WOT's unbalanced Sinkhorn (POT sinkhorn_unbalanced, method 'sinkhorn', reg_type 'entropy', the fate diagnostics'
    WOT parameters) on a given kernel: M = -eps log kernel, so exp(-M / eps) is the kernel."""
    import ot
    import torch
    eps = float(params['epsilon'])
    plan_, log_ = ot.unbalanced.sinkhorn_unbalanced(a, b, -eps * logkernel, reg=eps, reg_m=(params['lambda1'], params['lambda2']),
                                                    method='sinkhorn', reg_type='entropy', numItermax=params['numItermax'],
                                                    stopThr=params['stopThr'], log=True)
    err = log_.get('err', [])
    rows = plan_.sum(1)
    info = {'iterations_logged': len(err), 'final_err': float(err[-1]) if len(err) else None, 'mass': float(plan_.sum()),
            'row_mass_min_max': [float(rows.min()), float(rows.max())],
            'col_mass_rel_dev_max': float((plan_.sum(0) * plan_.shape[1] - plan_.sum()).abs().max() / plan_.sum()),
            'finite': bool(torch.isfinite(plan_).all())}
    if not bool((rows > 0).all()):
        raise SystemExit('a coupling row lost all mass (kernel underflow)')
    return plan_, info


def growth_masses(g, rows, device):
    import torch
    a = np.exp(2.0 * g[rows])
    return torch.from_numpy(a / a.sum()).to(device)


def rownorm(p):
    return p / p.sum(1, keepdim=True)


def conditional_stats(cond, coarse_targets):
    """Effective targets, largest weight, class-composition entropy and pooled composition of conditional rows (torch)."""
    import torch
    ent = -(cond * torch.log(torch.where(cond > 0, cond, torch.ones_like(cond)))).sum(1)
    onehot = torch.from_numpy(P2.onehot6(coarse_targets)).to(cond.device)
    comp = cond @ onehot
    q = lambda v: [float(torch.quantile(v.float().cpu(), x)) for x in (0.05, 0.5, 0.95)]      # noqa: E731
    return {'effective_targets_p5_p50_p95': q(ent.exp()), 'max_weight_p5_p50_p95': q(cond.max(1).values),
            'class_composition_entropy_mean': float(P2.entropy(comp.cpu().numpy()).mean()),
            'pooled_class_composition': comp.mean(0).cpu().numpy().tolist()}


def tables_stage(round_, seed, gate=False, smoke=False, source=None):
    """Round r's tables of one seed from its source model (round 1: the population-trained model; round 2: the round-1
    model): K = 64 samples of every training day-2 cell at day 4 and of every training day-4 cell at day 6, the D1
    kernel density and the D2 projection over the 12,000 WOT draws; D1 = WOT's unbalanced Sinkhorn on the kernel,
    chained through the day-4 draws; D2 = projection and rollout.  It also writes the teacher rows (the same pipeline
    on the test and validation sources) and the criterion conditionals.  gate=True adds the identity-model check:
    the D1 code path with every sample at its source reproduces TABLES/WOT.npz."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, conditional_self_term, transition_key
    device = cuda_device() if smoke else gpu_checks()
    if not smoke:
        bound()
    designs = ('D1', 'D2') if round_ == 1 else ('D1',)
    started = time.time()
    out_root = (ROOT / 'scratch' / f'smoke-tables-{time.strftime("%H%M%S")}') if smoke else None
    paths = {d: (out_root / f'{d}-r{round_}-s{seed}.npz' if smoke else table_path(d, round_, seed)) for d in designs}
    for p in paths.values():
        if p.exists():
            raise SystemExit(f'{p} exists')
    ET = evaluator()
    mods = M()
    diag, ef = mods['diag'], mods['ef']
    params = diag.PARAMETERS['wot']
    eps = float(params['epsilon'])
    ctx = diag.Context()
    g = ctx.growth()
    evs = ef.load_evalsets()[0]
    vctx = ef.val_context(ctx, evs)
    coarse = ctx.coarse
    Xr = rep_array()
    meta = metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    keep = pool_keep(len(t))                                 # a view whose pools follow it: its training cells only
    pool4 = np.where(np.isclose(t, 4.0) & (split == 'train') & keep)[0]
    pool6 = np.where(np.isclose(t, 6.0) & (split == 'train') & keep)[0]
    src2 = np.where(np.isclose(t, SOURCE_TIME) & (split == 'train') & keep)[0]
    d4 = np.sort(np.random.default_rng(WOT_DRAW_SEEDS[0]).choice(pool4, WOT_DRAWS, replace=False))
    d6 = np.sort(np.random.default_rng(WOT_DRAW_SEEDS[1]).choice(pool6, WOT_DRAWS, replace=False))
    val2, test2 = vctx.test_rows, ctx.test_rows
    k = K_TABLE
    if smoke:
        src2, test2, val2, k = src2[:40], test2[:50], val2[:50], 4
        d4s = d4[:300]
        pool4 = np.unique(np.concatenate([d4s, pool4[:60]]))
        d4, d6 = d4s, d6[:300]
    pos_d4 = np.searchsorted(pool4, d4)
    if not np.array_equal(pool4[pos_d4], d4):
        raise SystemExit('the day-4 draws are not training day-4 cells')
    run_dir = Path(source) if source is not None else source_run(round_, seed)
    ckpt = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, Xr.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=SOURCE_CHUNK).eval()
    base = PRED_SEED + 1000 * round_ + 10 * seed
    timing = {}
    t0 = time.time()
    pred = {'24': ET.predict(wrapped, Xr[src2], 2.0, k, device, base + 1),
            '46': ET.predict(wrapped, Xr[pool4], 2.0, k, device, base + 2),
            'val24': ET.predict(wrapped, Xr[val2], 2.0, k, device, base + 3),
            'test24': ET.predict(wrapped, Xr[test2], 2.0, k, device, base + 4)}
    timing['predictions'] = time.time() - t0
    for key, value in pred.items():
        if not np.isfinite(value).all():
            raise SystemExit(f'non-finite predictions {key}')
    del model, wrapped
    torch.cuda.empty_cache() if device.type == 'cuda' else None
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    Y4, Y6 = T(Xr[d4]), T(Xr[d6])
    bunif = torch.full((len(d4),), 1.0 / len(d4), dtype=torch.float64, device=device)
    info = {'utc': now(), 'space': SPACE, 'round': round_, 'seed': seed, 'source_run': str(run_dir),
            'source_checkpoint': str(ckpt), 'source_checkpoint_sha256': sha(ckpt),
            'source_best_validation': results.get('best_validation'), 'k_table': k,
            'prediction_seeds': {'24': base + 1, '46': base + 2, 'val24': base + 3, 'test24': base + 4},
            'kernel': {'eps': eps, 'normalization': 'median squared distance of the sample-0 predictions to the step targets'},
            'sinkhorn': params, 'medians': {}, 'steps': {}, 'n': {'src2': int(len(src2)), 'pool4': int(len(pool4)),
                                                                  'd4': int(len(d4)), 'd6': int(len(d6))}}
    t0 = time.time()
    K24, Q24, info['medians']['24'] = model_kernels(T(pred['24']), k, Y4, eps)
    K46a, Q46a, info['medians']['46_all'] = model_kernels(T(pred['46']), k, Y6, eps)
    s46 = T(pred['46']).reshape(len(pool4), k, -1)[torch.from_numpy(pos_d4).to(device)].reshape(-1, Y6.shape[1])
    K46c, Q46c, info['medians']['46_chain'] = model_kernels(s46, k, Y6, eps)
    del s46
    timing['kernels'] = time.time() - t0
    out = {}
    t0 = time.time()
    if 'D1' in designs:
        pi24, info['steps']['D1_24'] = sinkhorn_kernel(growth_masses(g, src2, device), bunif, K24, params)
        c24 = rownorm(pi24)
        del pi24
        pi46c, info['steps']['D1_46_chain'] = sinkhorn_kernel(growth_masses(g, d4, device), bunif, K46c, params)
        c26 = rownorm(c24 @ pi46c)
        pi46a, info['steps']['D1_46_all'] = sinkhorn_kernel(growth_masses(g, pool4, device), bunif, K46a, params)
        c46 = rownorm(pi46a)
        del pi46a
        out['D1'] = {'24': c24, '26': c26, '46': c46, 'chain': pi46c}
    if 'D2' in designs:
        q46c = Q46c.exp()
        q24 = Q24.exp()
        out['D2'] = {'24': q24, '26': q24 @ q46c, '46': Q46a.exp(), 'chain': q46c}
    timing['plans'] = time.time() - t0
    del K46a, Q46a
    # teacher rows (descriptive): both pipelines on the test and validation day-2 sources, the training chain step
    teacher = {d: {} for d in designs}
    crit = {d: {} for d in designs}
    rows_c = crit_rows(meta)
    t0 = time.time()
    for kind, rows_, key, c_ in (('val', val2, 'val24', vctx), ('test', test2, 'test24', ctx)):
        Kx, Qx, info['medians'][f'{kind}_24'] = model_kernels(T(pred[key]), k, Y4, eps)
        for d in designs:
            if d == 'D1':
                pi, info['steps'][f'D1_{kind}_24'] = sinkhorn_kernel(growth_masses(g, rows_, device), bunif, Kx, params)
                c24x = rownorm(pi)
                del pi
                c26x = rownorm(c24x @ out['D1']['chain'])
            else:
                c24x = Qx.exp()
                c26x = c24x @ out['D2']['chain']
            f4 = (c24x @ T(P2.onehot6(coarse[d4]))).cpu().numpy()
            f6 = (c26x @ T(P2.onehot6(coarse[d6]))).cpu().numpy()
            f6 = f6 / f6.sum(1, keepdims=True)
            if not smoke:
                teacher[d][f'{kind}_t4'], teacher[d][f'{kind}_t6'] = f4[c_.source_pos], f6[c_.source_pos]
            if kind == 'val' and not smoke:
                pos = np.searchsorted(rows_, rows_c)
                if not np.array_equal(rows_[pos], rows_c):
                    raise SystemExit('criterion rows are not validation day-2 cells')
                crit[d]['cond_t4'] = c24x[torch.from_numpy(pos).to(device)].cpu().numpy()
                crit[d]['cond_t6'] = c26x[torch.from_numpy(pos).to(device)].cpu().numpy()
            del c24x, c26x
        del Kx, Qx
    timing['teacher_rows'] = time.time() - t0
    # identity-model check: every sample at its source, through the same code path, reproduces the WOT table
    if gate and not smoke:
        t0 = time.time()
        info['GT_D1'] = gt_identity(g, src2, pool4, d4, d6, pos_d4, Xr, params, device)
        timing['gate'] = time.time() - t0
        if not info['GT_D1']['pass']:
            raise SystemExit(f'identity-model check failed: {info["GT_D1"]}')
    # write the tables and the criterion and teacher files
    for d in designs:
        o = out[d]
        stats = {name: conditional_stats(o[key], coarse[tg]) for name, key, tg in
                 (('2_4', '24', d4), ('2_6', '26', d6), ('4_6', '46', d6))}
        tables = {transition_key(2.0, 4.0): (src2, d4, o['24'].cpu().numpy()),
                  transition_key(2.0, 6.0): (src2, d6, o['26'].cpu().numpy()),
                  transition_key(4.0, 6.0): (pool4, d6, o['46'].cpu().numpy())}
        digest_ = write_table(paths[d], tables, TARGETS_SCHEMA, extra={'design': d, 'round': round_, 'seed': seed,
                                                                       'build': {k_: v for k_, v in info.items()},
                                                                       'conditional_stats': stats, 'timing': timing})
        del tables
        if not smoke:
            TEACHERS.mkdir(parents=True, exist_ok=True)
            CRITERIA.mkdir(parents=True, exist_ok=True)
            tp = TEACHERS / f'{d}-r{round_}-s{seed}.npz'
            np.savez(tp, **teacher[d])
            sd = train_std()[1]
            cp = CRITERIA / f'{d}-r{round_}-s{seed}.npz'
            arrays = {'crit_rows': rows_c, 'targets_t4': d4, 'targets_t6': d6}
            for tag, tg in (('t4', d4), ('t6', d6)):
                cond = crit[d][f'cond_{tag}']
                arrays[f'cond_{tag}'] = cond
                arrays[f'self_{tag}'] = conditional_self_term(torch.from_numpy(rep_array()[tg]).to(device),
                                                              torch.from_numpy(cond).to(device),
                                                              torch.from_numpy(sd.reshape(-1)).to(device)).cpu().numpy()
                arrays[f'composition_{tag}'] = cond @ P2.onehot6(coarse[tg])
            np.savez(cp, **arrays)
            write_json(tp.with_suffix('.json'), {'utc': now(), 'table_sha256': digest_, 'teacher_sha256': sha(tp),
                                                 'criterion_sha256': sha(cp), 'environment': env()})
        log(f'{d} round {round_} seed {seed}: table {paths[d]} ({digest_[:12]}); stats 2_6 '
            f'{json.dumps(clean(stats["2_6"]))[:200]}')
    log(f'tables done {time.time() - started:.0f}s {json.dumps(clean(timing))}')


def tables_direct_stage(seed, smoke=False, source=None):
    """For the view without day-4 cells: the D1 kernel density of the round-0 model's day-6 predictions (time step 4)
    of every training day-2 cell over the 12,000 day-6 draws, one unbalanced Sinkhorn 2 -> 6 (masses exp(4 g)), no
    chain; the table (transition 2_6 only) in the view's rows; teacher rows and criterion conditionals at day 6 only.
    smoke: CPU, a few sources, a given source run, output under ROOT/scratch, no teacher or criterion files."""
    import torch
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, conditional_self_term, transition_key
    device = cuda_device() if smoke else gpu_checks()
    addendum_bound()
    if 'kept_rows' not in SPACE_CFG[SPACE]:
        raise SystemExit('the direct tables belong to the view without day 4')
    path = (ROOT / 'scratch' / f'smoke-tables-direct-{time.strftime("%H%M%S")}' / f'D1d-r1-s{seed}.npz') if smoke else \
        table_path('D1d', 1, seed)
    if path.exists():
        raise SystemExit(f'{path} exists')
    started = time.time()
    ET = evaluator()
    mods = M()
    diag, ef = mods['diag'], mods['ef']
    params = diag.PARAMETERS['wot']
    eps = float(params['epsilon'])
    ctx = diag.Context()
    g = ctx.growth()
    evs = ef.load_evalsets()[0]
    vctx = ef.val_context(ctx, evs)
    coarse = ctx.coarse
    Xr = rep_array()
    meta = metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    keep = pool_keep(len(t))      # a view whose pools follow it; every row otherwise
    pool6 = np.where(np.isclose(t, 6.0) & (split == 'train') & keep)[0]
    src2 = np.where(np.isclose(t, SOURCE_TIME) & (split == 'train') & keep)[0]
    d6 = np.sort(np.random.default_rng(WOT_DRAW_SEEDS[1]).choice(pool6, WOT_DRAWS, replace=False))
    k = K_TABLE
    test_rows, val_rows = ctx.test_rows, vctx.test_rows
    if smoke:
        src2, d6, test_rows, val_rows, k = src2[:40], d6[:300], test_rows[:30], val_rows[:30], 4
    run_dir = Path(source) if source is not None else RUNS / 'L-e' / f'seed{seed}'
    ckpt = ET.selected_checkpoint(run_dir)
    model, results = ET.load_our_model(run_dir, Xr.shape[1], device, checkpoint_path=ckpt)
    wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=SOURCE_CHUNK).eval()
    base = PRED_SEED + 5000 + 10 * seed
    pred = {'26': ET.predict(wrapped, Xr[src2], 4.0, k, device, base + 1),
            'val26': ET.predict(wrapped, Xr[val_rows], 4.0, k, device, base + 3),
            'test26': ET.predict(wrapped, Xr[test_rows], 4.0, k, device, base + 4)}
    del model, wrapped
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    Y6 = T(Xr[d6])
    b = torch.full((len(d6),), 1.0 / len(d6), dtype=torch.float64, device=device)

    def masses(rows):
        a = np.exp(4.0 * g[rows])
        return torch.from_numpy(a / a.sum()).to(device)
    info = {'utc': now(), 'space': SPACE, 'design': 'D1d', 'seed': seed, 'source_run': str(run_dir),
            'source_checkpoint': str(ckpt), 'source_checkpoint_sha256': sha(ckpt), 'k_table': k, 'medians': {}, 'steps': {},
            'note': 'direct 2 -> 6 (no day 4), masses exp(4 g)'}
    logK, _, info['medians']['26'] = model_kernels(T(pred['26']), k, Y6, eps)
    pi, info['steps']['D1d_26'] = sinkhorn_kernel(masses(src2), b, logK, params)
    c26 = rownorm(pi)
    del pi, logK
    teacher, crit = {}, {}
    rows_c = crit_rows(meta)
    for kind, rows_, key, c_ in (('val', val_rows, 'val26', vctx), ('test', test_rows, 'test26', ctx)):
        lk, _, info['medians'][f'{kind}_26'] = model_kernels(T(pred[key]), k, Y6, eps)
        px, info['steps'][f'D1d_{kind}_26'] = sinkhorn_kernel(masses(rows_), b, lk, params)
        cx = rownorm(px)
        f6 = (cx @ T(P2.onehot6(coarse[d6]))).cpu().numpy()
        f6 = f6 / f6.sum(1, keepdims=True)
        if not smoke:
            teacher[f'{kind}_t6'] = f6[c_.source_pos]
            teacher[f'{kind}_t4'] = np.full_like(teacher[f'{kind}_t6'], np.nan)
        if kind == 'val' and not smoke:
            pos = np.searchsorted(rows_, rows_c)
            crit['cond_t6'] = cx[torch.from_numpy(pos).to(device)].cpu().numpy()
        del lk, px, cx
    stats = {'2_6': conditional_stats(c26, coarse[d6])}
    digest_ = write_table(path, {transition_key(2.0, 6.0): (src2, d6, c26.cpu().numpy())}, TARGETS_SCHEMA,
                          extra={'design': 'D1d', 'round': 1, 'seed': seed, 'build': info, 'conditional_stats': stats,
                                 'seconds': time.time() - started, 'smoke': smoke})
    if smoke:
        log(f'direct tables smoke: {path} ({digest_[:12]}) {json.dumps(clean(stats))[:200]}')
        return
    TEACHERS.mkdir(parents=True, exist_ok=True)
    CRITERIA.mkdir(parents=True, exist_ok=True)
    tp, cp = TEACHERS / f'D1d-r1-s{seed}.npz', CRITERIA / f'D1d-r1-s{seed}.npz'
    np.savez(tp, **teacher)
    sd = train_std()[1]
    np.savez(cp, crit_rows=rows_c, targets_t6=d6, cond_t6=crit['cond_t6'],
             self_t6=conditional_self_term(T(Xr[d6]), torch.from_numpy(crit['cond_t6']).to(device),
                                           torch.from_numpy(sd.reshape(-1).astype(np.float64)).to(device)).cpu().numpy(),
             composition_t6=crit['cond_t6'] @ P2.onehot6(coarse[d6]))
    write_json(tp.with_suffix('.json'), {'utc': now(), 'table_sha256': digest_, 'teacher_sha256': sha(tp),
                                         'criterion_sha256': sha(cp), 'environment': env()})
    log(f'direct tables seed {seed}: {path} ({digest_[:12]}) {json.dumps(clean(stats))[:200]} {time.time() - started:.0f}s')


def gt_identity(g, src2, pool4, d4, d6, pos_d4, Xr, params, device):
    """Identity-model check: with every sample at its source (two identical samples), the D1 kernel and plan code
    reproduce the WOT table."""
    import torch
    eps = float(params['epsilon'])
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(device)      # noqa: E731
    two = lambda rows: T(np.repeat(Xr[rows].astype(np.float64), 2, axis=0))                   # noqa: E731
    Y4, Y6 = T(Xr[d4]), T(Xr[d6])
    b = torch.full((len(d4),), 1.0 / len(d4), dtype=torch.float64, device=device)
    K24, _, _ = model_kernels(two(src2), 2, Y4, eps)
    c24 = rownorm(sinkhorn_kernel(growth_masses(g, src2, device), b, K24, params)[0])
    del K24
    K46c, _, _ = model_kernels(two(d4), 2, Y6, eps)
    c26 = rownorm(c24 @ sinkhorn_kernel(growth_masses(g, d4, device), b, K46c, params)[0])
    del K46c
    K46a, _, _ = model_kernels(two(pool4), 2, Y6, eps)
    c46 = rownorm(sinkhorn_kernel(growth_masses(g, pool4, device), b, K46a, params)[0])
    del K46a
    rec = table_record(wot_table())
    out = {'wot_table_sha256': rec['sha256'], 'max_abs_diff': {}}
    to_view = view_index if 'kept_rows' in SPACE_CFG[SPACE] else (lambda r: r)   # stored rows of a view: view rows
    with np.load(wot_table()) as z:
        for key, mine, src in (('2_4', c24, src2), ('2_6', c26, src2), ('4_6', c46, pool4)):
            if not (np.array_equal(z[f'{key}__source_rows'], to_view(src))
                    and np.array_equal(z[f'{key}__target_rows'], to_view(d4 if key == '2_4' else d6))):
                raise SystemExit(f'identity-model check: {key} rows differ from the WOT table')
            out['max_abs_diff'][key] = float(np.abs(mine.cpu().numpy().astype(np.float32) - z[f'{key}__conditional']).max())
    out['pass'] = all(v <= 1e-6 for v in out['max_abs_diff'].values())
    log(f'identity-model check: {out}')
    return out


# ------------------------------------------------------------------------------------------------ smoke


SMOKE_SIZES = P2.SMOKE_SIZES
SMOKE_BATCH = P2.SMOKE_BATCH


def smoke_table():
    """CPU: a uniform table over 64 drawn training target cells for every transition between the space's times (every
    training source has a row), to exercise a student's per-source term in a smoke run."""
    from cellworldmodel.training.source_ot import TARGETS_SCHEMA, transition_key
    meta = metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    if 'kept_rows' in SPACE_CFG[SPACE]:
        keep = np.zeros(len(t), dtype=bool)
        keep[np.load(SPACE_CFG[SPACE]['kept_rows'])] = True
    else:
        keep = np.ones(len(t), dtype=bool)
    times = sorted(set(t[keep].tolist()))
    rng = np.random.default_rng(0)
    tables = {}
    for i, a in enumerate(times):
        for b in times[i + 1:]:
            src = np.where(np.isclose(t, a) & (split == 'train') & keep)[0]
            tgt = np.sort(rng.choice(np.where(np.isclose(t, b) & (split == 'train') & keep)[0], 64, replace=False))
            tables[transition_key(a, b)] = (src, tgt, np.full((len(src), len(tgt)), 1.0 / len(tgt)))
    path = ROOT / 'scratch' / f'smoke-table-{SPACE}-{time.strftime("%H%M%S")}' / 'uniform.npz'
    write_table(path, tables, TARGETS_SCHEMA, extra={'smoke': True})
    log(f'smoke table {path}: {sorted(tables)}')


def smoke(arm, table=None, seed=0):
    """CPU: two updates of an arm (batch 64, small validation) with the given table and a tiny export; the run's config
    may differ from the reference run's config only in the expected keys."""
    import torch
    base = ROOT / 'scratch' / f'smoke-{arm}-{time.strftime("%H%M%S")}'
    argv = arm_argv(arm, seed, str(base / 'run'), smoke=True)
    if table is not None:
        argv[argv.index('--psrc-targets') + 1] = str(table)
    for flag, value, expect in SMOKE_SIZES:
        P2.setv(argv, flag, value, expect)
    argv += ['--batch-size', str(SMOKE_BATCH)]
    seconds = run_training(argv, base / 'run', {'smoke': arm, 'table': str(table) if table else None})
    export(arm, seed, base / 'run', base / 'export', torch.device('cpu'), smoke=True)
    res = read_json(base / 'run' / 'results.json')
    ref = read_json(PADAPT / 'runs' / 'Sa' / f'seed{seed}' / 'results.json')
    keys = sorted(set(res['cfg']) | set(ref['cfg']))
    cfg_diff = {k: [ref['cfg'].get(k, '<absent>'), res['cfg'].get(k, '<absent>')] for k in keys
                if ref['cfg'].get(k, '<absent>') != res['cfg'].get(k, '<absent>')}
    expected = {'epochs', 'batch_size', 'val_every', 'wdit_stochastic_landscape'}
    if ARMS[arm][0] != 'none':
        expected |= {'lambda_psrc', 'psrc_targets', 'psrc_permute'}
    if arm == 'D1-r1-sink':        # the objective, and the energy-only coordinates key the core then leaves unset
        expected |= {'transport_objective', 'transport_energy_coordinates'}
    if arm == 'D1-r1-nocurl':
        expected |= {'wdit_disable_curl'}
    unexpected = sorted(set(cfg_diff) - expected - {k for k in cfg_diff if k.startswith('validation')})
    steps = [h for h in res['train_history'] if isinstance(h, dict) and 'event' not in h]
    write_json(base / 'smoke.json', {'utc': now(), 'arm': arm, 'table': str(table) if table else None,
                                     'train_seconds': seconds, 'cfg': res['cfg'],
                                     'cfg_diff_vs_padapt_Sa [S-a, this]': cfg_diff, 'unexpected_cfg_keys': unexpected,
                                     'n_params': res['n_params'], 'dataset': res['dataset'],
                                     'representation_dir': res.get('representation_dir'), 'first_steps': steps,
                                     'environment': env()})
    log(f'smoke {arm}: {base}; cfg differences vs S-a: {sorted(cfg_diff)}; unexpected {unexpected}; steps {steps}')
    if unexpected:
        raise SystemExit(f'smoke {arm}: unexpected cfg keys {unexpected}')


def addendum_bound():
    """Check, in the original runs, that the plan of the added items was unchanged; a no-op here.  Other modules replace
    this function with their own, so the calls stay at the same points."""
    return None


def bound():
    """Check, in the original runs, that the pre-registered plan was unchanged; a no-op here.  Other modules replace this
    function with their own, so the calls stay at the same points."""
    return None


# ------------------------------------------------------------------------------------------------ labels


class Classifier(P2.Classifier):
    """The per-source study's cell-type classifier (KNeighborsClassifier(20) on the annotated atlas cells, train-split
    z-scores) in this module's space."""

    def __init__(self, threads):
        from sklearn.neighbors import KNeighborsClassifier
        cf = M()['cf']
        meta = metadata()
        split = meta['split'].astype(str).to_numpy()
        names = meta['cell_type'].astype(str).to_numpy()
        z = rep_array()
        self.mu, self.sd = standardization(z, split)
        with np.load(P2.CF_EVALSET) as ev:
            rows = ev['atlas_main']
        zs = ((z - self.mu) / self.sd).astype(np.float32)
        self.model = KNeighborsClassifier(n_neighbors=cf.N_CLASSIFIER, n_jobs=threads).fit(zs[rows], names[rows])
        self.index = {name: i for i, name in enumerate(cf.CELLTYPES)}
        self.space = SPACE


def export_dir(key):
    d = EXPORTS / key
    rec = read_json(d / 'summary.json')
    for name, digest_ in rec['sha256'].items():
        if sha(d / f'{name}.npz') != digest_:
            raise SystemExit(f'{d}/{name}.npz changed after export')
    return d, rec


def classify(threads):
    """Label every finished export's fate64 and crit64 samples in this space."""
    bound()
    started = time.time()
    test_rows, val_rows = fate_sources()
    meta = metadata()
    with limit_threads(threads):
        clf = None
        for d in sorted(EXPORTS.glob('*')):
            key = d.name
            target = LABELS / f'{key}.npz'
            if target.exists() or not (d / 'summary.json').exists():
                continue
            d, rec = export_dir(key)
            clf = clf or Classifier(threads)
            arrays, within = {}, {}
            with np.load(d / 'fate64.npz') as z:
                if not (np.array_equal(z['test_rows'], test_rows) and np.array_equal(z['val_rows'], val_rows)):
                    raise SystemExit(f'{key}: source rows differ')
                for kk in ('test_t4', 'test_t6', 'val_t4', 'val_t6'):
                    n = len(test_rows) if kk.startswith('test') else len(val_rows)
                    arrays[kk] = clf.labels(z[kk]).reshape(n, K)
                    within[kk] = P2.within_share(z[kk], K, clf.mu, clf.sd)
            with np.load(d / 'crit64.npz') as z:
                if not np.array_equal(z['crit_rows'], crit_rows(meta)):
                    raise SystemExit(f'{key}: criterion rows differ')
                for T_ in ENDPOINTS:
                    arrays[f'crit_t{int(T_)}'] = clf.labels(z[f'crit_t{int(T_)}']).reshape(len(z['crit_rows']), K)
            LABELS.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **arrays)
            write_json(target.with_suffix('.json'), {
                'utc': now(), 'run': key, 'export_sha256': rec['sha256'], 'labels_sha256': sha(target),
                'classifier': {'space': SPACE, 'k': 20, 'atlas': 'atlas_main (88,390)', 'standardization': 'train split'},
                'within_source': within, 'environment': env()})
            log(f'classified {key} {time.time() - started:.0f}s')


def labels_npz(path):
    return P2.labels_npz(path)


def row_keys(name):
    """Seed -> label file of a sampled row of this study."""
    return {s: LABELS / f'{name}-s{s}.npz' for s in SEEDS}


def row_arrays(name, seed):
    lab = labels_npz(row_keys(name)[seed])
    return {k: P2.counts6(lab[k], K) / K for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


def teacher_arrays(name, seed):
    """A teacher row named 'T-<design>-r<round>': the table pipeline of that design and round applied to the test and
    validation sources (descriptive)."""
    design, round_ = name[2:].split('-r')
    path = TEACHERS / f'{design}-r{round_}-s{seed}.npz'
    rec = read_json(path.with_suffix('.json'))
    if sha(path) != rec['teacher_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return {k: z[k] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


def fixed_arrays(name):
    path = OUT / {'WOT': 'wot-diag.npz', 'WOT-tr': 'wot-tr.npz'}[name]
    w = read_json(OUT / 'wot.json')
    if sha(path) != w['wot_diag_sha256' if name == 'WOT' else 'wot_tr_sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as z:
        return {k: z[k] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}


ROWS_NEW = tuple(ARMS)
TEACHER_ROWS = ('T-D1-r1', 'T-D2-r1', 'T-D1-r2', 'T-D1d-r1')
CONTEXT_PA = {'S-a': 'Sa', 'F-a': 'Fa'}                                  # rows of the pretrained-adaptation study
CONTEXT_P2 = {'N2N:L-e': 'L-e'}                                         # population row of the per-source study


def seed_rows(name, T):
    Dm = D()
    if name in ROWS_NEW:
        return [(s, Dm.weinreb_calibrated(row_arrays(name, s), name, T, 'first')) for s, p in row_keys(name).items()
                if p.exists()]
    if name in TEACHER_ROWS:
        design, round_ = name[2:].split('-r')
        out = []
        for s in SEEDS:
            if not (TEACHERS / f'{design}-r{round_}-s{s}.npz').exists():
                continue
            arrays = teacher_arrays(name, s)
            if np.isnan(arrays[f'test_t{int(T)}']).any():
                continue
            out.append((s, Dm.weinreb_calibrated(arrays, name, T, 'first')))
        return out
    if name in CONTEXT_PA:
        return PA.seed_rows(CONTEXT_PA[name], T)
    if name in CONTEXT_P2:
        return P2.seed_rows(CONTEXT_P2[name], T)
    raise SystemExit(f'unknown row {name}')


# ------------------------------------------------------------------------------------------------ scoring

PAIRS = [('D1-r1', 'L-e'), ('D1-r1', 'D1-r1-perm'), ('D1-r2', 'L-e'), ('D1-r2', 'D1-r2-perm'), ('D2-r1', 'L-e'),
         ('D2-r1', 'D2-r1-perm'), ('D1-r2', 'D1-r1'), ('D1-r1', 'D2-r1'), ('D1-r2', 'D2-r1'),
         ('L-e', 'WOT'), ('WOT-tr', 'WOT'),
         ('D1-r1-perm', 'L-e'), ('D1-r2-perm', 'L-e'), ('D2-r1-perm', 'L-e'),
         ('FT-D1-r1', 'D1-r1'), ('FT-D1-r1', 'L-e'), ('FT-D1-r1', 'WOT'),
         ('T-D1-r1', 'L-e'), ('T-D2-r1', 'L-e'), ('T-D1-r2', 'T-D1-r1'), ('T-D1-r1', 'T-D2-r1'),
         ('D1-r1', 'T-D1-r1'), ('D2-r1', 'T-D2-r1'), ('D1-r2', 'T-D1-r2'),
         ('L-e', 'S-a'), ('S-a', 'WOT'), ('F-a', 'S-a'), ('WOT', 'WOT-n2n'), ('WOT', 'WOT-s2a'), ('L-e', 'N2N:L-e')]
PAIRS += [('D1-r1-det', 'D1-r1'), ('D1-r1-det', 'L-e'), ('D1-r1-sink', 'D1-r1'), ('D1-r1-sink', 'L-e'),
          ('D1-r1-nocurl', 'D1-r1'), ('D1-r1-nocurl', 'L-e')]
for _d in ('D1-r1', 'D1-r2', 'D2-r1', 'FT-D1-r1'):
    PAIRS += [(_d, 'WOT'), (_d, 'WOT-tr'), (_d, 'WOT-n2n')]
PAIRS = list(dict.fromkeys(PAIRS))


def per_seed_contrast(per_x, per_y, c):
    """Seed s of X against seed s of Y (a deterministic row pairs with every seed): calibrated and uncalibrated."""
    cf = M()['cf']
    dx, dy = dict(per_x), dict(per_y)
    out = {}
    for s in sorted(k for k in dx if k is not None):
        ry = dy.get(s, dy.get(None))
        if ry is None:
            continue
        out[str(s)] = {kind: cf.paired_clone_test(ry[key] - dx[s][key], c['weights'])['estimate']
                       for kind, key in (('uncal', 's_raw'), ('cal', 's_cal'))}
    return out


def score_endpoint(T):
    Dm = D()
    cf = M()['cf']
    c = Dm.weinreb_context('first', T)
    const = Dm.weinreb_constant(T, 'first')
    rows, scores, pers = {}, {}, {}
    for name in ROWS_NEW + TEACHER_ROWS + tuple(CONTEXT_PA) + tuple(CONTEXT_P2):
        per = seed_rows(name, T)
        if per:
            rows[name], scores[name] = P2.summarize(per, c)
            pers[name] = per
    for name in ('WOT', 'WOT-tr'):
        r = Dm.weinreb_calibrated(fixed_arrays(name), name, T, 'first')
        rows[name], scores[name] = P2.summarize([(None, r)], c)
        pers[name] = [(None, r)]
    arrays, _ = Dm.ot_arrays('W', 'n2n', 'wot')
    r = Dm.weinreb_calibrated(arrays, 'n2n', T, 'first')
    rows['WOT-n2n'], scores['WOT-n2n'] = P2.summarize([(None, r)], c)
    pers['WOT-n2n'] = [(None, r)]
    if SPACE != 's2a':                                       # WOT of the development space as context (stored coupling)
        r = Dm.weinreb_calibrated(PA.ot_arrays('s2a')[0], 's2a', T, 'first')
        rows['WOT-s2a'], scores['WOT-s2a'] = P2.summarize([(None, r)], c)
        pers['WOT-s2a'] = [(None, r)]
    contrasts = {}
    for x, y in PAIRS:
        if x in scores and y in scores:
            contrasts[f'{x} - {y}'] = {k: cf.paired_clone_test(scores[y][k] - scores[x][k], c['weights']) for k in ('uncal', 'cal')}
            if any(s is not None for s, _ in pers[x]):
                contrasts[f'{x} - {y}']['per_seed'] = per_seed_contrast(pers[x], pers[y], c)
    shares = {}
    for row in ROWS_NEW + TEACHER_ROWS:
        if row in scores and 'L-e' in scores and row != 'L-e':
            shares[row] = {k: gap_share(scores, c, k, row) for k in ('uncal', 'cal')}
    return {'endpoint': T, 'n_clones': int(c['n']), 'n_sources': int(len(c['q'])), 'rows': rows, 'contrasts': contrasts,
            'gap_shares_Le_to_WOT': shares, 'calibrated_constant': {'ig': const['ig'], 'tb': const['tb']},
            'observed_clone_mean': D().clone_mean(c['q'], c['pos'], c['n']), 'prior': c['prior_hat'][0]}


def gap_share(scores, c, kind, row):
    """Share of the gap between the population-trained model and WOT (in the space) closed by a row, with its
    percentile interval, and the contrast against the half-gap."""
    cf = M()['cf']
    s_x, s_0, s_w = scores[row][kind], scores['L-e'][kind], scores['WOT'][kind]
    num, den = s_0 - s_x, s_0 - s_w
    n = len(num)
    boot = (c['weights'] @ num / n) / (c['weights'] @ den / n)
    return {'share': float(num.mean() / den.mean()), 'share_ci95': [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            'gap_Le_to_WOT': float(den.mean()), 'closed': float(num.mean()),
            'contrast_vs_half_gap': cf.paired_clone_test(0.5 * (s_0 + s_w) - s_x, c['weights'])}


def three_seed(t):
    """The paired three-seed rule: 'above (established)' when the calibrated interval lies above 0 and every seed's
    estimate is positive, 'below (established)' in the mirror case, otherwise 'not established'."""
    lo, hi = t['cal']['ci95']
    ps = [v['cal'] for v in t.get('per_seed', {}).values()]
    full = len(ps) == len(SEEDS)
    if lo > 0 and full and all(p > 0 for p in ps):
        return 'above (established)'
    if hi < 0 and full and all(p < 0 for p in ps):
        return 'below (established)'
    return 'not established'


def final_round():
    r = 1
    for rr in (2,):
        if all((LABELS / f'{a}-s{s}.npz').exists() for a in (f'D1-r{rr}', f'D1-r{rr}-perm') for s in SEEDS):
            r = rr
    return r


def readings(res, pop):
    cf = M()['cf']
    cell = res['cells']['day6']
    con = cell['contrasts']
    r = final_round()
    d1 = f'D1-r{r}'
    fam = {'Q1': f'{d1} - L-e', 'Q2': f'{d1} - {d1}-perm', 'Q3': 'D2-r1 - L-e', 'Q4': 'D2-r1 - D2-r1-perm'}
    out = {'final_round_D1': r, 'family': fam, 'seeds': {n: cell['rows'].get(n, {}).get('seeds') for n in ROWS_NEW}}
    present = [k for k, name in fam.items() if name in con]
    holm = dict(zip(present, cf.holm(np.array([con[fam[k]]['cal']['p'] for k in present])))) if present else {}
    for key, name in fam.items():
        if name not in con:
            out[key] = {'contrast': name, 'reading': 'not evaluable: a row did not run within the budget'}
            continue
        t = con[name]
        out[key] = {'contrast': name, 'reading': three_seed(t), 'estimate': t['cal']['estimate'], 'ci95': t['cal']['ci95'],
                    'p': t['cal']['p'], 'holm_p': holm.get(key), 'per_seed': {s: v['cal'] for s, v in t.get('per_seed', {}).items()}}
    head = {}
    for d in (d1, 'D2-r1', 'FT-D1-r1'):
        for y in ('WOT', 'WOT-tr', 'L-e', 'WOT-n2n'):
            name = f'{d} - {y}'
            if name in con:
                lo, hi = con[name]['cal']['ci95']
                head[name] = {'estimate': con[name]['cal']['estimate'], 'ci95': [lo, hi],
                              'reading': 'above' if lo > 0 else ('below' if hi < 0 else 'not distinguished'),
                              'per_seed': {s: v['cal'] for s, v in con[name].get('per_seed', {}).items()}}
    out['headline'] = head
    pre = {'P1': 'FT-D1-r1 - D1-r1', 'P2': 'FT-D1-r1 - L-e', 'P3': 'FT-D1-r1 - WOT'}
    out['pretrained'] = {k: ({'contrast': n, 'reading': three_seed(con[n]), 'estimate': con[n]['cal']['estimate'],
                              'ci95': con[n]['cal']['ci95'], 'per_seed': {s: v['cal'] for s, v in con[n].get('per_seed', {}).items()}}
                             if n in con else {'contrast': n, 'reading': 'not evaluable'}) for k, n in pre.items()}
    out['population'] = {row: population_guard(row, pop) for row in (d1, 'D2-r1', 'FT-D1-r1')}
    along = {}
    for label, cell_name, kind in (('uncalibrated day 6', 'day6', 'uncal'), ('calibrated day 4', 'day4', 'cal')):
        cc = res['cells'][cell_name]['contrasts']
        along[label] = {name: {'estimate': cc[name][kind]['estimate'], 'ci95': cc[name][kind]['ci95']}
                        for name in list(fam.values()) + list(head) + list(pre.values()) if name in cc}
    out['alongside'] = along
    return out


# ------------------------------------------------------------------------------------------------ population


def population_guard(row, pop):
    rows = pop['rows']
    a_rows = [rows[f'{row}-s{s}'] for s in SEEDS if f'{row}-s{s}' in rows]
    b_rows = [rows[f'L-e-s{s}'] for s in SEEDS if f'L-e-s{s}' in rows]
    if len(a_rows) < 2 or len(b_rows) < 2:
        return {'reading': 'not evaluable', 'n_seeds': [len(a_rows), len(b_rows)]}
    out = {'n_seeds': [len(a_rows), len(b_rows)]}
    ok = {'pooled': True, 'control_only': True}
    for T_ in ENDPOINTS:
        for metric in ('energy', 'variance_ratio'):
            a = np.array([r[f'own|{T_}'][metric] for r in a_rows])
            b = np.array([r[f'own|{T_}'][metric] for r in b_rows])
            sd_a, sd_b = float(a.std(ddof=1)), float(b.std(ddof=1))
            worse = float(a.mean() - b.mean()) if metric == 'energy' else float(abs(1 - a.mean()) - abs(1 - b.mean()))
            tol = {'pooled': 1.5 * float(np.sqrt((sd_a ** 2 + sd_b ** 2) / 2)), 'control_only': 1.5 * sd_b}
            cell = {'X_mean': float(a.mean()), 'X_sd': sd_a, 'L_e_mean': float(b.mean()), 'L_e_sd': sd_b, 'worse_by': worse}
            for name, value in tol.items():
                cell[f'tol_{name}'] = value
                cell[f'pass_{name}'] = bool(worse <= value)
                ok[name] = ok[name] and cell[f'pass_{name}']
            out[f'{metric}|{T_}'] = cell
    out['pass_pooled'], out['pass_control_only'] = ok['pooled'], ok['control_only']
    return out


# ------------------------------------------------------------------------------------------------ fit criteria


def fit(threads):
    """Lineage-free fit descriptions on the 1,024 validation criterion sources: S_fit (a run's samples against its own
    teacher's criterion conditionals), S_wot (against the WOT conditionals of the space), the round-0 and round-1
    runs against the next round's teacher (how far a round moved), and S_pop (the selected validation energy)."""
    bound()
    with limit_threads(threads):
        z = rep_array()
        sd = train_std()[1]
        path = OUT / 'fit.json'
        res = read_json(path) if path.exists() else {'runs': {}}
        crit_files = {'WOT': OUT / 'criterion-wot.npz', **{p.stem: p for p in sorted(CRITERIA.glob('*.npz'))}}
        caches = {}

        def cache(name):
            if name not in caches:
                with np.load(crit_files[name]) as f:
                    caches[name] = {k: f[k] for k in f.files}
            return caches[name]
        keys = [d.name for d in sorted(EXPORTS.glob('*')) if (d / 'summary.json').exists()]
        for key in keys:
            arm, seed = key.rsplit('-s', 1)
            design, round_, _ = ARMS[arm]
            own = f'{design}-r{round_}-s{seed}' if design in ('D1', 'D2') else None
            targets = {'S_wot': 'WOT', 'S_fit': own}
            if arm == 'L-e':
                targets['S_vs_T-D1-r1'] = f'D1-r1-s{seed}'
                targets['S_vs_T-D2-r1'] = f'D2-r1-s{seed}'
            if arm == 'D1-r1':
                targets['S_vs_T-D1-r2'] = f'D1-r2-s{seed}'
            available = {k: v for k, v in targets.items() if v is not None and v in crit_files}
            if key in res['runs'] and all(k in res['runs'][key] for k in available):
                continue                                     # recomputed when a new teacher's criterion file appears
            d, rec = export_dir(key)
            out = {}
            with np.load(d / 'crit64.npz') as f:
                for label, name in targets.items():
                    if name is None or name not in crit_files:
                        continue
                    cc = cache(name)
                    per = {}
                    for T_ in ENDPOINTS:
                        tag = f't{int(T_)}'
                        if f'cond_{tag}' not in cc:                  # the direct (no day 4) teacher has day 6 only
                            continue
                        dd = P2.energy_distance_per_source(f[f'crit_{tag}'].astype(np.float64), z[cc[f'targets_{tag}']],
                                                           cc[f'cond_{tag}'], cc[f'self_{tag}'], sd)
                        per[tag] = float(dd.mean())
                    out[label] = {'mean': float(np.mean(list(per.values()))), 'per_day': per, 'against': name}
            bv = rec.get('best_validation') or {}
            res['runs'][key] = {**out, 'S_pop': bv.get('best_validation_metric'), 'selected_update': bv.get('epoch')}
            res['utc'] = now()
            write_json(path, res)
            log(f'fit {key}: {json.dumps(clean(res["runs"][key]))[:300]}')
        res['environment'] = env()
        write_json(path, res)


# ------------------------------------------------------------------------------------------------ gates and score


def reference_gate(res):
    """Check that this scorer reproduces the rows that the two earlier studies (pretrained adaptation and per-source
    objective) recorded in their results."""
    worst, checked, missing = 0.0, [], []
    pa = read_json(PADAPT / 'out' / 'results.json')
    p2 = read_json(PSRC2 / 'out' / 'results.json')
    pairs = [('S-a', pa, 'Sa'), ('F-a', pa, 'Fa'), ('WOT' if SPACE == 's2a' else 'WOT-s2a', pa, 'WOT-s2a'),
             ('N2N:L-e', p2, 'L-e'), ('WOT-n2n', p2, 'WOT-n2n')]
    for cell in ('day6', 'day4'):
        for mine_name, prev, their_name in pairs:
            mine, theirs = res['cells'][cell]['rows'].get(mine_name), prev['cells'][cell]['rows'].get(their_name)
            if mine is None or theirs is None:
                missing.append(f'{cell}/{mine_name}')
                continue
            for kind in ('uncal', 'cal'):
                worst = max(worst, abs(mine[kind]['estimate'] - theirs[kind]['estimate']),
                            *(abs(x - y) for x, y in zip(mine[kind]['ci95'], theirs[kind]['ci95'])))
                for a, b in zip(mine['per_seed'], theirs['per_seed']):
                    worst = max(worst, abs(a[kind]['estimate'] - b[kind]['estimate']))
            checked.append(f'{cell}/{mine_name}')
    return {'checked': checked, 'missing': missing, 'max_abs_diff': worst, 'pass': worst <= 1e-9 and not missing}


def config_gate():
    """Check that every finished run's config equals the reference run's config of the seed plus the stochastic
    landscape and the arm's own keys."""
    split = metadata()['split'].astype(str).to_numpy()
    std_hash = hashlib.sha256(np.ascontiguousarray(standardization(rep_array(), split)[1]).tobytes()).hexdigest()
    out = {}
    for path in sorted(RUNS.glob('*/seed*/results.json')):
        arm, seed = path.parent.parent.name, int(path.parent.name[4:])
        r = read_json(path)
        expected = dict(read_json(PADAPT / 'runs' / 'Sa' / f'seed{seed}' / 'results.json')['cfg'])
        if arm != 'D1-r1-det':                               # the deterministic-landscape ablation keeps the default model
            expected['wdit_stochastic_landscape'] = True
        if arm == 'D1-r1-sink':
            expected['transport_objective'] = 'sinkhorn_divergence'
            expected.pop('transport_energy_coordinates', None)   # set by the core for the energy objective only
        if arm == 'D1-r1-nocurl':
            expected['wdit_disable_curl'] = True
        design, round_, permute = ARMS[arm]
        if design != 'none':
            tp = table_path(design, round_, seed)
            expected.update(lambda_psrc=LAMBDA, psrc_permute=permute,
                            psrc_targets={'path': str(tp.resolve()), 'sha256': table_record(tp)['sha256']})
        keys = sorted(set(r['cfg']) | set(expected))
        diff = {k: [expected.get(k, '<absent>'), r['cfg'].get(k, '<absent>')] for k in keys
                if expected.get(k, '<absent>') != r['cfg'].get(k, '<absent>')}
        hist = [h for h in (r.get('train_history') or []) if isinstance(h, dict)]
        init = r.get('init_info') or {}
        out[f'{arm}-s{seed}'] = {
            'cfg_ok': not diff, 'cfg_diff [expected, this]': diff, 'dataset': r['dataset'],
            'representation_dir_ok': r.get('representation_dir') == str(SPACE_CFG[SPACE]['rep_dir']),
            'metric_std_is_space_train_std': std_hash in json.dumps(r.get('provenance') or {}),
            'init_checkpoint': r.get('init_checkpoint'), 'init_match_ratio': init.get('match_ratio'),
            'init_ok': (init_checkpoint(arm, seed) is None and not r.get('init_checkpoint'))
            or (r.get('init_checkpoint') == str(init_checkpoint(arm, seed)) and float(init.get('match_ratio', 0)) >= 1.0),
            'n_params': r['n_params'], 'train_time_s': r['train_time_s'], 'best_validation': r.get('best_validation'),
            'last_logged_update': max((h.get('epoch', 0) for h in hist), default=None),
            'seconds_per_update': r['train_time_s'] / (max((h.get('epoch', 0) for h in hist), default=0) + 1)}
    out['pass'] = all(v['cfg_ok'] and v['representation_dir_ok'] and v['metric_std_is_space_train_std'] and v['init_ok']
                      for v in out.values() if isinstance(v, dict))
    return out


def dispersion():
    """Descriptive dispersion of the sampled rows on the scored test sources and agreement with WOT-tr / WOT."""
    Dm = D()
    out = {}
    wot = {'WOT-tr': fixed_arrays('WOT-tr'), 'WOT': fixed_arrays('WOT')}
    for T_ in ENDPOINTS:
        c = Dm.weinreb_context('first', T_)
        idx = c['sel']['src_index']
        tag = f'test_t{int(T_)}'
        cell = {}
        for name in ROWS_NEW + TEACHER_ROWS:
            per = []
            for s in SEEDS:
                if name in ROWS_NEW:
                    if not row_keys(name)[s].exists():
                        continue
                    arrays = row_arrays(name, s)
                else:
                    design, round_ = name[2:].split('-r')
                    if not (TEACHERS / f'{design}-r{round_}-s{s}.npz').exists():
                        continue
                    arrays = teacher_arrays(name, s)
                arr = arrays[tag][idx]
                cal = Dm.weinreb_calibrated(arrays, name, T_, 'first')['pcal']
                rec = {'seed': s, **P2.composition_measures(arr, cal)}
                for wname, warr in wot.items():
                    rec.update({f'{k}_vs_{wname}': v for k, v in P2.agreement(arr, warr[tag][idx]).items()})
                per.append(rec)
            if per:
                cell[name] = {'per_seed': per, **{k: (float(np.mean([p[k] for p in per])) if all(p[k] is not None for p in per)
                                                      else None) for k in per[0] if k != 'seed'}}
        for name, arrays in wot.items():
            cell[name] = P2.composition_measures(arrays[tag][idx], Dm.weinreb_calibrated(arrays, name, T_, 'first')['pcal'])
        cell['observed clone composition'] = {'entropy_mean': float(P2.entropy(c['q']).mean())}
        out[f'day{int(T_)}'] = cell
    out['within_source_fraction'] = {p.stem: {k: v['within_fraction'] for k, v in read_json(p).get('within_source', {}).items()}
                                     for p in sorted(LABELS.glob('*.json'))}
    return out


def score(tag=None):
    """Every row and contrast at days 6 and 4, the readings and the checks -> OUT/results.json (or results-<tag>.json)
    and a markdown summary next to it."""
    bound()
    started = time.time()
    plan_file = (ROOT / 'r24a' / 'plan.json' if SPACE in R24A_SPACES else ROOT / 'addendum' / 'plan.json' if SPACE in ADDENDUM_SPACES
                 else OUT / 'plan.json')
    res = {'utc': now(), 'plan_sha256': sha(plan_file) if plan_file.exists() else None, 'plan_file': str(plan_file), 'space': SPACE, 'environment': env(),
           'cells': {}}
    res['cells']['day6'] = score_endpoint(6.0)
    res['cells']['day4'] = score_endpoint(4.0)
    pop = read_json(OUT / 'population.json') if (OUT / 'population.json').exists() else {'rows': {}}
    res['readings'] = readings(res, pop)
    res['G_ref'] = reference_gate(res)
    res['G_cfg'] = config_gate()
    res['G_recipe'] = ({'recipe_sha256': sha(OUT / 'recipe.json'), 'pass': read_json(OUT / 'recipe.json')['pass']}
                       if (OUT / 'recipe.json').exists() else None)
    res['GT_wot'] = read_json(OUT / 'wot.json')['GT_wot']
    gt = [read_json(p)['build'].get('GT_D1') for p in sorted(TABLES.glob('D1-r1-s0.json'))]
    res['GT_D1'] = gt[0] if gt else None
    res['G_pop'] = pop.get('G_pop')
    res['dispersion'] = dispersion()
    res['population_rows'] = pop['rows']
    name = 'results.json' if tag is None else f'results-{tag}.json'
    write_json(OUT / name, res)
    (OUT / name.replace('.json', '.md')).write_text(markdown(res))
    log(f'score done {time.time() - started:.0f}s; readings {json.dumps(clean({k: res["readings"][k] for k in ("Q1", "Q2", "Q3", "Q4")}))[:900]}')


def fmt(t, key='estimate'):
    if t is None:
        return 'n/a'
    lo, hi = t['ci95']
    return f'{t[key]:+.3f} [{lo:+.3f}, {hi:+.3f}]'


ROW_LABEL = {'L-e': 'population objective only (stochastic landscape, energy)',
             'D1-r1-det': 'round-1 tables, deterministic landscape', 'D1-r1-sink': 'round-1 tables, Sinkhorn objective',
             'D1-r1': 'D1 round 1 (model-derived transport from the population-trained model)',
             'D1-r1-perm': 'D1 round 1, permuted control',
             'D1-r2': 'D1 round 2 (from round 1)', 'D1-r2-perm': 'D1 round 2, permuted control',
             'D2-r1': 'D2 data-snapped rollouts (from the population-trained model)', 'D2-r1-perm': 'D2, permuted control',
             'FT-D1-r1': 'pretrained model fine-tuned with the D1 round-1 objective',
             'T-D1-r1': 'teacher row of D1 round 1 (table pipeline on the test sources)', 'T-D2-r1': 'teacher row of D2 round 1',
             'T-D1-r2': 'teacher row of D1 round 2', 'WOT': f'WOT in {SPACE} (diagnostics pipeline)',
             'WOT-tr': f'WOT in {SPACE} (training-table pipeline)',
             'S-a': 'default architecture from scratch (pretrained-adaptation study)',
             'F-a': 'pretrained, fine-tuned (pretrained-adaptation study)',
             'N2N:L-e': 'population objective, first encoder space (per-source study)',
             'WOT-n2n': 'WOT in the first encoder space (diagnostics)', 'WOT-s2a': 'WOT in the development space (stored coupling)'}


def markdown(res):
    lines = [f'# Per-source fate without WOT as the teacher (space {SPACE}; Weinreb)', '',
             f'plan sha256 `{str(res["plan_sha256"])[:12]}`, scored {res["utc"]}', '']
    for cell_name in ('day6', 'day4'):
        cell = res['cells'][cell_name]
        lines += [f'## {cell_name}: {cell["n_clones"]} clones, {cell["n_sources"]} sources', '',
                  '| row | seeds | IG uncalibrated | IG calibrated | per-seed calibrated | tb a | assignment value (p) |',
                  '|---|---|---:|---:|---|---|---:|']
        for name, label in ROW_LABEL.items():
            r = cell['rows'].get(name)
            if r is None:
                continue
            ps = ', '.join(f'{p["cal"]["estimate"]:+.3f}' for p in r['per_seed'])
            ta = ', '.join(f'{p["tb"]["a"]:.2f}' for p in r['per_seed'])
            seeds = ','.join(str(s) for s in r['seeds'] if s is not None) or '-'
            lines.append(f'| {label} | {seeds} | {fmt(r["uncal"])} | {fmt(r["cal"])} | {ps} | {ta} | '
                         f'{r["assignment_value"]:+.3f} ({r["p_informative"]:.3f}) |')
        lines += [f'| calibrated constant | - | 0 | {fmt(cell["calibrated_constant"]["ig"])} | | | |', '',
                  '| contrast | uncalibrated | calibrated | per-seed calibrated |', '|---|---:|---:|---|']
        for k, v in cell['contrasts'].items():
            ps = ', '.join(f'{x["cal"]:+.3f}' for x in v.get('per_seed', {}).values())
            lines.append(f'| {k} | {fmt(v["uncal"])} | {fmt(v["cal"])} | {ps} |')
        for row, sh in cell['gap_shares_Le_to_WOT'].items():
            g = sh['cal']
            lines.append(f'| share of the L-e -> WOT gap closed by {row} (cal) | {g["share"]:+.3f} '
                         f'[{g["share_ci95"][0]:+.3f}, {g["share_ci95"][1]:+.3f}] | half-gap contrast {fmt(g["contrast_vs_half_gap"])} | |')
        lines.append('')
    rd = res['readings']
    lines += [f'## Readings (pre-registered; day 6 calibrated; D1 final round {rd["final_round_D1"]})', '']
    for key in ('Q1', 'Q2', 'Q3', 'Q4'):
        v = rd[key]
        lines.append(f'- {key} {v["contrast"]}: {v["reading"]}' + (f' ({fmt(v)}; per seed {v["per_seed"]}; Holm p '
                                                                  f'{v["holm_p"]:.3g})' if 'estimate' in v else ''))
    for name, v in rd['headline'].items():
        lines.append(f'- headline {name}: {v["reading"]} ({fmt(v)})')
    for key, v in rd['pretrained'].items():
        lines.append(f'- pretrained {key} {v["contrast"]}: {v["reading"]}' + (f' ({fmt(v)})' if 'estimate' in v else ''))
    for row, g in rd['population'].items():
        if 'pass_pooled' in g:
            lines.append(f'- population {row} vs L-e: pooled {g["pass_pooled"]}, control-only {g["pass_control_only"]}; '
                         + '; '.join(f'{k} worse by {c["worse_by"]:+.4f} (tol {c["tol_pooled"]:.4f} / {c["tol_control_only"]:.4f})'
                                     for k, c in g.items() if isinstance(c, dict)))
    lines.append('')
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------------------------------------ cell-cycle score (CPU)

# Definition written into the record of the cell-cycle score.
ADDENDUM_R = {
    'R3': {
        'cycle_score': 'per cell: mean over the Tirosh 2016 / Seurat S and G2/M genes (97; mouse symbols, those present) of '
                        'log1p(CP10k) expression z-scored per gene over the training-split cells (the LARRY counts of '
                        'the data repository, processed/larry/counts.h5ad)',
    },
}
WEINREB_H5AD = paths.data('processed', 'larry', 'counts.h5ad')
# Tirosh et al. 2016 / Seurat cc.genes (human symbols; renamed genes listed with their newer names); mouse = capitalized
CC_S = ('MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 MLF1IP CENPU HELLS RFC2 RPA2 NASP RAD51AP1 '
        'GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN DSCC1 BLM CASP8AP2 USP1 CLSPN POLA1 '
        'CHAF1B BRIP1 E2F8').split()
CC_G2M = ('HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 FAM64A PIMREG SMC4 CCNB2 '
          'CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP CDCA3 HN1 JPT1 CDC20 TTK CDC25C KIF2C RANGAP1 NCAPD2 '
          'DLGAP5 CDCA2 CDCA8 ECT2 KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA').split()


def weinreb_expression():
    """log1p(CP10k) of every LARRY cell (the ortholog-mapped counts of the dataset repository) and the gene names;
    rows in the metadata order."""
    import anndata as ad
    import scipy.sparse as sp
    a = ad.read_h5ad(WEINREB_H5AD)
    if a.shape[0] != len(metadata()):
        raise SystemExit('expression rows differ from the metadata')
    x = sp.csr_matrix(a.X, dtype=np.float32)
    total = np.asarray(x.sum(1)).ravel()
    scale = np.divide(1e4, total, out=np.zeros_like(total, dtype=np.float64), where=total > 0)
    xn = sp.diags(scale.astype(np.float32)) @ x
    xn.data = np.log1p(xn.data)
    return x, xn.tocsr(), [str(g) for g in a.var_names]


def cycle_stage(threads):
    """Cell-cycle score per cell: mean over the S and G2/M genes present of log1p(CP10k) z-scored per gene over the
    training-split cells -> OUT/cycle.npz and a JSON record of the genes found."""
    addendum_bound()
    path = OUT / 'cycle.npz'
    if path.exists():
        raise SystemExit(f'{path} exists')
    with limit_threads(threads):
        _, xn, genes = weinreb_expression()
        split = metadata()['split'].astype(str).to_numpy()
        index = {g: i for i, g in enumerate(genes)}
        want = {'S': CC_S, 'G2M': CC_G2M}
        found = {k: sorted({index[g.capitalize()] for g in v if g.capitalize() in index}) for k, v in want.items()}
        cols = sorted(set(found['S']) | set(found['G2M']))
        sub = xn[:, cols].toarray().astype(np.float64)
        train = split == 'train'
        mu, sd = sub[train].mean(0), np.maximum(sub[train].std(0), 1e-6)
        z = (sub - mu) / sd
        score = z.mean(1)
        pos = {c: i for i, c in enumerate(cols)}
        s_score = z[:, [pos[c] for c in found['S']]].mean(1)
        g_score = z[:, [pos[c] for c in found['G2M']]].mean(1)
    np.savez(path, cycle=score, s_score=s_score, g2m_score=g_score, gene_cols=np.array(cols))
    write_json(path.with_suffix('.json'), {'utc': now(), 'sha256': sha(path), 'definition': ADDENDUM_R['R3']['cycle_score'],
                                           'genes_found': {k: [genes[i] for i in v] for k, v in found.items()},
                                           'n_found': {k: len(v) for k, v in found.items()},
                                           'missing': {k: [g for g in v if g.capitalize() not in index] for k, v in want.items()},
                                           'environment': env()})
    log(f'cycle score: {len(cols)} genes; train mean {score[train].mean():.3f} sd {score[train].std():.3f}')


def cycle_array():
    path = OUT / 'cycle.npz'
    if sha(path) != read_json(path.with_suffix('.json'))['sha256']:
        raise SystemExit('cycle.npz changed')
    with np.load(path) as z:
        return z['cycle']
