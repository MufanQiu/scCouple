#!/usr/bin/env python3
"""Population forecasting with the pretrained dynamics model: states, pretraining, fine-tuning, baselines, scoring.

Every evaluation study is encoded once with the shared encoder (the count-splitting encoder trained on the corpus plus
the evaluation studies' unlabeled non-test cells, codec ``n2nxe128``); every method, baseline and reference reads these
states, and no task adapts the encoder.  Each stage reruns an accepted code path and changes only the representation
space (and, for LARRY, the training pool).  Labels in file names and tables: s2xe = the shared space (codec n2nxe128),
PT-SL-s2xe+ = the pretrained model, E-S-s2xe = the model trained from scratch.  Stages, in the order they run (CPU
unless marked GPU):

  setup          work directories and the link to the encoder's latents of the evaluation cells (read by cache and pool)
  cache          the latent caches of the dynamics corpus in the shared space: the snapshot-baseline pipeline's cache
                 (the six time-series studies of the base corpus) -> the space setup's stage2-extra (+ one scLTdb
                 study) -> the dynamics corpus cache's verify-encoder and build (+ a second scLTdb study)
  reps           the states of LARRY, Veres and ZESTA (all cells, all splits) with the shared encoder
  pool           the representation root of every later stage: LARRY as a derived view whose train split is the
                 encoder corpus's LARRY cells (84,219) and whose val split has no cell of an excluded clone and no
                 technical-duplicate partner of a test-split, test-clone or excluded-clone cell (test split unchanged);
                 Veres and ZESTA unchanged
  split          the snapshot baselines' split data of each benchmark from the representation root
  pretrain-plan  the pretraining command: the accepted temporal pretraining command with only --latent-cache-dir (the
                 shared-space cache), --catalog-dir and --transition-index-dir (the catalog and the transition index the
                 cache stage writes next to it, byte-identical to the accepted ones) and --output-dir changed; data
                 parallel on 2 GPUs
  pretrain-job   GPU: the planned command under torchrun, from the newest resumable checkpoint if an earlier job stopped;
                 the last chunk writes completion.json and PRETRAINED_READY
  finetune-plan / finetune-job / finetune-select
                 GPU: the fine-tunes of the pretrained model and of the model trained from scratch (learning rate chosen
                 on validation with seed 0, full budget without early stopping, checkpoint with the best validation
                 energy, extra checkpoints at 250 / 500 / 1,000 / 2,000 updates), the LARRY day-4 data-amount runs and
                 the held-out time-point folds
  baseline-argv / baseline-job / baseline-batch / rescue-baseline
                 the snapshot baselines with their accepted commands in the shared space
  joint / references / readings / budget-score / fixed-budget-export / contraction
                 the joint scoring of every method and reference, the readings, the fixed-budget check and the
                 variance-scaling control
  fold-views / fold-split / heldout-batch / heldout-baseline-job / fold-rescue / fold-score / r22-score / r6-export /
  r6-score / wave2-readings / pooled-test / wave3-readings
                 the held-out time points: one fold per held-out time, its baselines, its scoring and the readings
  output-adapter / oa-submit
                 GPU: frozen backbones with a trained output adapter, one chain of steps per benchmark

Paths: $S2XE_DYN (default <work>/forecasting); the shared space's root is space/.  Run with the checkout and its src/ on
PYTHONPATH.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

WORK = paths.repo()
DYN = Path(os.environ.get('S2XE_DYN', str(paths.work('forecasting'))))
BASE = paths.work('earlier_runs')                 # outputs of earlier runs that this repository does not regenerate
PY = Path(sys.executable)
S2X_ROOT = paths.work('encoder/expanded_corpus')  # the earlier encoder space (its checkpoint path is passed to children)
PRETRAIN_V1 = BASE / 'perf1002_pretrain-v1'       # the accepted pretraining and fine-tuning commands (plan files)
A1 = paths.work('encoder/shared')                 # the shared encoder: checkpoint, corpus pack, latents of the cells

ARMS = ('s2xe',)
SPACE = {'s2xe': DYN / 'space'}
CODEC = {'s2xe': 'n2nxe128'}
CKPT = {'s2xe': (A1 / 'codec' / 'ckpt' / 's2xe.pt', '48667e6b8a1729ef18711c507812a29b7d86c353ed7624276277f3eb1aa74877'),
        's2x': (S2X_ROOT / 'codec' / 'ckpt' / 's2x.pt', '8adc1b8f08b832ed6ad678ae22944f60e84c092658c0762fc36bfb832a88660a')}
PHASE1_LATENT = {'s2xe': A1 / 'encv2' / 'out' / 'latent' / 's2xe'}         # the encoder's latents of the evaluation cells
REP = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}
BENCHES = tuple(REP)
# LARRY training pool: the encoder corpus's LARRY leaf, and the rule that built it
A1_PACK = A1 / 'codec' / 'data' / 'corpus'
W_LEAF = 'eval:Weinreb_2020'
W_LEAF_GID0 = 2 * 10 ** 10                     # encoder corpus: a new leaf's global_cell_id = 2e10 + target no. * 1e7 + row
CF_EVALSET = paths.work('fate', 'clone_fate_metrics') / 'evalset.npz'
DUP = paths.work('states/technical_duplicates', 'out')
SCVI_REPS = BASE / 'matched_preprocessing_v1' / 'representations'
LATENT_TOL = 1e-4                              # the tolerance of the reused scripts' cache and encoder checks
ESTABLISHED_RULE = ('three-seed paired difference, t 95 % interval (df 2); established = the interval excludes 0 and all '
                    'three per-seed differences have one sign; reported with the point estimate and the one-sided p')


def log(msg):
    print(f'[forecasting {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=str) + '\n')
    tmp.replace(path)


def threads():
    return os.environ.get('OMP_NUM_THREADS', '8')


def check_ckpt(arm):
    from experiments.common import weights
    path, expected = CKPT[arm]
    got = sha(path)
    if not weights.same_weights(path, expected):
        raise SystemExit(f'{path}: sha256 {got} differs from the recorded {expected} and its state dict is not '
                         f'the one that digest names')
    return {'path': str(path), 'sha256': got}


def child_env(arm, **extra):
    """The CPU environment of the encoder and snapshot-baseline scripts for one space."""
    root = SPACE[arm]
    t = threads()
    env = dict(os.environ, PYTHONPATH=f'{WORK / "src"}:{WORK}', OMP_NUM_THREADS=t, MKL_NUM_THREADS=t,
               OPENBLAS_NUM_THREADS=t, NUMPY_MADVISE_HUGEPAGE='0', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
               CUDA_VISIBLE_DEVICES='', ENCV2_ROOT=str(root / 'encv2'), CWM_BOTTLENECK_ROOT=str(root / 'encv2'),
               S2X_CKPT=str(CKPT['s2x'][0]), S2XE_CKPT=str(CKPT['s2xe'][0]))
    env.pop('S2X_ROOT', None)                                  # the earlier space's files: the space setup's defaults
    env.update({k: str(v) for k, v in extra.items()})
    return env


def run(argv, env, log_path):
    log(f'run: {shlex.join(str(a) for a in argv)}')
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(log_path, 'a') as handle:
        handle.write(f'\n# {now()} {shlex.join(str(a) for a in argv)}\n')
        handle.flush()
        res = subprocess.run([str(a) for a in argv], cwd=WORK, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if res.returncode:
        raise SystemExit(f'command failed ({res.returncode}); see {log_path}')
    return round(time.time() - started, 1)


# ------------------------------------------------------------------------------------------------ setup


def stage_setup(args):
    """Work directories of the shared space and the link to the encoder's latents of the evaluation cells."""
    for arm in ARMS:
        root = SPACE[arm]
        for d in ('encv2/out/latent', 'stage2', 'logs'):
            (root / d).mkdir(parents=True, exist_ok=True)
        link = root / 'encv2' / 'out' / 'latent' / arm
        if not link.exists():
            link.symlink_to(PHASE1_LATENT[arm], target_is_directory=True)
        log(f'{arm}: {root}; encoder latents {link} -> {link.resolve()}')
    (DYN / 'logs').mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------------------------------------ cache


def stage_cache(args):
    """The three cache builders, in order, for the shared space (each skips when its output exists): the base corpus's
    time-series studies, then the first added scLTdb study (x1), then the second (x2) with the encoder check."""
    arm = args.arm
    root = SPACE[arm]
    rec = {'utc': now(), 'arm': arm, 'checkpoint': check_ckpt(arm), 'codec': CODEC[arm], 'root': str(root),
           'runtime_head': subprocess.run(['git', '-C', str(WORK), 'rev-parse', 'HEAD'], capture_output=True,
                                          text=True).stdout.strip(),
           'core_head': subprocess.run(['git', '-C', str(WORK / 'src' / 'cellworldmodel'), 'rev-parse', 'HEAD'],
                                       capture_output=True, text=True).stdout.strip(), 'seconds': {}}
    logs = root / 'logs'
    main = root / 'encv2' / 'p2' / 'cache' / f'{arm}_corpus'
    if not (main / 'manifest.json').exists():
        rec['seconds']['main'] = run([PY, paths.repo('experiments', 'baselines', 'snapshot_baselines_pipeline.py'), 'cache',
                                      '--arm', arm, '--device', 'cpu', '--threads', threads()], child_env(arm),
                                     logs / 'cache-main.log')
    x1 = root / 'stage2'
    if not (x1 / 'transitions_x1' / 'transition_index.parquet').exists():
        rec['seconds']['x1'] = run([PY, paths.repo('experiments', 'states', 'space_setup.py'), 'stage2-extra', '--device',
                                    'cpu', '--codec-arm', arm], child_env(arm, S2X_STAGE2_ROOT=x1), logs / 'cache-x1.log')
    x2 = root / 'stage2_x2'
    env2 = child_env(arm, X2_OUT=x2, X2_X1_STAGE2=x1, X2_CODEC=CODEC[arm])
    if not (x2 / 'verify-encoder.json').exists():
        rec['seconds']['x2-verify'] = run([PY, paths.repo('experiments', 'pretraining', 'dynamics_corpus_cache.py'),
                                           'verify-encoder'], env2, logs / 'cache-x2.log')
    if not (x2 / 'x2.json').exists():
        rec['seconds']['x2'] = run([PY, paths.repo('experiments', 'pretraining', 'dynamics_corpus_cache.py'), 'build'], env2,
                                   logs / 'cache-x2.log')
    write_json(root / f'cache-{now().replace(":", "")}.json', rec)
    log(f'{arm} caches built: {json.dumps(rec["seconds"])}')


# ------------------------------------------------------------------------------------------------ representations


def tier1_reps():
    """The study encoder (imported after CWM_TIER1_WORKSPACE is set; the fine-tuning helpers read it at import)."""
    from experiments.states import encode_studies as reps_mod
    return reps_mod


def full_reps_root(arm):
    return SPACE[arm] / 'full' / 'reps' / CODEC[arm]


def stage_reps(args):
    """The states of the three time-course benchmarks with the shared encoder, all cells and splits."""
    from cellworldmodel.foundation.codec import build_codec
    from experiments.common.weights import encoder_checkpoint, gene_vocabulary, same_codec_checkpoint
    arm = args.arm
    check_ckpt(arm)
    os.environ['CWM_TIER1_WORKSPACE'] = str(SPACE[arm] / 'full')
    R = tier1_reps()
    codec = build_codec(CODEC[arm], device='cpu', checkpoint=encoder_checkpoint(), gene_vocab=gene_vocabulary())
    if not same_codec_checkpoint(codec.identity(), CKPT[arm][1]):
        raise SystemExit('the registered checkpoint differs')
    spec = {'name': CODEC[arm], 'options': {}, 'key': CODEC[arm]}
    rec = R.build(codec, spec, full_reps_root(arm), names=tuple(REP.values()), compare=False)
    write_json(full_reps_root(arm) / 'build-record.json', rec)
    log(f'{arm} reps built under {full_reps_root(arm)}')


# ------------------------------------------------------------------------------------------------ LARRY pool view


def pool_root():
    """The representation root of every later stage in the shared space (CWM_TIER1_WORKSPACE = space/tier1ws)."""
    return SPACE['s2xe'] / 'tier1ws' / 'reps' / CODEC['s2xe']


def weinreb_leaf_rows(n_rows):
    """Rows (in the LARRY export order = the count-splitting codec's LARRY target pack order) of the encoder corpus's
    LARRY leaf, read from the corpus pack and checked against its recorded count and digest."""
    pk = read_json(A1_PACK / 'pack.json')
    code = int(pk['leaf_code'][W_LEAF])
    with np.load(A1_PACK / 'train_meta.npz') as z:
        gid = z['global_cell_id'][z['leaf'] == code].astype(np.int64)
    rows = np.sort(gid - W_LEAF_GID0)
    dedup = pk['amendment_1_dedup']
    if rows.min() < 0 or rows.max() >= n_rows or len(np.unique(rows)) != len(rows):
        raise SystemExit('leaf ids are not rows of the LARRY export')
    if len(rows) != int(dedup['fit_cells_after']):
        raise SystemExit(f'{len(rows)} leaf cells, the pack records {dedup["fit_cells_after"]}')
    os.environ.setdefault('CODEC_ROOT', str(paths.work('encoder', 'base_codec')))
    from experiments.encoder import count_splitting_codec as c1
    digest = c1.digest(rows)
    if digest != dedup['fit_digest_after']:
        raise SystemExit(f'leaf digest {digest} differs from the pack record {dedup["fit_digest_after"]}')
    return rows, {'pack': str(A1_PACK / 'pack.json'), 'pack_sha256': sha(A1_PACK / 'pack.json'), 'leaf': W_LEAF,
                  'n': int(len(rows)), 'digest': digest, 'removed_by_amendment_1': int(dedup['removed']),
                  'removed_by_reason': dedup['removed_by_reason']}


def val_exclusions(meta):
    """The encoder corpus's removal rule for LARRY applied to the val split: drop every val cell of an excluded clone
    (every clone with a test-split day-2 cell; the day-6 and day-4 test clones are among them) and every val cell whose
    within-group technical-duplicate partner (pairs.npz category W) is a test-split, test-clone or excluded-clone
    cell."""
    split = meta['split'].astype(str).to_numpy()
    n = len(split)
    with np.load(CF_EVALSET) as ev:
        clone_of, excl, src = ev['clone_of'], ev['exclusion_clones'], ev['source_rows']
        desc = {T: ev[f'desc_t{T}'] for T in (6, 4)}
    if len(clone_of) != n:
        raise SystemExit(f'evalset has {len(clone_of)} rows, the LARRY export {n}')
    tclones = {}
    for T in (6, 4):
        cl = np.unique(clone_of[src])
        tclones[T] = cl[desc[T][cl].sum(1) >= 2]
    if (len(tclones[6]), len(tclones[4])) != (230, 283):
        raise SystemExit(f'test clones {len(tclones[6])} / {len(tclones[4])}, expected 230 / 283')
    barcoded = clone_of >= 0
    is_test = split == 'test'
    is_tclone = barcoded & np.isin(clone_of, np.union1d(tclones[6], tclones[4]))
    is_excl = barcoded & np.isin(clone_of, excl)
    target = is_test | is_tclone | is_excl
    pj = read_json(DUP / 'pairs.json')
    if not pj.get('pass'):
        raise SystemExit('the technical-duplicate pairs.json did not pass its checks')
    with np.load(DUP / 'pairs.npz') as z:
        pi, pjx, cat = z['i'], z['j'], z['cat']
    w = cat == list(pj['categories']).index('W')
    a, b = pi[w].astype(np.int64), pjx[w].astype(np.int64)
    is_val = split == 'val'
    partner = np.zeros(n, bool)
    for x, y in ((a, b), (b, a)):
        hit = is_val[x] & target[y]
        partner[x[hit]] = True
    drop = is_val & (is_excl | is_tclone | partner)
    rec = {'val_cells': int(is_val.sum()), 'dropped': int(drop.sum()),
           'dropped_excluded_clone': int((is_val & is_excl).sum()), 'dropped_test_clone': int((is_val & is_tclone).sum()),
           'dropped_partner_of_target': int((is_val & partner).sum()),
           'dropped_partner_only': int((is_val & partner & ~is_excl & ~is_tclone).sum()),
           'excluded_clones': int(len(excl)), 'test_clones': {'day6': int(len(tclones[6])), 'day4': int(len(tclones[4]))},
           'within_group_pairs': int(w.sum()),
           'files': {'evalset': str(CF_EVALSET), 'evalset_sha256': sha(CF_EVALSET),
                     'pairs.npz': sha(DUP / 'pairs.npz'), 'pairs.json': sha(DUP / 'pairs.json')},
           'rule': val_exclusions.__doc__}
    return drop, rec, {'is_excl': is_excl, 'is_tclone': is_tclone, 'target': target, 'pairs': (a, b)}


def train_statistics(z, meta):
    """Train-split mean / std, as the held-out time-point views, the output adapter and the unified evaluator compute
    them."""
    train = np.flatnonzero(meta['split'].astype(str).to_numpy() == 'train')
    mean = z[train].mean(axis=0, keepdims=True).astype(np.float32)
    std = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    return mean, std


def stage_pool(args):
    """The representation root of the shared space: weinreb = the pool view of the full LARRY representation (the
    layout of the held-out time-point views: both latent keys, parent row ids, the view's own metric standardization,
    the parent manifest plus a derived_view block); veres and zestaspatial = links to the full representations (no
    clones, no pool rule)."""
    import pandas as pd
    full, root = full_reps_root('s2xe'), pool_root()
    view = root / 'weinreb'
    if view.exists():
        raise SystemExit(f'{view} exists; the view is written once')
    parent = full / 'weinreb'
    meta = pd.read_csv(parent / 'metadata.tsv', sep='\t')
    if sha(parent / 'metadata.tsv') != sha(SCVI_REPS / 'weinreb' / 'metadata.tsv'):
        raise SystemExit('the LARRY metadata differs from the accepted export')
    with np.load(parent / 'representations.npz') as archive:
        arrays = {k: archive[k] for k in archive.files}
    if sorted(arrays) != ['latent', 'scvi128']:
        raise SystemExit(f'unexpected arrays {sorted(arrays)}')
    # row order of the export = the LARRY target pack's (the order the encoder corpus's leaf ids refer to): the export's
    # latents equal the encoder's latents of the LARRY target pack
    with np.load(PHASE1_LATENT['s2xe'] / 'W.npz') as z:
        ph1 = z['z']
    order_diff = float(np.abs(arrays['scvi128'].astype(np.float64) - ph1).max())
    if ph1.shape != arrays['scvi128'].shape or order_diff > LATENT_TOL:
        raise SystemExit(f'the LARRY export is not in the target pack order (max diff {order_diff})')
    split = meta['split'].astype(str).to_numpy()
    leaf, leaf_rec = weinreb_leaf_rows(len(meta))
    if not (split[leaf] == 'train').all():
        raise SystemExit('a leaf cell is not a train-split cell')
    drop_val, val_rec, sets = val_exclusions(meta)
    keep_train = np.zeros(len(meta), bool)
    keep_train[leaf] = True
    keep = np.flatnonzero(keep_train | ((split == 'val') & ~drop_val) | (split == 'test'))
    view.mkdir(parents=True)
    np.savez(view / 'representations.npz', **{k: a[keep] for k, a in arrays.items()})
    view_meta = meta.iloc[keep].reset_index(drop=True)
    view_meta.to_csv(view / 'metadata.tsv', sep='\t', index=False)
    np.savez_compressed(view / 'parent_row_ids.npz', parent_row_ids=keep)
    mean, std = train_statistics(arrays['scvi128'][keep].astype(np.float32), view_meta)
    np.savez(view / 'metric_standardization.npz', mean=mean[0], std=std[0])
    manifest = read_json(parent / 'split_manifest.json')
    if 'produced_files' in manifest:
        raise SystemExit(f'{parent}: a manifest with produced_files needs them rewritten (not implemented)')
    manifest['derived_view'] = {
        'purpose': ('LARRY training pool of the forecasting benchmarks: train split = the encoder corpus\'s LARRY '
                    'leaf; val split without cells of excluded clones and without '
                    'technical-duplicate partners of test-split, test-clone or excluded-clone cells; test split unchanged'),
        'parent_dir': str(parent),
        'parent_sha256': {name: sha(parent / name) for name in ('representations.npz', 'metadata.tsv', 'split_manifest.json')},
        'rows': int(len(keep)), 'parent_rows': int(len(meta)), 'train_leaf': leaf_rec, 'val_rule': val_rec,
        'script': str(Path(__file__).resolve()), 'script_sha256': sha(__file__)}
    (view / 'split_manifest.json').write_text(json.dumps(manifest, indent=2, default=str) + '\n')
    # checks
    vsplit = view_meta['split'].astype(str).to_numpy()
    test_parent = np.flatnonzero(split == 'test')
    assert np.array_equal(keep[vsplit == 'test'], test_parent), 'test rows changed'
    assert np.array_equal(keep[vsplit == 'train'], leaf), 'train rows are not the leaf'
    kept_val = keep[vsplit == 'val']
    a, b = sets['pairs']
    kv = np.zeros(len(meta), bool)
    kv[kept_val] = True
    kt = np.zeros(len(meta), bool)
    kt[keep[vsplit != 'test']] = True
    checks = {
        'test_rows_equal_parent': True, 'train_rows_equal_leaf': True,
        'kept_val_in_excluded_clone': int(sets['is_excl'][kept_val].sum()),
        'kept_val_in_test_clone': int(sets['is_tclone'][kept_val].sum()),
        'kept_train_or_val_with_target_partner': int(sum(int((kt[x] & sets['target'][y]).sum()) for x, y in ((a, b), (b, a)))),
        'kept_train_or_val_in_excluded_clone': int(sets['is_excl'][kt].sum()),
        'counts_parent': {str(k): v for k, v in pd.crosstab(meta['time'], meta['split']).to_dict(orient='index').items()},
        'counts_view': {str(k): v for k, v in pd.crosstab(view_meta['time'], view_meta['split']).to_dict(orient='index').items()},
        'row_order_vs_w_target_pack_max_abs': order_diff}
    if checks['kept_val_in_excluded_clone'] or checks['kept_val_in_test_clone'] or \
            checks['kept_train_or_val_with_target_partner'] or checks['kept_train_or_val_in_excluded_clone']:
        raise SystemExit(f'pool view checks failed: {checks}')
    full_mean, full_std = train_statistics(arrays['scvi128'].astype(np.float32), meta)
    checks['train_statistics_max_abs_change_vs_full'] = {'mean': float(np.abs(mean - full_mean).max()),
                                                         'std': float(np.abs(std - full_std).max())}
    for name in ('veres', 'zestaspatial'):
        link = root / name
        if not link.exists():
            link.symlink_to(full / name, target_is_directory=True)
    rec = {'utc': now(), 'root': str(root), 'weinreb_view': str(view),
           'view_sha256': {p.name: sha(p) for p in sorted(view.iterdir())},
           'links': {name: str((root / name).resolve()) for name in ('veres', 'zestaspatial')},
           'train_leaf': leaf_rec, 'val_rule': {k: v for k, v in val_rec.items() if k != 'rule'}, 'checks': checks}
    write_json(root / 'pool-view.json', rec)
    write_json(DYN / 'gates' / 'pool-view.json', rec)
    log(f'pool view: {json.dumps(checks["counts_view"])}; val {json.dumps({k: v for k, v in val_rec.items() if k.startswith("dropped")})}')


# ------------------------------------------------------------------------------------------------ baseline split data


def stage_split(args):
    """The snapshot-baseline pipeline's split stage (the split-data export of each benchmark with the accepted export
    statistics) from the pool root of the shared space."""
    arm = args.arm
    t1 = SPACE[arm] / 'tier1ws'
    run([PY, paths.repo('experiments', 'baselines', 'snapshot_baselines_pipeline.py'), 'split', '--arm', arm, '--bench',
         *BENCHES], child_env(arm, CWM_TIER1_WORKSPACE=t1), SPACE[arm] / 'logs' / 'split.log')


# ------------------------------------------------------------------------------------------------ pretraining

PT_ARM = 'PT-SL-s2xe+'                          # the pretrained model (accepted pretraining recipe, shared space)
PT_SOURCE = PRETRAIN_V1 / 'pretrain' / 'PT-SL-s2xp'   # the accepted pretraining run (its model initializes the fine-tunes)
# sha256 of the accepted pretraining run's plan and model, recorded in the new plan as the source of the command
PT_SOURCE_PLAN_SHA = '6dca0dc76289aebab9cd19f6514ae49b1856dd98217d03f1c680375a5841ff77'
PT_SOURCE_MODEL_SHA = '3fd2928573904072f315870cd18cb6bd9cc9526b72f3cb362ac1c9209d129c92'
PT_DIR = DYN / 'pretrain' / PT_ARM
STAGE2 = paths.work()


def option(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


def replace_flag(argv, flag, value):
    if argv.count(flag) != 1:
        raise SystemExit(f'{flag} must appear exactly once')
    argv[argv.index(flag) + 1] = str(value)


def git_head(path):
    return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                          check=True).stdout.strip()


def stage_pretrain_plan(args):
    """plan.json + binding.json of the pretrained model: the accepted pretraining command with four paths replaced (the
    latent cache, the catalog and the transition index of the shared space, and the output directory)."""
    plan_path, bind_path = PT_DIR / 'plan.json', PT_DIR / 'binding.json'
    if bind_path.exists():
        raise SystemExit(f'{bind_path} exists')
    from experiments.forecasting import accepted_commands
    src = accepted_commands.pretraining_plan()          # the accepted command (explicit list in accepted_commands)
    argv = list(src['command'])
    accepted = list(argv)
    cache = SPACE['s2xe'] / 'stage2_x2' / 'cache_x2'
    catalog, transitions = SPACE['s2xe'] / 'stage2_x2' / 'catalog_x2', SPACE['s2xe'] / 'stage2_x2' / 'transitions_x2'
    directory = PT_DIR / 'dyn_steps28400'
    replace_flag(argv, '--latent-cache-dir', cache)
    replace_flag(argv, '--output-dir', directory)
    for flag in ('--catalog-dir', '--transition-index-dir'):
        if not option(argv, flag).startswith(str(PRETRAIN_V1 / 'a3x' / 'stage2_x2')):
            raise SystemExit(f'{flag}: unexpected {option(argv, flag)}')
    replace_flag(argv, '--catalog-dir', catalog)                 # the cache stage's catalog and transition index
    replace_flag(argv, '--transition-index-dir', transitions)
    plan = {
        'schema': 'pretraining-plan-v1', 'arm': PT_ARM, 'created_utc': now(),
        'definition': ('the accepted temporal pretraining command in the shared space: only --latent-cache-dir (the x2 '
                       'cache of the shared space: the same cells, splits, times and layout as the accepted cache, encoded '
                       'with the shared encoder), --catalog-dir and --transition-index-dir (the catalog and the '
                       'transition index that the cache stage writes next to that cache, byte-identical to the '
                       'accepted ones) and --output-dir changed. 28,400 updates, batch 1,024 x K 8, AdamW lr 3e-4, '
                       'seed 0, energy objective, horizon cap 19, data parallel on 2 GPUs, resumable checkpoints every '
                       '2,000 updates'),
        'command': argv, 'directory': str(directory), 'launch': {'nproc_per_node': 2},
        'source': {'plan': str(accepted_commands.ACCEPTED_FILE), 'plan_sha256': PT_SOURCE_PLAN_SHA,
                   'command_sha256': sha(accepted_commands.ACCEPTED_FILE), 'model_sha256': PT_SOURCE_MODEL_SHA,
                   'launch': src.get('launch')},
        'edits': {'--latent-cache-dir': [option(accepted, '--latent-cache-dir'), str(cache)],
                  '--catalog-dir': [option(accepted, '--catalog-dir'), str(catalog)],
                  '--transition-index-dir': [option(accepted, '--transition-index-dir'), str(transitions)],
                  '--output-dir': [option(accepted, '--output-dir'), str(directory)]},
        'cache': {'manifest_sha256': sha(cache / 'manifest.json'), 'index_sha256': sha(cache / 'index.parquet'),
                  'encoder': check_ckpt('s2xe')},
        'launch_note': ('chunks of 3,550 updates (--stop-at-step, then --resume-from the newest resumable checkpoint; '
                        'the chunks equal the uninterrupted run), one 2-GPU job per chunk with a 4 h limit; a stopped job is '
                        'continued by the next from its newest checkpoint; 16 GB of host memory per GPU is enough (chunks '
                        'peaked at 6.1-7.7 GB); on 80 GB or 96 GB cards without activation checkpointing (66 GiB per GPU); '
                        'on a GPU under 80 GB (48 GB cards) the job appends --wdit-activation-checkpointing, the memory-only '
                        'option (not in train_cfg nor in the resume signature; the losses are equal value by value with and '
                        'without it; 60 updates on two 48 GB cards peaked at 44,376 MiB of 49,140 per card)'),
        'memory_option_rule': {'min_gpu_memory_mib_without_checkpointing': 80000,
                               'flag_below': '--wdit-activation-checkpointing'},
        'chunk_steps': 3550,
        'launch_environment': {'NCCL_P2P_DISABLE': '1',
                               'why': ('two-GPU data parallel timed out in NCCL on PCIe-only cards at the first '
                                       'broadcast; P2P off is the standard fix for PCIe-only cards; set for every chunk on '
                                       'any GPU type (only the allreduce transport changes; float differences from '
                                       'hardware or transport are recorded, not treated as failures)'),
                               'check': 'two-GPU run of 60 updates on 48 GB cards with this setting: exit 0'},
        'code': {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')}}
    PT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(plan_path, plan)
    write_json(bind_path, {'plan_sha256': sha(plan_path), 'utc': now()})
    write_json(PT_DIR / 'command.json', argv)
    log(f'bound {plan_path} {sha(plan_path)}')


def pretrain_resume_point(directory):
    """The newest resumable checkpoint of an earlier job of this run (None before the first job)."""
    steps = sorted(int(p.stem.split('_')[-1]) for p in Path(directory).glob('checkpoint_step_*.pt'))
    return (steps[-1], Path(directory) / f'checkpoint_step_{steps[-1]}.pt') if steps else (0, None)


def stage_pretrain_job(args):
    """One chunk of the planned command under torchrun, resumed from the newest checkpoint if an earlier job stopped;
    after the last chunk, completion.json and PRETRAINED_READY (the model, its last resumable checkpoint and its inputs,
    one line each)."""
    plan_path = PT_DIR / 'plan.json'
    plan = read_json(plan_path)
    code = {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')}
    directory = Path(plan['directory'])
    total = int(option(plan['command'], '--max-steps'))
    start, resume = pretrain_resume_point(directory) if directory.exists() else (0, None)
    if not (PT_DIR / 'completion.json').exists():
        if start == 0 and directory.exists() and any(directory.iterdir()):
            raise SystemExit(f'{directory} has files but no checkpoint (an interrupted start); move it aside first')
        chunk = int(plan.get('chunk_steps') or total)
        stop = min((start // chunk + 1) * chunk, total)
        command = list(plan['command']) + (['--resume-from', str(resume)] if resume else []) + \
            (['--stop-at-step', str(stop)] if stop < total else [])
        rule = plan['memory_option_rule']
        mem = [int(x) for x in subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                                              capture_output=True, text=True, check=True).stdout.split()]
        if min(mem) < int(rule['min_gpu_memory_mib_without_checkpointing']):
            command.append(rule['flag_below'])
        command = [command[0], '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node',
                   str(plan['launch']['nproc_per_node']), *command[1:]]
        with (PT_DIR / 'runtime-jobs.jsonl').open('a') as handle:
            handle.write(json.dumps({**code, 'runtime': str(WORK), 'plan_sha256': sha(plan_path), 'start_step': start,
                                     'stop_step': stop,
                                     'resume_from': str(resume) if resume else None, 'command': command,
                                     'job_id': os.environ.get('SLURM_JOB_ID'), 'node': os.environ.get('SLURM_JOB_NODELIST'),
                                     'gpus': subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                                            capture_output=True, text=True).stdout.split('\n')[0],
                                     'gpu_memory_mib': mem, 'memory_option': rule['flag_below'] in command,
                                     'nccl_env': {**{k: v for k, v in os.environ.items() if k.startswith('NCCL_')},
                                                  **{k: v for k, v in (plan.get('launch_environment') or {}).items()
                                                     if k.startswith('NCCL_')}},
                                     'utc': now()}) + '\n')
        env = dict(os.environ, PYTHONPATH=f'{WORK / "src"}:{WORK}',
                   PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4',
                   MKL_NUM_THREADS='4', WANDB_MODE='disabled',
                   **{k: v for k, v in (plan.get('launch_environment') or {}).items() if k.startswith('NCCL_')})
        subprocess.run(command, cwd=WORK, env=env, check=True)
        if stop < total:
            rec = read_json(directory / f'chunk_step_{stop}.json')
            log(f'chunk {start} -> {stop} done ({rec.get("elapsed_s", 0):.0f} s elapsed in total)')
            return
        summary = read_json(directory / 'summary.json')
        if summary['max_steps'] != total or summary['history'][-1]['step'] != total:
            raise SystemExit('the run did not reach its last step')
        write_json(PT_DIR / 'completion.json', {
            'utc': now(), 'model_sha256': sha(directory / 'model.pt'),
            'statistics_sha256': sha(directory / 'energy_coordinate_statistics.json'), 'elapsed_s': summary['elapsed_s'],
            'steps_per_s': summary['steps_per_s'], 'memory_options': summary.get('memory_options')})
    pretrained_ready()


def pretrained_ready():
    """PRETRAINED_READY in the work root: the pretrained model and its inputs, one line per item."""
    comp = read_json(PT_DIR / 'completion.json')
    directory = PT_DIR / 'dyn_steps28400'
    if sha(directory / 'model.pt') != comp['model_sha256']:
        raise SystemExit('model.pt changed after completion')
    last = directory / 'checkpoint_step_28000.pt'
    lines = [f'model {directory / "model.pt"} {comp["model_sha256"]}',
             f'resumable_checkpoint {last} {sha(last)}',
             f'run_dir {directory}',
             f'command {PT_DIR / "command.json"} {sha(PT_DIR / "command.json")}',
             f'plan {PT_DIR / "plan.json"} {sha(PT_DIR / "plan.json")}',
             f'latent_cache {SPACE["s2xe"] / "stage2_x2" / "cache_x2"}',
             f'catalog {option(read_json(PT_DIR / "plan.json")["command"], "--catalog-dir")}',
             f'transition_index {option(read_json(PT_DIR / "plan.json")["command"], "--transition-index-dir")}',
             f'encoder n2nxe128 {CKPT["s2xe"][0]} {CKPT["s2xe"][1]}',
             f'utc {now()}']
    target = STAGE2 / 'PRETRAINED_READY'
    if not target.exists():
        target.write_text('\n'.join(lines) + '\n')
    log('\n'.join(lines))


# ------------------------------------------------------------------------------------------------ fine-tunes

FT = DYN / 'finetune'
FT_SOURCE = {'E-S-s2xe': 'a3x-es-s2x', 'PT-SL-s2xe+': 'a3x-ptslp-s2x'}
BUDGETS = (250, 500, 1000, 2000)
FT_STATE = 'resume_state.pt'
SCORE_LABEL = 'temporal'                       # the fine-tuning helpers' export label (folder name; scorer labels come later)


def ft_paths(arm, bench, seed):
    run_root = FT / arm / 'runs' / 'table1' / bench
    return {'run_root': str(run_root), 'run_dir': str(run_root / f'seed{seed}'),
            'export_full': str(FT / arm / 'exports' / 'table1' / bench),
            'export_budget': {str(u): str(FT / arm / 'exports' / f'u{u}' / bench) for u in BUDGETS},
            'done': str(FT / arm / 'done' / f'table1-{bench}-s{seed}.json'),
            'segments': str(FT / arm / 'segments' / f'table1-{bench}-s{seed}.jsonl')}


FOLD_ROOT = DYN / 'folds'
R22_FRACTIONS = (0.05, 0.10, 0.25)
# Learning-rate selection: both models select the learning rate on validation (seed 0) from one grid, the composition
# term off everywhere; the accepted fine-tuning command is then 'normalized' (no --lambda-comp, no two-pass).  The rule
# applies when its record exists.
AMENDMENT_LR = paths.repo('configs', 'forecasting', 'learning_rate_selection.json')
LR_GRID = ('1e-4', '3e-4', '1e-3')
NORMALIZE_DROP = ('--lambda-comp', '--two-pass-backward-rows')
ARM_FLAGS = ('--init-checkpoint', '--init-min-match-ratio')     # the only flags in which the two arms may differ


def selection_path(arm, bench):
    return FT / 'selection' / f'{arm}-{bench}.json'


# Full budget without early stopping: every fine-tune of both models runs the full budget and the selection is redone;
# plan parts nsselect, nsfinal-<bench>, nsr22, nsfold keep the earlier jobs' ids, names and paths (the earlier runs are
# moved aside first).  The rule applies when its record exists.
AMENDMENT_NOSTOP = paths.repo('configs', 'forecasting', 'full_budget_without_early_stopping.json')
NOSTOP_DROP = ('--early-stopping-patience', '--early-stopping-min-delta')
# selection runs that reached the budget under the command with early stopping: the runs the new command defines
NOSTOP_REUSED_SELECTION = {('E-S-s2xe', 'veres', '1e-3'), ('E-S-s2xe', 'zesta', '1e-3'), ('PT-SL-s2xe+', 'veres', '3e-4')}
# seed 1-2 runs that reached the budget under the command with early stopping, at the learning rate chosen then
NOSTOP_FULL_FINALS = {('E-S-s2xe', 'veres', 2): '1e-4', ('PT-SL-s2xe+', 'veres', 2): '3e-4'}
NS_ARCHIVE = 'archive-earlystop-20261017'      # where a selection record of the early-stopping rule is moved


def normalize_argv(argv, nostop=False):
    """The accepted command without the composition term and its memory-only two-pass option; with nostop=True also
    without early stopping."""
    drop = NORMALIZE_DROP + (NOSTOP_DROP if nostop else ())
    out, dropped, i = [], [], 0
    while i < len(argv):
        if argv[i] in drop:
            dropped += [argv[i], argv[i + 1]]
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out, dropped


def arm_invariant(bench):
    """After normalization the two models' fine-tuning commands of a benchmark must differ only in ARM_FLAGS, --lr and
    --output-dir."""
    def options(argv):                                  # flag -> values (argparse ignores the order of flags)
        a, _ = normalize_argv(list(argv))
        i, out = a.index('-m') + 2, {}
        while i < len(a):
            j = i + 1
            while j < len(a) and not a[j].startswith('--'):
                j += 1
            if a[i] not in (*ARM_FLAGS, '--lr', '--output-dir'):
                out[a[i]] = tuple(a[i + 1:j])
            i = j
        return out
    pt = options(table1_argv(FT_SOURCE['PT-SL-s2xe+'], f'table1-{bench}-s0')[0])
    es = options(table1_argv(FT_SOURCE['E-S-s2xe'], f'table1-{bench}-s0')[0])
    return {'equal': pt == es, 'pt_only': sorted(set(pt.items()) - set(es.items())),
            'es_only': sorted(set(es.items()) - set(pt.items()))}


def ft_plan_paths(arm, part):
    sfx = '' if part == 'main' else f'-{part}'
    return FT / f'plan-{arm}{sfx}.json', FT / f'binding-{arm}{sfx}.json'


def fold_view_root(bench, t):
    return FOLD_ROOT / 'views' / f'{bench}-t{t:g}'


def r6r4():
    """The held-out time-point module with its parent representation pointed at the pool root (build_view,
    export_holdout)."""
    from experiments.forecasting import held_out_time_points as R
    R.S2X_REPS = pool_root()
    return R


def parse_fold(text):
    b, t = text.split(':')
    return b, float(t)


def fold_targets_path(bench, t):
    return FOLD_ROOT / 'targets' / f'{bench}-t{t:g}.npz'


def fold_targets(bench, t):
    """The targets file of the fold in the SDE-baseline driver's layout (the held-out time's test and train rows of the
    parent, raw latent, parent row ids and cell ids), read by the PI-SDE / PRESCIENT held-out export."""
    import pandas as pd
    parent = pool_root() / REP[bench]
    z = np.load(parent / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(parent / 'metadata.tsv', sep='\t')
    held = np.isclose(meta['time'].astype(float).to_numpy(), t)
    split = meta['split'].astype(str).to_numpy()
    test_rows, train_rows = np.flatnonzero(held & (split == 'test')), np.flatnonzero(held & (split == 'train'))
    target = fold_targets_path(bench, t)
    if target.exists():
        raise SystemExit(f'{target} exists')
    target.parent.mkdir(parents=True, exist_ok=True)
    ids = meta['cell_id'].to_numpy(dtype=str)
    np.savez_compressed(target, test=z[test_rows], test_parent_rows=test_rows, test_cell_ids=ids[test_rows],
                        train=z[train_rows], train_parent_rows=train_rows, train_cell_ids=ids[train_rows])
    return {'path': str(target), 'sha256': sha(target), 'n_test': int(len(test_rows)), 'n_train': int(len(train_rows))}


def stage_fold_views(args):
    """CPU: the held-out time-point view of each fold on the pool root (LARRY: the pool view): every row of the held-out
    time removed (train, val, test), parent order, both latent keys, the view's own standardization, parent row ids."""
    R = r6r4()
    rec_path = FOLD_ROOT / 'views.json'
    rec = read_json(rec_path) if rec_path.exists() else {'parent_root': str(pool_root()), 'views': {}}
    for text in args.folds:
        b, t = parse_fold(text)
        if text in rec['views']:
            log(f'{text}: view exists')
            continue
        root = fold_view_root(b, t)
        root.mkdir(parents=True, exist_ok=True)
        v = R.build_view(b, t, root=root, extrapolation=(b, t) in R.EXTRAPOLATION)
        v['targets'] = fold_targets(b, t)
        rec['views'][text] = v
        log(f'{text}: {json.dumps(v["counts"])}; targets {json.dumps(v["targets"])}')
    rec['utc'] = now()
    write_json(rec_path, rec)


def stage_finetune_plan(args):
    """plan-<arm>[-<part>].json + binding.  main: the 9 fine-tunes of one model: the accepted fine-tuning command of
    each benchmark (the accepted plan of the earlier run) with --output-dir, the representation root and (pretrained
    model) --init-checkpoint replaced, plus --checkpoint-updates 250 500 1000 2000.  select: the seed-0 runs of the
    learning-rate grid; final --bench <b>: three seeds at the chosen learning rate (seed 0 is the selection run).  r22:
    the LARRY command on the day-4 held-out view with --training-fraction 0.05 / 0.10 / 0.25.  fold: the benchmark's
    command on each held-out time-point view (the 100 % point of the data-amount curve is fold weinreb:4).
    --gpu-class ada adds the memory-only --wdit-activation-checkpointing to every command without its own two-pass
    backward.  The ns parts (nsselect, nsfinal --bench <b>, nsr22, nsfold) are the same parts with the command without
    early stopping and the selection redone; nsselect leaves out the selection runs that reached the budget (reused),
    nsfinal reuses a seed 1-2 run that reached the budget at the chosen learning rate."""
    arm, part = args.arm, args.part
    amended = AMENDMENT_LR.exists()
    if part in ('final', 'nsfinal'):
        if not args.bench:
            raise SystemExit(f'--part {part} needs --bench')
        part = f'{part}-{args.bench}'
    ns = part.startswith('ns')
    base = part[2:] if ns else part
    if ns and not AMENDMENT_NOSTOP.exists():
        raise SystemExit('the ns parts need the full-budget rule\'s record (configs/forecasting)')

    def ns_selection(bench):
        """The learning rate chosen under the full-budget rule (finetune-select --ns)."""
        rec = read_json(selection_path(arm, bench))
        if ns and rec.get('rule_set') != 'amendment-nostop':
            raise SystemExit(f'{selection_path(arm, bench)} is not a selection under the full-budget rule')
        return rec
    if part == 'main' and amended:
        raise SystemExit('the main part is superseded by the learning-rate selection: --part select, then --part final '
                         '--bench <b>')
    if part in ('select',) or part.startswith('final-'):
        if not amended:
            raise SystemExit('select / final need the learning-rate selection\'s record (configs/forecasting)')
    plan_path, bind_path = ft_plan_paths(arm, part)
    if bind_path.exists():
        raise SystemExit(f'{bind_path} exists')
    init = None
    if arm == 'PT-SL-s2xe+':
        comp = read_json(PT_DIR / 'completion.json')
        init = PT_DIR / 'dyn_steps28400' / 'model.pt'
        if sha(init) != comp['model_sha256']:
            raise SystemExit('the pretrained model differs from its completion record')
    root = pool_root()
    from experiments.forecasting import accepted_commands
    src_plan = accepted_commands.ACCEPTED_FILE         # the source of the accepted fine-tuning commands
    jobs = {}
    specs = []                                    # (job id, bench, seed, extra fields)
    if part == 'main':
        specs = [(f'table1-{b}-s{s}', b, s, {'kind': 'table1', 'rep_root': str(root), **ft_paths(arm, b, s)})
                 for b in BENCHES for s in (0, 1, 2)]
    elif base == 'r22':
        vroot = fold_view_root('weinreb', 4.0)
        for f in R22_FRACTIONS:
            pct = f'f{int(round(100 * f)):02d}'
            for s in (0, 1, 2):
                run_dir = FT / arm / 'r22' / 'runs' / 'weinreb' / pct / f'seed{s}'
                specs.append((f'r22-weinreb-{pct}-s{s}', 'weinreb', s,
                              {'kind': 'r22', 'fraction': f, 'holdout_time': 4.0, 'source_time': None,
                               'rep_root': str(vroot), 'run_dir': str(run_dir),
                               'export_dir': str(FT / arm / 'r22' / 'predictions' / 'weinreb' / pct / f'seed{s}'),
                               'done': str(FT / arm / 'done-r22' / f'r22-weinreb-{pct}-s{s}.json'),
                               'segments': str(FT / arm / 'segments-r22' / f'r22-weinreb-{pct}-s{s}.jsonl')}))
    elif base == 'select':
        for b in BENCHES:
            inv = arm_invariant(b)
            if not inv['equal']:
                raise SystemExit(f'{b}: the normalized commands of the two models differ beyond the arm flags: {inv}')
            for lr in LR_GRID:
                if ns and (arm, b, lr) in NOSTOP_REUSED_SELECTION:
                    continue                        # reached the budget with early stopping on: reused
                run_root = FT / arm / 'runs' / 'select' / b / f'lr{lr}'
                specs.append((f'select-{b}-lr{lr}', b, 0,
                              {'kind': 'select', 'lr': lr, 'rep_root': str(root), 'run_root': str(run_root),
                               'run_dir': str(run_root / 'seed0'),
                               'done': str(FT / arm / 'done-select' / f'select-{b}-lr{lr}.json'),
                               'segments': str(FT / arm / 'segments-select' / f'select-{b}-lr{lr}.jsonl')}))
    elif base.startswith('final-'):
        b = base.split('-', 1)[1]
        sel = ns_selection(b) if ns else read_json(selection_path(arm, b))
        for s_ in (0, 1, 2):
            paths = {'kind': 'table1', 'lr': sel['lr'], 'rep_root': str(root), **ft_paths(arm, b, s_)}
            if s_ == 0:                    # the selection run at the selected value is seed 0 (the same command)
                paths.update(run_root=sel['run_root'], run_dir=sel['run_dir'], reuse_selection=True,
                             selection=str(selection_path(arm, b)), selection_sha256=sha(selection_path(arm, b)))
            elif ns and NOSTOP_FULL_FINALS.get((arm, b, s_)) == sel['lr'] and (Path(paths['run_dir']) / 'results.json').exists():
                paths.update(reuse_final=True)  # reached the budget with early stopping on, at the chosen lr: kept
            specs.append((f'table1-{b}-s{s_}', b, s_, paths))
    elif base == 'fold':
        R = r6r4()
        views = read_json(FOLD_ROOT / 'views.json')['views']
        for text in args.folds:
            b, t = parse_fold(text)
            v = views[text]
            for s in (0, 1, 2):
                jid = f'fold-{b}-t{t:g}-s{s}'
                specs.append((jid, b, s, {'kind': 'fold', 'fold': text,
                                          'fold_kind': 'extrapolation' if (b, t) in R.EXTRAPOLATION else 'interpolation',
                                          'holdout_time': t, 'source_time': v['source_time'],
                                          'rep_root': str(fold_view_root(b, t)),
                                          'run_dir': str(FT / arm / 'folds' / 'runs' / f'{b}-t{t:g}' / f'seed{s}'),
                                          'export_dir': str(FT / arm / 'folds' / 'predictions' / f'{b}-t{t:g}' / f'seed{s}'),
                                          'done': str(FT / arm / 'done-folds' / f'{jid}.json'),
                                          'segments': str(FT / arm / 'segments-folds' / f'{jid}.jsonl')}))
    for jid, bench, seed, extra in specs:
        if True:
            argv, old_root = table1_argv(FT_SOURCE[arm], f'table1-{bench}-s{seed}')
            accepted = list(argv)
            paths = extra
            replace_flag(argv, '--output-dir', paths['run_dir'])
            edits = {'--output-dir': [option(accepted, '--output-dir'), paths['run_dir']],
                     'representation_root': [old_root, paths['rep_root']]}
            if init is not None:
                if option(accepted, '--init-checkpoint') != str(PT_SOURCE / 'dyn_steps28400' / 'model.pt'):
                    raise SystemExit(f'{jid}: unexpected init {option(accepted, "--init-checkpoint")}')
                replace_flag(argv, '--init-checkpoint', init)
                edits['--init-checkpoint'] = [option(accepted, '--init-checkpoint'), str(init)]
            elif '--init-checkpoint' in argv:
                raise SystemExit(f'{jid}: the from-scratch command has an --init-checkpoint')
            if amended and part != 'main':
                argv, dropped = normalize_argv(argv, nostop=ns)
                lr = paths['lr'] if 'lr' in paths else (ns_selection(bench) if ns else read_json(selection_path(arm, bench)))['lr']
                edits['amendment-lr'] = {'dropped': dropped, '--lr': [option(argv, '--lr'), lr]}
                replace_flag(argv, '--lr', lr)
            with_budgets = base in ('main', 'select') or base.startswith('final-')
            added = ['--checkpoint-updates', *map(str, BUDGETS)] if with_budgets else []
            if base == 'r22':
                added += ['--training-fraction', f'{paths["fraction"]:g}']
            if args.gpu_class == 'ada' and '--two-pass-backward-rows' not in argv:
                added.append('--wdit-activation-checkpointing')
            if args.gpu_class == 'ada' and '--two-pass-backward-rows' in argv and args.two_pass_checkpointing:
                added.append('--wdit-activation-checkpointing')
            argv += added
            if paths.get('reuse_selection'):
                reused = ns and (arm, bench, paths['lr']) in NOSTOP_REUSED_SELECTION
                sel_plan, sel_entry = ft_entry(arm, f'select-{bench}-lr{paths["lr"]}',
                                               'nsselect' if ns and not reused else 'select')
                executed = [str(a) for a in sel_entry['argv']]
                if reused:                  # run with early stopping on; equal to the new command without it
                    paths['executed_argv'] = executed
                    executed = [str(a) for a in normalize_argv(executed, nostop=True)[0]]
                if executed != [str(a) for a in argv]:
                    raise SystemExit(f'{jid}: seed 0 is not the selection run\'s command')
            if paths.get('reuse_final'):
                _, old_entry = ft_entry(arm, jid, f'final-{bench}')
                paths['executed_argv'] = [str(a) for a in old_entry['argv']]
                if [str(a) for a in normalize_argv(old_entry['argv'], nostop=True)[0]] != [str(a) for a in argv]:
                    raise SystemExit(f'{jid}: the kept full-budget run\'s command is not the new command')
            vdir = Path(paths['rep_root']) / REP[bench]
            jobs[jid] = {'id': jid, 'arm': arm, 'bench': bench, 'seed': seed, 'argv': argv, 'accepted_argv': accepted,
                         'edits': edits, 'added': added, **paths,
                         'view_sha256': {n: sha(vdir / n) for n in ('representations.npz', 'metadata.tsv')}}
    plan = {'schema': 'finetune-plan-v1', 'arm': arm, 'part': part, 'created_utc': now(), 'gpu_class': args.gpu_class,
            'amendment_lr': read_json(AMENDMENT_LR) if amended else None,
            'amendment_nostop': read_json(AMENDMENT_NOSTOP) if ns else None,
            'source_plan': str(src_plan), 'source_plan_sha256': sha(src_plan),
            'init': None if init is None else {'path': str(init), 'sha256': sha(init)},
            'representation_root': str(root),
            'view_sha256': {REP[b]: {n: sha(root / REP[b] / n) for n in ('representations.npz', 'metadata.tsv')}
                            for b in BENCHES},
            'code': {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')}, 'jobs': jobs}
    write_json(plan_path, plan)
    write_json(bind_path, {'plan_sha256': sha(plan_path), 'utc': now()})
    log(f'bound {plan_path} {sha(plan_path)}: {len(jobs)} jobs, gpu class {args.gpu_class}')


def ft_entry(arm, jid, part='main'):
    plan_path, _ = ft_plan_paths(arm, part)
    plan = read_json(plan_path)
    return plan, plan['jobs'][jid]


def ft_export(entry, budget=None):
    """The fine-tuning helpers' export: raw K = 8 predictions of every test source at every target (the selected
    checkpoint, or the budget's curve checkpoint)."""
    from experiments.forecasting.finetune.recipes import child_env
    rep = Path(entry['rep_root']) / REP[entry['bench']]
    out = Path(entry['export_budget'][str(budget)] if budget else entry['export_full'])
    seed = entry['seed']
    if (out / SCORE_LABEL / f'seed{seed}' / 'predictions.npz').exists():
        return str(out)
    argv = [sys.executable, paths.repo('experiments', 'forecasting', 'unified_evaluator.py'), '--representations',
            rep / 'representations.npz', '--metadata', rep / 'metadata.tsv', '--seeds', str(seed), '--k-samples', '8', '--max-target', '20000',
            '--json-only', '--out', out / f'unused-seed{seed}.json', '--ours', f'{SCORE_LABEL}={entry["run_root"]}',
            '--export-predictions', out, '--device', 'cuda']
    if budget:
        rel = f'checkpoints/checkpoint_epoch_{int(budget):05d}.pt'
        if not (Path(entry['run_dir']) / rel).exists():
            raise SystemExit(f'{entry["run_dir"]}: no checkpoint at update {budget}')
        argv += ['--checkpoint-relative-path', rel]
    out.mkdir(parents=True, exist_ok=True)
    run(argv, child_env(entry['rep_root']), out / f'export-seed{seed}.log')
    return str(out)


def stage_finetune_job(args):
    """One segment of one fine-tune: done record -> exit; trained earlier -> exports; otherwise the planned command plus
    --resume-state <run_dir>/resume_state.pt --max-wall-minutes M; a segment that stops early exits 0; the segment in
    which training finishes exports (selected checkpoint and the four budgets) and writes the done record."""
    from experiments.forecasting.finetune.recipes import child_env
    _, entry = ft_entry(args.arm, args.id, args.part)
    code = {'outer': git_head(WORK), 'core': git_head(WORK / 'src' / 'cellworldmodel')}
    done, run_dir = Path(entry['done']), Path(entry['run_dir'])
    seg_log = Path(entry['segments'])
    state = run_dir / FT_STATE

    def note(**kw):
        seg_log.parent.mkdir(parents=True, exist_ok=True)
        with seg_log.open('a') as handle:
            handle.write(json.dumps({'utc': now(), 'segment': args.segment, 'job': os.environ.get('SLURM_JOB_ID'),
                                     'node': os.environ.get('SLURMD_NODENAME'), 'code': code, **kw}) + '\n')
    if done.exists():
        log(f'{args.id}: done record exists; nothing to do')
        note(event='already_done')
        return
    root = Path(entry['rep_root'])
    for name, digest in entry['view_sha256'].items():
        if sha(root / REP[entry['bench']] / name) != digest:
            raise SystemExit(f'{root / REP[entry["bench"]] / name}: sha256 differs from the plan')
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], capture_output=True,
                         text=True).stdout.strip()
    if not (run_dir / 'results.json').is_file():
        fresh = not state.exists()
        if fresh and run_dir.exists() and any(run_dir.iterdir()):
            stamp = int(time.time())
            aside = run_dir.with_name(f'{run_dir.name}.interrupted-{stamp}')
            run_dir.rename(aside)
            note(event='moved_aside', to=str(aside))
        run_dir.mkdir(parents=True, exist_ok=True)
        if fresh:
            write_json(run_dir / 's2xe-train.json', {'utc': now(), 'id': args.id, 'arm': args.arm, 'argv': entry['argv'],
                                                     'representation_root': entry['rep_root'], 'gpu': gpu, 'code': code})
        argv = list(entry['argv']) + ['--resume-state', str(state), '--max-wall-minutes', str(args.max_wall_minutes)]
        started = time.time()
        with (run_dir.parent / f'{run_dir.name}.log').open('a') as handle:
            handle.write(f'===== {now()} segment {args.segment} job {os.environ.get("SLURM_JOB_ID")} on {gpu} '
                         f'{"fresh start" if fresh else "resume"} =====\n')
            handle.flush()
            rc = subprocess.run([sys.executable, *argv], cwd=WORK, env=child_env(entry['rep_root']), stdout=handle,
                                stderr=subprocess.STDOUT).returncode
        status = read_json(run_dir / f'{FT_STATE}.json') if (run_dir / f'{FT_STATE}.json').exists() else None
        finished = (run_dir / 'results.json').is_file()
        note(event='trained', returncode=rc, train_wall_s=round(time.time() - started, 1), fresh=fresh, finished=finished,
             gpu=gpu, next_update=None if status is None else status.get('next_update'))
        if rc:
            raise SystemExit(f'training failed (rc {rc}); the next segment resumes from the last state')
        if not finished:
            if status is None or status.get('finished') is not False:
                raise SystemExit(f'{run_dir}: training stopped without results.json or an unfinished status')
            log(f'{args.id}: segment {args.segment} stopped at update {status["next_update"]}; the next segment continues')
            return
        (run_dir / 'command.txt').write_text(shlex.join(str(a) for a in entry['argv']) + '\n')
    if entry.get('kind') == 'select':                 # learning-rate grid: train only; the chosen run is seed 0's
        exports = {}
    elif entry.get('kind', 'table1') == 'table1':
        exports = {'full': ft_export(entry)}
        for u in BUDGETS:
            exports[str(u)] = ft_export(entry, u)
    else:                                             # data amount / fold: the held-out export (K = 8 from the source)
        if Path(entry['export_dir']).exists():
            aside = Path(entry['export_dir']).with_name(Path(entry['export_dir']).name + f'.interrupted-{int(time.time())}')
            Path(entry['export_dir']).rename(aside)
        exports = {'holdout': r6r4().export_holdout(entry)}
    events = [json.loads(x) for x in seg_log.read_text().splitlines()] if seg_log.exists() else []
    segs = [e for e in events if e.get('event') == 'trained']
    res = read_json(run_dir / 'results.json')
    write_json(done, {'utc': now(), 'id': args.id, 'arm': args.arm, 'exports': exports, 'gpu': gpu,
                      'train_s': sum(float(e['train_wall_s']) for e in segs), 'segments': segs,
                      'best_validation': res.get('best_validation'), 'epochs': res.get('epochs'),
                      'slurm_job': os.environ.get('SLURM_JOB_ID'), 'code': code})
    note(event='exported', exports=exports)
    log(f'{args.id}: done; exports {json.dumps(exports)}')


def stage_finetune_select(args):
    """CPU: the learning rate of one model on one benchmark from its three seed-0 selection runs: the lowest
    best_validation.best_validation_metric (the recipe's val_energy_standardized_mean); a run must have finished with
    finite losses, or be named in --unselectable with a reason; no tie band, no extension, edge flagged."""
    import math
    out_path = selection_path(args.arm, args.bench)
    old_rule = out_path.exists() and args.ns and read_json(out_path).get('rule_set') != 'amendment-nostop'
    if out_path.exists() and not old_rule:
        raise SystemExit(f'{out_path} exists')
    if args.ns and not AMENDMENT_NOSTOP.exists():
        raise SystemExit('--ns needs the full-budget rule\'s record (configs/forecasting)')
    bad = dict(x.split('=', 1) for x in args.unselectable)
    runs = {}
    for lr in LR_GRID:
        part = 'select' if (not args.ns or (args.arm, args.bench, lr) in NOSTOP_REUSED_SELECTION) else 'nsselect'
        plan, e = ft_entry(args.arm, f'select-{args.bench}-lr{lr}', part)
        res_path = Path(e['run_dir']) / 'results.json'
        if lr in bad:
            runs[lr] = {'selectable': False, 'reason': bad[lr], 'run_dir': e['run_dir']}
            continue
        if not res_path.exists() or not Path(e['done']).exists():
            raise SystemExit(f'{args.bench} lr {lr}: not finished ({res_path}); name it in --unselectable lr=reason '
                             'only if it failed')
        res = read_json(res_path)
        losses = [h['loss'] for h in res['train_history'] if 'loss' in h]
        value = (res.get('best_validation') or {}).get('best_validation_metric')
        finite = value is not None and math.isfinite(value) and all(math.isfinite(x) for x in losses)
        runs[lr] = {'selectable': bool(finite), 'best_validation_metric': value,
                    'validation_metric': (res.get('best_validation') or {}).get('validation_metric'),
                    'best_update': (res.get('best_validation') or {}).get('epoch'), 'logged_losses': len(losses),
                    'run_dir': e['run_dir'], 'run_root': e['run_root'], 'results_sha256': sha(res_path),
                    'gpu': read_json(e['done']).get('gpu'), 'plan_part': part,
                    'stop_update': max(h['epoch'] for h in res['train_history'] if 'epoch' in h) + 1}
        if not finite:
            runs[lr]['reason'] = 'non-finite loss or validation value'
    ok = {lr: r for lr, r in runs.items() if r['selectable']}
    if not ok:
        raise SystemExit(f'{args.arm} {args.bench}: no selectable run')
    lr = min(ok, key=lambda k: ok[k]['best_validation_metric'])
    rec = {'utc': now(), 'arm': args.arm, 'bench': args.bench, 'grid': list(LR_GRID), 'runs': runs, 'lr': lr,
           'edge': lr in (LR_GRID[0], LR_GRID[-1]), 'run_dir': runs[lr]['run_dir'], 'run_root': runs[lr]['run_root'],
           'rule': stage_finetune_select.__doc__, 'amendment_lr': read_json(AMENDMENT_LR)}
    if args.ns:
        rec.update(rule_set='amendment-nostop', amendment_nostop=read_json(AMENDMENT_NOSTOP),
                   reused=[x for x in LR_GRID if (args.arm, args.bench, x) in NOSTOP_REUSED_SELECTION])
    if old_rule:                                  # the early-stopping rule's record goes to the archive, not overwritten
        aside = FT / args.arm / NS_ARCHIVE / 'selection' / out_path.name
        aside.parent.mkdir(parents=True, exist_ok=True)
        out_path.rename(aside)
        log(f'{out_path} (early-stopping rule) moved to {aside}')
    write_json(out_path, rec)
    log(f'{args.arm} {args.bench}: lr {lr} ' + json.dumps({k: v.get('best_validation_metric') for k, v in runs.items()}))


# ------------------------------------------------------------------------------------------------ scoring


def stage_budget_score(args):
    """CPU: the fixed-budget scores: per (benchmark, budget) one unified-evaluator call with both models' budget exports
    (labels PT-SL-s2xe+ and E-S-s2xe; they set the CRC32 cuts), --energy-distance."""
    for bench in args.bench:
        rep = pool_root() / REP[bench]
        for u in (args.budgets or BUDGETS):
            out = FT / 'budget-scores' / f'{bench}-u{u}.json'
            if out.exists():
                log(f'{out} exists')
                continue
            argv = [PY, paths.repo('experiments', 'forecasting', 'unified_evaluator.py'), '--representations',
                    rep / 'representations.npz', '--metadata', rep / 'metadata.tsv', '--seeds', '0', '1', '2',
                    '--k-samples', '8', '--max-target', '20000', '--energy-distance', '--device', 'cpu', '--json-only',
                    '--out', out]
            missing = []
            for arm in FT_SOURCE:
                pattern = FT / arm / 'exports' / f'u{u}' / bench / SCORE_LABEL / 'seed{seed}'
                if not all((Path(str(pattern).format(seed=s)) / 'predictions.npz').exists() for s in (0, 1, 2)):
                    missing.append(arm)
                argv += ['--baseline', f'{arm}={pattern}']
            if missing:
                log(f'{bench} u{u}: missing exports of {missing}; skipped')
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            env = dict(child_env('s2xe'), CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(pool_root()),
                       CWM_PAPER_BENCH_STANDARDIZE_METRICS='1')
            run(argv, env, out.with_suffix('.log'))


def stage_joint(args):
    """CPU: the joint scoring module (--space s2xe) for each benchmark: the finite-sample-floor reference (training cells
    of each target time), the inputs (links + sha256 of every arm with three seeds), the joint unified-evaluator call and
    the table."""
    a3 = [PY, paths.repo('experiments', 'forecasting', 'joint_scoring.py'), '--space', 's2xe']
    env = dict(child_env('s2xe'), CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(pool_root()),
               CWM_PAPER_BENCH_STANDARDIZE_METRICS='1', S2XE_DYN=str(DYN))
    for bench in args.bench:
        logs = DYN / 'joint' / 'logs'
        if not (DYN / 'joint' / 'reference' / bench / 'predictions.npz').exists():
            run([*a3, 'reference', '--bench', bench], env, logs / f'reference-{bench}.log')
        run([*a3, 'inputs', '--bench', bench], env, logs / f'inputs-{bench}.log')
        tag = ['--tag', args.tag] if args.tag else []
        run([*a3, 'joint', '--bench', bench, *tag, *(['--allow-missing'] if args.allow_missing else [])], env,
            logs / f'joint-{bench}.log')
        run([*a3, 'table', '--bench', bench, *tag], env, logs / f'table-{bench}.log')


def stage_references(args):
    """CPU: the reference lines of the joint scoring (the figure-number module's helpers, with the shared space's
    representation root, joint rows and arm names): per benchmark and target time the finite-sample floor (energy
    distance between two random halves of the target pool, 20 draws), no movement (the source cells), copy previous
    (training cells of the previous observed time; and its test-cell variant), each cut as the scorer cuts
    ('<name>|<seed>|<time>'), and the share of each reference that the two models leave; checked (GT_T2): the scorer's
    own rows (pisde, real_cells) are reproduced from the inputs."""
    from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
    from experiments.analyses import figure_numbers as F
    arms = ('PT-SL-s2xe+', 'E-S-s2xe')
    out = {'utc': now(), 'rule': stage_references.__doc__, 'benchmarks': {}}
    gate_all = []
    for bi, bench in enumerate(BENCHES):
        rep = pool_root() / REP[bench]
        ctx = F.table1_context(rep / 'representations.npz', rep / 'metadata.tsv')
        ET, std = ctx['ET'], ctx['std']
        joint = read_json(DYN / 'joint' / 'joint' / f'{bench}.json')
        jrows = {(r['arm'], int(r['seed']), float(r['target_time'])): r for r in joint['rows']}
        n_scored = {}
        for (arm, sd, t), r in jrows.items():
            n_scored.setdefault(t, set()).add(int(r['n_scored']))
        if any(len(v) != 1 for v in n_scored.values()):
            raise SystemExit(f'{bench}: n_scored differs between rows')
        n_scored = {t: v.pop() for t, v in n_scored.items()}
        times = ctx['times']
        block = {'source_time': ctx['source_t'], 'n_sources': int(len(ctx['source_ids'])), 'targets': {}}
        gate = {}
        for ti, t in enumerate(ctx['target_times']):
            n_cut = n_scored[t]
            target = ctx['targets'][t]
            target_cut = ET.subsample(target, n_cut, f'target|{t}')
            tb = {'n_scored': n_cut, 'n_target_pool': int(target.shape[0])}
            for arm in ('pisde', 'real_cells'):
                for sd in (0, 1, 2):
                    cloud = std(F.load_cloud(DYN / 'joint' / 'inputs' / bench / arm / f'seed{sd}' / 'predictions.npz', t))
                    e = energy_distance_unbiased(ET.subsample(cloud, n_cut, f'{arm}|{sd}|{t}'), target_cut)
                    gate[f'{arm}|{sd}|{t}'] = abs(e - jrows[(arm, sd, t)]['energy'])
            rng = np.random.default_rng([20261009, 4, bi, ti])          # the figure-number module's floor draws
            fl = []
            for _ in range(20):
                perm = rng.permutation(target.shape[0])
                h = target.shape[0] // 2
                fl.append(energy_distance_unbiased(target[perm[:h]], target[perm[h:]]))
            tb['noise_floor'] = {'mean': float(np.mean(fl)), 'sd': float(np.std(fl, ddof=1)), 'q025_q975': F.ci(np.array(fl)),
                                 'values': fl}
            t_prev = times[times.index(t) - 1]
            clouds = {'no-movement': std(ctx['z'][ctx['source_ids']]),
                      'copy-previous': std(ctx['z'][np.where(np.isclose(ctx['t'], t_prev) & (ctx['split'] == 'train'))[0]]),
                      'copy-previous-test': std(ctx['z'][ctx['source_ids'] if t_prev == ctx['source_t']
                                                          else ctx['pools'][t_prev]])}
            for name, cloud in clouds.items():
                vals = [energy_distance_unbiased(ET.subsample(cloud, n_cut, f'{name}|{sd}|{t}'), target_cut) for sd in (0, 1, 2)]
                tb[name] = {'mean': float(np.mean(vals)), 'sd': float(np.std(vals, ddof=1)), 'per_seed': vals,
                            'n_cloud': int(cloud.shape[0]), 'from_time': ctx['source_t'] if name == 'no-movement' else t_prev}
            for arm in (*arms, 'pisde', 'prescient', 'otcfm', 'real_cells'):
                vals = [jrows[(arm, sd, t)]['energy'] for sd in (0, 1, 2) if (arm, sd, t) in jrows]
                if vals:
                    tb[f'table:{arm}'] = {'mean': float(np.mean(vals)), 'per_seed': vals}
            block['targets'][str(t)] = tb
        avg = {name: float(np.mean([block['targets'][str(t)][name]['mean'] for t in ctx['target_times']]))
               for name in ('noise_floor', 'no-movement', 'copy-previous', 'copy-previous-test')}
        avg['noise_floor_q975_max'] = float(max(block['targets'][str(t)]['noise_floor']['q025_q975'][1]
                                                for t in ctx['target_times']))
        for arm in (*arms, 'pisde', 'prescient', 'otcfm', 'real_cells'):
            if all(f'table:{arm}' in block['targets'][str(t)] for t in ctx['target_times']):
                avg[f'table:{arm}'] = float(np.mean([block['targets'][str(t)][f'table:{arm}']['mean'] for t in ctx['target_times']]))
        for arm in arms:
            if f'table:{arm}' in avg:
                e = avg[f'table:{arm}']
                avg[f'reading:{arm}'] = {'share_of_no_movement': e / avg['no-movement'],
                                         'share_of_copy_previous': e / avg['copy-previous']}
        block['average_over_targets'] = avg
        block['GT_T2'] = {'max_abs_diff': max(gate.values()) if gate else None, 'n': len(gate),
                          'pass': bool(gate and max(gate.values()) <= 1e-9)}
        gate_all.append(block['GT_T2']['pass'])
        out['benchmarks'][bench] = block
        log(f'references {bench}: {json.dumps(avg)[:400]}')
    write_json(DYN / 'joint' / 'references.json', out)
    if not all(gate_all):
        raise SystemExit('the scorer rows were not reproduced (GT-T2)')


# ------------------------------------------------------------------------------------------------ contraction curves

C2_ALL = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5)   # the dispersion diagnostic's grid + 1.1, 1.2, 1.5
CONTRACTION = DYN / 'contraction'


def diag_module():
    """The dispersion diagnostic (its transform shrinks or widens a cloud about its mean)."""
    from experiments.analyses import dispersion_diagnostic
    return dispersion_diagnostic


def contraction_cuts():
    """Per benchmark (pool root, train-standardized): the target cut (tag target|t) and the training-cell reference cut
    (tag trainref|t) of every target time, n per target = min(test sources at the first time, target pool) as the
    joint scorer's smallest cloud (the baselines' one prediction per source); checked against the joint table when it
    exists (the dispersion diagnostic's preparation with the pool root)."""
    import pandas as pd
    from experiments.forecasting import unified_evaluator as ET
    out = {}
    for bench in BENCHES:
        path = CONTRACTION / 'cuts' / f'{bench}.npz'
        if path.exists():
            continue
        rep = pool_root() / REP[bench]
        x = np.load(rep / 'representations.npz')['scvi128'].astype(np.float32)
        meta = pd.read_csv(rep / 'metadata.tsv', sep='\t')
        sp, tm = meta['split'].astype(str).to_numpy(), meta['time'].astype(float).to_numpy()
        train = np.where(sp == 'train')[0]
        mu = x[train].mean(axis=0, keepdims=True).astype(np.float32)
        sd = np.maximum(x[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        times = sorted(float(t) for t in np.unique(tm))
        n_src = int((np.isclose(tm, times[0]) & (sp == 'test')).sum())
        arrays, counts = {}, {}
        for t in times[1:]:
            target = ((x[ET.target_pool(meta, t, 20000)] - mu) / sd).astype(np.float32)
            n = int(min(n_src, target.shape[0]))
            counts[str(t)] = n
            arrays[f'target__{t}'] = ET.subsample(target, n, f'target|{t}')
            ref = ((x[np.isclose(tm, t) & (sp == 'train')] - mu) / sd).astype(np.float32)
            arrays[f'trainref__{t}'] = ET.subsample(ref, n, f'trainref|{t}')
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
        write_json(path.with_suffix('.json'), {'representation': str(rep / 'representations.npz'),
                                               'representation_sha256': sha(rep / 'representations.npz'),
                                               'n_sources': n_src, 'counts': counts, 'npz_sha256': sha(path)})
        out[bench] = counts
    return out


def stage_contraction(args):
    """CPU: the variance-scaling control in the shared space: the training-cell reference cut shrunk or widened about
    its mean, x -> m + c (x - m) with c^2 in C2_ALL, scored against the target cut with the diagnostic's metrics (exact
    W2 and MMD of compute_branchsbm_style_metrics with seed 0, energy_distance_unbiased, variance ratio); --worker /
    --workers deal the cases round-robin, largest first (resumable); --collect writes contraction/results.json."""
    DG = diag_module()
    if args.collect:
        rows = [read_json(f) for f in sorted((CONTRACTION / 'rows').glob('*.json'))]
        res = {'utc': now(), 'rule': stage_contraction.__doc__, 'benches': {}}
        for bench in BENCHES:
            meta = read_json(CONTRACTION / 'cuts' / f'{bench}.json')
            joint = DYN / 'joint' / 'tables' / f'{bench}.json'
            check = None
            if joint.exists():
                jn = {str(float(k)): int(v) for k, v in read_json(joint)['n_scored_per_target'].items()}
                check = jn == {str(float(k)): v for k, v in meta['counts'].items()}
            br = [r for r in rows if r['bench'] == bench]
            per_c2 = {}
            for c2 in C2_ALL:
                rr = [r for r in br if abs(r['c2'] - c2) < 1e-9]
                if len(rr) == len(meta['counts']):
                    per_c2[f'{c2:.1f}'] = {m: float(np.mean([r[m] for r in rr])) for m in ('energy', 'mmd', 'w2', 'variance_ratio')}
            res['benches'][bench] = {'counts': meta['counts'], 'joint_n_check': check, 'mean_over_targets': per_c2,
                                     'rows': sorted(br, key=lambda r: (r['t'], r['c2']))}
        write_json(CONTRACTION / 'results.json', res)
        log(json.dumps({b: v['mean_over_targets'].get('1.0') for b, v in res['benches'].items()}))
        return
    import torch
    from cellworldmodel.benchmark.common_metrics import compute_branchsbm_style_metrics, energy_distance_unbiased
    torch.set_num_threads(1)
    if args.worker == 0:
        contraction_cuts()
    cases = []
    for bench in BENCHES:
        while not (CONTRACTION / 'cuts' / f'{bench}.json').exists():
            time.sleep(10)
        counts = read_json(CONTRACTION / 'cuts' / f'{bench}.json')['counts']
        for t, n in counts.items():
            for c2 in C2_ALL:
                cases.append({'bench': bench, 't': float(t), 'c2': c2, 'n': n, 'id': f'{bench}-t{float(t):g}-c2={c2:.1f}'})
    cases.sort(key=lambda c: (-c['n'], c['id']))
    arrays = {}
    for i, c in enumerate(cases):
        if i % args.workers != args.worker:
            continue
        out = CONTRACTION / 'rows' / f'{c["id"]}.json'
        if out.exists():
            continue
        if c['bench'] not in arrays:
            with np.load(CONTRACTION / 'cuts' / f'{c["bench"]}.npz') as z:
                arrays[c['bench']] = {k: z[k] for k in z.files}
        a = arrays[c['bench']]
        target, x = a[f'target__{c["t"]}'], a[f'trainref__{c["t"]}']
        y = DG.transform(x, target, f'c2={c["c2"]:.1f}')
        t0 = time.monotonic()
        m = compute_branchsbm_style_metrics(torch.from_numpy(y), torch.from_numpy(target), seed=0, skip_w1=True)
        write_json(out, {**c, 'w2': float(m['branchsbm_w2_full_mean']), 'mmd': float(m['branchsbm_mmd_full_mean']),
                         'variance_ratio': float(y.var(axis=0).sum() / target.var(axis=0).sum()),
                         'energy': float(energy_distance_unbiased(y, target)), 'seconds': time.monotonic() - t0,
                         'n_pred': int(y.shape[0]), 'n_target': int(target.shape[0]), 'utc': now()})
        log(f'{c["id"]}: done in {time.monotonic() - t0:.0f} s')


# ------------------------------------------------------------------------------------------------ readings

READ_SPACES = {
    's2xe': {'tables': DYN / 'joint' / 'tables', 'pt': 'PT-SL-s2xe+', 'es': 'E-S-s2xe',
             'budget': lambda b, u: FT / 'budget-scores' / f'{b}-u{u}.json'},
}
BASELINE_POOL = ('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm_reimplementation')


def paired(d, direction='lower'):
    """Three-seed paired difference: mean, t 95 % interval (df 2), the seed-sign rule, one-sided p in the claim's
    direction ('lower': H1 mean < 0) and the two-sided p."""
    from scipy import stats
    d = np.asarray(d, dtype=float)
    m, sd, n = float(d.mean()), float(d.std(ddof=1)), len(d)
    se = sd / np.sqrt(n)
    h = float(stats.t.ppf(0.975, n - 1) * se)
    t = m / se if se > 0 else (-np.inf if m < 0 else np.inf)
    one = float(stats.t.cdf(t, n - 1)) if direction == 'lower' else float(stats.t.sf(t, n - 1))
    same = bool(np.all(d > 0) or np.all(d < 0))
    return {'mean': m, 'ci95': [m - h, m + h], 'per_seed': d.tolist(), 'p_one_sided': one,
            'p_two_sided': float(2 * min(stats.t.cdf(t, n - 1), stats.t.sf(t, n - 1))),
            'established': bool(same and (m - h > 0 or m + h < 0)), 'seeds_one_sign': same}


def budget_per_seed(path, arm):
    rows = read_json(path)['rows']
    out = {}
    for sd in (0, 1, 2):
        rr = [r for r in rows if r['arm'] == arm and int(r['seed']) == sd]
        out[sd] = {m: float(np.mean([r[m] for r in rr])) for m in ('energy', 'mmd')} if rr else None
    return out


def stage_readings(args):
    """CPU: the pre-specified readings from the joint tables and the fixed-budget scores, with per-seed differences,
    95 % intervals, one-sided p and the seed-sign rule: each model minus the best baseline, the two models' MMD^2 against
    every baseline, the pretrained model minus the model trained from scratch (with Holm-adjusted two-sided p over the
    benchmarks and the pooled test over them), the same difference at each fixed budget and, at 2,000 updates, each
    model minus the fully trained best baseline; descriptive ratios beside (best baseline over model, variance ratios,
    energy selection minus the default selection).  The keys of readings-<space>.json name the readings."""
    from scipy import stats
    cfg = READ_SPACES[args.space]
    pt, es = cfg['pt'], cfg['es']
    res = {'utc': now(), 'space': args.space, 'benches': {}, 'rule': ESTABLISHED_RULE}
    holm_p = {}
    for bench in BENCHES:
        tp = cfg['tables'] / f'{bench}.json'
        if not tp.exists():
            log(f'no table {tp}')
            continue
        t = read_json(tp)
        ps, summ = t['per_seed'], t['summary']
        pool = [b for b in BASELINE_POOL if b in ps]
        r = {'table': str(tp), 'table_sha256': sha(tp), 'n_scored': t['n_scored_per_target'], 'baselines': pool}
        best = {m: min(pool, key=lambda b: (abs(1 - summ[b][m]['mean']) if m == 'variance_ratio' else summ[b][m]['mean']))
                for m in ('energy', 'mmd', 'variance_ratio', 'w2')}
        r['best_baseline'] = best
        for arm in (pt, es):
            if arm not in ps:
                continue
            for m in ('energy', 'mmd'):
                d = [ps[arm][str(sd)][m] - ps[best[m]][str(sd)][m] for sd in (0, 1, 2)]
                r[f'R1R2:{arm}-best:{m}'] = paired(d)
            r[f'R3:{arm}:mmd_below_every_baseline'] = bool(all(summ[arm]['mmd']['mean'] < summ[b]['mmd']['mean']
                                                               for b in pool))
            r[f'N2:{arm}:best_over_arm_energy'] = summ[best['energy']]['energy']['mean'] / summ[arm]['energy']['mean']
            r[f'N5:{arm}:variance_ratio'] = summ[arm]['variance_ratio']['mean']
        for b in pool:
            r[f'N5:{b}:variance_ratio'] = summ[b]['variance_ratio']['mean']
        if pt in ps and es in ps:
            for m in ('energy', 'mmd'):
                r[f'R8:{pt}-{es}:{m}'] = paired([ps[pt][str(sd)][m] - ps[es][str(sd)][m] for sd in (0, 1, 2)])
            holm_p[bench] = r[f'R8:{pt}-{es}:energy']['p_two_sided']
            r['R8:r_energy'] = (summ[pt]['energy']['mean'] - summ[es]['energy']['mean']) / summ[es]['energy']['mean']
            r['R8:r_mmd'] = (summ[pt]['mmd']['mean'] - summ[es]['mmd']['mean']) / summ[es]['mmd']['mean']
        for sel in ('pisde', 'prescient'):
            if f'{sel}@E' in ps:
                r[f'N15:{sel}@E-{sel}:energy'] = summ[f'{sel}@E']['energy']['mean'] - summ[sel]['energy']['mean']
        # fixed budgets
        budgets = {}
        for u in BUDGETS:
            path = cfg['budget'](bench, u)
            if not path.exists():
                continue
            a, b = budget_per_seed(path, pt), budget_per_seed(path, es)
            if any(v is None for v in (*a.values(), *b.values())):
                continue
            ent = {'source': str(path), 'pt_mean': {m: float(np.mean([a[sd][m] for sd in (0, 1, 2)])) for m in ('energy', 'mmd')},
                   'es_mean': {m: float(np.mean([b[sd][m] for sd in (0, 1, 2)])) for m in ('energy', 'mmd')}}
            for m in ('energy', 'mmd'):
                ent[f'pt-es:{m}'] = paired([a[sd][m] - b[sd][m] for sd in (0, 1, 2)])
            ent['ratio_es_over_pt_energy'] = ent['es_mean']['energy'] / ent['pt_mean']['energy']
            if u == 2000:
                ent['R7:pt-best_full:energy'] = paired([a[sd]['energy'] - ps[best['energy']][str(sd)]['energy']
                                                        for sd in (0, 1, 2)])
                ent['R7:es-best_full:energy'] = paired([b[sd]['energy'] - ps[best['energy']][str(sd)]['energy']
                                                        for sd in (0, 1, 2)], direction='higher')
            budgets[str(u)] = ent
        r['R6R7:budgets'] = budgets
        res['benches'][bench] = r
    if holm_p:
        names = sorted(holm_p, key=holm_p.get)
        adj, running = {}, 0.0
        for i, b in enumerate(names):
            running = max(running, min(1.0, (len(names) - i) * holm_p[b]))
            adj[b] = running
        res['R8:holm_two_sided_energy'] = adj
        # the pre-registered pooled test over the tasks that exist (r of three-seed means, two-sided Wilcoxon over tasks,
        # bootstrap of tasks within benchmark then seeds within task)
        tasks = [{'bench': b, 'per_seed': read_json(cfg['tables'] / f'{b}.json')['per_seed']} for b in names]
        for m in ('energy', 'mmd'):
            rs = [res['benches'][b][f'R8:r_{m}'] for b in names]
            rng, draws = np.random.default_rng(20261007), np.empty(10000)
            for i in range(len(draws)):
                acc = []
                for b in BENCHES:
                    ts = [t for t in tasks if t['bench'] == b]
                    for j in rng.integers(0, len(ts), len(ts)):
                        sd = [str(x) for x in rng.integers(0, 3, 3)]
                        dp = np.mean([ts[j]['per_seed'][pt][x][m] for x in sd])
                        ds = np.mean([ts[j]['per_seed'][es][x][m] for x in sd])
                        acc.append((dp - ds) / ds)
                draws[i] = np.mean(acc)
            res[f'R8:pooled:{m}'] = {'tasks': names, 'r': rs, 'n_negative': int(sum(x < 0 for x in rs)),
                                     'mean_r': float(np.mean(rs)),
                                     'wilcoxon_two_sided_p': float(stats.wilcoxon(rs).pvalue) if len(rs) >= 3 else None,
                                     'bootstrap_mean_r_ci95': [float(np.percentile(draws, 2.5)),
                                                               float(np.percentile(draws, 97.5))]}
    out = DYN / 'joint' / f'readings-{args.space}.json'
    write_json(out, res)
    log(f'{out} written')


def _f(x):
    """A number for the readings tables: three decimals at or above 1, four below."""
    if x is None:
        return '—'
    return f'{x:.3f}' if abs(x) >= 1 else f'{x:.4f}'


def _diff(p):
    """A paired difference as table text: difference, 95 % interval, one-sided p; per-seed values."""
    pv = '<0.001' if p['p_one_sided'] < 0.001 else f'{p["p_one_sided"]:.3f}'
    return (f'{_f(p["mean"])} [{_f(p["ci95"][0])}, {_f(p["ci95"][1])}], one-sided p {pv}'
            f' (per seed {", ".join(_f(x) for x in p["per_seed"])})')


def _side(p, lower='lower', higher='higher'):
    """The direction a 95 % interval shows: below 0, above 0, or containing 0."""
    lo, hi = p['ci95']
    return lower if hi < 0 else higher if lo > 0 else 'interval contains 0'


# ------------------------------------------------------------------------------------------------ fixed-budget export

FIXED_STEPS_S2X = BASE / 'perf1005_fixed-steps_v1'
FB_ARMS = {'s2x': {'pretrained': 'PT-SL-s2x+', 'scratch': 'E-S-s2x', 'second_pretraining': 'PT-SL-s2x'},
           's2xe': {'pretrained': 'PT-SL-s2xe+', 'scratch': 'E-S-s2xe'}}


def fb_scores(space, bench, steps):
    """The scorer JSON of one (benchmark, budget): s2x = the earlier space's fixed-budget scores (earlier runs), s2xe =
    budget-score's; steps 'full' = the joint table (the earlier space's / the joint stage's scoring)."""
    if steps == 'full':
        return (PRETRAIN_V1 / 'a3x' / 'joint' / f'{bench}.json') if space == 's2x' else (DYN / 'joint' / 'joint' / f'{bench}.json')
    return (FIXED_STEPS_S2X / 'scores' / f'{bench}-u{steps}.json') if space == 's2x' else \
        (FT / 'budget-scores' / f'{bench}-u{steps}.json')


def stage_fixed_budget_export(args):
    """The fixed-budget figure files: per (benchmark, arm, steps, seed) the test energy distance and MMD² (mean over
    target times, as every joint table), and per (benchmark, steps, metric) the paired pretrained minus from-scratch
    differences with the three-seed t interval and the seed-sign rule (the joint scoring inputs' t_interval)."""
    import csv
    from experiments.forecasting import joint_scoring_inputs as A2M
    space = args.space
    arms = FB_ARMS[space]
    per_seed, paired = [], []
    for bench in BENCHES:
        for steps in (*BUDGETS, 'full'):
            path = fb_scores(space, bench, steps)
            if not path.exists():
                log(f'missing {path}')
                continue
            rows = read_json(path)['rows']
            vals = {}
            for role, arm in arms.items():
                for seed in (0, 1, 2):
                    rr = [r for r in rows if r['arm'] == arm and int(r['seed']) == seed]
                    if not rr:
                        continue
                    v = {m: float(np.mean([r[m] for r in rr])) for m in ('energy', 'mmd')}
                    vals[(role, seed)] = v
                    per_seed.append({'space': space, 'benchmark': bench, 'arm': arm, 'role': role, 'steps': steps,
                                     'seed': seed, 'energy_distance': v['energy'], 'mmd2': v['mmd'],
                                     'n_target_times': len(rr), 'source': str(path), 'source_sha256': sha(path)})
            for metric in ('energy', 'mmd'):
                if not all(('pretrained', s) in vals and ('scratch', s) in vals for s in (0, 1, 2)):
                    continue
                d = [vals[('pretrained', s)][metric] - vals[('scratch', s)][metric] for s in (0, 1, 2)]
                t = A2M.t_interval(d)
                paired.append({'space': space, 'benchmark': bench, 'steps': steps,
                               'metric': 'energy_distance' if metric == 'energy' else 'mmd2',
                               'pretrained_arm': arms['pretrained'], 'scratch_arm': arms['scratch'],
                               'd_seed0': d[0], 'd_seed1': d[1], 'd_seed2': d[2], 'mean': t['mean'],
                               'ci95_low': t['ci95'][0], 'ci95_high': t['ci95'][1],
                               'established': t['established'],
                               'ratio_scratch_over_pretrained': float(np.mean([vals[('scratch', s)][metric] for s in (0, 1, 2)]) /
                                                                      np.mean([vals[('pretrained', s)][metric] for s in (0, 1, 2)])),
                               'rule': 'pretrained minus from scratch by seed; t 95% (df 2); established = interval '
                                       'excludes 0 and all three per-seed differences have one sign'})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in ((f'fixed-budget-{space}-per-seed.csv', per_seed), (f'fixed-budget-{space}-paired.csv', paired)):
        with open(out / name, 'w', newline='') as handle:
            w = csv.DictWriter(handle, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        log(f'{out / name}: {len(rows)} rows')


# ------------------------------------------------------------------------------------------------ baselines

BASELINE_FRAMEWORKS = ('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm', 'prescient-faithful')
# prescient-faithful: ZESTA PRESCIENT with the published lr 0.005, a descriptive run that shows whether the published
# recipe diverges on ZESTA (not a baseline row, not in any reading)
PRESCIENT_ZESTA_LR = {'--train_lr': '0.0025'}   # chosen on validation only: every ZESTA PRESCIENT run halves its lr


def baseline_modules():
    """The SDE-baseline driver (and through it the snapshot-baseline pipeline) with a shared-space entry 'x': use('x')
    points the pipeline's roots at the pool root and this work tree's p2 tree, so the accepted commands, path checks,
    selection and energy selection run unchanged; ZESTA PRESCIENT gets its one edit (lr 0.005 -> 0.0025) as framework
    'prescient-lr0.0025'.  The environment is set before the first import (both modules read it at import); later calls
    return the module already set up."""
    os.environ.setdefault('EVALV3_ROOT', str(DYN / 'evalv3'))   # the driver's default trees are never written from here
    os.environ['ENCV2_ROOT'] = str(SPACE['s2xe'] / 'encv2')
    os.environ['CWM_BOTTLENECK_ROOT'] = str(SPACE['s2xe'] / 'encv2')
    os.environ['CWM_TIER1_WORKSPACE'] = str(SPACE['s2xe'] / 'tier1ws')
    os.environ['S2XE_CKPT'] = str(CKPT['s2xe'][0])
    os.environ.pop('EVALV3_FOLD', None)
    if 'experiments.baselines.sde_baselines' in sys.modules:
        return sys.modules['experiments.baselines.sde_baselines']
    from experiments.baselines import sde_baselines as E
    E.SPACES['x'] = {'arm': 's2xe', 't1ws': SPACE['s2xe'] / 'tier1ws', 'p2': SPACE['s2xe'] / 'encv2' / 'p2',
                     'benches': BENCHES, 'what': 'shared-space representations (LARRY pool view), observed times'}
    E.KINDS['prescient-lr0.0025'] = 'prescient-lr0.0025'
    E.NAMES['prescient-lr0.0025'] = 'PRESCIENT (uniform), lr 0.0025 (every ZESTA run)'
    original = E.sde_argv

    def sde_argv(space, framework, bench, seed):
        argv, env, root, rec, out = original(space, 'prescient' if framework == 'prescient-lr0.0025' else framework,
                                             bench, seed)
        if framework == 'prescient-lr0.0025':
            if bench != 'zesta':
                raise SystemExit('the lr 0.0025 edit is the ZESTA PRESCIENT setting only')
            out = E.run_dir(space, framework, bench, seed)
            for flag, value in PRESCIENT_ZESTA_LR.items():
                for seq in (argv, rec['args']):
                    i = seq.index(flag)
                    old = seq[i + 1]
                    seq[i + 1] = value
                rec['edits'].append(f'{flag} {old} -> {value} (every ZESTA PRESCIENT run; nothing else changes)')
            mapping_old = str(E.run_dir(space, 'prescient', bench, seed))
            argv = [a.replace(mapping_old, str(out)) if isinstance(a, str) else a for a in argv]
            rec['args'] = [a.replace(mapping_old, str(out)) if isinstance(a, str) else a for a in rec['args']]
            rec['argv'] = argv
            rec['path_mapping'] = {k: (str(out) if v == mapping_old else v) for k, v in rec['path_mapping'].items()}
        return argv, env, root, rec, out
    E.sde_argv = sde_argv
    return E


def wfr_zesta_argv(P2, seed):
    """The ZESTA WFR-MFM command in the shared space: the accepted WFR-MFM command exists for LARRY and Veres only and
    the two are identical once their paths are masked; ZESTA's = the Veres one with the ZESTA representation and this
    work tree's output directory (no ZESTA-specific setting)."""
    from experiments.baselines import accepted_commands
    cmds = {b: accepted_commands.wfrmfm(b, seed) for b in ('weinreb', 'veres')}
    masked = {b: P2.substitute(c, {str(P2.SCVI_REPS / b): '<REPRESENTATION>', str(P2.WFR_RUNS / b / f'seed{seed}'): '<OUT>'})
              for b, c in cmds.items()}
    if masked['weinreb'] != masked['veres']:
        raise SystemExit(f'seed {seed}: the accepted LARRY and Veres WFR-MFM commands differ beyond their paths')
    out = P2.baseline_out('s2xe', 'wfrmfm', 'zesta', seed)
    src = P2.WFR_RUNS / 'veres' / f'seed{seed}'
    mapping = {str(P2.SCVI_REPS / 'veres'): str(P2.rep_root('s2xe') / 'zestaspatial'), str(src): str(out)}
    argv = P2.substitute(cmds['veres'], mapping)
    if any(P2.foreign(a, 's2xe') for a in argv) or P2.opt(argv, '--seed') != str(seed):
        raise SystemExit(f'seed {seed}: unexpected WFR-MFM command {argv}')
    return argv, P2.WFR_ROOT, {'accepted_command': str(accepted_commands.ACCEPTED_FILE),
                               'accepted_sha256': sha(accepted_commands.ACCEPTED_FILE),
                               'accepted_argv': cmds['veres'], 'path_mapping': mapping,
                               'note': 'the Veres command with the ZESTA paths'}, out


def run_baseline(framework, bench, seed):
    """One baseline run of one seed in the shared space with its accepted command (training, the accepted validation
    selection and test export; the SDE baselines also the selection by validation energy, a secondary row)."""
    E = baseline_modules()
    P2 = E.P2
    E.use('x')
    assert str(P2.P2).startswith(str(DYN)) and str(P2.T1WS).startswith(str(DYN)), (P2.P2, P2.T1WS)
    if framework == 'otcfm':
        P2.simple_baseline('s2xe', 'otcfm-adj', bench, seed)
    elif framework == 'otmfm':
        P2.baseline('s2xe', 'otmfm', bench, seed)
    elif framework == 'wfrmfm':
        if bench == 'zesta':
            argv, cwd, rec, out = wfr_zesta_argv(P2, seed)
            if not (out / 'predictions.npz').exists():
                if out.exists():
                    raise SystemExit(f'{out} exists without predictions (interrupted)')
                env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4',
                           MKL_NUM_THREADS='4', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONPATH=f'{cwd / "src"}:{cwd}')
                out.parent.mkdir(parents=True, exist_ok=True)
                write_json(out.parent / f'seed{seed}.launch.json', {'utc': now(), 'argv': argv, **rec})
                P2.run_logged(argv, env, out.parent / f'seed{seed}.log', cwd=cwd)
        else:
            P2.simple_baseline('s2xe', 'wfrmfm', bench, seed)
    elif framework == 'prescient-faithful':
        if bench != 'zesta':
            raise SystemExit('prescient-faithful is the ZESTA diagnostic only')
        try:
            E.train_sde('x', 'prescient', bench, seed)                # the accepted command, lr 0.005
        except SystemExit as e:
            _, _, _, rec, out = E.sde_argv('x', 'prescient', bench, seed)
            if E.trained(out, rec) or not list(out.rglob('train.epoch_*.pt')):
                raise
            write_json(out.parent / f'seed{seed}-diverged.json', {'utc': now(), 'error': str(e),
                                                                  'checkpoints': sorted(p.name for p in out.rglob('train.epoch_*.pt'))})
            log(f'prescient lr 0.005 zesta seed {seed}: stopped before its budget ({e}); recorded as diverged')
    elif framework in ('pisde', 'prescient'):
        fw = 'prescient-lr0.0025' if (framework == 'prescient' and bench == 'zesta') else framework
        E.train_sde('x', fw, bench, seed)
        if fw in ('prescient-lr0.0025', 'prescient', 'pisde'):
            E.energy_select('x', fw, bench, seed, 'energy')        # the @E rows: checkpoint by validation energy
    else:
        raise SystemExit(f'unknown framework {framework}')


def stage_rescue_baseline(args):
    """CPU: the secondary rescue row for one PI-SDE / PRESCIENT seed of the observed-time runs whose later checkpoints
    hold nonfinite weights (the SDE-baseline driver's rescue_sde with this stage's command): the accepted validation
    selection over the manifest-cadence checkpoints before the first nonfinite one into <run>/evaluation-partial."""
    import torch
    E = baseline_modules()
    P2 = E.P2
    E.use('x')
    fw, bench, seed = args.framework, args.bench, args.seed
    argv, env, root, rec, out = E.sde_argv('x', fw, bench, seed)
    configs = [c for c in out.rglob('config.pt') if 'attempt-' not in str(c)]
    if len(configs) != 1:
        raise SystemExit(f'{out}: expected one config.pt, found {len(configs)}')
    config = torch.load(configs[0], map_location='cpu', weights_only=False)
    base = fw.split('-')[0]
    m, w = P2.manifest_worker(bench, seed, base)
    total, cadence = int(w['optimizer_budget']['Adam']), int(w['checkpoint_cadence'])
    saved = sorted(int(f.stem.split('_')[-1]) for f in configs[0].parent.glob('train.epoch_*.pt'))
    nonfinite = []
    for st in saved:
        state = torch.load(configs[0].parent / f'train.epoch_{st:06d}.pt', map_location='cpu', weights_only=False)
        if not all(torch.isfinite(v).all() for v in state['model_state_dict'].values()):
            nonfinite.append(st)
    if not nonfinite:
        raise SystemExit(f'{out}: every checkpoint is finite; nothing to rescue')
    if total not in saved:
        raise SystemExit(f'{out}: training stopped before its budget; use the SDE-baseline driver\'s rescue_sde')
    steps = [st for st in range(cadence, total + 1, cadence) if st < nonfinite[0] and st in saved]
    if not steps:
        raise SystemExit(f'{out}: no finite candidate before step {nonfinite[0]}')
    arm = 's2xe'
    reps_dir = P2.rep_root(arm) / P2.REP_NAME[bench]
    train_data = Path(config['data_path'])
    completion = out / 'source-training-completion-partial.json'
    write_json(completion, {'framework': base, 'training_completed': True, 'effective_config': config,
                            'artifacts': [{'path': str(q), 'sha256': sha(q)} for q in sorted(out.rglob('*'))
                                          if q.is_file() and not q.relative_to(out).parts[0].startswith(
                                              ('evaluation', 'heldout', 'source-training-completion-partial'))],
                            'source_representations_sha256': sha(reps_dir / 'representations.npz'),
                            'source_metadata_sha256': sha(reps_dir / 'metadata.tsv'),
                            'train_data_path': str(train_data), 'train_data_sha256': sha(train_data),
                            'rescue': {'reached_budget': True, 'planned_epochs': total, 'saved_steps': saved,
                                       'nonfinite_steps': nonfinite, 'candidates': steps, 'cadence': cadence,
                                       'note': (f'training reached its budget but the checkpoints from step '
                                                f'{nonfinite[0]} on hold nonfinite weights; the candidates are the earlier '
                                                'manifest-cadence ones; training_completed is set only because the '
                                                'accepted selection script requires it')}})
    if not (out / 'evaluation-partial' / 'predictions.npz').exists():
        sel = [argv[0], str(paths.repo('experiments', 'baselines', 'select_sde_checkpoint.py')), '--framework', base,
               '--config', str(configs[0]), '--representation-dir', str(reps_dir),
               '--validation-data', str(P2.split_dir(arm, bench) / 'val.pt'),
               '--test-data', str(P2.split_dir(arm, bench) / 'test.pt'), '--training-completion', str(completion),
               '--output-dir', str(out / 'evaluation-partial'), '--validation-seed', '20260906', '--test-seed', '0',
               '--training-seed', str(seed), '--validation-cells', '512', '--validation-space', 'raw',
               '--checkpoint-steps', *map(str, steps)]
        P2.run_logged(sel, env, out.parent / f'seed{seed}-select-partial.log', cwd=root)
    log(f'{fw} {bench} seed {seed}: rescue over {len(steps)} candidates (steps {steps[0]}-{steps[-1]}); first nonfinite '
        f'checkpoint {nonfinite[0]}')


def stage_baseline_argv(args):
    """No training: every baseline command of the shared space as it would run (path mapping and checks of the accepted
    drivers), written to gates/baseline-argv.json (the settings table of the snapshot baselines)."""
    E = baseline_modules()
    P2 = E.P2
    E.use('x')
    out = {'utc': now(), 'p2': str(P2.P2), 't1ws': str(P2.T1WS), 'rep_root': str(P2.rep_root('s2xe')), 'runs': {}}
    for bench in BENCHES:
        for seed in (0, 1, 2):
            for fw in ('pisde', 'prescient'):
                f = 'prescient-lr0.0025' if (fw == 'prescient' and bench == 'zesta') else fw
                argv, env, root, rec, o = E.sde_argv('x', f, bench, seed)
                out['runs'][f'{f}/{bench}/s{seed}'] = {'argv': argv, 'out': str(o), 'edits': rec['edits']}
            py, entry, a, _, root, rec = P2.baseline_argv('s2xe', 'otmfm', bench, seed)
            out['runs'][f'otmfm/{bench}/s{seed}'] = {'argv': [py, entry, *a],
                                                     'out': str(P2.baseline_out('s2xe', 'otmfm', bench, seed))}
            argv, cwd, rec = P2.adjacent_argv('s2xe', bench, seed)
            out['runs'][f'otcfm/{bench}/s{seed}'] = {'argv': argv,
                                                     'out': str(P2.baseline_out('s2xe', 'otcfm-adj', bench, seed))}
            if bench == 'zesta':
                argv, cwd, rec, o = wfr_zesta_argv(P2, seed)
            else:
                argv, cwd, rec = P2.wfr_argv('s2xe', bench, seed)
                o = P2.baseline_out('s2xe', 'wfrmfm', bench, seed)
            out['runs'][f'wfrmfm/{bench}/s{seed}'] = {'argv': argv, 'out': str(o)}
    bad = [k for k, v in out['runs'].items()
           if any(isinstance(a, str) and a.startswith(str(paths.work())) and ('/s2x/' in a or 'n2nx128' in a)
                  for a in v['argv'])]
    out['argv_with_s2x_paths'] = bad
    write_json(DYN / 'gates' / 'baseline-argv.json', out)
    log(f'{len(out["runs"])} commands; with earlier-space paths: {bad}')
    if bad:
        raise SystemExit('a baseline command still reads the earlier space')


def stage_baseline_job(args):
    """GPU (WFR-MFM: CPU) job body: one framework x benchmark, the seeds as concurrent processes on the job's GPU
    (--parallel) or one after another."""
    if args.parallel and len(args.seeds) > 1:
        procs = {}
        logdir = SPACE['s2xe'] / 'logs' / 'baselines'
        logdir.mkdir(parents=True, exist_ok=True)
        for s in args.seeds:
            lp = logdir / f'{args.framework}-{args.bench}-seed{s}.log'
            env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
            handle = open(lp, 'a')
            procs[s] = (subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'baseline-job', '--framework',
                                          args.framework, '--bench', args.bench, '--seeds', str(s)], env=env,
                                         stdout=handle, stderr=subprocess.STDOUT), handle, lp)
            log(f'{args.framework} {args.bench} seed {s}: process {procs[s][0].pid}, log {lp}')
        failed = []
        for s, (proc, handle, lp) in procs.items():
            rc = proc.wait()
            handle.close()
            if rc:
                failed.append(f'seed {s}: exit {rc} ({lp})')
        if failed:
            raise SystemExit(f'{args.framework} {args.bench}: ' + '; '.join(failed))
        return
    failed = []
    for s in args.seeds:
        try:
            run_baseline(args.framework, args.bench, s)
        except (SystemExit, RuntimeError, OSError, subprocess.CalledProcessError) as e:
            failed.append(f'{args.framework} {args.bench} seed {s}: {e}')
            log(f'FAILED {failed[-1]}')
    if failed:
        raise SystemExit('failed: ' + '; '.join(failed))


def stage_baseline_batch(args):
    """GPU job body: several framework x benchmark baseline runs one after another on the job's GPU (each as
    baseline-job, its seeds as concurrent processes with --parallel), so short baselines share one GPU slot; every pair
    is attempted and the failures are reported at the end."""
    failed = []
    for pair in args.pairs:
        fw, bench = pair.split(':')
        try:
            stage_baseline_job(argparse.Namespace(framework=fw, bench=bench, seeds=args.seeds, parallel=args.parallel))
            log(f'{pair}: done')
        except SystemExit as e:
            failed.append(f'{pair}: {e}')
            log(f'FAILED {pair}: {e}')
    if failed:
        raise SystemExit('failed: ' + '; '.join(failed))


def heldout_modules(bench, t):
    """The SDE-baseline driver's held-out space 'h' pointed at the fold view of (bench, t): its tree (split data, runs)
    under folds/evalv3/<bench>-t<t>, its view and targets this work tree's, HOLDOUT = {bench: t}, source = the previous
    observed time; so the driver's accepted held-out commands, edits (PI-SDE generic branch, PRESCIENT train-all-later on
    LARRY / Veres), selection and held-out export run unchanged."""
    E = baseline_modules()
    tree = FOLD_ROOT / 'evalv3' / f'{bench}-t{t:g}'
    link = tree / 'tier1ws' / 'reps' / CODEC['s2xe']
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(fold_view_root(bench, t), target_is_directory=True)
    E.SPACES['h'] = {'arm': 's2xe', 't1ws': tree / 'tier1ws', 'p2': tree / 'encv2' / 'p2', 'benches': (bench,),
                     'what': f'shared-space fold view {bench}:{t:g} (held-out time point)'}
    E.H = tree
    E.HOLDOUT = {bench: float(t)}
    E.SOURCE = 'previous'
    E.views_dir = lambda: fold_view_root(bench, t)
    E.targets_path = lambda b: fold_targets_path(b, t)
    return E


def stage_heldout_baseline_job(args):
    """GPU (WFR-MFM: CPU) job body: baselines trained on one fold view and exported from the previous observed time (the
    SDE-baseline driver's stage_train in space 'h'; ZESTA PRESCIENT with lr 0.0025; ZESTA WFR-MFM with the Veres command
    and the ZESTA paths); the fold's baseline split data first (the snapshot-baseline pipeline's split from the view)."""
    b, t = parse_fold(args.fold)
    if args.parallel and len(args.seeds) > 1:
        procs = {}
        logdir = FOLD_ROOT / 'logs'
        logdir.mkdir(parents=True, exist_ok=True)
        E = heldout_modules(b, t)
        E.use('h')
        if not (E.P2.split_dir('s2xe', b) / 'manifest.json').exists():
            E.P2.split('s2xe', b)
        for sd in args.seeds:
            lp = logdir / f'{b}-t{t:g}-{args.framework}-seed{sd}.log'
            handle = open(lp, 'a')
            env = dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
            procs[sd] = (subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'heldout-baseline-job', '--fold',
                                           args.fold, '--framework', args.framework, '--seeds', str(sd)], env=env,
                                          stdout=handle, stderr=subprocess.STDOUT), handle, lp)
        bad = [f'seed {sd} ({lp})' for sd, (pr, h, lp) in procs.items() if pr.wait() or h.close()]
        if bad:
            raise SystemExit(f'{args.fold} {args.framework}: failed {bad}')
        return
    E = heldout_modules(b, t)
    E.use('h')
    if not (E.P2.split_dir('s2xe', b) / 'manifest.json').exists():
        E.P2.split('s2xe', b)
    fw = 'prescient-lr0.0025' if (args.framework == 'prescient' and b == 'zesta') else args.framework
    failed = []
    for sd in args.seeds:
        try:
            if fw == 'wfrmfm' and b == 'zesta':
                P2 = E.P2
                argv, cwd, rec, out = wfr_zesta_argv(P2, sd)
                out = E.run_dir('h', 'wfrmfm', b, sd)
                argv = [a.replace(str(P2.baseline_out('s2xe', 'wfrmfm', 'zesta', sd)), str(out)) for a in argv]
                if not (out / 'predictions.npz').exists():
                    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',
                               PYTHONPATH=f'{cwd / "src"}:{cwd}')
                    out.parent.mkdir(parents=True, exist_ok=True)
                    write_json(out.parent / f'seed{sd}.launch.json', {'utc': now(), 'argv': argv, **rec})
                    P2.run_logged(argv, env, out.parent / f'seed{sd}.log', cwd=cwd)
                E.export('h', 'wfrmfm', b, sd)
            elif fw == 'prescient-lr0.0025':
                # the driver's stage_train sends unknown frameworks to the simple-baseline runner (the WFR command);
                # train the SDE directly, as for every ZESTA fold, then the held-out export
                E.train_sde('h', fw, b, sd)
                E.export('h', fw, b, sd)
            else:
                E.stage_train('h', fw, b, [sd])
        except (SystemExit, RuntimeError, OSError, subprocess.CalledProcessError) as e:
            failed.append(f'{fw} {args.fold} seed {sd}: {e}')
            log(f'FAILED {failed[-1]}')
    if failed:
        raise SystemExit('failed: ' + '; '.join(failed))


def stage_fold_rescue(args):
    """CPU: the secondary rescue row for a fold's PI-SDE / PRESCIENT seed whose training stopped by divergence before its
    budget (divergent seeds are reported with this row; test: the run did not reach its budget and saved checkpoints):
    the SDE-baseline driver's rescue_sde in the fold's held-out space, i.e. the accepted validation selection over the
    checkpoints saved before it stopped into <run>/evaluation-partial, then the held-out export from the previous
    observed time into <run>/heldout-partial.  fold-score then lists <framework>-rescue (the rescued seed, the regular
    files of the other seeds) as a secondary row; the main row lacks the seed, so the fold is scored with
    --allow-missing and the best baseline is taken over the complete baselines (the driver's build_table)."""
    b, t = parse_fold(args.fold)
    E = heldout_modules(b, t)
    E.use('h')
    fw = 'prescient-lr0.0025' if (args.framework == 'prescient' and b == 'zesta') else args.framework
    _, _, _, rec, out = E.sde_argv('h', fw, b, args.seed)
    if E.trained(out, rec):
        raise SystemExit(f'{out}: the run reached its budget (not a divergence before the budget)')
    if not list(out.rglob('train.epoch_*.pt')):
        raise SystemExit(f'{out}: no saved checkpoint to rescue')
    E.rescue_sde('h', fw, b, args.seed)
    part = E.run_dir('h', fw, b, args.seed) / 'heldout-partial' / 'predictions.npz'
    if not part.exists():
        raise SystemExit(f'{part} was not written')
    write_json(part.parent / 's2xe-rescue.json', {'utc': now(), 'fold': args.fold, 'framework': fw, 'seed': args.seed,
                                                  'rule': stage_fold_rescue.__doc__, 'prediction': str(part),
                                                  'sha256': sha(part)})
    log(f'{args.fold} {fw} seed {args.seed}: rescue row written ({part})')


def stage_fold_score(args):
    """CPU: the fold scoring of the SDE-baseline driver (stage_refs, stage_joint and stage_table in fold mode) on the
    fold view: references (replay of the previous and next observed time, the OT midpoint, the held-out time's training
    cells), the method arms (both models' fold exports with three seeds), the fold's baselines (ZESTA: PRESCIENT lr
    0.0025 and WFR-MFM with the Veres command, no STORIES); the table adds the pretrained model minus the model trained
    from scratch."""
    b, t = parse_fold(args.fold)
    E = heldout_modules(b, t)
    E.FOLD, E.FOLD_BENCH, E.FOLD_TIME = f'{b}:{t:g}', b, t
    E.use('h')
    if b == 'zesta':
        E.BASELINES = dict(E.BASELINES, zesta=('otcfm', 'otmfm', 'pisde', 'prescient-lr0.0025', 'wfrmfm'))
    E.R8SEL_PAIRS = list(E.R8SEL_PAIRS) + [('PT-SL-s2xe+', 'E-S-s2xe')]
    if not (E.H / 'refs' / f'{b}.npz').exists():
        E.stage_refs(b)
    arms = {}
    for arm in FT_SOURCE:
        d = FT / arm / 'folds' / 'predictions' / f'{b}-t{t:g}'
        files = {str(s_): str(d / f'seed{s_}' / 'predictions.npz') for s_ in (0, 1, 2)}
        if all(Path(f).exists() for f in files.values()):
            arms[arm] = files
    write_json(E.H / 'method-arms.json', {b: arms, '_record': {'utc': now(), 'fold': args.fold,
                                                               'source': 'fold exports of the fine-tuned models'}})
    if args.refs_only:
        return
    E.stage_joint(b, tag=args.tag, allow_missing=args.allow_missing, workers=args.workers)
    E.stage_table(b, tag=args.tag)


R22_TASK = 'weinreb-d4'
R22_PCTS = tuple(f'f{int(round(100 * f)):02d}' for f in R22_FRACTIONS)
R22_BASELINES = ('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm')
R22_REFS = ('ot_midpoint', 'replay_prev', 'replay_next')


def r22_scoring_view():
    """The scoring view of the LARRY day-4 data-amount experiment: the rows of day 2 (source) and day 4 (held-out) of the
    LARRY pool view, all splits, parent order; the scorer then standardizes with the training cells of these two
    days."""
    import pandas as pd
    d = DYN / 'heldout-scoring' / R22_TASK
    if (d / 'metadata.tsv').exists():
        return d
    parent = pool_root() / REP['weinreb']
    meta = pd.read_csv(parent / 'metadata.tsv', sep='\t')
    t = meta['time'].astype(float).to_numpy()
    keep = np.flatnonzero(np.isclose(t, 2.0) | np.isclose(t, 4.0))
    with np.load(parent / 'representations.npz') as a:
        arrays = {k: a[k][keep] for k in a.files}
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / 'representations.npz', **arrays)
    meta.iloc[keep].reset_index(drop=True).to_csv(d / 'metadata.tsv', sep='\t', index=False)
    np.savez_compressed(d / 'parent_row_ids.npz', parent_row_ids=keep)
    manifest = read_json(parent / 'split_manifest.json')
    if 'derived_view' in manifest:
        manifest['parent_derived_view'] = manifest.pop('derived_view')
    manifest['derived_view'] = {
        'purpose': 'data-amount scoring view: the rows of day 2 and day 4 of the LARRY pool view, all splits',
        'bench': 'weinreb', 'source_t': 2.0, 'holdout_t': 4.0, 'parent_dir': str(parent),
        'parent_sha256': {n: sha(parent / n) for n in ('representations.npz', 'metadata.tsv', 'split_manifest.json')},
        'script': str(Path(__file__).resolve())}
    (d / 'split_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    write_json(d / 'view.json', {'utc': now(), 'task': R22_TASK, 'rows': int(len(keep)), 'parent': str(parent)})
    return d


def stage_r22_score(args):
    """CPU, the LARRY day-4 data-amount experiment: (1) one unified-evaluator call (--energy-distance) on its scoring
    view over both models' runs with 5 / 10 / 25 % of the training cells and the day-4 fold runs (100 %) and the day-4
    training cells (real cells); (2) the figure lines in the same view and target cut: the five baselines trained on
    the day-4 view with all cells (held-out exports from day 2), the OT midpoint and the two replays (the fold's
    references), energy distance, MMD^2 and variance ratio with the scorer's CRC32 cuts, at the score's n ('primary')
    and at the smallest cloud of all arms ('joint rule'); check GT_R22: the scorer's energy rows of the two models are
    reproduced from the inputs."""
    view = r22_scoring_view()
    out = DYN / 'heldout-scoring' / 'scores' / f'{R22_TASK}{"-" + args.tag if args.tag else ""}.json'
    E = heldout_modules('weinreb', 4.0)
    E.use('h')
    refs_path = FOLD_ROOT / 'evalv3' / 'weinreb-t4' / 'refs' / 'weinreb.npz'
    refs = np.load(refs_path)
    refdir = DYN / 'heldout-scoring' / 'refs-pred'
    if not (refdir / 'real_cells' / 'predictions.npz').exists():
        (refdir / 'real_cells').mkdir(parents=True, exist_ok=True)
        np.savez_compressed(refdir / 'real_cells' / 'predictions.npz', **{'4.0': refs['real_cells'].astype(np.float32)})
    arms = {}
    for arm in FT_SOURCE:
        for pct in R22_PCTS:
            d = FT / arm / 'r22' / 'predictions' / 'weinreb' / pct
            if all((d / f'seed{s_}' / 'predictions.npz').is_file() for s_ in (0, 1, 2)):
                arms[f'{arm}-{pct}'] = str(d / 'seed{seed}')
        d = FT / arm / 'folds' / 'predictions' / 'weinreb-t4'
        if all((d / f'seed{s_}' / 'predictions.npz').is_file() for s_ in (0, 1, 2)):
            arms[f'{arm}-f100'] = str(d / 'seed{seed}')
    arms['real_cells'] = str(refdir / 'real_cells')
    if not out.exists():
        argv = [PY, paths.repo('experiments', 'forecasting', 'unified_evaluator.py'), '--representations',
                view / 'representations.npz', '--metadata', view / 'metadata.tsv', '--seeds', '0', '1', '2', '--k-samples',
                '8', '--max-target', '20000', '--energy-distance', '--device', 'cpu', '--json-only', '--out', out]
        for name, pattern in arms.items():
            argv += ['--baseline', f'{name}={pattern}']
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out.with_suffix('.launch.json'), {'utc': now(), 'argv': [str(a) for a in argv], 'arms': list(arms)})
        env = dict(child_env('s2xe'), CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(pool_root()),
                   CWM_PAPER_BENCH_STANDARDIZE_METRICS='1')
        run(argv, env, out.with_suffix('.log'))
    # (2) the figure lines
    from experiments.analyses import figure_numbers as F
    ctx = F.table1_context(view / 'representations.npz', view / 'metadata.tsv')
    ET, std = ctx['ET'], ctx['std']
    t = 4.0
    if ctx['target_times'] != [t]:
        raise SystemExit(f'data-amount view target times {ctx["target_times"]}')
    score = read_json(out)
    srows = {(r['arm'], int(r['seed']), float(r['target_time'])): r for r in score['rows']}
    n22 = {int(r['n_scored']) for r in score['rows']}
    if len(n22) != 1:
        raise SystemExit('data-amount n_scored differs between rows')
    n22 = n22.pop()
    target = ctx['targets'][t]
    clouds = {}
    for name, pattern in arms.items():
        for s_ in (0, 1, 2):
            path = Path(pattern.format(seed=s_)) / 'predictions.npz' if '{seed}' in pattern else Path(pattern) / 'predictions.npz'
            clouds[(name, s_)] = std(F.load_cloud(path, t))
    missing = []
    for fw in R22_BASELINES:
        preds = {s_: E.heldout_prediction('weinreb', fw, s_) for s_ in (0, 1, 2)}
        if not all(pth is not None and pth.exists() for pth in preds.values()):
            missing.append(fw)
            continue
        for s_, pth in preds.items():
            clouds[(fw, s_)] = std(F.load_cloud(pth, t))
    for name in R22_REFS:
        for s_ in (0, 1, 2):
            clouds[(name, s_)] = std(refs[name].astype(np.float32))
    res = {'utc': now(), 'view': str(view), 'score': str(out), 'score_sha256': sha(out), 'n_r22_cut': n22,
           'refs': str(refs_path), 'refs_sha256': sha(refs_path), 'missing_baselines': missing, 'rows': {},
           'joint_rule_rows': {}}
    tcut = ET.subsample(target, n22, f'target|{t}')
    gate = {}
    for (name, s_), cloud in clouds.items():
        m = F.pop_metrics(ET.subsample(cloud, n22, f'{name}|{s_}|{t}'), tcut, s_)
        res['rows'][f'{name}|{s_}'] = m
        if (name, s_, t) in srows:
            gate[f'{name}|{s_}'] = abs(m['energy'] - srows[(name, s_, t)]['energy'])
    n_min = min(c_.shape[0] for c_ in clouds.values())
    tcut2 = ET.subsample(target, n_min, f'target|{t}')
    for (name, s_), cloud in clouds.items():
        res['joint_rule_rows'][f'{name}|{s_}'] = F.pop_metrics(ET.subsample(cloud, n_min, f'{name}|{s_}|{t}'), tcut2, s_)
    res['n_joint_rule_cut'] = int(n_min)
    res['GT_R22'] = {'max_abs_diff': max(gate.values()) if gate else None, 'n': len(gate),
                     'pass': bool(gate and max(gate.values()) <= 1e-9)}
    write_json(out.with_name(out.stem + '-lines.json'), res)
    log(f'r22-score: n {n22}, joint-rule n {n_min}, GT_R22 {res["GT_R22"]}, missing baselines {missing}')
    if not res['GT_R22']['pass']:
        raise SystemExit('GT_R22 failed: the scorer rows were not reproduced')


R6_TASK = 'zesta-r6'                                  # ZESTA 18 hpf predicted from 3.3 hpf


def r6_export_dir(arm, b, t, s_):
    root = FT / arm / 'folds' / 'predictions-r6' if (b, t) == ('zesta', 18.0) else DYN / 'scratch' / 'r6-export-check' / arm
    return root / f'{b}-t{t:g}' / f'seed{s_}'


def stage_r6_export(args):
    """CPU: ZESTA 18 hpf predicted from 3.3 hpf = a second export of the zesta:18 fold runs of both models: the same
    run, view and selected checkpoint, the earliest time's test cells moved to the held-out time (the held-out export
    with no source time: K = 8, generator seeded with the seed); on the CPU (the fold exports ran on the GPU, so the
    noise draws differ; both models here the same way).  Writes finetune/<arm>/folds/predictions-r6/<b>-t<t>/seed<s>/.
    --fold weinreb:4 is a check only (written under scratch/r6-export-check): its earliest time is the previous one, so
    the sources must equal the fold export's."""
    b, t = parse_fold(args.fold)
    R = r6r4()
    for arm in FT_SOURCE:
        for s_ in args.seeds:
            entry = ft_entry(arm, f'fold-{b}-t{t:g}-s{s_}', 'nsfold')[1]
            if not Path(entry['done']).exists():
                raise SystemExit(f'{entry["done"]}: the fold run has not finished')
            out = r6_export_dir(arm, b, t, s_)
            if (out / 'predictions.npz').exists():
                log(f'{out} exists')
                continue
            if out.exists():
                out.rename(out.with_name(f'{out.name}.interrupted-{int(time.time())}'))
            exp = R.export_holdout(dict(entry, source_time=None, kind='r6', export_dir=str(out)), device='cpu')
            rec = read_json(out / 'summary.json')
            fold_rec = read_json(Path(entry['export_dir']) / 'summary.json')
            same = rec['source_parent_rows'] == fold_rec['source_parent_rows']
            if b == 'weinreb' and not same:
                raise SystemExit(f'{args.fold}: the earliest-time sources differ from the fold export\'s')
            write_json(out / 'r6.json', {'utc': now(), 'amendment': 'export from the earliest time', 'fold': args.fold,
                                         'arm': arm, 'seed': s_, 'run_dir': entry['run_dir'], 'export': exp,
                                         'source_time': rec['source_time'], 'n_sources': rec['n_sources'],
                                         'sources_equal_fold_export': same, 'device': rec['device']})
            log(f'{arm} {args.fold} seed {s_}: export from {rec["source_time"]:g} ({rec["n_sources"]} sources) -> {out}')


def stage_r6_score(args):
    """CPU, ZESTA 18 hpf from 3.3 hpf: one unified-evaluator call (--energy-distance), as r22-score part (1) does, on the
    scoring view of the ZESTA rows at 3.3 and 18 hpf (all splits, parent order; the scorer standardizes with the
    training cells of these two times) over both models' exports from r6-export and the training cells of 18 hpf (real
    cells; the zesta:18 fold's references); then pretrained minus from scratch at 18 hpf (energy distance, MMD^2;
    three-seed paired by seed index, t 95 % interval, one-sided p) and each model's three-seed mean.  Writes
    heldout-scoring/scores/zesta-r6.json and heldout-scoring/readings-r6.json."""
    import pandas as pd
    b, t_h = 'zesta', 18.0
    d = DYN / 'heldout-scoring' / R6_TASK
    parent = pool_root() / REP[b]
    if not (d / 'metadata.tsv').exists():
        meta = pd.read_csv(parent / 'metadata.tsv', sep='\t')
        t = meta['time'].astype(float).to_numpy()
        t0 = float(t.min())
        keep = np.flatnonzero(np.isclose(t, t0) | np.isclose(t, t_h))
        with np.load(parent / 'representations.npz') as a:
            arrays = {k: a[k][keep] for k in a.files}
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / 'representations.npz', **arrays)
        meta.iloc[keep].reset_index(drop=True).to_csv(d / 'metadata.tsv', sep='\t', index=False)
        np.savez_compressed(d / 'parent_row_ids.npz', parent_row_ids=keep)
        manifest = read_json(parent / 'split_manifest.json')
        if 'derived_view' in manifest:
            manifest['parent_derived_view'] = manifest.pop('derived_view')
        manifest['derived_view'] = {
            'purpose': 'scoring view of ZESTA 18 hpf from 3.3 hpf: the rows of the earliest time and 18 hpf of '
                       'the ZESTA representation, all splits', 'bench': b, 'source_t': t0, 'holdout_t': t_h,
            'parent_dir': str(parent),
            'parent_sha256': {n: sha(parent / n) for n in ('representations.npz', 'metadata.tsv', 'split_manifest.json')},
            'script': str(Path(__file__).resolve())}
        (d / 'split_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        write_json(d / 'view.json', {'utc': now(), 'task': R6_TASK, 'rows': int(len(keep)), 'parent': str(parent)})
    meta = pd.read_csv(d / 'metadata.tsv', sep='\t')
    keep = np.load(d / 'parent_row_ids.npz')['parent_row_ids']
    t = meta['time'].astype(float).to_numpy()
    src = keep[np.isclose(t, t.min()) & (meta['split'].astype(str).to_numpy() == 'test')].tolist()
    arms = {}
    for arm in FT_SOURCE:
        for s_ in (0, 1, 2):
            rec = read_json(r6_export_dir(arm, b, t_h, s_) / 'summary.json')
            if rec['source_parent_rows'] != src:
                raise SystemExit(f'{arm} seed {s_}: the export\'s sources are not the scoring view\'s source test cells')
        arms[f'{arm}-r6'] = str(r6_export_dir(arm, b, t_h, '{seed}'))
    refs = np.load(FOLD_ROOT / 'evalv3' / f'{b}-t{t_h:g}' / 'refs' / f'{b}.npz')
    real = DYN / 'heldout-scoring' / 'refs-pred' / f'{R6_TASK}-real_cells'
    if not (real / 'predictions.npz').exists():
        real.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(real / 'predictions.npz', **{str(t_h): refs['real_cells'].astype(np.float32)})
    arms['real_cells'] = str(real)
    out = DYN / 'heldout-scoring' / 'scores' / f'{R6_TASK}.json'
    if not out.exists():
        argv = [PY, paths.repo('experiments', 'forecasting', 'unified_evaluator.py'), '--representations',
                d / 'representations.npz', '--metadata', d / 'metadata.tsv', '--seeds', '0', '1', '2', '--k-samples', '8',
                '--max-target', '20000', '--energy-distance', '--device', 'cpu', '--json-only', '--out', out]
        for name, pattern in arms.items():
            argv += ['--baseline', f'{name}={pattern}']
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out.with_suffix('.launch.json'), {'utc': now(), 'argv': [str(a) for a in argv], 'arms': list(arms)})
        env = dict(child_env('s2xe'), CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(pool_root()),
                   CWM_PAPER_BENCH_STANDARDIZE_METRICS='1')
        run(argv, env, out.with_suffix('.log'))
    score = read_json(out)
    rows = {(r['arm'], int(r['seed'])): r for r in score['rows'] if np.isclose(float(r['target_time']), t_h)}
    pt, es = READ_SPACES['s2xe']['pt'], READ_SPACES['s2xe']['es']
    res = {'utc': now(), 'task': R6_TASK, 'score': str(out), 'score_sha256': sha(out), 'rule': ESTABLISHED_RULE,
           'n_scored': sorted({int(r['n_scored']) for r in rows.values()}), 'means': {}, 'pt_minus_es': {}}
    for m in ('energy', 'mmd'):
        for name in (f'{pt}-r6', f'{es}-r6', 'real_cells'):
            res['means'].setdefault(name, {})[m] = float(np.mean([rows[(name, s_)][m] for s_ in (0, 1, 2)]))
        res['pt_minus_es'][m] = paired([rows[(f'{pt}-r6', s_)][m] - rows[(f'{es}-r6', s_)][m] for s_ in (0, 1, 2)])
    write_json(DYN / 'heldout-scoring' / 'readings-r6.json', res)
    e = res['pt_minus_es']['energy']
    log(f'ZESTA 18 hpf from 3.3 hpf: pretrained - scratch energy {e["mean"]:.4f} {e["ci95"]}, one-sided p '
        f'{e["p_one_sided"]:.3f}')


def stage_wave2_readings(args):
    """CPU: the readings of the data-amount experiment and of the output adapter from the scored files.  Data amount:
    from r22-score's lines (primary cut), pretrained minus from scratch at 5 / 10 / 25 / 100 % of the training cells
    (energy distance, MMD^2; three-seed paired by seed index, t 95 % interval, one-sided p), and the pretrained 5 % run
    minus each baseline trained on all cells; the references beside.  Output adapter: its collected results (the
    output-adapter module's collect), copied with its Holm and secondary contrasts.  Writes
    heldout-scoring/readings-wave2.json and a markdown table."""
    lines_path = DYN / 'heldout-scoring' / 'scores' / f'{R22_TASK}-lines.json'
    out = {'utc': now(), 'rule': ESTABLISHED_RULE}
    md = ['| Question | Setting | Comparison | Reading |', '|---|---|---|---|']
    if lines_path.exists():
        lines = read_json(lines_path)
        rows = lines['rows']
        pt, es = READ_SPACES['s2xe']['pt'], READ_SPACES['s2xe']['es']

        def per_seed(name, m):
            vals = [rows.get(f'{name}|{s_}', {}).get(m) for s_ in (0, 1, 2)]
            return None if any(v is None for v in vals) else vals
        r10 = {'source': str(lines_path), 'source_sha256': sha(lines_path), 'n_cut': lines['n_r22_cut'], 'fractions': {},
               'pt5_minus_baselines': {}, 'means': {}}
        for pct in (*R22_PCTS, 'f100'):
            ent = {}
            for m in ('energy', 'mmd'):
                a, b = per_seed(f'{pt}-{pct}', m), per_seed(f'{es}-{pct}', m)
                if a and b:
                    ent[m] = paired([x - y for x, y in zip(a, b)])
            r10['fractions'][pct] = ent
        for name in (*(f'{arm}-{p}' for arm in (pt, es) for p in (*R22_PCTS, 'f100')), *R22_BASELINES, *R22_REFS):
            v = per_seed(name, 'energy')
            if v:
                r10['means'][name] = {'energy': float(np.mean(v)), 'mmd': float(np.mean(per_seed(name, 'mmd') or [np.nan]))}
        a5 = per_seed(f'{pt}-f05', 'energy')
        for fw in R22_BASELINES:
            b = per_seed(fw, 'energy')
            if a5 and b:
                r10['pt5_minus_baselines'][fw] = paired([x - y for x, y in zip(a5, b)])
        out['R10'] = r10
        cells = '; '.join(f'{pct.replace("f", "")} %: {_diff(e["energy"])}, {_side(e["energy"])}'
                          for pct, e in r10['fractions'].items() if 'energy' in e)
        md.append(f'| LARRY with day 4 held out: pretrained minus from scratch by the share of training cells (energy '
                  f'distance) | data-amount view (rows of days 2 and 4), 5 / 10 / 25 % are the data-amount runs, 100 % the '
                  f'day-4 fold runs; three seeds paired by seed index, t 95% interval | {cells} | |')
        cells = '; '.join(f'{fw} {_diff(p)}, {_side(p)}' for fw, p in r10['pt5_minus_baselines'].items())
        md.append(f'| Pretrained model with 5 % of the cells against the baselines trained on all cells (energy distance) '
                  f'| same view and cuts | {cells} | |')
    probe = OA_ROOT / 'results.json'
    if probe.exists():
        res = read_json(probe)
        out['R9'] = {'source': str(probe), 'source_sha256': sha(probe), 'holm': res.get('holm'),
                     'benches': {b: {k: r.get(k) for k in ('contrasts', 'secondary', 'probe_full', 'lr', 'U', 'replicates')}
                                 for b, r in res.get('benches', {}).items()}}
    write_json(DYN / 'heldout-scoring' / 'readings-wave2.json', out)
    (DYN / 'heldout-scoring' / 'readings-wave2.md').write_text('\n'.join(md) + '\n')
    log(f'data-amount and output-adapter readings written ({", ".join(k for k in ("R10", "R9") if k in out)})')


POOLED_FOLDS = ('weinreb:4', 'weinreb:6', 'zesta:24', 'veres:7', 'zesta:12', 'veres:4', 'zesta:5.25', 'veres:1', 'zesta:18',
                'veres:2', 'zesta:10', 'veres:5', 'veres:3', 'veres:6')


def fold_table_path(text):
    b, t = parse_fold(text)
    tables = FOLD_ROOT / 'evalv3' / f'{b}-t{t:g}' / 'tables'
    cands = sorted(tables.glob(f'{b}*.json')) if tables.exists() else []
    return cands[0] if cands else None


def stage_pooled_test(args):
    """CPU: the pre-registered pooled test: tasks = the three observed-time joint tables and every fold table (LARRY day
    4 and the 13 other held-out time points) on which both models have three seeds; per task D = mean over the three
    seeds of the per-run energy distance (each run already averaged over its target times), r = (D_pre - D_scratch) /
    D_scratch; main test: two-sided Wilcoxon signed-rank over the tasks; secondary: the stratified bootstrap of the mean
    r (10,000 draws; within benchmark over tasks, within task over seeds; seed 20261007), MMD^2 the same way; the
    per-fold three-seed paired intervals beside.  Refuses while a planned task is missing unless --allow-missing."""
    from scipy import stats
    pt, es = READ_SPACES['s2xe']['pt'], READ_SPACES['s2xe']['es']
    tasks, missing = [], []
    for b in BENCHES:
        tp = DYN / 'joint' / 'tables' / f'{b}.json'
        if tp.exists() and pt in read_json(tp)['per_seed'] and es in read_json(tp)['per_seed']:
            tasks.append({'task': f'{b}:observed', 'bench': b, 'kind': 'observed', 'path': str(tp), 'sha256': sha(tp),
                          'per_seed': read_json(tp)['per_seed']})
        else:
            missing.append(f'{b}:observed')
    for text in POOLED_FOLDS:
        tp = fold_table_path(text)
        ps = read_json(tp)['per_seed'] if tp else {}
        if tp and all(arm in ps and all(str(s_) in ps[arm] for s_ in (0, 1, 2)) for arm in (pt, es)):
            tasks.append({'task': text, 'bench': text.split(':')[0], 'kind': 'fold', 'path': str(tp), 'sha256': sha(tp),
                          'per_seed': ps})
        else:
            missing.append(text)
    if missing and not args.allow_missing:
        raise SystemExit(f'planned tasks missing: {missing} (use --allow-missing for a partial look)')
    res = {'utc': now(), 'prereg': 'pre-registered pooled test (rule below)',
           'rule': stage_pooled_test.__doc__, 'missing': missing, 'tasks': [], 'metrics': {}}
    for t in tasks:
        row = {'task': t['task'], 'kind': t['kind'], 'path': t['path'], 'sha256': t['sha256']}
        for m in ('energy', 'mmd'):
            a = [t['per_seed'][pt][str(s_)][m] for s_ in (0, 1, 2)]
            b = [t['per_seed'][es][str(s_)][m] for s_ in (0, 1, 2)]
            row[m] = {'D_pre': float(np.mean(a)), 'D_scratch': float(np.mean(b)),
                      'r': float((np.mean(a) - np.mean(b)) / np.mean(b)), 'paired': paired([x - y for x, y in zip(a, b)])}
        res['tasks'].append(row)
    for m in ('energy', 'mmd'):
        rs = [row[m]['r'] for row in res['tasks']]
        rng, draws = np.random.default_rng(20261007), np.empty(10000)
        for i in range(len(draws)):
            acc = []
            for bench in BENCHES:
                ts = [t for t in tasks if t['bench'] == bench]
                for j in rng.integers(0, len(ts), len(ts)) if ts else []:
                    sd = [str(x) for x in rng.integers(0, 3, 3)]
                    dp = np.mean([ts[j]['per_seed'][pt][x][m] for x in sd])
                    ds = np.mean([ts[j]['per_seed'][es][x][m] for x in sd])
                    acc.append((dp - ds) / ds)
            draws[i] = np.mean(acc)
        res['metrics'][m] = {'n_tasks': len(rs), 'r': rs, 'n_negative': int(sum(x < 0 for x in rs)),
                             'mean_r': float(np.mean(rs)), 'median_r': float(np.median(rs)),
                             'wilcoxon_two_sided_p': float(stats.wilcoxon(rs).pvalue) if len(rs) >= 3 else None,
                             'bootstrap_mean_r_ci95': [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                             'by_kind': {k: {'n': sum(1 for row in res['tasks'] if row['kind'] == k),
                                             'mean_r': float(np.mean([row[m]['r'] for row in res['tasks'] if row['kind'] == k]))}
                                         for k in ('observed', 'fold') if any(row['kind'] == k for row in res['tasks'])}}
    out = DYN / 'joint' / f'pooled-test{"-partial" if missing else ""}.json'
    write_json(out, res)
    e = res['metrics']['energy']
    log(f'{out}: {e["n_tasks"]} tasks, r < 0 in {e["n_negative"]}, mean r {e["mean_r"]:.3f}, Wilcoxon p '
        f'{e["wilcoxon_two_sided_p"]}, bootstrap {e["bootstrap_mean_r_ci95"]}')


W3_EXTRAPOLATION = ('weinreb:6', 'veres:7', 'zesta:24')       # extrapolation folds: the last time of each benchmark
W3_BLOCK_REF = {'interpolation': 'ot_midpoint', 'extrapolation': 'replay_prev'}   # OT interpolant; copy previous
W3_REF_NAMES = {'ot_midpoint': 'OT interpolant', 'replay_prev': 'copy previous', 'replay_next': 'copy next'}
W3_METRIC_NAMES = {'energy': 'energy distance', 'mmd': 'MMD²'}


def stage_wave3_readings(args):
    """CPU: the readings of the held-out time points from the fold tables and pooled-test's file.  Per fold:
    pretrained minus from scratch, and each model minus the fold's best baseline and minus each reference, three-seed
    paired by seed index (t 95 % interval, one-sided p in the 'lower' direction), recomputed from the tables' per-seed
    values; descriptive (the pre-registration judges no fold on its own).  The pooled test as pooled-test wrote it.  Per
    block (interpolation; extrapolation = the last time of a benchmark) and model, the mean over the block's folds of
    the model minus the best baseline and minus the block reference (OT interpolant; copy previous), with the folds
    whose interval lies below 0, above 0 or contains 0 (descriptive).  Writes joint/readings-wave3.json and a markdown
    table (summary rows, then one row per fold)."""
    pt, es = READ_SPACES['s2xe']['pt'], READ_SPACES['s2xe']['es']
    folds, missing = {}, []
    for text in POOLED_FOLDS:
        tp = fold_table_path(text)
        tab = read_json(tp) if tp else None
        if not tab or not all(a in tab['per_seed'] for a in (pt, es)):
            missing.append(text)
            continue
        ps, kind = tab['per_seed'], 'extrapolation' if text in W3_EXTRAPOLATION else 'interpolation'

        def diff(a, b, m):
            return paired([ps[a][str(s_)][m] - ps[b][str(s_)][m] for s_ in (0, 1, 2)])
        ent = {'path': str(tp), 'sha256': sha(tp), 'kind': kind, 'block_reference': W3_BLOCK_REF[kind],
               'best_baseline': tab['best_baseline'], 'missing': tab.get('missing', []), 'n_scored': tab.get('n_scored'),
               'metrics': {}}
        for m in W3_METRIC_NAMES:
            bb = tab['best_baseline'][m]
            e = {'means': {a: float(np.mean([ps[a][str(s_)][m] for s_ in (0, 1, 2)])) for a in ps},
                 f'{pt} - {es}': diff(pt, es, m)}
            for arm in (pt, es):
                e[f'{arm} - best baseline'] = dict(diff(arm, bb, m), baseline=bb)
                for r in W3_REF_NAMES:
                    if r in ps:
                        e[f'{arm} - {r}'] = diff(arm, r, m)
            ent['metrics'][m] = e
        folds[text] = ent
    if missing and not args.allow_missing:
        raise SystemExit(f'fold tables missing: {missing} (use --allow-missing for a partial look)')
    blocks = {}
    for kind, ref in W3_BLOCK_REF.items():
        ks = [f for f, e in folds.items() if e['kind'] == kind]
        blocks[kind] = {'folds': ks, 'reference': ref, 'metrics': {}}
        for m in W3_METRIC_NAMES:
            bm = {}
            for arm in (pt, es):
                for what in ('best baseline', ref):
                    key = f'{arm} - {what}'
                    ds = {f: folds[f]['metrics'][m][key] for f in ks if key in folds[f]['metrics'][m]}
                    if ds:
                        bm[key] = {'n_folds': len(ds), 'fold_mean': float(np.mean([d['mean'] for d in ds.values()])),
                                   'per_fold': {f: d['mean'] for f, d in ds.items()},
                                   'n_below': sum(d['ci95'][1] < 0 for d in ds.values()),
                                   'n_above': sum(d['ci95'][0] > 0 for d in ds.values()),
                                   'n_contains_0': sum(d['ci95'][0] <= 0 <= d['ci95'][1] for d in ds.values())}
            blocks[kind]['metrics'][m] = bm
    pooled_path = DYN / 'joint' / 'pooled-test.json'
    if not pooled_path.exists() and args.allow_missing:
        pooled_path = DYN / 'joint' / 'pooled-test-partial.json'
    pooled = read_json(pooled_path) if pooled_path.exists() else None
    out = {'utc': now(), 'rule': ESTABLISHED_RULE, 'missing': missing, 'W3-R1': folds, 'W3-R3': blocks,
           'W3-R2': None if pooled is None else {'path': str(pooled_path), 'sha256': sha(pooled_path),
                                                 'missing': pooled['missing'], 'metrics': pooled['metrics']}}
    md = ['| Question | Setting | Comparison | Reading |', '|---|---|---|---|']
    for m, name in W3_METRIC_NAMES.items():
        if pooled is None:
            break
        e = pooled['metrics'][m]
        lo, hi = e['bootstrap_mean_r_ci95']
        p = e['wilcoxon_two_sided_p']
        reading = ('Wilcoxon p < 0.05: ' + ('pretrained lower overall' if e['mean_r'] < 0 else 'pretrained higher overall')
                   if p is not None and p < 0.05 else 'Wilcoxon p ≥ 0.05: no overall difference detected')
        md.append(f'| Is the fully trained pretrained model lower than from scratch overall (pooled test, {name}) | '
                  f'{e["n_tasks"]} tasks'
                  f' ({e["by_kind"].get("observed", {}).get("n", 0)} observed-time, {e["by_kind"].get("fold", {}).get("n", 0)} '
                  f'folds); r = (D_pretrained − D_from-scratch) / D_from-scratch; two-sided Wilcoxon signed-rank; '
                  f'stratified bootstrap, 10,000 draws | '
                  f'tasks with r < 0: {e["n_negative"]}/{e["n_tasks"]}; mean r {_f(e["mean_r"])}, bootstrap '
                  f'[{_f(lo)}, {_f(hi)}]; '
                  f'Wilcoxon two-sided p {"—" if p is None else f"{p:.3g}"} | {reading}'
                  f'{" (missing " + ", ".join(pooled["missing"]) + ")" if pooled["missing"] else ""} |')
    for kind, blk in blocks.items():
        ref = W3_REF_NAMES[blk['reference']]
        for m, name in W3_METRIC_NAMES.items():
            cells = []
            for arm, label in ((pt, 'pretrained'), (es, 'from scratch')):
                for what, wl in (('best baseline', 'best baseline'), (blk['reference'], ref)):
                    s = blk['metrics'][m].get(f'{arm} - {what}')
                    if s:
                        cells.append(f'{label} − {wl}: fold mean {_f(s["fold_mean"])}, interval below 0 in {s["n_below"]} '
                                     f'folds, above 0 in {s["n_above"]}, containing 0 in {s["n_contains_0"]} folds')
            md.append(f'| On the {"interpolation" if kind == "interpolation" else "extrapolation"} folds, both models against '
                      f'the best baseline and against {ref} ({name}) | '
                      f'{len(blk["folds"])} folds ({", ".join(blk["folds"])}); three-seed paired t interval per fold; '
                      f'descriptive | '
                      f'{"; ".join(cells)} | |')
    r6_path = DYN / 'heldout-scoring' / 'readings-r6.json'
    if r6_path.exists():                          # ZESTA 18 hpf from 3.3 hpf (r6-score)
        r6 = read_json(r6_path)
        out['R6_zesta'] = dict(r6, path=str(r6_path), sha256=sha(r6_path))
        cells = '; '.join(f'{name} {_diff(r6["pt_minus_es"][m])}, {_side(r6["pt_minus_es"][m])}'
                          for m, name in W3_METRIC_NAMES.items())
        means = ', '.join(f'{a} {_f(v["energy"])}' for a, v in r6['means'].items())
        md.append(f'| ZESTA: pretrained minus from scratch when 18 hpf is predicted from 3.3 hpf | a second export of the '
                  f'zesta:18 fold runs (same run and checkpoint, '
                  f'sources moved to the earliest time, CPU); 3.3 / 18 hpf scoring view, n = '
                  f'{", ".join(str(n) for n in r6["n_scored"])}; three seeds paired by seed index | '
                  f'{cells} (three-seed means of the energy distance: {means}) | |')
    md += ['', 'Per fold (descriptive; energy distance; difference [95% interval], one-sided p):', '',
           '| Fold | Kind | Pretrained − from scratch | Pretrained − best baseline | From scratch − best baseline | '
           'Pretrained − block reference | From scratch − block reference |', '|---|---|---|---|---|---|---|']
    for f, ent in folds.items():
        e, r = ent['metrics']['energy'], ent['block_reference']

        def cell(key):
            p = e.get(key)
            if p is None:
                return '—'
            pv = '<0.001' if p['p_one_sided'] < 0.001 else f'{p["p_one_sided"]:.3f}'
            return f'{_f(p["mean"])} [{_f(p["ci95"][0])}, {_f(p["ci95"][1])}], p {pv}'
        md.append(f'| {f} | {"interpolation" if ent["kind"] == "interpolation" else "extrapolation"} | '
                  f'{cell(f"{pt} - {es}")} | '
                  f'{cell(f"{pt} - best baseline")} ({e[f"{pt} - best baseline"]["baseline"]}) | '
                  f'{cell(f"{es} - best baseline")} | {cell(f"{pt} - {r}")} ({W3_REF_NAMES[r]}) | {cell(f"{es} - {r}")} |')
    if missing:
        md += ['', f'Missing: {", ".join(missing)}']
    name = 'readings-wave3' + ('-partial' if missing else '')
    write_json(DYN / 'joint' / f'{name}.json', out)
    (DYN / 'joint' / f'{name}.md').write_text('\n'.join(md) + '\n')
    log(f'held-out time-point readings: {len(folds)} folds, missing {missing}, pooled {"yes" if pooled else "no"}')


def stage_heldout_batch(args):
    """GPU job body: the GPU baselines of one fold one after another on the job's GPU (each as heldout-baseline-job,
    its seeds as concurrent processes with --parallel); every framework is attempted, failures reported at the end."""
    failed = []
    for fw in args.frameworks:
        try:
            stage_heldout_baseline_job(argparse.Namespace(fold=args.fold, framework=fw, seeds=args.seeds,
                                                          parallel=args.parallel))
            log(f'{args.fold} {fw}: done')
        except SystemExit as e:
            failed.append(f'{fw}: {e}')
            log(f'FAILED {args.fold} {fw}: {e}')
    if failed:
        raise SystemExit(f'{args.fold} failed: ' + '; '.join(failed))


def stage_fold_splits(args):
    """CPU: the baseline split data of one fold view (the snapshot-baseline pipeline's split in the SDE-baseline driver's
    held-out space), written before any baseline job of the fold starts (the CPU WFR-MFM run and the GPU job of a fold
    would otherwise race to write it); one fold per process, as heldout_modules points the driver at one fold."""
    b, t = parse_fold(args.fold)
    E = heldout_modules(b, t)
    E.use('h')
    if (E.P2.split_dir('s2xe', b) / 'manifest.json').exists():
        log(f'{args.fold}: split exists')
        return
    E.P2.split('s2xe', b)
    log(f'{args.fold}: split written to {E.P2.split_dir("s2xe", b)}')


# ------------------------------------------------------------------------------------------------ output adapter

OA_ROOT = DYN / 'output-adapter'
OA_BACKBONES = ('PT-SL-s2xe+', 'R0', 'R1', 'R2')


def stage_output_adapter(args):
    """GPU / CPU: the output-adapter module (frozen backbone, trained output adapter) in the shared space:
    PROBE_SPACE=s2xe, the pool root as the representation root, $DYN/output-adapter as its root; the arguments go to the
    module unchanged."""
    env = dict(os.environ, PROBE_SPACE='s2xe', S2XE_DYN=str(DYN), PROBE_ROOT=str(OA_ROOT),
               CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(pool_root()), CWM_PAPER_BENCH_STANDARDIZE_METRICS='1')
    rc = subprocess.run([sys.executable, str(paths.repo('experiments', 'forecasting', 'output_adapter.py')),
                         *args.probe_args], env=env).returncode
    if rc:
        raise SystemExit(f'output_adapter.py {" ".join(args.probe_args)}: exit {rc}')


def oa_chain(bench):
    """The output adapter of one benchmark as one chain of steps: the four feature caches, the lr grid at U = 3,000, the
    doubled grid if the budget binds, then four bootstrap steps of 50 resamples each (the first also scores the grid
    lanes at the selected lrs).  Each step is (name, output-adapter arguments, time limit of one GPU job)."""
    chain = [('cache', ['cache', '--bench', bench, '--backbone', *OA_BACKBONES], '02:00:00'),
             ('grid', ['grid', '--bench', bench, '--epochs', '3000', '--lane-chunk', '8'], '02:00:00'),
             ('grid-u6000', ['grid', '--bench', bench, '--epochs', '6000', '--lane-chunk', '8', '--only-if-binding'],
              '03:00:00')]
    for k, (a, b) in enumerate(((0, 49), (50, 99), (100, 149), (150, 199))):
        argv = ['boot', '--bench', bench, '--selection', 'auto', '--replicates', f'boot:{a}-{b}', '--tag',
                f'r{a:03d}-{b:03d}', '--score', '--lane-chunk', '8'] + (['--score-grid'] if k == 0 else [])
        chain.append((f'boot-r{a:03d}', argv, '04:00:00'))
    return chain


def stage_oa_submit(args):
    """GPU: the output adapter of each benchmark, the steps of oa_chain one after another in this process (each as the
    output-adapter stage; a step reads the files of the steps before it); --dry-run prints the steps' commands."""
    for bench in args.bench:
        for k, (what, probe_argv, limit) in enumerate(oa_chain(bench), start=1):
            if args.dry_run:
                print(shlex.join(['output-adapter', *probe_argv]))
                continue
            log(f'output adapter {bench}: step {k} ({what}; up to {limit} on one GPU)')
            stage_output_adapter(argparse.Namespace(probe_args=probe_argv))


# ------------------------------------------------------------------------------------------------ accepted fine-tunes

A3X_RUNS = PRETRAIN_V1 / 'runs'                    # the accepted fine-tuning runs of the earlier space (output directories)


def table1_argv(run, job):
    """The executed fine-tuning command of one job of an accepted run (from '-m' on) and its representation root,
    from the explicit list in experiments.forecasting.accepted_commands."""
    from experiments.forecasting import accepted_commands
    return accepted_commands.finetuning_command(run, job), accepted_commands.finetuning_rep_root(run)


# ------------------------------------------------------------------------------------------------ main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    sub.add_parser('setup').set_defaults(func=stage_setup)
    p = sub.add_parser('cache')
    p.add_argument('--arm', choices=ARMS, required=True)
    p.set_defaults(func=stage_cache)
    p = sub.add_parser('reps')
    p.add_argument('--arm', choices=ARMS, required=True)
    p.set_defaults(func=stage_reps)
    sub.add_parser('pool').set_defaults(func=stage_pool)
    p = sub.add_parser('split')
    p.add_argument('--arm', choices=ARMS, required=True)
    p.set_defaults(func=stage_split)
    sub.add_parser('pretrain-plan').set_defaults(func=stage_pretrain_plan)
    sub.add_parser('pretrain-job').set_defaults(func=stage_pretrain_job)
    sub.add_parser('baseline-argv').set_defaults(func=stage_baseline_argv)
    p = sub.add_parser('budget-score')
    p.add_argument('--bench', nargs='+', choices=BENCHES, default=list(BENCHES))
    p.add_argument('--budgets', type=int, nargs='+', default=None, help='a subset of the fixed budgets (parallel jobs)')
    p.set_defaults(func=stage_budget_score)
    p = sub.add_parser('joint')
    p.add_argument('--bench', nargs='+', choices=BENCHES, default=list(BENCHES))
    p.add_argument('--tag', default='')
    p.add_argument('--allow-missing', action='store_true')
    p.set_defaults(func=stage_joint)
    sub.add_parser('references').set_defaults(func=stage_references)
    p = sub.add_parser('contraction')
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--collect', action='store_true')
    p.set_defaults(func=stage_contraction)
    p = sub.add_parser('readings')
    p.add_argument('--space', choices=tuple(READ_SPACES), default='s2xe')
    p.set_defaults(func=stage_readings)
    p = sub.add_parser('fixed-budget-export')
    p.add_argument('--space', choices=('s2x', 's2xe'), required=True)
    p.add_argument('--out', required=True)
    p.set_defaults(func=stage_fixed_budget_export)
    p = sub.add_parser('fold-views')
    p.add_argument('--folds', nargs='+', required=True, help='e.g. weinreb:4 veres:1 zesta:5.25')
    p.set_defaults(func=stage_fold_views)
    p = sub.add_parser('finetune-select')
    p.add_argument('--arm', choices=tuple(FT_SOURCE), required=True)
    p.add_argument('--bench', choices=BENCHES, required=True)
    p.add_argument('--unselectable', nargs='*', default=[], help='lr=reason for a selection run that failed')
    p.add_argument('--ns', action='store_true', help='full-budget rule: the redone selection (nsselect runs + reused)')
    p.set_defaults(func=stage_finetune_select)
    p = sub.add_parser('finetune-plan')
    p.add_argument('--arm', choices=tuple(FT_SOURCE), required=True)
    p.add_argument('--part', choices=('main', 'select', 'final', 'r22', 'fold', 'nsselect', 'nsfinal', 'nsr22', 'nsfold'),
                   default='main')
    p.add_argument('--bench', choices=BENCHES, default=None, help='--part final: the benchmark whose selection is done')
    p.add_argument('--folds', nargs='*', default=[])
    p.add_argument('--gpu-class', choices=['ada', 'big'], required=True)
    p.add_argument('--two-pass-checkpointing', action='store_true',
                   help='ada: also add activation checkpointing to the two-pass ZESTA commands (if memory needs it)')
    p.set_defaults(func=stage_finetune_plan)
    p = sub.add_parser('finetune-job')
    p.add_argument('--arm', choices=tuple(FT_SOURCE), required=True)
    p.add_argument('--part', choices=('main', 'select', 'r22', 'fold', *(f'final-{b}' for b in BENCHES), 'nsselect', 'nsr22',
                                      'nsfold', *(f'nsfinal-{b}' for b in BENCHES)), default='main')
    p.add_argument('--id', required=True)
    p.add_argument('--segment', type=int, required=True)
    p.add_argument('--max-wall-minutes', type=float, default=215.0)
    p.set_defaults(func=stage_finetune_job)
    p = sub.add_parser('baseline-job')
    p.add_argument('--framework', choices=BASELINE_FRAMEWORKS, required=True)
    p.add_argument('--bench', choices=BENCHES, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--parallel', action='store_true')
    p.set_defaults(func=stage_baseline_job)
    p = sub.add_parser('rescue-baseline')
    p.add_argument('--framework', choices=('pisde', 'prescient-lr0.0025'), required=True)
    p.add_argument('--bench', choices=BENCHES, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.set_defaults(func=stage_rescue_baseline)
    p = sub.add_parser('baseline-batch')
    p.add_argument('--pairs', nargs='+', required=True, help='framework:bench, e.g. otcfm:weinreb otmfm:veres')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--parallel', action='store_true')
    p.set_defaults(func=stage_baseline_batch)
    p = sub.add_parser('heldout-baseline-job')
    p.add_argument('--fold', required=True)
    p.add_argument('--framework', choices=('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm'), required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--parallel', action='store_true')
    p.set_defaults(func=stage_heldout_baseline_job)
    p = sub.add_parser('fold-rescue')
    p.add_argument('--fold', required=True)
    p.add_argument('--framework', choices=('pisde', 'prescient'), required=True)
    p.add_argument('--seed', type=int, required=True)
    p.set_defaults(func=stage_fold_rescue)
    p = sub.add_parser('fold-score')
    p.add_argument('--fold', required=True)
    p.add_argument('--tag', default='')
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--refs-only', action='store_true')
    p.set_defaults(func=stage_fold_score)
    p = sub.add_parser('r22-score')
    p.add_argument('--tag', default='')
    p.set_defaults(func=stage_r22_score)
    p = sub.add_parser('r6-export')
    p.add_argument('--fold', default='zesta:18')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.set_defaults(func=stage_r6_export)
    sub.add_parser('r6-score').set_defaults(func=stage_r6_score)
    sub.add_parser('wave2-readings').set_defaults(func=stage_wave2_readings)
    p = sub.add_parser('pooled-test')
    p.add_argument('--allow-missing', action='store_true')
    p.set_defaults(func=stage_pooled_test)
    p = sub.add_parser('wave3-readings')
    p.add_argument('--allow-missing', action='store_true')
    p.set_defaults(func=stage_wave3_readings)
    p = sub.add_parser('heldout-batch')
    p.add_argument('--fold', required=True)
    p.add_argument('--frameworks', nargs='+', choices=('otcfm', 'otmfm', 'pisde', 'prescient', 'wfrmfm'),
                   default=['otcfm', 'otmfm', 'prescient', 'pisde'])
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--parallel', action='store_true')
    p.set_defaults(func=stage_heldout_batch)
    p = sub.add_parser('output-adapter', help='output_adapter.py <args> in the shared space')
    p.add_argument('probe_args', nargs=argparse.REMAINDER)
    p.set_defaults(func=stage_output_adapter)
    p = sub.add_parser('fold-split')
    p.add_argument('--fold', required=True)
    p.set_defaults(func=stage_fold_splits)
    p = sub.add_parser('oa-submit')
    p.add_argument('--bench', nargs='+', choices=BENCHES, default=list(BENCHES))
    p.add_argument('--dry-run', action='store_true')
    p.set_defaults(func=stage_oa_submit)
    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
