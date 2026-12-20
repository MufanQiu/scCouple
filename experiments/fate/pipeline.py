#!/usr/bin/env python3
"""Per-cell fate prediction in the shared space: the training views, the self-coupled training chain of the model, the
references (WOT, CoSpar, scDiffEq, the snapshot baselines, the lineage-supervised reference), the encoder comparison and
the scoring of the per-cell fate endpoints.

The shared space is the count-split encoder trained once on the encoder corpus, which includes the unlabeled non-test
cells of the evaluation studies (no test cell, no label, no per-task adaptation).  Nothing here re-implements training,
tables, exports, classification, transport or scoring: the self-coupling core (experiments.self_coupling.core) is
loaded once more per chain with this workspace as its root and the chain's space set, the encoder module
(experiments.encoder.alternative_objectives) encodes, and the scorers are those of experiments.fate.scoring (built on
the per-cell scoring, the figure numbers and the fate diagnostics).  The pieces defined here are the space's
directories, the training view and the de-duplicated reference pools.

Training view: every LARRY cell except (i) the training and validation cells of the excluded clones (they hold the
scored test clones; every day) and (ii) the training and validation cells that are technical duplicates (same cell
barcode in the same library group) of a test-split or excluded-clone cell.  Test-split cells stay (exports, population
scoring).

Workspace FATE (default paths.work('fate'); VIEWS, the space directories, has the same default):
  encv2/               the encoding of the shared encoder (out/latent/<checkpoint>: LARRY, CellTag-multi and
                       Watermelon latents)
  W/reps/              the representation directories of every LARRY cell, of the training view and of the training
                       view without day 4
  W/                   the LARRY chain in the training view (runs, tables, exports, labels, out); W/lam/<tag> the
                       chains at the other per-source weights; W/pt/<prefix> round 0 started from pretrained weights
  W26/, W1/            round 0 of the ablation chains: the training view without day 4; the count-VAE encoder's
                       training view
  C/reps/, C/          CellTag-multi in the shared space and its chain (C/r2 round 2, C/lam/<tag> other weights)
  enc/                 the comparison encoders (count VAE, Gaussian reconstruction, masked genes) and their spaces
  bl/                  the snapshot baselines, scDiffEq (bl/scdiffeq) and the lineage-supervised reference
  cospar/              CoSpar inputs, runs and rows
  score/               the score files (score.json, c-score.json, population.json, diag.json, encoders.json, fig/)
  record-exports/      the distribution and truth exports (read by wot_inductive, main_chain_exports, test_read)
Stages (CPU unless marked GPU):
  encode, reps, view, view26                              the encoding and the space directories
  enc-gpu (GPU), enc-space, enc-c, enc-probe, enc-score   the encoder comparison
  wot, r11, cospar-prep, cospar-collect                    the references of the LARRY chain
  pt-register, recipe, smoke, job (GPU), tables (GPU), classify   the LARRY chain
  lam-fit, lam-select                                     the rule that selects the per-source weight lambda
  c (CellTag-multi steps), c-lam-select, c-score
  bl-prep, bl-train (GPU), bl-classify, sd-prep, sd-classify      the snapshot baselines and scDiffEq
  score, population, diag, exports, dist-exports, truth-exports, fig, teacher-grid (GPU), grid-score, r50
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head, now, read_json
from experiments.common.module_copies import fresh_copy

HERE = Path(__file__).resolve().parent                     # this package's directory (other modules resolve files here)
WORK = paths.repo()                                        # this repository (its commit is recorded with the outputs)
RECORD = paths.work('fate', 'record')                      # the exports read by the figure and reading steps
FATE = Path(os.environ.get('S2XE_FATE_ROOT', str(paths.work('fate'))))
VIEWS = Path(os.environ.get('S2XE_FATE_VIEWS', str(paths.work('fate'))))   # space directories (read only elsewhere)
SEEDS = (0, 1, 2)

# read-only inputs
S2XE_CKPT = paths.work('encoder/shared', 'codec', 'ckpt', 's2xe.pt')   # the shared encoder (seed 0)
S2XE_SHA = '48667e6b8a1729ef18711c507812a29b7d86c353ed7624276277f3eb1aa74877'
SHAREDENC_META = paths.work('encoder/shared', 'codec', 'data', 'corpus', 'train_meta.npz')
LEAF_W, LEAF_OFFSET = 21, 2 * 10 ** 10                     # the corpus's LARRY leaf and its global_cell_id offset
STAGE1 = paths.work('encoder/base_codec')
WF_ROOT = paths.work('self_coupling_core')
WF_S2XA = WF_ROOT / 's2xa'
DUP_PAIRS = paths.work('states/technical_duplicates', 'out', 'pairs.npz')


def log(msg):
    print(f'[fate-pipeline {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value, exist_ok=True):
    path = Path(path)
    if path.exists() and not exist_ok:
        raise SystemExit(f'{path} exists')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def load_module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def bound():
    """In the original runs this checked that the plan written before the runs and its later additions were unchanged; a
    no-op here.  The chains keep it as their bound and addendum_bound hooks, and other modules pass it on the same way, so
    the calls stay at the same points."""
    return None


def max_abs(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float('inf')
    return float(np.abs(a - b).max())


# ------------------------------------------------------------------------------------------------ the self-coupling core

_M = {}


def space_cfgs():
    """The spaces of this pipeline in the self-coupling core's SPACE_CFG format (build.json read when it exists): every
    LARRY cell in the shared space, the training view, CellTag-multi, the training view without day 4, and for each
    comparison encoder its full space, its training view and its CellTag-multi space."""
    def built(rep_dir):
        p = rep_dir / 'build.json'
        return read_json(p) if p.exists() else {}
    full = VIEWS / 'W' / 'reps' / 'weinrebs2xe'
    view = VIEWS / 'W' / 'reps' / 'weinrebs2xex'
    c = VIEWS / 'C' / 'reps' / 'celltags2xe'
    s2xe = {'role': 'every LARRY cell in the shared space (coordinates of the training view)',
            'label': ('the shared space: seed 0 of the shared encoder, the count-split encoder trained once on the encoder '
                      'corpus plus the LARRY and CellTag-multi non-test cells without technical duplicates of test cells, '
                      'no adaptation; ' + str(full)),
            'rep_dir': full, 'rep_root': full.parent, 'dataset': 'paper_native_weinrebs2xe', 'pcs': 128,
            'sha256': built(full).get('representations_sha256'), 'wot_reference': None}
    s2xex = {'role': 'the LARRY training view (no test cell, no test-clone cell, no technical duplicate of either in any '
                     'training, validation or table-building set)',
             'label': ('the shared space without the excluded-clone cells and the duplicate partners of target cells '
                       '(training view); ' + str(view)),
             'rep_dir': view, 'rep_root': view.parent, 'dataset': 'paper_native_weinrebs2xex', 'pcs': 128,
             'sha256': built(view).get('representations_sha256'), 'metadata_sha256': built(view).get('metadata_sha256'),
             'coords': s2xe, 'kept_rows': view / 'kept_rows.npy', 'pools_in_view': True, 'wot_reference': None}
    s2xec = {'role': 'CellTag-multi in the shared space (cell order of the second-system export)',
             'label': 'the shared-space latents of every CellTag-multi cell; ' + str(c),
             'rep_dir': c, 'rep_root': c.parent, 'dataset': 'paper_native_celltags2xe', 'pcs': 128,
             'config_of': 'paper_native_celltagiep', 'system': 'C', 'sha256': built(c).get('representations_sha256'),
             'wot_reference': None}
    v26 = VIEWS / 'W' / 'reps' / 'weinrebs2xex26'
    s2xex26 = {'role': 'ablation without the day-4 population: the training view without its day-4 cells',
               'label': 'the training view without the day-4 cells of every split (training sees only (2, 6) pairs); ' + str(v26),
               'rep_dir': v26, 'rep_root': v26.parent, 'dataset': 'paper_native_weinrebs2xex26', 'pcs': 128,
               'sha256': built(v26).get('representations_sha256'), 'metadata_sha256': built(v26).get('metadata_sha256'),
               'coords': s2xe, 'kept_rows': v26 / 'kept_rows.npy', 'pools_in_view': True, 'wot_reference': None}
    out = {'s2xe': s2xe, 's2xeX': s2xex, 's2xeC': s2xec, 's2xeX26': s2xex26}
    for arm, (_, spec) in ENC_ARMS.items():               # encoders on the shared corpus: full space and training view
        f_, v_ = VIEWS / 'W' / 'reps' / f'weinreb{arm}', VIEWS / 'W' / 'reps' / f'weinreb{arm}x'
        full_ = {'role': f'encoder {arm} ({spec["kind"]} objective) trained on the shared encoder corpus, every LARRY cell',
                 'label': f'{arm}: seed 0, shared recipe, shared encoder corpus pack, no adaptation; ' + str(f_),
                 'rep_dir': f_, 'rep_root': f_.parent, 'dataset': f'paper_native_weinreb{arm}', 'pcs': 128,
                 'sha256': built(f_).get('representations_sha256'), 'wot_reference': None}
        out[arm] = full_
        out[arm + 'X'] = {'role': f'{arm} in the training view (the kept rows of the shared-space training view)',
                          'label': f'{arm} without the excluded-clone cells and the duplicate partners of target cells; ' + str(v_),
                          'rep_dir': v_, 'rep_root': v_.parent, 'dataset': f'paper_native_weinreb{arm}x', 'pcs': 128,
                          'sha256': built(v_).get('representations_sha256'),
                          'metadata_sha256': built(v_).get('metadata_sha256'), 'coords': full_,
                          'kept_rows': v_ / 'kept_rows.npy', 'pools_in_view': True, 'wot_reference': None}
        c_ = VIEWS / 'C' / 'reps' / f'celltag{arm}'
        out[arm + 'C'] = {'role': f'CellTag-multi in the coordinates of encoder {arm} (cell order of the second-system export)',
                          'label': f'{arm}-C: the {arm} latents of every CellTag-multi cell; ' + str(c_),
                          'rep_dir': c_, 'rep_root': c_.parent, 'dataset': f'paper_native_celltag{arm}', 'pcs': 128,
                          'config_of': 'paper_native_celltagiep', 'system': 'C',
                          'sha256': built(c_).get('representations_sha256'), 'wot_reference': None}
    return out


def CH(space='s2xeX', sroot=None):
    """The self-coupling core loaded once more as its own module instance (registered under the name
    wot_free_s2xe_<space>_<n>) with this workspace as its root (imported with the core's main LARRY space so that every
    import-time path lies here), then set up for the chain: SPACE_CFG gets this pipeline's spaces, SPACE is the given
    space, the chain lives in sroot (default FATE/W, FATE/C for CellTag-multi), and the plan hooks are this module's."""
    key = (space, str(sroot))
    if key in _M:
        return _M[key]
    keys = ('CWM_WOTFREE_ROOT', 'CWM_WOTFREE_SPACE')
    saved = {k: os.environ.get(k) for k in keys}
    os.environ['CWM_WOTFREE_ROOT'], os.environ['CWM_WOTFREE_SPACE'] = str(FATE), 's2xa'
    name = f'wot_free_s2xe_{space}_{len(_M)}'
    try:
        m = fresh_copy('experiments.self_coupling.core', name=name, register=True)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if Path(m.ROOT) != FATE:
        raise SystemExit('the chain module must have this workspace as its root')
    m.SPACE_CFG.update(space_cfgs())
    m.SPACE = space
    m.SROOT = Path(sroot) if sroot else FATE / ('C' if space == 's2xeC' else 'W')
    m.OUT, m.RUNS, m.EXPORTS, m.LABELS, m.TABLES = (m.SROOT / d for d in ('out', 'runs', 'exports', 'labels', 'tables'))
    m.TEACHERS, m.CRITERIA = m.OUT / 'teachers', m.OUT / 'criteria'
    m.PT_SL_RECORD = m.OUT / 'ptsl.json'
    m.bound = m.addendum_bound = bound
    m._REP.clear()
    if space == 's2xeX':
        add_le_det(m)
    _M[key] = m
    return m


def add_le_det(m):
    """Adds the round-0 arm with the deterministic landscape to the chain's ARMS: the default Waddington-DiT experiment
    (the --experiment of the core's deterministic-landscape ablation) trained with the population objective only, i.e.
    the round-0 command with that --experiment."""
    m.ARMS['L-e-det'] = ('none', None, False)
    base = m.arm_argv

    def arm_argv(arm, seed, out_dir, smoke=False):
        if arm != 'L-e-det':
            return base(arm, seed, out_dir, smoke)
        args = m.base_argv(seed, out_dir, smoke)
        m.P2.setv(args, '--experiment', m.P2.E1_EXPERIMENT, m.STOCHLAND_EXPERIMENT)
        return args + m.arm_tail(arm, seed)
    m.arm_argv = arm_argv


# ------------------------------------------------------------------------------------------------ encoding


def encv2(root):
    """The encoder module (experiments.encoder.alternative_objectives) with its workspace at root; the module is imported
    once, so a later call with another root stops."""
    os.environ['ENCV2_ROOT'] = str(root)
    from experiments.encoder import alternative_objectives as m
    if Path(m.ROOT) != Path(root):
        raise SystemExit(f'the encoder module\'s root {m.ROOT} is not {root}')
    return m


def stage_encode(which, threads):
    """The encoder module's encode on the CPU: the shared encoder's checkpoint (which = 's2xe', the only choice) into
    FATE/encv2 (latents of LARRY, CellTag-multi and Watermelon, and the corpus-validation likelihoods)."""
    if which == 's2xe':
        from experiments.common.weights import same_weights
        ckpt, root = S2XE_CKPT, FATE / 'encv2'
        if not same_weights(ckpt, S2XE_SHA):
            raise SystemExit('the shared encoder checkpoint differs from its recorded sha256')
    ev = encv2(root)
    out = ev.LAT / ckpt.stem
    if (out / 'encode.json').exists():
        raise SystemExit(f'{out} exists')
    import torch
    torch.set_num_threads(threads)
    started = time.time()
    ev.encode(ckpt, 'cpu')
    rec = read_json(out / 'encode.json')
    rec['s2xe_fate'] = {'seconds': time.time() - started, 'threads': threads, 'device': 'cpu', 'runtime_head': git_head(WORK)}
    write_json(out / 'encode.json', rec)
    log(f'encoded {ckpt.stem} in {time.time() - started:.0f}s: {rec["latent"]}')


ENC = FATE / 'enc'                                         # the comparison encoders trained on the shared encoder corpus
SHAREDENC_DATA = paths.work('encoder/shared', 'codec', 'data')   # its corpus/ = the shared encoder's corpus pack
ENC_ARMS = {   # name: (code path, codec arm spec): the shared recipe (count_splitting_codec.RECIPE), seed 0, no adaptation
    's1xe': ('codec', {'kind': 'nb', 'latent': 128, 'corpus_tag': 's2xe'}),     # count VAE (also an ablation chain)
    's0rxe': ('codec', {'kind': 'gauss', 'latent': 128, 'corpus_tag': 's2xe'}),  # Gaussian reconstruction
    'mkxe': ('encv2', {'kind': 'mask'}),                                       # masked genes (the encoder module's mask arm)
}


def stage_enc_gpu(arms):
    """GPU: each comparison encoder trained once (seed 0) on the shared encoder's corpus pack (the encoder corpus plus the
    LARRY and CellTag-multi non-test cells without technical duplicates of test cells) with the shared recipe, the
    objective being the only difference from the count-split encoder; then the latents of every LARRY, CellTag-multi and
    Watermelon cell (the codec's encode_stage for the codec arms, the encoder module's encode for the mask arm) ->
    FATE/enc.  Resumable."""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('enc-gpu needs a CUDA device')
    pack = read_json(SHAREDENC_DATA / 'corpus' / 'pack.json')
    if pack.get('corpus_tag') != 's2xe' or sha(SHAREDENC_DATA / 'corpus' / 'train_meta.npz') != sha(SHAREDENC_META):
        raise SystemExit('the corpus pack is not the shared encoder\'s pack')
    from experiments.encoder import count_splitting_codec as c1
    c1.DATA, c1.CKPT, c1.OUT = SHAREDENC_DATA, ENC / 'ckpt', ENC / 'out'
    for arm in arms:
        path, spec = ENC_ARMS[arm]
        if path == 'codec':
            c1.ARMS[arm] = spec
            if not c1.arm_ckpt_path(arm).exists():
                log(f'train {arm} ({spec}) on {SHAREDENC_DATA / "corpus"}')
                c1.train(arm, 'cuda', seed=0)
    ev = encv2(ENC / 'encv2')                               # sets c1.CKPT / c1.OUT to its own root
    if 'mkxe' in arms:
        ev.NEW['mkxe'], ev.KIND_OF['mkxe'] = dict(ENC_ARMS['mkxe'][1]), 'mask'
        c1.DATA = SHAREDENC_DATA
        if not ev.ckpt_path('mkxe').exists():
            log(f'train mkxe (masked-gene objective) on {SHAREDENC_DATA / "corpus"}')
            ev.train_corpus('mkxe', seed=0)
    c1.DATA = STAGE1 / 'data'                               # targets: LARRY, CellTag-multi, Watermelon and the corpus-validation sets
    for arm in arms:
        if ENC_ARMS[arm][0] == 'codec':
            ck = ENC / 'ckpt' / f'{arm}.pt'
            saved = (c1.CKPT, c1.OUT)
            c1.CKPT, c1.OUT = ENC / 'ckpt', ENC / 'out'
            try:
                if not (ENC / 'out' / 'latent' / arm / 'encode.json').exists():
                    c1.encode_stage(ck, 'cuda')
            finally:
                c1.CKPT, c1.OUT = saved
        elif not (ev.LAT / 'mkxe' / 'encode.json').exists():
            ev.encode(ev.ckpt_path('mkxe'), 'cuda')
    log(f'encoders done: {arms}')


def enc_latent_dir(arm):
    return ENC / 'out' / 'latent' / arm if ENC_ARMS[arm][0] == 'codec' else ENC / 'encv2' / 'out' / 'latent' / arm


def enc_sroot(arm):
    """Workspace of an encoder's training view: the count-VAE encoder's view holds its ablation chain (FATE/W1); the other
    comparison encoders live in FATE/enc/<arm>/W."""
    return FATE / SIDE['s1'][1] if arm == 's1xe' else ENC / arm / 'W'


def stage_enc_space(arm, threads):
    """CPU, for one encoder trained by enc-gpu: (1) W/reps/weinreb<arm> = its LARRY latents in the benchmark order (the
    core's reps_stage; latent sha256 = its encode record); (2) the training view W/reps/weinreb<arm>x with the kept rows of
    the shared-space training view (no excluded-clone cell, no duplicate partner in any training or validation set; its
    own training-cell standardization); (3) the diagnostic WOT in the view with the de-duplicated pools (the frozen-space
    WOT readout; for the count-VAE encoder also the WOT row and the WOT training table of its ablation chain)."""
    lat = enc_latent_dir(arm)
    enc = read_json(lat / 'encode.json')
    if not (ENC / 'ckpt' / f'{arm}.pt').exists() and ENC_ARMS[arm][0] == 'codec':
        raise SystemExit(f'{arm}: no checkpoint')
    m = CH(arm)
    if not (m.SPACE_CFG[arm]['rep_dir'] / 'build.json').exists():
        m.reps_stage(lat / 'W.npz', lat / 'encode.json', STAGE1,
                     f'encoder {arm} ({ENC_ARMS[arm][1]["kind"]} objective) trained once (seed 0) on the shared corpus pack with '
                     f'the shared recipe, no adaptation; encoded on the GPU into {lat} (checkpoint {enc["checkpoint_sha256"][:12]})')
    mv = CH(arm + 'X', sroot=enc_sroot(arm))
    cfg = mv.SPACE_CFG[arm + 'X']
    rep_dir = cfg['rep_dir']
    if not (rep_dir / 'build.json').exists():
        kept = np.load(VIEWS / 'W' / 'reps' / 'weinrebs2xex' / 'kept_rows.npy')
        meta = mv.metadata()
        mv._REP.clear()
        Z = mv.rep_array()[kept]
        sub = meta.iloc[kept].reset_index(drop=True)
        mu, sd = mv.standardization(Z, sub['split'].astype(str).to_numpy())
        rep_dir.mkdir(parents=True, exist_ok=False)
        np.save(rep_dir / 'kept_rows.npy', kept)
        np.savez(rep_dir / 'representations.npz', scvi128=Z.astype(np.float32))
        sub.to_csv(rep_dir / 'metadata.tsv', sep='\t', index=False)
        np.savez(rep_dir / 'metric_standardization.npz', mean=mu[0], std=sd[0])
        manifest = read_json(cfg['coords']['rep_dir'] / 'split_manifest.json')
        manifest.update(dataset=f'weinreb{arm}x', n_cells=int(len(kept)),
                        view={'of': str(cfg['coords']['rep_dir']), 'kept': 'the kept rows of the shared-space training view'})
        write_json(rep_dir / 'split_manifest.json', manifest)
        write_json(rep_dir / 'build.json', {'utc': now(), 'representations_sha256': sha(rep_dir / 'representations.npz'),
                                            'metadata_sha256': sha(rep_dir / 'metadata.tsv'),
                                            'metric_standardization_sha256': sha(rep_dir / 'metric_standardization.npz'),
                                            'kept_rows_sha256': sha(rep_dir / 'kept_rows.npy'), 'dim': 128,
                                            'times': sorted(set(sub['time'].astype(float).tolist())), 'environment': mv.env()})
        log(f'{arm} view built: {len(kept)} cells')
    mv.SPACE_CFG.update(space_cfgs())                        # the new build.json fingerprints
    if not (mv.OUT / 'wot.json').exists():
        dedup_diagnosis_pools(mv, pool_masks()['partner'])
        mv.wot_stage(threads)
        w = read_json(mv.OUT / 'wot.json')
        w['s2xe_fate'] = {'diagnosis_pools': 'partners of target cells removed (pool-masks.npz)', 'encoder': arm}
        write_json(mv.OUT / 'wot.json', w)
    log(f'{arm}: reps, view and WOT ready ({mv.OUT})')


def enc_ckpt(arm):
    return ENC / 'ckpt' / f'{arm}.pt' if ENC_ARMS[arm][0] == 'codec' else ENC / 'encv2' / 'ckpt' / f'{arm}.pt'


def enc_ct(arm):
    """The self-coupling core's CellTag-multi module (its own instance, wot_free_1004_celltag_<arm>) bound to an
    encoder's CellTag-multi space (FATE/enc/<arm>/C)."""
    key = f'enc-ct-{arm}'
    if key not in _M:
        m = CH(arm + 'C', sroot=ENC / arm / 'C')
        m.SPACE_CFG.update(space_cfgs())
        ct = fresh_copy('experiments.self_coupling.celltag_multi', name=f'wot_free_1004_celltag_{arm}', register=True,
                        reuse=True)
        ct.WF = m
        _M[key] = ct
    return _M[key]


def stage_enc_score(threads):
    """The encoder comparison, descriptive: count splitting (the shared encoder, name 's2xe') and every comparison encoder
    with readouts: the frozen-space WOT (LARRY days 6 and 4 with the de-duplicated scorer; CellTag-multi day 21 with the
    CellTag-multi protocol) and the lineage-supervised probe (100 % of the reference clones; 10 % = per-clone mean of 10
    draws), each encoder against count splitting (paired clone bootstrap, one-sided p) -> FATE/score/encoders.json."""
    sc = SC()
    c_f = sc.cf()
    cal = sc.CalEval(pool_masks()['partner'])
    names = ['s2xe'] + [a for a in ENC_ARMS if (enc_sroot(a) / 'out' / 'wot.json').exists()]
    out = {'utc': now(), 'encoders': names, 'runtime_head': git_head(WORK)}
    with sc.ro().limit_threads(threads):
        rows = {f'WOT ({a})': [(None, (CH('s2xeX') if a == 's2xe' else CH(a + 'X', sroot=enc_sroot(a))).fixed_arrays('WOT'))]
                for a in names}
        out['weinreb_wot'] = sc.score_rows(rows, [(f'WOT ({a})', 'WOT (s2xe)') for a in names if a != 's2xe'], cal=cal)
        out['probe'] = {}
        for T in (6.0, 4.0):
            c = cal.ctx(T)[0]
            day = f'day{int(T)}'
            S = {}
            for a in names:
                path = FATE / 'score' / f'probe-{a}.npz'
                if path.exists():
                    with np.load(path) as z:
                        for frac in ('100', '10'):
                            S[(a, frac)] = z[f'{day}__{frac}'].mean(0)
            res = {}
            for (a, frac), s_ in S.items():
                res[f'{a}|{frac}'] = c_f.paired_clone_test(c['g'] - s_, c['weights'])
                if a != 's2xe' and ('s2xe', frac) in S:
                    t = c_f.paired_clone_test(S[('s2xe', frac)] - s_, c['weights'])
                    t['p_one_sided_greater'] = sc.one_sided(t)
                    res[f'{a}|{frac} - s2xe|{frac}'] = t
            out['probe'][day] = res
        cts = {'s2xe': CT(1)}
        cts.update({a: enc_ct(a) for a in names if a != 's2xe' and (ENC / a / 'C' / 'out' / 'wot-C.npz').exists()})
        if len(cts) > 1:
            ct0 = CT(1)
            cf, Dm, P, c = ct0.WF.M()['cf'], ct0.WF.D(), ct0.pac(), ct0.ctx()
            crow, cscore = {}, {}
            for a, ct in cts.items():
                crow[a], cscore[a] = P.summarize([(None, Dm.cm_calibrated('C', ct.wot_arrays()))], c)
            ccon = {}
            for a in cts:
                if a != 's2xe':
                    t = {k: cf.paired_clone_test(cscore['s2xe'][k] - cscore[a][k], c['weights']) for k in ('uncal', 'cal')}
                    t['cal']['p_one_sided_greater'] = sc.one_sided(t['cal'])
                    ccon[f'WOT-C ({a}) - WOT-C (s2xe)'] = t
            out['celltag_wot'] = {'rows': crow, 'contrasts': ccon, 'n_clones': int(c['n'])}
    write_json(FATE / 'score' / 'encoders.json', out)
    log(f'encoders scored: {names}')


def stage_enc_c(arm, threads):
    """The encoder comparison on CellTag-multi: the encoder's CellTag-multi latents in the cell order of the
    second-lineage-systems export (c_reps), the CellTag-multi sources, then the CellTag-multi WOT (the core's CellTag-multi wot_stage: its check
    of the WOT code, then WOT in the encoder's CellTag-multi coordinates) -> FATE/enc/<arm>/C/out/wot-C.npz."""
    ck = enc_ckpt(arm)
    m = CH(arm + 'C', sroot=ENC / arm / 'C')
    c_reps(m, enc_latent_dir(arm), arm, ck, sha(ck))
    m.SPACE_CFG.update(space_cfgs())
    ct = fresh_copy('experiments.self_coupling.celltag_multi', name=f'wot_free_1004_celltag_{arm}', register=True,
                    reuse=True)
    ct.WF = m
    if not (m.OUT / 'c-sources.npz').exists():
        ct.sources_stage()
    if not (m.OUT / 'wot-C.npz').exists():
        ct.wot_stage(threads)
    log(f'{arm}: CellTag-multi WOT ready ({m.OUT / "wot-C.npz"})')


# ------------------------------------------------------------------------------------------------ representations


def stage_reps():
    """The representation directory of every LARRY cell = the shared encoder's LARRY latents in the benchmark order (the
    core's reps_stage: the encoding's target pack is the base codec's, latent sha256 = its encode record); the
    CellTag-multi directory = its CellTag-multi latents in the cell order of the second-lineage-systems export (c_reps,
    with a check of that order against the base codec's CellTag-multi latents)."""
    lat = FATE / 'encv2' / 'out' / 'latent' / 's2xe'
    m = CH('s2xe')
    if not (m.SPACE_CFG['s2xe']['rep_dir'] / 'build.json').exists():
        m.reps_stage(lat / 'W.npz', lat / 'encode.json', STAGE1,
                     'the shared space: seed 0 of the shared encoder, encoded on the CPU by the encoder module\'s encode '
                     'into ' + str(lat))
    c_reps(m, lat)


def c_reps(m, lat, name='s2xe', ckpt=None, ckpt_sha=S2XE_SHA):
    """The CellTag-multi representation directory of an encoding without adaptation (the core's CellTag-multi reps code
    with this encoding as the latent source): the shared encoder (the default name), or a comparison encoder trained
    by enc-gpu."""
    import pandas as pd
    ckpt = ckpt or S2XE_CKPT
    out = space_cfgs()[f'{name}C']['rep_dir']
    if (out / 'build.json').exists():
        log(f'{out} exists')
        return
    from experiments.fate import pretrained_dynamics_adaptation_celltag_multi as P
    PA = m.PA
    meta_path = P.C_SRC / 'metadata.tsv'
    meta = pd.read_csv(meta_path, sep='\t', keep_default_na=False, dtype={'clone': str})
    split = meta['split'].astype(str).to_numpy()
    with np.load(P.C_SRC / 'representations.npz') as z:
        S = z['scvi128'].astype(np.float32)
    with np.load(PA.CODEC_LAT / 's0' / 'C.npz') as z:
        S0 = z['z']
    order_gate = float(np.abs(S0 - S).max())
    if S0.shape != S.shape or order_gate > 1e-4:
        raise SystemExit(f'codec C cells are not in the export order (max abs {order_gate})')
    from experiments.common.weights import same_weights
    enc = read_json(lat / 'encode.json')
    # the latent was encoded with the expected encoder: its record names the expected file, or names this checkpoint
    # file and this file holds the expected weights
    expected = enc['checkpoint_sha256'] == ckpt_sha or (enc['checkpoint_sha256'] == sha(ckpt)
                                                        and same_weights(ckpt, ckpt_sha))
    if not expected or sha(lat / 'C.npz') != enc['latent']['C']['npz_sha256']:
        raise SystemExit(f'the {name} C latent differs from its records')
    with np.load(lat / 'C.npz') as z:
        Z = z['z'].astype(np.float32)
    if Z.shape != (len(meta), 128) or not np.isfinite(Z).all():
        raise SystemExit(f'unexpected latent array {Z.shape}')
    mu, sd = PA.standardization(Z, split)
    train = split == 'train'
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / 'representations.npz', scvi128=Z)
    shutil.copyfile(meta_path, out / 'metadata.tsv')
    np.savez(out / 'metric_standardization.npz', mean=mu[0], std=sd[0])
    scale = {f'{name}_c_train_per_dim_std': {'min': float(Z[train].std(0).min()), 'median': float(np.median(Z[train].std(0))),
                                             'max': float(Z[train].std(0).max())},
             f'{name}_c_train_total_variance': float(Z[train].var(0).sum()),
             'scvi128_train_total_variance': float(S[train].var(0).sum())}
    if sha(PA.CATALOG / 'gene_vocab.parquet') != PA.VOCAB_SHA:
        raise SystemExit('gene vocabulary changed')
    manifest = {
        'dataset': f'celltag{name}', 'n_cells': int(len(meta)), 'dim': 128,
        'representation_note': ('CellTag-multi iEP cells in the order, metadata and splits of the second-system export '
                                f'(its representations/celltagiep directory); coordinates are the {name} latents '
                                '(no adaptation), raw, not rescaled. The array key "scvi128" is the adapter\'s fixed name.'),
        'encoder': {'vae_checkpoint': str(ckpt), 'vae_sha256': ckpt_sha,
                    'gene_vocab': str(PA.CATALOG / 'gene_vocab.parquet'), 'gene_vocab_sha256': PA.VOCAB_SHA,
                    'n_vocab_genes': PA.N_VOCAB},
        'codec_encoder': {'name': name, 'arm': enc.get('arm'), 'kind': enc.get('kind'), 'adapt_target': None,
                          'latent_source': str(lat / 'C.npz'), 'latent_source_sha256': enc['latent']['C']['npz_sha256'],
                          'encode_record': str(lat / 'encode.json'), 'encode_record_sha256': sha(lat / 'encode.json')},
        'metadata': {'source': str(meta_path), 'sha256': sha(meta_path)}, 'scale': scale,
        'order_gate_codec_s0_vs_export_max_abs': order_gate}
    write_json(out / 'split_manifest.json', manifest)
    write_json(out / 'build.json', {'utc': now(), 'representations_sha256': sha(out / 'representations.npz'),
                                    'metadata_sha256': sha(out / 'metadata.tsv'), 'environment': m.env(), **scale})
    log(f'C reps built: {out} {scale}; order check {order_gate}')


# ------------------------------------------------------------------------------------------------ the training view


def targets_and_partners(m):
    """(target, partner) row masks over the full LARRY metadata: target = test-split cells and every cell of the 831
    excluded clones (they hold the scored test clones); partner = the other member of a technical-duplicate pair (same
    library group, same cell barcode; experiments.states.technical_duplicates pairs.npz, category LARRY) whose member is
    a target cell (the shared encoder corpus's rule)."""
    meta = m.metadata()
    split = meta['split'].astype(str).to_numpy()
    ev = m.M()['diag'].Context().ev
    clone = ev['clone_of']
    in_x = (clone >= 0) & np.isin(clone, ev['exclusion_clones'])
    target = (split == 'test') | in_x
    with np.load(DUP_PAIRS) as z:
        w = z['cat'] == 0
        a, b = z['i'][w].astype(np.int64), z['j'][w].astype(np.int64)
    partner = np.zeros(len(split), dtype=bool)
    partner[a[target[b]]] = True
    partner[b[target[a]]] = True
    return target, partner, in_x, split, ev


def stage_view():
    """The training view (W/reps/weinrebs2xex): the shared space without (i) every training / validation cell of the
    excluded clones (every day) and (ii) every training / validation cell that is the partner of a target cell;
    test-split cells stay (exports, population scoring).  Own metadata, training-cell standardization and kept_rows.npy
    (the core's view format).  Pool check: the view's training rows equal the encoder corpus's LARRY leaf, and no target
    or partner cell is in the view's training or validation rows."""
    m = CH('s2xeX')
    cfg = m.SPACE_CFG['s2xeX']
    rep_dir = cfg['rep_dir']
    if (rep_dir / 'build.json').exists():
        raise SystemExit(f'{rep_dir} exists')
    target, partner, in_x, split, ev = targets_and_partners(m)
    meta = m.metadata()
    t = meta['time'].astype(float).to_numpy()
    fit = (split == 'train') | (split == 'val')
    drop = fit & (in_x | partner)
    kept = np.where(~drop)[0].astype(np.int64)
    tm = np.load(SHAREDENC_META)
    leaf = np.sort(tm['global_cell_id'][tm['leaf'] == LEAF_W] - LEAF_OFFSET).astype(np.int64)
    train_rows = kept[split[kept] == 'train']
    gate = {'train_rows_equal_corpus_weinreb_leaf': bool(np.array_equal(train_rows, leaf)),
            'n_train': int(len(train_rows)), 'n_leaf': int(len(leaf)),
            'targets_in_train_or_val': int((target[kept] & (split[kept] != 'test')).sum()),
            'partners_in_train_or_val': int((partner[kept] & (split[kept] != 'test')).sum()),
            'test_cells_kept': int((split[kept] == 'test').sum()), 'test_cells_total': int((split == 'test').sum())}
    gate['pass'] = (gate['train_rows_equal_corpus_weinreb_leaf'] and gate['targets_in_train_or_val'] == 0
                    and gate['partners_in_train_or_val'] == 0 and gate['test_cells_kept'] == gate['test_cells_total'])
    if not gate['pass']:
        raise SystemExit(f'the pool check failed: {gate}')
    counts = {f'{s_}_day{int(T_)}': {'kept': int(((split == s_) & np.isclose(t, T_) & ~drop).sum()),
                                     'dropped_exclusion_clone': int(((split == s_) & np.isclose(t, T_) & drop & in_x).sum()),
                                     'dropped_partner_only': int(((split == s_) & np.isclose(t, T_) & drop & ~in_x).sum())}
              for s_ in ('train', 'val', 'test') for T_ in (2.0, 4.0, 6.0)}
    Z = m.rep_array()[kept]
    sub = meta.iloc[kept].reset_index(drop=True)
    mu, sd = m.standardization(Z, sub['split'].astype(str).to_numpy())
    rep_dir.mkdir(parents=True, exist_ok=False)
    np.save(rep_dir / 'kept_rows.npy', kept)
    np.savez(rep_dir / 'representations.npz', scvi128=Z.astype(np.float32))
    sub.to_csv(rep_dir / 'metadata.tsv', sep='\t', index=False)
    np.savez(rep_dir / 'metric_standardization.npz', mean=mu[0], std=sd[0])
    full = cfg['coords']['rep_dir']
    manifest = read_json(full / 'split_manifest.json')
    note = {'kept': ('every cell except the train / validation cells of the 831 excluded clones (every day) and the train / '
                     'validation technical-duplicate partners (pairs.npz, LARRY category) of test-split or excluded-clone cells'),
            'n_kept': int(len(kept)), 'counts': counts, 'pairs': {'path': str(DUP_PAIRS), 'sha256': sha(DUP_PAIRS)},
            'corpus_train_meta': {'path': str(SHAREDENC_META), 'sha256': sha(SHAREDENC_META)}, 'gate_G_pool': gate}
    manifest.update(dataset='weinrebs2xex', n_cells=int(len(kept)), view={'of': str(full), **note})
    write_json(rep_dir / 'split_manifest.json', manifest)
    write_json(rep_dir / 'build.json', {'utc': now(), 'representations_sha256': sha(rep_dir / 'representations.npz'),
                                        'metadata_sha256': sha(rep_dir / 'metadata.tsv'),
                                        'metric_standardization_sha256': sha(rep_dir / 'metric_standardization.npz'),
                                        'kept_rows_sha256': sha(rep_dir / 'kept_rows.npy'), 'dim': 128,
                                        'times': sorted(set(sub['time'].astype(float).tolist())), 'environment': m.env()})
    np.savez(FATE / 'out' / 'pool-masks.npz', target=target, partner=partner, in_x=in_x, drop=drop)
    write_json(FATE / 'out' / 'view.json', {'utc': now(), 'rep_dir': str(rep_dir), 'gate_G_pool': gate, 'counts': counts,
                                            'pool_masks_sha256': sha(FATE / 'out' / 'pool-masks.npz')})
    log(f'view built: {len(kept)} cells; pool check {gate}')


def pool_masks():
    rec = read_json(FATE / 'out' / 'view.json')
    if sha(FATE / 'out' / 'pool-masks.npz') != rec['pool_masks_sha256']:
        raise SystemExit('pool-masks.npz changed')
    with np.load(FATE / 'out' / 'pool-masks.npz') as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------------------------------------ WOT


def dedup_diagnosis_pools(m, partner):
    """The diagnostic WOT contexts with every partner row removed from their target pools (test context: training day-4
    cells outside the excluded clones and atlas_d6; validation context: its pools); sources unchanged."""
    mods = m.M()
    diag, ef = mods['diag'], mods['ef']
    rows = np.flatnonzero(partner)
    base_ctx, base_val = diag.Context, ef.val_context
    if getattr(base_ctx, '_s2xe_dedup', False):
        return

    class Context(base_ctx):
        _s2xe_dedup = True

        def __init__(self):
            super().__init__()
            self.pool4 = np.setdiff1d(self.pool4, rows)
            self.pool6 = np.setdiff1d(self.pool6, rows)

    def val_context(ctx, evs):
        v = base_val(ctx, evs)
        v.pool4, v.pool6 = np.setdiff1d(v.pool4, rows), np.setdiff1d(v.pool6, rows)
        return v
    diag.Context, ef.val_context = Context, val_context


def stage_wot(threads):
    """The core's wot_stage in the training view with the de-duplicated diagnostic pools: the WOT (default) row
    (out/wot-diag.npz), the reference table used to check the projection (tables/WOT.npz, pools of the view),
    the WOT training-pool rows and the validation criterion."""
    m = CH('s2xeX')
    dedup_diagnosis_pools(m, pool_masks()['partner'])
    ctx = m.M()['diag'].Context()
    log(f'de-duplicated diagnosis pools: day 4 {len(ctx.pool4)}, day 6 {len(ctx.pool6)}')
    m.wot_stage(threads)
    w = read_json(m.OUT / 'wot.json')
    w['s2xe_fate'] = {'diagnosis_pools': 'partners of target cells removed (pool-masks.npz)',
                      'pool4': int(len(ctx.pool4)), 'pool6': int(len(ctx.pool6)),
                      'pool_masks_sha256': read_json(FATE / 'out' / 'view.json')['pool_masks_sha256']}
    write_json(m.OUT / 'wot.json', w)


# ------------------------------------------------------------------------------------------------ the LARRY chain

ARMS_W = ('L-e', 'D1-r1', 'D1-r2', 'D1-r2-perm',                       # rounds 0-2, permuted table
          'D1-r1-perm', 'D2-r1', 'D2-r1-perm', 'D1-r1-det', 'D1-r1-sink', 'D1-r1-nocurl',   # ablations of round 1
          'L-e-det')                                                                     # deterministic landscape, round 0
PT_BASE = {'r0': 'L-e'}                                    # a pretrained-start round -> the random-init arm it repeats


def replace_value(args, flag, value):
    args = list(args)
    args[args.index(flag) + 1] = str(value)
    return args


def wf_command(m, arm, seed):
    """The executed command (module arguments) of an arm and seed in the core's main LARRY space (WF_S2XA/runs: the
    reference commands this chain repeats with its own dataset, output directory and tables)."""
    return m.P2.module_args((WF_S2XA / 'runs' / arm / f'seed{seed}' / 'command.txt').read_text())


def pt_of(arm):
    """(prefix, round key) of a pretrained-start arm '<prefix>-r<k>', or None."""
    head, _, tail = arm.rpartition('-')
    ok = head.isalpha() and head.isupper() and len(head) >= 2 and tail in PT_BASE   # prefixes such as PT, PTC
    return (head, tail) if ok else None


def expected_argv(m, arm, seed, out_dir):
    """The command an arm must run: the reference command of the same arm and seed (wf_command) with --dataset (the
    view's dataset), --output-dir and --psrc-targets (this chain's table) changed; a pretrained-start arm runs its
    random-init arm's command plus the core's fine-tuning init flags with the registered checkpoint."""
    if arm in LAM_ARMS:                                     # the random-init command with lambda changed
        real = LAM_ARMS[arm][1]
        ref = replace_value(wf_command(m, real, seed), '--dataset', m.SPACE_CFG[m.SPACE]['dataset'])
        ref = replace_value(replace_value(ref, '--output-dir', out_dir), '--lambda-psrc', f'{m.LAMBDA:g}')
        design, round_, _ = m.ARMS[real]
        return replace_value(ref, '--psrc-targets', m.table_path(design, round_, seed))
    if arm in SIDE_ARMS:                                    # ablation chains: the reference command of the matching space
        tag, real = SIDE_ARMS[arm]
        ref = m.P2.module_args((WF_ROOT / SIDE[tag][2] / 'runs' / real / f'seed{seed}' / 'command.txt').read_text())
        return replace_value(replace_value(ref, '--dataset', m.SPACE_CFG[m.SPACE]['dataset']), '--output-dir', out_dir)
    pt = pt_of(arm)
    base = PT_BASE[pt[1]] if pt else ('L-e' if arm == 'L-e-det' else arm)
    ref = replace_value(wf_command(m, base, seed), '--dataset', m.SPACE_CFG[m.SPACE]['dataset'])
    if arm == 'L-e-det':                                    # the deterministic landscape's --experiment
        ref = replace_value(ref, '--experiment', le_det_experiment(m, seed))
    ref = replace_value(ref, '--output-dir', out_dir)
    design, round_, _ = m.ARMS[arm]
    if design != 'none':
        ref = replace_value(ref, '--psrc-targets', m.table_path(design, round_, seed))
    if pt:
        ref += ['--init-checkpoint', str(m.init_checkpoint(arm, seed)), '--init-min-match-ratio', '1.0']
    return ref


def le_det_experiment(m, seed):
    """The --experiment of the reference deterministic-landscape command (round-1 ablation) of the seed; checks that this
    command equals the reference round-1 command except --experiment, so the deterministic round 0 is round 0 with that
    one change."""
    det, d1 = wf_command(m, 'D1-r1-det', seed), wf_command(m, 'D1-r1', seed)
    exp = det[det.index('--experiment') + 1]
    strip = lambda a: replace_value(replace_value(a, '--experiment', 'X'), '--output-dir', 'X')     # noqa: E731
    if strip(det) != strip(d1) or exp != m.P2.E1_EXPERIMENT:
        raise SystemExit('the reference deterministic-landscape command does not differ from round 1 by --experiment only')
    return exp


def pt_record(prefix):
    path = FATE / 'W' / 'pt' / prefix / 'init.json'
    rec = read_json(path)
    if sha(rec['checkpoint']) != rec['sha256']:
        raise SystemExit(f'{rec["checkpoint"]} differs from {path}')
    return rec


def PT(prefix):
    """Round 0 of the pretrained-start chain, <prefix>-r0, in the same view: its own runs, exports and labels under
    FATE/W/pt/<prefix>, initialised from the registered checkpoint. Rounds 1 and 2 of prefix PT are trained from this
    round 0 by experiments.self_coupling.ablations (chain pt)."""
    m = CH('s2xeX', sroot=FATE / 'W' / 'pt' / prefix)
    if getattr(m, '_pt_prefix', None) == prefix:
        return m
    rec = pt_record(prefix)
    arms = {f'{prefix}-r0': ('none', None, False)}
    m.ARMS.update(arms)
    base_init = m.init_checkpoint
    m.init_checkpoint = lambda arm, seed: Path(rec['checkpoint']) if arm in arms else base_init(arm, seed)
    m._pt_prefix = prefix
    return m


SIDE = {   # ablation chains in their own space: tag -> (space, workspace, core space of the reference commands)
    '26': ('s2xeX26', 'W26', 's2xa26'),   # the training view without day 4
    's1': ('s1xeX', 'W1', 's1xa'),        # the count-VAE (reconstruction) encoder in the same training view
}
# round 0 of the ablation chains; their round 1 is trained by experiments.self_coupling.ablations (chains 26 and s1)
SIDE_ARMS = {'L-e-26': ('26', 'L-e'), 'L-e-s1': ('s1', 'L-e')}


def SIDE_CH(tag):
    space, d, _ = SIDE[tag]
    return CH(space, sroot=FATE / d)


def CH26():
    """The ablation chain in the training view without day 4: own runs, tables, exports and labels in FATE/W26."""
    return SIDE_CH('26')


LAM_GRID = (0.3, 1.0, 3.0)                                 # --lambda-psrc grid (1 = the main chain)


def lam_tag(v):
    return f'L{v:g}'


LAM_TAGS = tuple(lam_tag(v) for v in LAM_GRID if v != 1.0)
LAM_ARMS = {f'{a}-{lam_tag(v)}': (lam_tag(v), a) for v in LAM_GRID if v != 1.0
            for a in ('D1-r1', 'D1-r2', 'D1-r2-perm',                                   # the lambda selection, then lambda*
                      'D1-r1-perm', 'D1-r1-det', 'D2-r1', 'D2-r1-perm', 'D1-r1-sink', 'D1-r1-nocurl')}   # ablations at lambda*


def lam_star():
    """The selected lambda of the self-coupling chain (FATE/W/out/lam-choice.json), 1 before the choice exists."""
    p_ = FATE / 'W' / 'out' / 'lam-choice.json'
    return float(read_json(p_)['chosen_lambda']) if p_.exists() else 1.0


def LAM(tag):
    """The self-coupling chain at another lambda in the training view: round 1 on the main chain's round-1 tables
    (projected by round 0, so independent of lambda), round-2 tables projected by this chain's round 1; own runs,
    tables, exports, labels and criteria under FATE/W/lam/<tag>; the main chain's WOT table."""
    lam = float(tag[1:])
    m = CH('s2xeX', sroot=FATE / 'W' / 'lam' / tag)
    if getattr(m, '_lam', None) == lam:
        return m
    main_tables = VIEWS / 'W' / 'tables'
    base_tp = m.table_path
    m.LAMBDA = lam
    m.table_path = lambda design, round_, seed: (main_tables / f'{design}-r{round_}-s{seed}.npz'
                                                 if round_ == 1 and design in ('D1', 'D2') else base_tp(design, round_, seed))
    m.wot_table = lambda: main_tables / 'WOT.npz'
    m._lam = lam
    return m


def real_arm(arm):
    return SIDE_ARMS[arm][1] if arm in SIDE_ARMS else LAM_ARMS[arm][1] if arm in LAM_ARMS else arm


def chain(arm=None, prefix=None):
    if arm in SIDE_ARMS:
        return SIDE_CH(SIDE_ARMS[arm][0])
    if arm in LAM_ARMS:
        return LAM(LAM_ARMS[arm][0])
    if prefix in LAM_TAGS:
        return LAM(prefix)
    pt = pt_of(arm) if arm else None
    prefix = prefix or (pt[0] if pt else None)
    return PT(prefix) if prefix else CH('s2xeX')


def stage_pt_register(prefix, checkpoint, note):
    """Records a pretrained checkpoint (path, sha256, note) as the start of the arms <prefix>-r<k>: round 0 here, rounds
    1 and 2 of prefix PT in experiments.self_coupling.ablations; the pretrained start of this pipeline (prefix PT) and
    other studies' continuation checkpoints (their own prefixes)."""
    if pt_of(f'{prefix}-r0') is None:
        raise SystemExit(f'prefix {prefix} is not allowed')
    path = FATE / 'W' / 'pt' / prefix / 'init.json'
    write_json(path, {'utc': now(), 'prefix': prefix, 'checkpoint': str(Path(checkpoint).resolve()),
                      'sha256': sha(checkpoint), 'note': note, 'runtime_head': git_head(WORK)}, exist_ok=False)
    log(f'registered {prefix}: {checkpoint}')


def stage_recipe(prefix=None):
    """Recipe check: every arm's command (the chain module's arm_argv) equals expected_argv, for every seed."""
    m = SIDE_CH(prefix) if prefix in SIDE else chain(prefix=prefix)
    arms = ([a for a, (t, _) in SIDE_ARMS.items() if t == prefix] if prefix in SIDE else
            [a for a, (t, _) in LAM_ARMS.items() if t == prefix] if prefix in LAM_TAGS else
            [f'{prefix}-r0'] if prefix else list(ARMS_W))
    out = {'utc': now(), 'space': m.SPACE, 'arms': {}, 'pass': True}
    for arm in arms:
        for seed in SEEDS:
            run_dir = m.RUNS / real_arm(arm) / f'seed{seed}'
            got, want = m.arm_argv(real_arm(arm), seed, run_dir), expected_argv(m, arm, seed, run_dir)
            ok = got == want
            out['arms'][f'{arm}|{seed}'] = {'equal': ok, 'argv': got} if ok else {'equal': False, 'got': got, 'want': want}
            out['pass'] &= ok
    write_json(m.OUT / f'recipe{"-" + prefix if prefix else ""}.json', out)
    log(f'recipe {"pass" if out["pass"] else "FAIL"} ({len(out["arms"])} commands)')
    if not out['pass']:
        raise SystemExit('the recipe check failed')


def stage_smoke(arm):
    """CPU: two updates and a tiny export of an arm (the core's smoke; a per-source arm uses a uniform smoke table).
    --arm tables-direct-26: the direct 2 -> 6 tables of the view without day 4 on the CPU, from the newest smoke run of
    that view's round 0."""
    if arm == 'tables-direct-26':                            # direct tables from the newest round-0 smoke run of the view
        m = CH26()
        ds = m.SPACE_CFG['s2xeX26']['dataset']
        runs = sorted((r for r in Path(m.ROOT / 'scratch').glob('smoke-L-e-[0-9]*/run')
                       if f'--dataset {ds}' in (r / 'command.txt').read_text()), key=lambda r: r.stat().st_mtime)
        if not runs:
            raise SystemExit('run smoke --arm L-e-26 first')
        m.tables_direct_stage(0, smoke=True, source=runs[-1])
        return
    m = chain(arm)
    arm = real_arm(arm)
    table = None
    if m.ARMS[arm][0] != 'none':
        before = set(Path(m.ROOT / 'scratch').glob('smoke-table-*'))
        m.smoke_table()
        new = sorted(set(Path(m.ROOT / 'scratch').glob('smoke-table-*')) - before)
        table = new[-1] / 'uniform.npz'
    m.smoke(arm, table)


def stage_job(arm, seed):
    """GPU: train one arm and seed (the checked command), then export its samples (the core's job)."""
    m = chain(arm)
    run_dir = m.RUNS / real_arm(arm) / f'seed{seed}'
    if m.arm_argv(real_arm(arm), seed, run_dir) != expected_argv(m, arm, seed, run_dir):
        raise SystemExit('the command differs from the checked recipe')
    pt = pt_of(arm)
    if pt:
        pt_record(pt[0])
    m.job(real_arm(arm), seed)


def stage_tables(round_, seed, gate=False, prefix=None):
    """GPU: one round's tables of one seed from the chain's source model (the core's tables_stage; --gate: the core's
    table check); prefix 26: the direct 2 -> 6 tables of the view without day 4 from its round 0 (the core's
    tables_direct_stage, pools in the view)."""
    if prefix == '26':
        m = CH26()
        if not (m.RUNS / 'L-e' / f'seed{seed}' / 'results.json').exists():
            raise SystemExit(f'round 0 of the view without day 4, seed {seed}, has not finished')
        m.tables_direct_stage(seed)
        return
    m = SIDE_CH(prefix) if prefix in SIDE else chain(prefix=prefix)
    src = m.source_run(round_, seed)
    if not (src / 'results.json').exists():
        raise SystemExit(f'{src} has not finished')
    m.tables_stage(round_, seed, gate=gate)


def stage_classify(threads, prefix=None):
    """Labels of every finished export (the core's classify: KNN(20) in the space's train-split z-scores) with the
    de-duplicated reference set (atlas_main without the duplicate partners, dedup_classifier); for the main chain also
    the old-scorer labels of round 2 (classify_old)."""
    m = SIDE_CH(prefix) if prefix in SIDE else chain(prefix=prefix)
    base = m.Classifier
    m.Classifier = dedup_classifier(m)                       # reference set without the duplicate partners
    try:
        m.classify(threads)
    finally:
        m.Classifier = base
    for p in sorted(m.LABELS.glob('*.json')):
        rec = read_json(p)
        if rec.get('classifier', {}).get('amendment_1') is None:
            rec['classifier'].update(atlas='atlas_main without the partner cells (84,219), amendment 1', amendment_1=True)
            write_json(p, rec)
    if prefix is None:                                        # the old-scorer row: round 2 labelled with atlas_main
        classify_old(m, base, threads)


def stage_view26():
    """The training view without its day-4 cells (W/reps/weinrebs2xex26, every split), so training sees only (2, 6)
    pairs; own metadata, training-cell standardization and kept_rows.npy (rows of the full metadata).  Pool check: the
    kept rows are the view's kept rows of days 2 and 6, no day-4 row, and the training rows are the encoder corpus's LARRY
    leaf at days 2 and 6."""
    m = CH26()
    cfg = m.SPACE_CFG['s2xeX26']
    rep_dir = cfg['rep_dir']
    if (rep_dir / 'build.json').exists():
        raise SystemExit(f'{rep_dir} exists')
    kx = np.load(VIEWS / 'W' / 'reps' / 'weinrebs2xex' / 'kept_rows.npy')
    meta = m.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    kept = kx[np.isclose(t[kx], 2.0) | np.isclose(t[kx], 6.0)].astype(np.int64)
    tm = np.load(SHAREDENC_META)
    leaf = np.sort(tm['global_cell_id'][tm['leaf'] == LEAF_W] - LEAF_OFFSET).astype(np.int64)
    leaf26 = leaf[np.isclose(t[leaf], 2.0) | np.isclose(t[leaf], 6.0)]
    train_rows = kept[split[kept] == 'train']
    gate = {'no_day4_row': bool(not np.isclose(t[kept], 4.0).any()), 'subset_of_view': bool(np.isin(kept, kx).all()),
            'train_rows_equal_corpus_weinreb_leaf_days_2_6': bool(np.array_equal(train_rows, leaf26)),
            'n_kept': int(len(kept)), 'n_train': int(len(train_rows)),
            'n_view_day4_dropped': int(np.isclose(t[kx], 4.0).sum())}
    gate['pass'] = gate['no_day4_row'] and gate['subset_of_view'] and gate['train_rows_equal_corpus_weinreb_leaf_days_2_6']
    if not gate['pass']:
        raise SystemExit(f'the pool check of the view without day 4 failed: {gate}')
    Z = m.rep_array()[kept]
    sub = meta.iloc[kept].reset_index(drop=True)
    mu, sd = m.standardization(Z, sub['split'].astype(str).to_numpy())
    rep_dir.mkdir(parents=True, exist_ok=False)
    np.save(rep_dir / 'kept_rows.npy', kept)
    np.savez(rep_dir / 'representations.npz', scvi128=Z.astype(np.float32))
    sub.to_csv(rep_dir / 'metadata.tsv', sep='\t', index=False)
    np.savez(rep_dir / 'metric_standardization.npz', mean=mu[0], std=sd[0])
    manifest = read_json(cfg['coords']['rep_dir'] / 'split_manifest.json')
    manifest.update(dataset='weinrebs2xex26', n_cells=int(len(kept)),
                    view={'of': str(VIEWS / 'W' / 'reps' / 'weinrebs2xex'), 'kept': 'the training view without day 4',
                          'gate_G_pool_26': gate})
    write_json(rep_dir / 'split_manifest.json', manifest)
    write_json(rep_dir / 'build.json', {'utc': now(), 'representations_sha256': sha(rep_dir / 'representations.npz'),
                                        'metadata_sha256': sha(rep_dir / 'metadata.tsv'),
                                        'metric_standardization_sha256': sha(rep_dir / 'metric_standardization.npz'),
                                        'kept_rows_sha256': sha(rep_dir / 'kept_rows.npy'), 'dim': 128,
                                        'times': sorted(set(sub['time'].astype(float).tolist())), 'environment': m.env()})
    write_json(FATE / 'out' / 'view26.json', {'utc': now(), 'rep_dir': str(rep_dir), 'gate_G_pool_26': gate})
    log(f'view without day 4 built: {len(kept)} cells; pool check {gate}')


def classify_old(m, base_classifier, threads):
    """The old-scorer row of round 2: round 2 (every finished seed) labelled with the core's classifier on atlas_main
    (88,390 cells, duplicate partners included), in the core's classify format -> W/labels-oldscorer/D1-r2-s<seed>.npz."""
    old = m.SROOT / 'labels-oldscorer'
    test_rows, val_rows = m.fate_sources()
    clf = None
    with m.limit_threads(threads):
        for s_ in SEEDS:
            d, target = m.EXPORTS / f'D1-r2-s{s_}', old / f'D1-r2-s{s_}.npz'
            if target.exists() or not (d / 'summary.json').exists():
                continue
            d, rec = m.export_dir(d.name)
            clf = clf or base_classifier(threads)
            arrays = {}
            with np.load(d / 'fate64.npz') as z:
                if not (np.array_equal(z['test_rows'], test_rows) and np.array_equal(z['val_rows'], val_rows)):
                    raise SystemExit(f'{d}: source rows differ')
                for kk in ('test_t4', 'test_t6', 'val_t4', 'val_t6'):
                    n = len(test_rows) if kk.startswith('test') else len(val_rows)
                    arrays[kk] = clf.labels(z[kk]).reshape(n, m.K)
            old.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **arrays)
            write_json(target.with_suffix('.json'), {'utc': now(), 'run': d.name, 'export_sha256': rec['sha256'],
                                                     'labels_sha256': sha(target),
                                                     'classifier': {'space': m.SPACE, 'k': 20, 'atlas': 'atlas_main (88,390)',
                                                                    'standardization': 'train split', 'old_scorer': True}})
            log(f'old-scorer labels of round 2, seed {s_}')


# ------------------------------------------------------------------------------------------------ snapshot baselines

BL = FATE / 'bl'
BL_FRAMEWORKS = ('otcfm', 'pisde', 'prescient')
BL_ROW = {'otcfm': 'OT-CFM', 'pisde': 'PI-SDE', 'prescient': 'PRESCIENT'}
EV3_S2XA = paths.work('sde_baselines', 's2xa')          # the baselines' earlier space (reference checks only)


def EV():
    """The snapshot-baseline module (experiments.baselines.sde_baselines) with its root in FATE/bl and a space 'e' = the
    shared-space training view (arm 's2xe', codec name 'n2nxe128' for its representation directory); its fate export
    and classifier read the full shared-space directory and this pipeline's fate rows."""
    if 'ev' in _M:
        return _M['ev']
    os.environ['EVALV3_ROOT'] = str(BL)
    for k in ('ENCV2_ROOT', 'CWM_BOTTLENECK_ROOT', 'CWM_TIER1_WORKSPACE', 'EVALV3_FOLD'):
        os.environ.pop(k, None)
    from experiments.baselines import sde_baselines as ev
    if Path(ev.E3) != BL:
        raise SystemExit(f'the baseline module\'s root {ev.E3} is not {BL}')
    ev.SPACES['e'] = {'arm': 's2xe', 't1ws': BL / 'tier1ws', 'p2': BL / 'p2', 'benches': ('weinreb',),
                      'what': 'LARRY in the shared-space training view (per-cell fate pipeline)'}
    ev.P2.CODECS['s2xe'] = ('n2nxe128', S2XE_CKPT, 's2xe')
    ev.S2XA_REP = VIEWS / 'W' / 'reps' / 'weinrebs2xe'
    ev.FATE_ROWS = BL / 'fate-rows.npz'
    # export_argv reads the source time from the held-out view directory (views_dir()/weinreb/metadata.tsv), which this
    # pipeline has no use for: point it at the baselines' own directory (times 2, 4, 6 -> source time 2, no '-from' suffix)
    ev.views_dir = lambda: BL / 'tier1ws' / 'reps' / 'n2nxe128'
    _M['ev'] = ev
    return ev


def bl_rep_dir():
    ev = EV()
    ev.use('e')
    return ev.P2.rep_root('s2xe') / ev.P2.REP_NAME['weinreb']


def stage_bl_prep():
    """The baselines' LARRY directory = the training view in the baseline module's format (its representation-directory
    code with the view's rows: representations, metadata, train statistics by its train_statistics), this pipeline's
    fate rows (the per-source objective's 939 test and 342 validation sources, equal to the baseline module's), and the
    split data (the snapshot-baseline split export).  First a split check: the same export of the baseline module's
    earlier-space directory (EV3_S2XA) reproduces its split files."""
    import pandas as pd
    ev = EV()
    gate_path = BL / 'gt-split.json'
    if not gate_path.exists():
        ev.SPACES['g'] = {'arm': 's2xa', 't1ws': EV3_S2XA / 'tier1ws', 'p2': BL / 'gate' / 'p2', 'benches': ('weinreb',),
                          'what': 'split check: the earlier-space directory, split export into this workspace'}
        ev.use('g')
        ev.P2.split('s2xa', 'weinreb')
        mine, ref = ev.P2.split_dir('s2xa', 'weinreb'), EV3_S2XA / 'encv2' / 'p2' / 'split' / 's2xa' / 'weinreb' / 'weinreb_scvi128'
        cmp = {n: sha(mine / n) == sha(ref / n) for n in ('train.pt', 'val.pt', 'test.pt', 'fate_train.pt',
                                                          'uniform_weights.pt', 'metric_standardization.npz')}
        write_json(gate_path, {'utc': now(), 'files_equal_eval_v3': cmp, 'pass': all(cmp.values())})
        log(f'split check {cmp}')
    if not read_json(gate_path)['pass']:
        raise SystemExit('the split check failed')
    out = bl_rep_dir()
    view = VIEWS / 'W' / 'reps' / 'weinrebs2xex'
    if not (out / 'build.json').exists():
        meta = pd.read_csv(view / 'metadata.tsv', sep='\t')
        with np.load(view / 'representations.npz') as z:
            Z = z['scvi128'].astype(np.float32)
        out.mkdir(parents=True, exist_ok=False)
        np.savez(out / 'representations.npz', scvi128=Z)
        shutil.copyfile(view / 'metadata.tsv', out / 'metadata.tsv')
        mean, std = ev.train_statistics(Z, meta)
        np.savez(out / 'metric_standardization.npz', mean=mean[0], std=std[0])
        src = read_json(ev.S2XA_REP / 'split_manifest.json')
        manifest = {'dataset': 'weinreb', 'n_cells': int(len(meta)), 'dim': 128,
                    'representation_note': ('the LARRY training view of the per-cell fate pipeline (rows: every cell except '
                                            'the train / validation cells of the excluded clones and the partners of target '
                                            'cells; coordinates: the shared space, raw). The array key "scvi128" is the '
                                            'adapter\'s fixed name.'),
                    'encoder': src['encoder'], 'view': read_json(view / 'split_manifest.json').get('view'),
                    'source': {'dir': str(view), 'representations_sha256': sha(view / 'representations.npz'),
                               'metadata_sha256': sha(view / 'metadata.tsv')}}
        write_json(out / 'split_manifest.json', manifest)
        S = ev.ps2()
        test_rows, val_rows = S.fate_sources()
        BL.mkdir(parents=True, exist_ok=True)
        np.savez(ev.FATE_ROWS, test_rows=test_rows, val_rows=val_rows)
        with np.load(EV3_S2XA / 'fate-rows.npz') as r:
            same_rows = bool(np.array_equal(r['test_rows'], test_rows) and np.array_equal(r['val_rows'], val_rows))
        if not same_rows:
            raise SystemExit('fate rows differ from the baseline module\'s')
        write_json(out / 'build.json', {'utc': now(), 'representations_sha256': sha(out / 'representations.npz'),
                                        'metadata_sha256': sha(out / 'metadata.tsv'),
                                        'metric_standardization_sha256': sha(out / 'metric_standardization.npz'),
                                        'fate_rows': {'file': str(ev.FATE_ROWS), 'sha256': sha(ev.FATE_ROWS),
                                                      'equal_eval_v3': same_rows}, 'environment': ev.environment()})
        log(f'baseline directory {out}')
    ev.use('e')
    ev.P2.split('s2xe', 'weinreb')


def stage_bl_train(framework, seeds):
    """GPU: the baseline module's stage_train in space 'e' (the accepted commands with this pipeline's paths: the
    snapshot-baseline pipeline's mapping and checks), then the fate export (64 samples per source, held_out_export
    --fate64) of every seed."""
    ev = EV()
    if not (bl_rep_dir() / 'build.json').exists():
        raise SystemExit('bl-prep has not run')
    ev.stage_train('e', framework, 'weinreb', seeds)
    for s in seeds:
        ev.fate_export('e', framework, 'weinreb', s)


def bl_classifier(ev, threads):
    """The baseline module's S2xaClassifier on the full shared-space directory with the de-duplicated reference set
    (atlas_main without the duplicate partners, 84,219 cells; statistics of the full training split)."""
    from sklearn.neighbors import KNeighborsClassifier
    partner = pool_masks()['partner']
    clf = ev.S2xaClassifier.__new__(ev.S2xaClassifier)
    S = ev.ps2()
    cf = S.M()['cf']
    meta = S.metadata()
    split = meta['split'].astype(str).to_numpy()
    names = meta['cell_type'].astype(str).to_numpy()
    z = np.load(ev.S2XA_REP / 'representations.npz')['scvi128'].astype(np.float32)
    clf.mu, clf.sd = S.standardization(z, split)
    with np.load(S.CF_EVALSET) as e_:
        rows = e_['atlas_main']
    rows = rows[~partner[rows]]
    clf.n_atlas = int(len(rows))
    zs = ((z - clf.mu) / clf.sd).astype(np.float32)
    clf.model = KNeighborsClassifier(n_neighbors=cf.N_CLASSIFIER, n_jobs=threads).fit(zs[rows], names[rows])
    clf.index = {name: i for i, name in enumerate(cf.CELLTYPES)}
    return clf


SD = BL / 'scdiffeq'


def stage_sd_prep():
    """scDiffEq inputs (the scDiffEq module's stage_prep with this pipeline's space and pool): train-cells.npz = the
    training view's train rows (84,219) in raw shared-space coordinates, W = KEGG log growth per day on day-2 cells and 1
    elsewhere (the authors' weights; growth check: PRESCIENT's file equals the WOT mapping on training day-2 cells);
    sources.npz = the 939 test and 342 validation fate sources, the 5,650 population sources, the view's validation
    day-2 cells (secondary rule) and the 859 cells of scDiffEq's own metric."""
    m = CH('s2xeX')
    from experiments.baselines import scdiffeq as S1
    X = m.rep_array()
    meta = m.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    kept = np.load(m.SPACE_CFG['s2xeX']['kept_rows'])
    pool = kept[split[kept] == 'train']
    if len(pool) != 84219:
        raise SystemExit(f'unexpected training pool {len(pool)}')
    g = m.M()['diag'].Context().growth()
    import torch
    w = torch.load(S1.PRESCIENT_GROWTH, map_location='cpu', weights_only=False)['w'][0]
    w = np.asarray(w, dtype=np.float64)
    if sha(S1.PRESCIENT_GROWTH) != S1.PRESCIENT_GROWTH_SHA:
        raise SystemExit('PRESCIENT growth file changed')
    d2 = np.where(np.isclose(t, 2.0))[0]
    tr = d2[split[d2] == 'train']
    rank = {r: i for i, r in enumerate(d2)}
    growth_diff = float(np.abs(w[[rank[r] for r in tr]] - g[tr]).max())
    if growth_diff > 1e-6:
        raise SystemExit(f'the growth check failed {growth_diff}')
    wvec = np.ones(len(pool), dtype=np.float64)
    on2 = np.isclose(t[pool], 2.0)
    wvec[on2] = g[pool[on2]]
    if not np.isfinite(wvec).all():
        raise SystemExit('growth missing on the pool')
    test_rows, val_rows = m.fate_sources()
    pop_rows = np.where(np.isclose(t, 2.0) & (split == 'test'))[0]
    valsrc_rows = kept[(split[kept] == 'val') & np.isclose(t[kept], 2.0)]
    ref = read_json(S1.REF859)
    t3_rows = np.array(ref['subsets']['unique_test.all_fates']['index'], dtype=np.int64)
    (SD / 'inputs').mkdir(parents=True, exist_ok=True)
    np.savez(SD / 'inputs' / 'train-cells.npz', rows=pool.astype(np.int64), coords=X[pool].astype(np.float32),
             time=t[pool].astype(np.float32), W=wvec.astype(np.float32))
    sets = {'fate_test': np.asarray(test_rows, dtype=np.int64), 'fate_val': np.asarray(val_rows, dtype=np.int64),
            'pop': pop_rows.astype(np.int64), 'valsrc': valsrc_rows.astype(np.int64), 't3': t3_rows}
    arrays = {}
    for k, rows in sets.items():
        arrays[f'{k}_rows'] = rows
        arrays[f'{k}_coords'] = X[rows].astype(np.float32)
    np.savez(SD / 'inputs' / 'sources.npz', **arrays)
    write_json(SD / 'inputs' / 'inputs.json', {
        'utc': now(), 'space': 's2xe (training view s2xeX)', 'train_cells': {'sha256': sha(SD / 'inputs' / 'train-cells.npz'),
                                                                             'n': int(len(pool)),
                                                                             'n_by_day': {str(d): int(np.isclose(t[pool], d).sum())
                                                                                          for d in (2.0, 4.0, 6.0)}},
        'sources': {'sha256': sha(SD / 'inputs' / 'sources.npz'), 'n': {k: int(len(v)) for k, v in sets.items()}},
        'GT_growth_max_abs_diff': growth_diff, 'reference': 'the scDiffEq module\'s stage_prep (long-training settings in the job)'})
    log(f'scDiffEq inputs: pool {len(pool)}; sources {({k: len(v) for k, v in sets.items()})}; growth diff {growth_diff:.1e}')


def stage_sd_classify(threads):
    """scDiffEq's primary candidate per seed (the checkpoint of lowest validation loss, 'best') labelled with the
    de-duplicated classifier -> FATE/bl/scdiffeq/fate/best-s<seed>-fate.npz (class fractions of the fate sources)."""
    ev = EV()
    S = ev.ps2()
    test_rows, val_rows = S.fate_sources()
    clf = None
    (SD / 'fate').mkdir(parents=True, exist_ok=True)
    with S.limit_threads(threads):
        for s_ in SEEDS:
            d = SD / 'runs' / f'seed{s_}'
            target = SD / 'fate' / f'best-s{s_}-fate.npz'
            if target.exists() or not (d / 'samples-best.json').exists():
                continue
            srec = read_json(d / 'samples-best.json')
            if sha(d / 'samples-best.npz') != srec['samples_sha256']:
                raise SystemExit(f'{d}: samples changed')
            clf = clf or bl_classifier(ev, threads)
            z = np.load(d / 'samples-best.npz')
            if not (np.array_equal(z['fate_test_rows'], test_rows) and np.array_equal(z['fate_val_rows'], val_rows)):
                raise SystemExit(f'seed {s_}: source rows differ')
            fr, shares = {}, {}
            for kk, n in (('test_t4', len(test_rows)), ('test_t6', len(test_rows)), ('val_t4', len(val_rows)),
                          ('val_t6', len(val_rows))):
                counts = S.counts6(clf.labels(z[f'fate_{kk}']).reshape(n, ev.K_FATE), ev.K_FATE)
                fr[kk] = counts / ev.K_FATE
                shares[kk] = ev.branch_share(counts)
            np.savez_compressed(target, **fr)
            write_json(target.with_suffix('.json'), {'utc': now(), 'candidate': 'best', 'seed': s_,
                                                     'samples_sha256': srec['samples_sha256'], 'fate_npz_sha256': sha(target),
                                                     'branch_share': shares, 'classifier': 'amendment 1 (84,219)'})
            log(f'scDiffEq seed {s_} classified')


def stage_bl_classify(threads):
    """Class fractions of every finished baseline export (the baseline module's fate labelling: S2xaClassifier on the
    full shared-space directory = KNN(20) on atlas_main without the duplicate partners in train-split z-scores, counts6 /
    64) -> FATE/bl/fate/<f>-s<s>-fate.npz."""
    ev = EV()
    S = ev.ps2()
    test_rows, val_rows = S.fate_sources()
    out_dir = BL / 'fate'
    out_dir.mkdir(parents=True, exist_ok=True)
    clf = None
    with S.limit_threads(threads):
        for f in BL_FRAMEWORKS:
            for s in SEEDS:
                path = ev.run_dir('e', f, 'weinreb', s) / 'fate64' / 'fate64.npz'
                target = out_dir / f'{f}-s{s}-fate.npz'
                if target.exists() or not path.exists():
                    continue
                clf = clf or bl_classifier(ev, threads)
                arrays, shares = {}, {}
                with np.load(path) as z:
                    if not (np.array_equal(z['test_rows'], test_rows) and np.array_equal(z['val_rows'], val_rows)):
                        raise SystemExit(f'{path}: source rows differ')
                    for key in ('test_t4', 'test_t6', 'val_t4', 'val_t6'):
                        n = len(test_rows) if key.startswith('test') else len(val_rows)
                        counts = S.counts6(clf.labels(z[key]).reshape(n, ev.K_FATE), ev.K_FATE)
                        arrays[key] = counts / ev.K_FATE
                        shares[key] = ev.branch_share(counts)
                np.savez_compressed(target, **arrays)
                write_json(target.with_suffix('.json'), {'utc': now(), 'fate64': str(path), 'fate64_sha256': sha(path),
                                                         'fate_npz_sha256': sha(target), 'branch_share': shares,
                                                         'classifier': ('S2xaClassifier on ' + str(ev.S2XA_REP) +
                                                                        ', atlas_main without the partners (amendment 1)')})
                log(f'classified {f} seed {s}')


# ------------------------------------------------------------------------------------------------ CellTag-multi


def CT(round_=1):
    """The core's CellTag-multi module (its own instance per round) bound to the CellTag-multi chain module.  Round 1 =
    rounds 0 and 1 of CellTag-multi in FATE/C; round 2 = the table and student steps once more in FATE/C/r2 with the
    round-1 model as the tables' source model (the LARRY chain's round-2 step): its round-1 arm there is CellTag-multi
    round 2; sources, WOT and the CPU readiness are round 1's."""
    key = f'ct{round_}'
    if key in _M:
        return _M[key]
    m = CH('s2xeC') if round_ == 1 else CH('s2xeC', sroot=FATE / 'C' / 'r2')
    if round_ == 2:
        m.OUT = FATE / 'C' / 'out'
        m.TEACHERS, m.CRITERIA = m.SROOT / 'out' / 'teachers', m.SROOT / 'out' / 'criteria'
    m.addendum_bound = bound
    m.CELLTAG_SMOKE_REF = WF_S2XA / 'runs' / 'L-e' / 'seed0' / 'results.json'   # the CellTag-multi smokes' cfg reference
    ct = fresh_copy('experiments.self_coupling.celltag_multi', name=f'wot_free_1004_celltag_s2xe_r{round_}', register=True,
                    reuse=True)
    ct.WF = m
    _M[key] = ct
    return ct


def CTL(tag, round_=1):
    """The CellTag-multi self-coupling chain at another lambda (its own module instance): round 1 on the main round-1
    tables (projected by round 0, independent of lambda) in FATE/C/lam/<tag>, round 2 in FATE/C/lam/<tag>/r2 with
    tables projected by this chain's round 1; sources, WOT and the CPU readiness are the main chain's (FATE/C/out)."""
    key = f'ctl-{tag}-{round_}'
    if key in _M:
        return _M[key]
    root = FATE / 'C' / 'lam' / tag
    m = CH('s2xeC', sroot=root if round_ == 1 else root / 'r2')
    m.OUT = FATE / 'C' / 'out'
    m.TEACHERS, m.CRITERIA = m.SROOT / 'out' / 'teachers', m.SROOT / 'out' / 'criteria'
    if round_ == 1:
        m.TABLES = FATE / 'C' / 'tables'
    m.LAMBDA = float(tag[1:])
    m.addendum_bound = bound
    m.CELLTAG_SMOKE_REF = WF_S2XA / 'runs' / 'L-e' / 'seed0' / 'results.json'
    ct = fresh_copy('experiments.self_coupling.celltag_multi', name=f'wot_free_1004_celltag_s2xe_{tag}_r{round_}',
                    register=True, reuse=True)
    ct.WF = m
    _M[key] = ct
    return ct


def stage_c(step, threads, arm=None, seed=None, gate=False, round_=1, lam=None):
    """CellTag-multi stages (the core's CellTag-multi code): sources, wot (the core's WOT check, then WOT in the shared
    space), gt (the table check on the CPU), smoke --arm (a student with a uniform smoke table), smoke-tables (source:
    the newest round-0 smoke run), ready; GPU: job --arm --seed, tables --seed [--gate] (round 2: source = round 1's D1-C
    of the seed); classify.  --lam <tag>: the same steps in the lambda chain (job D1-C, tables --round 2, classify)."""
    ct = CTL(lam, round_) if lam else CT(round_)
    m = ct.WF
    if lam and step == 'job' and arm != 'D1-C':
        raise SystemExit('a lambda chain trains D1-C only')
    if step == 'sources':
        ct.sources_stage()
    elif step == 'wot':
        ct.wot_stage(threads)
    elif step == 'gt':
        ct.gt_stage(threads)
    elif step == 'smoke':
        table = None
        if ct.ARMS[arm] is not None:
            before = set(Path(m.ROOT / 'scratch').glob('smoke-c-table-*'))
            ct.smoke_table()
            table = sorted(set(Path(m.ROOT / 'scratch').glob('smoke-c-table-*')) - before)[-1] / 'uniform.npz'
        ct.smoke(arm, table)
    elif step == 'smoke-tables':
        runs = sorted(Path(m.ROOT / 'scratch').glob('smoke-c-L-e-C-*/run'))
        if not runs:
            raise SystemExit('no round-0 smoke run of CellTag-multi')
        ct.tables_stage(0, smoke=True, source=runs[-1])
    elif step == 'ready':
        ct.ready()
    elif step == 'job':
        if round_ == 2 and arm != 'D1-C':
            raise SystemExit('round 2 trains D1-C only')
        if lam:                                              # the main chain's command with lambda and its own table only
            ref = replace_value(replace_value(CT(round_).arm_argv('D1-C', seed, Path('X')), '--lambda-psrc',
                                              f'{m.LAMBDA:g}'), '--psrc-targets', ct.table_path(seed))
            if ct.arm_argv('D1-C', seed, Path('X')) != ref:
                raise SystemExit('the lambda command differs from the main chain command beyond lambda and table')
        ct.job(arm, seed)
    elif step == 'tables':
        source = None
        if round_ == 2:
            source = (FATE / 'C' / 'lam' / lam if lam else FATE / 'C') / 'runs' / 'D1-C' / f'seed{seed}'
            if not (source / 'results.json').exists():
                raise SystemExit(f'{source} has not finished')
        else:
            src = m.RUNS / 'L-e-C' / f'seed{seed}'
            if not (src / 'results.json').exists():
                raise SystemExit(f'{src} has not finished')
        ct.tables_stage(seed, gate=gate, source=source)
    elif step == 'classify':
        ct.classify(threads)
    else:
        raise SystemExit(f'unknown CellTag step {step}')


def stage_c_lam_select():
    """The lambda rule on seed 0's CellTag-multi round 2: C_fit = mean over the calibration sources (validation side, no
    clone label) of KL(teacher || student) between the smoothed 3-class compositions ((64 p + 0.5) / 67) of the round-2
    table's teacher row and of the round-2 student's 64 samples; population condition S_pop <= S_pop(round 0, seed 0) +
    1.5 x SD(round-0 S_pop, three seeds); among the grid points that meet it the smallest C_fit (ties within 1e-4: the
    smaller lambda); none: lambda = 1 -> FATE/C/out/lam-choice.json, written once before any score of the lambda runs."""
    target = FATE / 'C' / 'out' / 'lam-choice.json'
    if target.exists():
        raise SystemExit(f'{target} exists')

    def s_pop(ct, arm, seed):
        return read_json(ct.WF.EXPORTS / f'{arm}-s{seed}' / 'summary.json')['best_validation']['best_validation_metric']

    def c_fit(ct):
        st = ct.label_arrays('D1-C', 0)['cal']
        te = ct.teacher_arrays(0)['cal']
        sm = lambda f: (64 * f + 0.5) / (64 + 0.5 * f.shape[1])                                  # noqa: E731
        p_, q_ = sm(te), sm(st)
        return float(np.mean((p_ * (np.log(p_) - np.log(q_))).sum(1)))
    le = [s_pop(CT(1), 'L-e-C', s_) for s_ in SEEDS]
    thr = le[0] + 1.5 * float(np.std(le, ddof=1))
    table = {}
    for v in LAM_GRID:
        r2 = CT(2) if v == 1.0 else CTL(lam_tag(v), 2)
        r1 = CT(1) if v == 1.0 else CTL(lam_tag(v), 1)
        table[f'{v:g}'] = {'round2': {'C_fit': c_fit(r2), 'S_pop': s_pop(r2, 'D1-C', 0)},
                           'round1': {'C_fit': c_fit(r1) if (r1.WF.TEACHERS / 'D1C-r1-s0.npz').exists() else None,
                                      'S_pop': s_pop(r1, 'D1-C', 0)}}
        table[f'{v:g}']['round2']['passes_gate'] = bool(table[f'{v:g}']['round2']['S_pop'] <= thr)
    passing = [v for v in LAM_GRID if table[f'{v:g}']['round2']['passes_gate']]
    if passing:
        best = min(table[f'{v:g}']['round2']['C_fit'] for v in passing)
        chosen = min(v for v in passing if table[f'{v:g}']['round2']['C_fit'] <= best + 1e-4)
    else:
        chosen = 1.0
    write_json(target, {'utc': now(), 'rule': stage_c_lam_select.__doc__, 'L_e_C_S_pop': le, 'gate': thr, 'table': table,
                        'chosen_lambda': chosen, 'runtime_head': git_head(WORK)}, exist_ok=False)
    log(f'CellTag-multi lambda choice: {chosen}; gate {thr:.5f}; {json.dumps(table)[:400]}')


def c_rows():
    """CellTag-multi rows (name -> [(seed, arrays)]) whose seeds are complete: rounds 0, 1 and 2 (round 2 from C/r2), the
    teacher rows of rounds 1 and 2 and WOT (default)."""
    out = {}
    for name, rnd, arm in (('L-e-C', 1, 'L-e-C'), ('D1-C', 1, 'D1-C'), ('D1-C-r2', 2, 'D1-C')):
        ct = CT(rnd)
        if all((ct.WF.LABELS / f'{arm}-s{s}.npz').exists() for s in SEEDS):
            out[name] = [(s, ct.label_arrays(arm, s)) for s in SEEDS]
    for name, rnd in (('T-D1-C', 1), ('T-D1-C-r2', 2)):
        ct = CT(rnd)
        if all((ct.WF.TEACHERS / f'D1C-r1-s{s}.npz').exists() for s in SEEDS):
            out[name] = [(s, ct.teacher_arrays(s)) for s in SEEDS]
    if (FATE / 'C' / 'out' / 'wot-C.npz').exists():
        out['WOT-C'] = [(None, CT(1).wot_arrays())]
    return out


C_PAIRS = [('D1-C', 'L-e-C'), ('D1-C-r2', 'D1-C'), ('D1-C-r2', 'L-e-C'), ('D1-C', 'WOT-C'), ('D1-C-r2', 'WOT-C'),
           ('L-e-C', 'WOT-C'), ('D1-C', 'T-D1-C'), ('D1-C-r2', 'T-D1-C-r2'), ('T-D1-C', 'WOT-C')]


def stage_c_score():
    """CellTag-multi scores (the core's CellTag-multi scoring protocol: the diagnostics' cm_calibrated, cross-fit
    calibration, paired clone bootstrap; per-seed values, the three-seed rule and the one-sided p) ->
    FATE/score/c-score.json (plan_sha256 None: no plan check here)."""
    ct = CT(1)
    wf = ct.WF
    cf = wf.M()['cf']
    Dm = wf.D()
    P = ct.pac()
    c = ct.ctx()
    rows_in = c_rows()
    rows, scores, pers = {}, {}, {}
    for name, per in rows_in.items():
        res = [(s, Dm.cm_calibrated('C', a)) for s, a in per]
        rows[name], scores[name] = P.summarize(res, c)
        pers[name] = res
    const = Dm.cm_constant('C')
    sc = SC()
    contrasts = {}
    for x, y in C_PAIRS:
        if x in scores and y in scores:
            t = {k: cf.paired_clone_test(scores[y][k] - scores[x][k], c['weights']) for k in ('uncal', 'cal')}
            t['cal']['p_one_sided_greater'] = sc.one_sided(t['cal'])
            if any(s is not None for s, _ in pers[x]):
                t['per_seed'] = wf.per_seed_contrast(pers[x], pers[y], c)
            ps = [v['cal'] for v in t.get('per_seed', {}).values()]
            t['reading'] = sc.AV1().reading(*t['cal']['ci95'], ps or None)
            contrasts[f'{x} - {y}'] = t
    out = {'utc': now(), 'plan_sha256': None, 'unit': {'n_clones': int(c['n']), 'n_sources': int(len(c['q']))},
           'rows': rows, 'contrasts': contrasts, 'calibrated_constant': {'ig': const['ig'], 'tb': const['tb']},
           'runtime_head': git_head(WORK)}
    write_json(FATE / 'score' / 'c-score.json', out)
    log(f'C score written: {sorted(rows)}')


# ------------------------------------------------------------------------------------------------ LARRY scores


def SC():
    """The scorer module (experiments.fate.scoring, one shared instance) with its driver set to this module."""
    from experiments.fate import scoring as sc
    sc.D = sys.modules[__name__]
    return sc


def stage_score(threads, prefixes=()):
    """Every available row of the shared space (seeds complete) with the pre-specified contrasts and readings ->
    FATE/score/score.json (plan_sha256 None: no plan check here), then the distribution exports."""
    sc = SC()
    with sc.ro().limit_threads(threads):
        rows = sc.available_rows(prefixes)
        cal = sc.CalEval(pool_masks()['partner'])            # calibration units without the duplicate partners
        res = sc.score_rows(rows, sc.weinreb_pairs(prefixes), cal=cal,
                            old_rows=('D1-r2 (old scorer)', 'WOT (old scorer)'))
    res['amendment_1'] = {'calibration_cells_dropped': cal.n_dropped, 'classifier_reference_set': 84219}
    res['readings'] = sc.readings(res)
    res['lambda'] = lam_record(sc)
    res.update(utc=now(), plan_sha256=None, runtime_head=git_head(WORK), space='s2xe (view s2xeX)',
               prefixes=list(prefixes))
    write_json(FATE / 'score' / 'score.json', res)
    log(f'score written: {sorted(rows)}')
    stage_dist_exports(prefixes)                              # the distribution exports come with every score


def lam_record(sc):
    """The lambda record of the score files: the selected lambda and the rows that stand for each lambda-1 row."""
    return {'chain_lambda_star': lam_star(),
            'star_map': sc.star(),
            'note': ('Table 1, Fig. 3 and the readings use the rows of star_map (the same row at lambda*); the lambda-1 rows '
                     'are kept and reported as such (amendment 6 after_selection)')}


def r11_fit(z, partner, ev, vv, S, threads, val_of=None, clone_draw=None):
    """The lineage-supervised reference's fit (soft-label logistic regression, lineage_supervised_regression) on
    coordinates z (train-split z-scores of the full metadata), the reference rows (training-split day-2 cells of clones
    that are neither test nor validation clones) minus the partner rows; C is chosen on the validation units val_of(T)
    (default: the diagnostics' weinreb_val; the de-duplicated scorer: a1_val, without the partners).
    clone_draw = (seed, d, fraction): only the reference rows of ceil(fraction x clones) clones drawn with
    default_rng(seed + d) from the reference clones (the 10 % probe draws), before the partner rows are removed."""
    from experiments.fate import lineage_supervised_regression as F4
    Dm, M = S.D(), S.M()
    cf, ef = M['cf'], M['ef']
    meta = S.metadata()
    split = meta['split'].astype(str).to_numpy()
    tvec = meta['time'].astype(float).to_numpy()
    mu, sd = S.standardization(z, split)
    zs = ((z - mu) / sd).astype(np.float32)
    test_rows, val_rows = S.fate_sources()
    arrays, info = {}, {}
    for T in (4.0, 6.0):
        tag = f't{int(T)}'
        ref = np.intersect1d(ev[f'ref_rows_{tag}'], vv[f'ref_rows_{tag}'])
        if clone_draw is not None:
            seed0, d, frac = clone_draw
            clones = np.unique(ev['clone_of'][ref])
            pick = np.random.default_rng(seed0 + d).choice(clones, int(np.ceil(frac * len(clones))), replace=False)
            ref = ref[np.isin(ev['clone_of'][ref], pick)]
        n_before = len(ref)
        ref = ref[~partner[ref]] if partner is not None else ref
        if not ((split[ref] == 'train').all() and np.isclose(tvec[ref], 2.0).all()):
            raise SystemExit('a reference row is not a training-split day-2 cell')
        if set(ev['clone_of'][ref].tolist()) & set(ev['exclusion_clones'].tolist()):
            raise SystemExit('a reference row belongs to a test clone')
        desc = ev[f'desc_{tag}'][ev['clone_of'][ref]].astype(np.float64)
        Y = desc / desc.sum(1, keepdims=True)
        v = (val_of or Dm.weinreb_val)(T)
        grid = []
        for C in F4.C_GRID:
            predict, rec = F4.soft_logreg(zs[ref], Y, C)
            vphat = ef.smooth(predict(zs[val_rows])[v['vsel']['src_index']])
            grid.append({'C': C, 'val_log_score_raw': float((v['vw'] * cf.cross_entropy(v['vq'], vphat)).sum()), **rec})
        best = min(grid, key=lambda g_: (g_['val_log_score_raw'], -g_['C']))
        predict, _ = F4.soft_logreg(zs[ref], Y, best['C'])
        arrays[f'test_{tag}'] = predict(zs[test_rows])
        arrays[f'val_{tag}'] = predict(zs[val_rows])
        info[f'day{int(T)}'] = {'n_reference': int(len(ref)), 'n_reference_before_partner_removal': int(n_before),
                                'n_reference_clones': int(len(np.unique(ev['clone_of'][ref]))), 'grid': grid,
                                'chosen_C': best['C']}
    return arrays, info


def stage_enc_probe(arm, threads):
    """The encoder comparison's lineage-supervised probe (the lineage-supervised reference's fit) on an encoder's
    coordinates with 100 % of the reference clones and with 10 % (10 draws of ceil(0.1 n) clones,
    default_rng(20261013 + d)); reference cells without partners, C chosen on the de-duplicated validation units,
    per-clone calibrated scores of the de-duplicated scorer at days 6 and 4 -> FATE/score/probe-<arm>.npz / .json.
    arm s2xe = the count-split encoder itself (its 100 % fit must equal the lineage-supervised reference row; checked).
    8 threads (the LBFGS fit stops at a thread-dependent point)."""
    m = CH('s2xeX')
    S = m.P2
    ev, vv = dict(np.load(S.CF_EVALSET)), dict(np.load(S.EF_VAL))
    z = m.rep_array() if arm == 's2xe' else CH(arm).rep_array()
    partner = pool_masks()['partner']
    cal = SC().CalEval(partner)
    out, info = {}, {}
    with S.limit_threads(threads):
        for frac, draws in (('100', [None]), ('10', list(range(10)))):
            for d in draws:
                arrays, inf = r11_fit(z, partner, ev, vv, S, threads, val_of=a1_val(cal),
                                      clone_draw=None if d is None else (20261013, d, 0.10))
                if arm == 's2xe' and d is None:
                    with np.load(BL / 'fate' / 'r11-fate.npz') as r:
                        diff = max(max_abs(arrays[k], r[k]) for k in r.files)
                    if diff > 1e-12:
                        raise SystemExit(f'the shared encoder\'s 100 % probe differs from the lineage-supervised row by {diff}')
                    info['check_equals_R11_row'] = diff
                for T in (6.0, 4.0):
                    out.setdefault(f'day{int(T)}__{frac}', []).append(cal.calibrated(arrays, f'probe|{arm}', T)['s_cal'])
                info[f'{frac}|{d}'] = {k: {kk: v_ for kk, v_ in v.items() if kk != 'grid'} for k, v in inf.items()}
                log(f'probe {arm} {frac} {d}: C {[v["chosen_C"] for v in inf.values()]}')
    target = FATE / 'score' / f'probe-{arm}.npz'
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **{k: np.stack(v) for k, v in out.items()})
    write_json(target.with_suffix('.json'), {'utc': now(), 'arm': arm, 'threads': threads, 'info': info,
                                             'npz_sha256': sha(target), 'runtime_head': git_head(WORK)})
    log(f'probe {arm} written')


def stage_r11():
    """The lineage-supervised reference in the shared space with 8 threads (LBFGS stops at a thread-dependent point):
    first a reproduction check (the same fit on the baseline module's earlier-space coordinates, EV3_S2XA, without
    partner removal reproduces its r11-fate.npz), then the shared space with the reference cells minus the partners of
    target cells -> FATE/bl/fate/r11-fate.npz. The earlier-space coordinates and fit are not released: without them the
    check is skipped and logged, and the fit in the shared space runs as it does after a passed check."""
    m = CH('s2xeX')
    S = m.P2
    ev, vv = dict(np.load(S.CF_EVALSET)), dict(np.load(S.EF_VAL))
    gate_path = BL / 'gt-r11.json'
    with S.limit_threads(8):
        earlier = (EV3_S2XA / 'tier1ws' / 'reps' / 'n2nx128a' / 'weinreb' / 'representations.npz', EV3_S2XA / 'fate' / 'r11-fate.npz')
        if not gate_path.exists() and all(f.exists() for f in earlier):
            with np.load(earlier[0]) as z:
                za = z['scvi128'].astype(np.float32)
            mine, _ = r11_fit(za, None, ev, vv, S, 8)
            with np.load(earlier[1]) as r:
                diff = {k: max_abs(mine[k], r[k]) for k in r.files}
            write_json(gate_path, {'utc': now(), 'max_abs_diff': diff, 'pass': all(v <= 1e-9 for v in diff.values())})
            log(f'reproduction check {diff}')
        if gate_path.exists():
            if not read_json(gate_path)['pass']:
                raise SystemExit('the reproduction check of the lineage-supervised fit failed')
        else:
            log(f'reproduction check skipped: {", ".join(str(f) for f in earlier if not f.exists())} not in this work '
                'tree (the earlier-space coordinates and fit are not released)')
        partner = pool_masks()['partner']
        arrays, info = r11_fit(m.rep_array(), partner, ev, vv, S, 8, val_of=a1_val(SC().CalEval(partner)))
    info['validation_units'] = 'amendment 1: calibration units without the partners (CalEval calibration side)'
    (BL / 'fate').mkdir(parents=True, exist_ok=True)
    if (BL / 'fate' / 'r11-fate.npz').exists():
        raise SystemExit(f'{BL / "fate" / "r11-fate.npz"} exists: move it away first')
    np.savez_compressed(BL / 'fate' / 'r11-fate.npz', **arrays)
    write_json(BL / 'fate' / 'r11-fate.json', {'utc': now(), 'sha256': sha(BL / 'fate' / 'r11-fate.npz'), **info,
                                               'coordinates': str(m.SPACE_CFG['s2xe']['rep_dir'])})
    log(f'lineage-supervised reference: {json.dumps({k: (v["n_reference"], v["chosen_C"]) for k, v in info.items() if isinstance(v, dict)})}')


CS = FATE / 'cospar'
COSPAR_VENV = paths.third_party('envs', 'cospar')              # CoSpar's own environment (its runs; not used here)
COSPAR_ROWS = {'CoSpar-SPD': 'SPD'}                            # the CoSpar row (pools 'diag', CoSpar map)


def cospar_cells(kind):
    return CS / 'inputs' / f'cells-diag-{kind}.npz'


def stage_cospar_prep(threads):
    """CoSpar inputs in the shared space (the CoSpar module's prep): per kind (test, validation) the WOT context's day-2
    sources and its 12,000 day-4 / day-6 draws from the de-duplicated diagnostic pools, raw coordinates; cell check: the
    per-source objective's wot_chain on these cells reproduces the WOT row (wot-diag.npz) within 1e-12; then the run
    plan files of the CPU jobs (one line per CoSpar run: cells, cost, later day, output)."""
    m = CH('s2xeX')
    dedup_diagnosis_pools(m, pool_masks()['partner'])
    mods = m.M()
    diag, e = mods['diag'], mods['ef']
    ctx = diag.Context()
    vctx = e.val_context(ctx, e.load_evalsets()[0])
    X = m.rep_array()
    meta = m.metadata()
    t = meta['time'].astype(float).to_numpy()
    rec = {'utc': now(), 'space': 's2xe', 'sets': {}}
    (CS / 'inputs').mkdir(parents=True, exist_ok=True)
    for kind, c in (('test', ctx), ('val', vctx)):
        d4 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[0]).choice(c.pool4, m.WOT_DRAWS, replace=False))
        d6 = np.sort(np.random.default_rng(m.WOT_DRAW_SEEDS[1]).choice(c.pool6, m.WOT_DRAWS, replace=False))
        src = np.asarray(c.test_rows)
        rows = np.concatenate([src, d4, d6]).astype(np.int64)
        if len(np.unique(rows)) != len(rows) or not (np.allclose(t[src], 2) and np.allclose(t[d4], 4) and np.allclose(t[d6], 6)):
            raise SystemExit('cell set inconsistent')
        tcode = np.concatenate([np.full(len(src), 2), np.full(len(d4), 4), np.full(len(d6), 6)])
        path = cospar_cells(kind)
        np.savez(path, rows=rows, time=tcode, coords=X[rows].astype(np.float32), coarse=ctx.coarse[rows],
                 n_src=np.array(len(src)), source_pos=np.asarray(c.source_pos), src=src, d4=d4, d6=d6)
        rec['sets'][kind] = {'path': str(path), 'sha256': sha(path), 'n_sources': int(len(src)), 'n_d4': int(len(d4)),
                             'n_d6': int(len(d6))}
    g = ctx.growth()
    params = diag.PARAMETERS['wot']
    base = m.fixed_arrays('WOT')
    gate = {}
    with m.limit_threads(threads):
        for kind in ('test', 'val'):
            z = np.load(cospar_cells(kind))
            f4, f6 = m.P2.fates(m.P2.wot_chain(X.astype(np.float64), z['src'], z['d4'], z['d6'], g, params), ctx.coarse,
                                z['d4'], z['d6'])
            sp = z['source_pos']
            gate[kind] = max(max_abs(f4[sp], base[f'{kind}_t4']), max_abs(f6[sp], base[f'{kind}_t6']))
    rec['GT_cells'] = {'max_abs_diff': gate, 'pass': all(v <= 1e-12 for v in gate.values())}
    write_json(CS / 'inputs' / 'cells.json', rec)
    if not rec['GT_cells']['pass']:
        raise SystemExit(f'the cell check failed {gate}')
    for later in (6, 4):
        lines = [f's2xa --cells {cospar_cells(k)} --cost {cost} --later {later} --out {CS / "runs" / f"s2xe-diag-{k}-{cost}-d{later}"}'
                 for k in ('test', 'val') for cost in ('SPD',)]
        (CS / f'plan-d{later}.txt').write_text('\n'.join(lines) + '\n')
    log(f'CoSpar cells and plans written; cell check {gate}')


def stage_cospar_collect():
    """The CoSpar rows in the shared space (the CoSpar module's cospar_arrays): per source the CoSpar map row normalised
    to 1 and summed over the coarse classes of the later cells (a row with no mass gets the later cells' class
    composition) -> FATE/cospar/out/<row>.npz."""
    cells = read_json(CS / 'inputs' / 'cells.json')
    (CS / 'out').mkdir(parents=True, exist_ok=True)
    for name, cost in COSPAR_ROWS.items():
        arrays, info = {}, {}
        for later in (6, 4):
            for kind in ('test', 'val'):
                d = CS / 'runs' / f's2xe-diag-{kind}-{cost}-d{later}'
                rec = read_json(d / 'run.json')
                if sha(d / 'classsums.npz') != rec['classsums_sha256'] or rec['cells_sha256'] != cells['sets'][kind]['sha256']:
                    raise SystemExit(f'{d}: classsums or cells differ from the records')
                z, c = np.load(d / 'classsums.npz'), np.load(cospar_cells(kind))
                n_src = int(c['n_src'])
                tgt = c['d6'] if later == 6 else c['d4']
                if not (np.array_equal(z['src_rows'], c['src']) and np.array_equal(z['tgt_rows'], tgt)):
                    raise SystemExit(f'{d}: map rows / columns differ from the cell set')
                off = n_src + (len(c['d4']) if later == 6 else 0)
                lab = c['coarse'][off:off + len(tgt)]
                pooled = np.bincount(lab, minlength=6) / len(lab)
                cs_, rs = z['cospar'].astype(np.float64), z['cospar_rowsum'].astype(np.float64)
                zero = rs <= 0
                p = np.where(zero[:, None], pooled[None, :], cs_ / np.where(zero, 1.0, rs)[:, None])
                arrays[f'{kind}_t{later}'] = p[c['source_pos']]
                info[f'd{later}|{kind}'] = {'run': str(d), 'zero_rows_exported_sources': int(zero[c['source_pos']].sum()),
                                            'seconds': rec.get('seconds')}
        np.savez(CS / 'out' / f'{name}.npz', **arrays)
        write_json(CS / 'out' / f'{name}.json', {'utc': now(), 'sha256': sha(CS / 'out' / f'{name}.npz'), 'runs': info})
        log(f'{name}: {info}')


def DG():
    """The core's fate diagnostics (experiments.self_coupling.diagnostics, its own instance wot_free_1004_diag_s2xe) bound
    to the main chain module (its joint bootstrap, calibration, maturity and exact-refit code on this pipeline's rows)."""
    if 'dg' not in _M:
        dg = fresh_copy('experiments.self_coupling.diagnostics', name='wot_free_1004_diag_s2xe', register=True, reuse=True)
        dg.WF = CH('s2xeX')
        _M['dg'] = dg
    return _M['dg']


def reliability(pcal, q, w, bins=10):
    """The diagnostics' ece binning with the per-bin values returned: sources binned by the calibrated probability of
    their predicted class; per bin the clone-weighted mean confidence, the mean observed share of that class in the clone,
    the source count and the weight share; ECE = sum of weight share x |confidence - observed|."""
    pred = pcal.argmax(1)
    conf = pcal[np.arange(len(pcal)), pred]
    obs = q[np.arange(len(q)), pred]
    edges = np.linspace(0, 1, bins + 1)
    out, tot = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        msk = (conf > lo) & (conf <= hi)
        if msk.any():
            mc, mo = float(np.average(conf[msk], weights=w[msk])), float(np.average(obs[msk], weights=w[msk]))
            share = float(w[msk].sum() / w.sum())
            tot += share * abs(mc - mo)
            out.append({'bin': [float(lo), float(hi)], 'mean_confidence': mc, 'observed': mo, 'n_sources': int(msk.sum()),
                        'weight_share': share})
        else:
            out.append({'bin': [float(lo), float(hi)], 'mean_confidence': None, 'observed': None, 'n_sources': 0,
                        'weight_share': 0.0})
    return out, float(tot)


def a1_val(cal):
    """The diagnostics' weinreb_val dict built from CalEval's calibration side (the de-duplicated scorer: calibration
    units without the duplicate partners)."""
    def val(T):
        cv = cal.ctx(T)[1]
        return {'vsel': {'src_index': cv['vsrc_index'], 'clone_pos': cv['vpos'], 'clones': cv['vclones']},
                'vq': cv['vq'], 'vw': cv['vw'], 'n': cv['vn'], 'prior_hat': cv['vprior_hat']}
    return val


def amendment1_diag(dg):
    """The de-duplicated scorer inside the core's diagnostics: weinreb_val returns the calibration side of
    CalEval(partner), so weinreb_calibrated, weinreb_constant and the joint bootstrap fit on the calibration units without
    the duplicate partners; the classifier is dedup_classifier.  Checks the calibrated WOT row against CalEval within
    1e-12 and returns the function that undoes the patches."""
    m = dg.WF
    Dm = m.D()
    cal = SC().CalEval(pool_masks()['partner'])
    val = a1_val(cal)
    saved = (Dm.weinreb_val, m.Classifier)
    Dm.weinreb_val = val
    m.Classifier = dedup_classifier(m)

    def undo():
        Dm.weinreb_val, m.Classifier = saved
    arrays = dg.per_seed_arrays('WOT')[0][1]
    for T in dg.ENDS:
        d = float(np.abs(Dm.weinreb_calibrated(arrays, 'WOT', T, 'first')['s_cal'] - cal.calibrated(arrays, 'WOT', T)['s_cal']).max())
        if d > 1e-12:
            undo()
            raise SystemExit(f'the de-duplicated calibration in the diagnostics differs from CalEval at day {T}: {d}')
    return undo


def stage_diag(threads):
    """Diagnostics of the scored rows: classifier accuracy on the held-out annotated cells, IG by class and the seed
    disagreement against the clone log loss, ECE with its reliability curves (10 bins, every seed), the joint bootstrap
    over clones, seeds and calibration clones -> FATE/score/diag.json.  Everything with the de-duplicated scorer
    (amendment1_diag); the classifier accuracy also with the old reference set (descriptive)."""
    dg = DG()
    m = dg.WF
    Dm = m.D()
    out = {'utc': now(), 'runtime_head': git_head(WORK)}
    with m.limit_threads(threads):
        out['classifier_heldout_old_scorer'] = dg.classifier_heldout(threads)
        out['classifier_heldout_old_scorer']['reference_set'] = 'atlas_main (88,390 cells, with the partners)'
        undo = amendment1_diag(dg)
        undo_lam = lam_diag(dg)
        try:
            out.update(diag_rows(dg, Dm, m, threads))
        finally:
            undo_lam()
            undo()
    with np.load(m.P2.CF_EVALSET) as ev:
        n_ref = int((~pool_masks()['partner'][ev['atlas_main']]).sum())
    out['classifier_heldout']['reference_set'] = f'atlas_main without the partners ({n_ref:,} cells), amendment 1'
    write_json(FATE / 'score' / 'diag.json', out)
    log(f'diag written: rows {out["rows"]}; classifier {out["classifier_heldout"]}')


def diag_rows(dg, Dm, m, threads):
    """The diagnostics of stage_diag on the rows available now (run inside amendment1_diag)."""
    out = {}
    out['classifier_heldout'] = dg.classifier_heldout(threads)
    rows = dg.available_rows()
    out['rows'] = rows
    out['ece_10_bins'], out['reliability'] = {}, {}
    for T in dg.ENDS:
        c = Dm.weinreb_context('first', T)
        w = dg.efm().clone_weights(c['pos'], c['n'])
        day = f'day{int(T)}'
        out['ece_10_bins'][day], out['reliability'][day] = {}, {}
        for name in rows:
            per = [(s, reliability(Dm.weinreb_calibrated(a, name, T, 'first')['pcal'], c['q'], w))
                   for s, a in dg.per_seed_arrays(name)]
            out['ece_10_bins'][day][name] = float(np.mean([e for _, (_, e) in per]))
            out['reliability'][day][name] = {str(s): curve for s, (curve, _) in per}
    dg.r47(threads)
    r47 = read_json(m.OUT / 'r47.json')
    out['ig_by_class'], out['seed_disagreement'] = r47['ig_by_class'], r47['seed_disagreement']
    st = SC().star()                                          # the rows at the selected lambda first
    base = ('L-e', 'D1-r1', 'D1-r2', 'WOT')
    jrows = [r for r in dict.fromkeys([st.get(x, x) for x in base] + list(base)) if r in rows]
    out['joint_bootstrap'] = dg.joint_bootstrap(jrows)
    r2 = st.get('D1-r2', 'D1-r2')
    if 'L-e' in jrows and r2 in jrows:
        jb = dg.joint_bootstrap([r2, 'L-e'])
        out['joint_bootstrap']['round2_minus_round0'] = jb.get('differences', {}).get(f'{r2} - L-e')
        out['joint_bootstrap']['round2_row'] = r2
    out['lambda_rows'] = st
    return out


def lam_diag(dg):
    """The rows at the selected lambda in the diagnostics (the scorer's names with the suffix -L<lambda>, arrays from its
    available_rows) join the diagnostics module's rows; returns the function that undoes the patch."""
    sc = SC()
    st = sc.star()
    rows = sc.available_rows() if st else {}
    extra = {v: rows[v] for v in st.values() if v in rows}
    saved = (dg.per_seed_arrays, dg.ROWS, dg.TEACHERS)
    base_psa = dg.per_seed_arrays
    dg.per_seed_arrays = lambda name: extra[name] if name in extra else base_psa(name)
    dg.ROWS = tuple(dg.ROWS) + tuple(v for v in extra if not v.startswith('T-'))      # sampled rows (seed disagreement too)
    dg.TEACHERS = tuple(dg.TEACHERS) + tuple(v for v in extra if v.startswith('T-'))

    def undo():
        dg.per_seed_arrays, dg.ROWS, dg.TEACHERS = saved
    return undo


def stage_lam_fit(threads):
    """The core's fit (lineage-free S_fit against the run's own table criteria on the 1,024 validation criterion
    sources, and S_pop) for every export of the main chain (lambda = 1) and of each lambda chain; a lambda chain reads
    the main chain's WOT criterion and round-1 criteria (links), its round-2 criteria are its own."""
    main = CH('s2xeX')
    with main.limit_threads(threads):
        main.fit(threads)
        for tag in LAM_TAGS:
            m = LAM(tag)
            if not m.EXPORTS.exists():
                continue
            m.CRITERIA.mkdir(parents=True, exist_ok=True)
            links = {m.OUT / 'criterion-wot.npz': main.OUT / 'criterion-wot.npz'}
            for p_ in sorted(main.CRITERIA.glob('D*-r1-s*.npz')):
                links[m.CRITERIA / p_.name] = p_
            for dst, src in links.items():
                if not dst.exists():
                    dst.symlink_to(src)
            m.fit(threads)
    log('fit written for the lambda grid')


def stage_lam_select():
    """The lambda rule on seed 0's round 2 of the self-coupling chain:
    population condition S_pop <= S_pop(round 0, seed 0) + 1.5 x SD(round-0 S_pop, three seeds); among the grid points
    that meet it the smallest S_fit (ties within 1e-4: the smaller lambda); none: lambda = 1.  Written once, before any
    score of the lambda runs -> FATE/W/out/lam-choice.json."""
    target = FATE / 'W' / 'out' / 'lam-choice.json'
    if target.exists():
        raise SystemExit(f'{target} exists')
    for tag in LAM_TAGS:
        if any(LAM(tag).LABELS.glob('D1-r*.npz')):
            raise SystemExit(f'labels of {tag} exist before the choice')
    fm = read_json(CH('s2xeX').OUT / 'fit.json')['runs']
    le = [fm[f'L-e-s{s_}']['S_pop'] for s_ in SEEDS]
    thr = le[0] + 1.5 * float(np.std(le, ddof=1))
    runs = {1.0: fm}
    for v in LAM_GRID:
        if v != 1.0:
            runs[v] = read_json(LAM(lam_tag(v)).OUT / 'fit.json')['runs']
    table = {}
    for v, fr in runs.items():
        r2, r1 = fr['D1-r2-s0'], fr.get('D1-r1-s0', {})
        table[f'{v:g}'] = {'round2': {'S_fit': r2['S_fit']['mean'], 'S_fit_per_day': r2['S_fit']['per_day'], 'S_pop': r2['S_pop'],
                                      'S_wot': r2.get('S_wot', {}).get('mean'), 'passes_gate': bool(r2['S_pop'] <= thr)},
                           'round1': {'S_fit': (r1.get('S_fit') or {}).get('mean'), 'S_pop': r1.get('S_pop')}}
    passing = [v for v in LAM_GRID if table[f'{v:g}']['round2']['passes_gate']]
    if passing:
        best = min(table[f'{v:g}']['round2']['S_fit'] for v in passing)
        chosen = min(v for v in passing if table[f'{v:g}']['round2']['S_fit'] <= best + 1e-4)
    else:
        chosen = 1.0
    write_json(target, {'utc': now(), 'rule': stage_lam_select.__doc__, 'round0_S_pop': le, 'gate': thr, 'table': table,
                        'chosen_lambda': chosen, 'runtime_head': git_head(WORK)}, exist_ok=False)
    log(f'lambda choice: {chosen}; gate {thr:.5f}; {json.dumps(table)[:400]}')


def stage_fig(task, space, threads, extra=None):
    """Figure computations (experiments.fate.figure_computations): t6 single-fate share, t7 gene correlations with the
    predicted neutrophil share, t1 / t2 fate-bias scores and their map data, t3 example sources and their predicted
    descendants; --space s2xa runs the same code on the earlier adapted space's inputs and checks it against the stored
    outputs of the figure modules (reproduction checks).  The shared-space runs use the de-duplicated scorer (labels of
    the de-duplicated classifier; t6 and t7 need no calibration).  t3 --extra ranks23 / all: the rank-2 and rank-3
    sources of both rules, or all 250 day-6 analysis sources, next to the rank-1 files; fig4e: the rows of round 1 and the
    deterministic landscape only, into separate fig4e files."""
    from experiments.fate import figure_computations as fg
    fg.D = sys.modules[__name__]
    fg.run(task, space, threads, extra)


def stage_teacher_grid(seed, lam=None):
    """GPU: the diagnostics' teacher grid of one seed from this pipeline's round-0 and round-1 models in the training
    view -> FATE/W/out/teacher-grid/grid-s<seed>.npz (the settings are scored in the job).  lam: the round-2 part from
    the round-1 model at that lambda (the lambda-3 chain), its base row checked against that chain's round-2 teacher row
    -> FATE/W/lam/<lam>/out/teacher-grid/; the round-1 part (from round 0) is unchanged."""
    dg = DG()
    dg.WF.addendum_bound = bound
    lm = LAM(lam) if lam else None
    runs = {'L-e': dg.WF.RUNS / 'L-e' / f'seed{seed}',
            'D1-r1': (lm.RUNS if lm else dg.WF.RUNS) / 'D1-r1' / f'seed{seed}'}
    for arm, rd in runs.items():
        if not (rd / 'results.json').exists():
            raise SystemExit(f'{rd} has not finished')
    undo = amendment1_diag(dg)                                # the grid is scored with the de-duplicated scorer
    try:
        if lm is None:                                        # a setting the solver cannot couple is recorded, not fatal
            dg.teacher_grid(seed, skip_lost_mass=True)
        else:
            dg.teacher_grid(seed, run_dirs={'D1-r1': runs['D1-r1']}, ref_teachers={'T-D1-r2': lm.teacher_arrays},
                            out_dir=lm.OUT / 'teacher-grid', skip_lost_mass=True)
    finally:
        undo()


def stage_grid_score(threads, lam='L3'):
    """CPU: the teacher grid's settings of the three seeds as rows of the de-duplicated scorer (calibrated IG pooled over
    seeds and per seed, days 6 and 4); every round-1 setting against the round-1 base, the round-2 halving against the
    round-2 base and the round-2 base against the round-1 base (paired clone bootstrap, one-sided p); the grid jobs'
    base-row checks are carried over -> <grid dir>/grid-score.json."""
    gdir = (LAM(lam).OUT if lam else CH('s2xeX').OUT) / 'teacher-grid'
    sc = SC()
    rows, gates, names, failed = {}, {}, None, {}
    for s_ in SEEDS:
        rec = read_json(gdir / f'grid-s{s_}.json')
        if sha(gdir / f'grid-s{s_}.npz') != rec['arrays']['sha256']:
            raise SystemExit(f'grid-s{s_}.npz changed')
        names = names or list(rec['arrays']['order'])
        if list(rec['arrays']['order']) != names:
            raise SystemExit('grid settings differ between seeds')
        with np.load(gdir / f'grid-s{s_}.npz') as z:
            for i, name in enumerate(names):
                rows.setdefault(f'grid: {name}', []).append(
                    (s_, {k: z[f'{i}|{k}'] for k in ('test_t4', 'test_t6', 'val_t4', 'val_t6')}))
        gates[str(s_)] = rec['gates']
        for name, r_ in rec['settings'].items():
            if 'failed' in r_:
                failed.setdefault(name, {})[str(s_)] = r_['failed']
    r1, r2, h2 = 'base (= T-D1-r1)', 'round 2 base (= T-D1-r2)', 'halving round 2: h^2 / 4 (R36)'
    pairs = [(f'grid: {n}', f'grid: {r1}') for n in names if n not in (r1, r2, h2)]
    pairs += [(f'grid: {h2}', f'grid: {r2}'), (f'grid: {r2}', f'grid: {r1}')]
    cal = sc.CalEval(pool_masks()['partner'])
    with sc.ro().limit_threads(threads):
        res = sc.score_rows(rows, pairs, cal=cal, other_pairs=[])
    res.update(utc=now(), runtime_head=git_head(WORK), base_row_gates=gates, lam=lam, grid_dir=str(gdir), settings=names,
               not_computable=failed)
    write_json(gdir / 'grid-score.json', res)
    log(f'grid scored: {len(names)} settings x {len(SEEDS)} seeds -> {gdir / "grid-score.json"}')


def stage_r50(seed, rounds, threads):
    """The diagnostics' exact refits (r50) from this pipeline's round-1 table of the seed, with the de-duplicated scorer
    -> FATE/W/out/r50-s<seed>.json."""
    dg = DG()
    undo = amendment1_diag(dg)
    try:
        dg.r50(seed, rounds, threads)
    finally:
        undo()


FIG_EXPORTS = FATE / 'exports-fig'                         # large figure exports (paths listed in the manifest)
SAMPLE_ROWS = ('L-e', 'D1-r2', 'D1-r1-det')                  # 16 samples per test source, seed 0


def stage_exports():
    """Figure exports into RECORD/exports: (1) per-source predicted neutrophil share (the per-cell scoring's
    neumo_scores, the Neu vs Mo AUROC's score) of every scored row for the 939 LARRY day-2 test sources at days 6 and 4:
    one CSV per day (cell id = the benchmark metadata row, split, clone, the flag of the 168 Neu vs Mo sources among the
    250 day-6 sources, the seed mean of each row and each seed); (2) 16 samples per test source (the first 16 of the 64)
    of rounds 0 and 2 and of the deterministic landscape (seed 0) at days 6 and 4 with the classifier's label of every
    sample (NPZ under FATE/exports-fig); (3) the reliability curves of every row from diag.json as CSV."""
    import pandas as pd
    sc = SC()
    A, c_f = sc.AV1(), sc.cf()
    m = CH('s2xeX')
    rec_dir = RECORD / 'exports'
    rec_dir.mkdir(parents=True, exist_ok=True)
    rows = sc.available_rows()
    test_rows, _ = m.fate_sources()
    meta = m.metadata()
    with np.load(c_f.OUT / 'evalset.npz') as ev:
        clone_of, src_clone, neu_frac = ev['clone_of'], ev['source_clone'], ev['clone_neu_fraction']
        ev_src = ev['source_rows']
    c6 = sc.ro().D().weinreb_context('first', 6.0)
    sel6 = c6['sel']['src_index']
    flag = np.zeros(len(test_rows), dtype=bool)
    fin = np.isfinite(neu_frac[src_clone[sel6]])
    flag[np.asarray(sel6)[fin]] = True
    if not np.array_equal(ev_src, test_rows):
        raise SystemExit('evalset sources differ from the fate sources')
    manifest = {'utc': now(), 'files': {}}
    for T in (6, 4):
        df = pd.DataFrame({'metadata_row': test_rows, 'cell_id': meta['cell_id'].to_numpy()[test_rows],
                           'split': meta['split'].astype(str).to_numpy()[test_rows], 'clone': clone_of[test_rows],
                           'neu_mo_168': flag, 'clone_neu_share': neu_frac[src_clone]})
        for name, per in rows.items():
            sc_ = [A.neumo_scores(a[f'test_t{T}']) for _, a in per]
            df[name] = np.mean(sc_, 0)
            if per[0][0] is not None:
                for (s, _), v in zip(per, sc_):
                    df[f'{name}|seed{s}'] = v
        path = rec_dir / f'neu-share-day{T}.csv'
        df.to_csv(path, index=False, float_format='%.6g')
        manifest['files'][path.name] = {'sha256': sha(path), 'rows': int(len(df)), 'columns': list(df.columns)}
    FIG_EXPORTS.mkdir(parents=True, exist_ok=True)
    for name in SAMPLE_ROWS:
        d, lab = m.EXPORTS / f'{name}-s0', m.LABELS / f'{name}-s0.npz'
        if not (d / 'fate64.npz').exists() or not lab.exists():
            continue
        out = {'test_rows': test_rows}
        with np.load(d / 'fate64.npz') as z, np.load(lab) as L:
            for T in (6, 4):
                x = z[f'test_t{T}'].reshape(len(test_rows), m.K, -1)[:, :16]
                out[f'samples_t{T}'] = x.astype(np.float32)
                out[f'labels_t{T}'] = L[f'test_t{T}'][:, :16]
        path = FIG_EXPORTS / f'samples16-{name}-s0.npz'
        np.savez_compressed(path, **out)
        manifest['files'][str(path)] = {'sha256': sha(path), 'note': ('first 16 of the 64 samples per test source, raw '
                                                                      'shared-space coordinates; labels = fine cell-type index '
                                                                      'of the classifier (clone_fate_metrics.CELLTYPES)')}
    dpath = FATE / 'score' / 'diag.json'
    if dpath.exists():
        diag = read_json(dpath)
        recs = []
        for day, per_row in diag['reliability'].items():
            for name, per_seed in per_row.items():
                for s, curve in per_seed.items():
                    for b in curve:
                        recs.append({'day': day, 'row': name, 'seed': s, 'bin_lo': b['bin'][0], 'bin_hi': b['bin'][1],
                                     'mean_confidence': b['mean_confidence'], 'observed': b['observed'],
                                     'n_sources': b['n_sources'], 'weight_share': b['weight_share']})
        path = rec_dir / 'reliability.csv'
        pd.DataFrame(recs).to_csv(path, index=False, float_format='%.6g')
        manifest['files'][path.name] = {'sha256': sha(path), 'rows': len(recs)}
    write_json(rec_dir / 'manifest.json', manifest)
    log(f'exports: {sorted(manifest["files"])}')


def dedup_classifier(m):
    """The de-duplicated classifier: the core's Classifier with the reference set atlas_main without the duplicate
    partner cells (84,219 cells); z-score statistics of the full training split, as in the core."""
    partner = pool_masks()['partner']

    class Classifier(m.P2.Classifier):
        def __init__(self, threads):
            from sklearn.neighbors import KNeighborsClassifier
            cf = m.M()['cf']
            meta = m.metadata()
            split = meta['split'].astype(str).to_numpy()
            names = meta['cell_type'].astype(str).to_numpy()
            z = m.rep_array()
            self.mu, self.sd = m.standardization(z, split)
            with np.load(m.P2.CF_EVALSET) as ev:
                rows = ev['atlas_main']
            rows = rows[~partner[rows]]
            self.n_atlas = int(len(rows))
            zs = ((z - self.mu) / self.sd).astype(np.float32)
            self.model = KNeighborsClassifier(n_neighbors=cf.N_CLASSIFIER, n_jobs=threads).fit(zs[rows], names[rows])
            self.index = {name: i for i, name in enumerate(cf.CELLTYPES)}
            self.space = m.SPACE
    return Classifier


def stage_population(threads, prefixes=()):
    """The population column in the shared space (the figure-numbers module's population scorer), after a reproduction
    check of that scorer on its earlier-space inputs (scoring.population_gate, score/gt-pop.json) ->
    FATE/score/population.json (plan_sha256 None: no plan check here)."""
    sc = SC()
    with sc.ro().limit_threads(threads):
        gpath = FATE / 'score' / 'gt-pop.json'
        if not gpath.exists():
            write_json(gpath, {'utc': now(), **sc.population_gate()})
        if not read_json(gpath)['pass']:
            raise SystemExit('the reproduction check of the population scorer failed')
        res = sc.population(prefixes)
    res['lambda'] = lam_record(sc)
    res.update(utc=now(), plan_sha256=None, runtime_head=git_head(WORK), prefixes=list(prefixes))
    write_json(FATE / 'score' / 'population.json', res)
    log(f'population written: {sorted({k.split("|")[0] for k in res["rows"]})}')


COSPAR_T3 = paths.work('cospar', 'out', 't3-truth.npz')     # the CoSpar protocol truth (experiments.baselines.cospar_runner)


def day2_pseudotime(m, threads):
    """The diagnostics' maturity pseudotime (copied): scanpy diffusion pseudotime over every day-2 cell in the space's
    train-split z-scores (15 neighbours, 15 diffusion components), root = the cell farthest from the day-6 training centroid
    inside the Leiden cluster (resolution 1) with the largest mean distance to that centroid (lineage free)."""
    import anndata as ad
    import scanpy as sc
    meta = m.metadata()
    t = meta['time'].astype(float).to_numpy()
    split = meta['split'].astype(str).to_numpy()
    z = m.rep_array()
    mu, sd = m.standardization(z, split)
    zs = ((z - mu) / sd).astype(np.float32)
    day2 = np.where(np.isclose(t, 2.0))[0]
    with m.limit_threads(threads):
        A = ad.AnnData(X=zs[day2])
        sc.pp.neighbors(A, n_neighbors=15, use_rep='X', random_state=0)
        sc.tl.leiden(A, resolution=1.0, random_state=0)
        sc.tl.diffmap(A, n_comps=15)
        c6 = zs[np.isclose(t, 6.0) & (split == 'train')].mean(0)
        dist = np.linalg.norm(zs[day2] - c6, axis=1)
        cl = A.obs['leiden'].astype(int).to_numpy()
        means = {k: float(dist[cl == k].mean()) for k in np.unique(cl)}
        members = np.where(cl == max(means, key=means.get))[0]
        A.uns['iroot'] = int(members[np.argmax(dist[members])])
        sc.tl.dpt(A)
    dpt = np.full(len(t), np.nan)
    dpt[day2] = A.obs['dpt_pseudotime'].to_numpy()
    return dpt


def stage_truth_exports(threads):
    """Truth side of the distribution exports: per LARRY test source the clone's 6-class descendant counts at days 4 and
    6 and the relative counts the scorer's test side uses (the de-duplicated scorer keeps the test side: test clones and
    their relatives unchanged), clone_neu_fraction, the day-2 diffusion pseudotime in the shared space (the diagnostics'
    maturity definition); the protocol truth of the CoSpar protocol's 252 cells; per CellTag-multi evaluation source its
    test clone's relative 3-class counts -> FATE/record-exports/truth-*.csv, README-truth.md."""
    import pandas as pd
    sc_ = SC()
    c_f = sc_.cf()
    m = CH('s2xeX')
    out_dir = FATE / 'record-exports'
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(c_f.OUT / 'evalset.npz') as ev:
        src, sclone = ev['source_rows'], ev['source_clone']
        desc = {T: ev[f'desc_t{int(T)}'] for T in (4.0, 6.0)}
        neu = ev['clone_neu_fraction']
    Dm = sc_.ro().D()
    df = pd.DataFrame({'index': np.arange(len(src)), 'metadata_row': src, 'clone': sclone})
    classes = list(c_f.CLASSES)
    checks, prior = {}, {}
    for T in (6.0, 4.0):
        tag = f'day{int(T)}'
        c = Dm.weinreb_context('first', T)
        sel = np.asarray(c['sel']['src_index'])
        df[f'scored_{tag}'] = np.isin(np.arange(len(src)), sel)
        cnt = np.where((sclone >= 0)[:, None], desc[T][np.maximum(sclone, 0)], 0).astype(np.int64)
        for k, name in enumerate(classes):
            df[f'count_{tag}_{name}'] = cnt[:, k]
        q = np.full((len(src), len(classes)), np.nan)
        q[sel] = c['q']
        for k, name in enumerate(classes):
            df[f'q_{tag}_{name}'] = q[:, k]
        df[f'clone_unit_{tag}'] = -1
        df.loc[sel, f'clone_unit_{tag}'] = np.asarray(c['pos'])
        rel = cnt[sel] / np.maximum(cnt[sel].sum(1, keepdims=True), 1)
        checks[f'q_equals_counts_over_size_{tag}'] = float(np.abs(rel - c['q']).max())
        prior[tag] = {'classes': classes, 'prior_hat': [float(x) for x in np.asarray(c['prior_hat'])[0]],
                      'note': 'the test side\'s smoothed population prior (the IG reference), the same for every scored source'}
    df['clone_neu_fraction'] = np.where(sclone >= 0, neu[np.maximum(sclone, 0)], np.nan)
    dpt = day2_pseudotime(m, threads)
    df['dpt_day2'] = dpt[src]
    df.to_csv(out_dir / 'truth-weinreb.csv', index=False)
    with np.load(COSPAR_T3) as z:
        cs = pd.DataFrame({'index': z['sel'], 'metadata_row': src[z['sel']], 'clone': z['clone'][z['sel']] if len(z['clone']) == len(src) else z['clone'],
                           'protocol_truth': z['q_truth'][z['sel']] if len(z['q_truth']) == len(src) else z['q_truth']})
    cs.to_csv(out_dir / 'truth-cospar252.csv', index=False)
    ct = CT(1)
    cc = ct.ctx()
    t = cc['task']
    n_eval = len(t.eval_rows)
    sel_c = np.asarray(cc['src'])                            # positions of the 375 scored sources among the 1,239
    dc = pd.DataFrame({'index': np.arange(n_eval), 'metadata_row': t.eval_rows})
    dc['scored_day21'] = np.isin(np.arange(n_eval), sel_c)
    qc = np.full((n_eval, cc['q'].shape[1]), np.nan)
    qc[sel_c] = cc['q']
    for k, name in enumerate(t.classes):
        dc[f'q_day21_{name}'] = qc[:, k]
    dc['clone_unit_day21'] = -1
    dc.loc[sel_c, 'clone_unit_day21'] = np.asarray(cc['pos'])
    dc.to_csv(out_dir / 'truth-celltag.csv', index=False)
    (out_dir / 'README-truth.md').write_text(
        '# Truth side of the exports\n\n'
        'Written by `python -m experiments.fate.pipeline truth-exports`; rows in the order of the distribution exports.\n\n'
        '- `truth-weinreb.csv` (939 LARRY day-2 test sources): `index`, `metadata_row`, `clone`, `scored_day6` / `scored_day4`; '
        '`count_<day>_<class>` = the clone\'s descendant counts at that day (6 coarse classes, the evalset\'s `desc_t4` / `desc_t6`); '
        '`q_<day>_<class>` = the relative counts the scorer uses for the scored sources (= counts / clone size; NaN when not scored); '
        '`clone_unit_<day>` = the clone\'s position among the scored clones (the bootstrap unit; -1 = not scored); '
        '`clone_neu_fraction` = the clone\'s Neu / (Neu + Mo) over days 4 and 6 (fine labels; NaN without either); '
        '`dpt_day2` = day-2 diffusion pseudotime in the shared space by the maturity definition of the fate diagnostics (15 '
        'neighbours, 15 diffusion components, lineage-free root). The de-duplicated scorer removed technical duplicates on the '
        'calibration side and from the classifier reference set only; the test side (these counts) is unchanged, so the '
        'evaluation units are the same.\n'
        '- `truth-cospar252.csv`: the CoSpar protocol\'s 252 cells (indices into the 939 sources) with their protocol truth.\n'
        '- `truth-celltag.csv` (1,239 CellTag-multi evaluation sources): `scored_day21` (375), `q_day21_<class>` = the test '
        'clone\'s relative day-21 counts (3 classes) used by the CellTag-multi scorer, `clone_unit_day21` = the clone position '
        '(115).\n\n'
        'Total IG check: per scored source CE(q, prior) - CE(q, calibrated p), averaged over the sources of each clone unit, '
        'then over the clone units; the prior is `weinreb_prior.<day>.prior_hat` in `truth.json` (the test side\'s smoothed '
        'population prior); the calibrated p of each row and seed are in `weinreb-dist-<day>.npz`; seed rows are scored on '
        'the mean of their per-clone losses.\n')
    write_json(out_dir / 'truth.json', {'utc': now(), 'checks': checks, 'weinreb_prior': prior,
                                        'n_weinreb': int(len(df)), 'n_cospar': int(len(cs)),
                                        'n_celltag': int(n_eval), 'runtime_head': git_head(WORK)})
    log(f'truth exports written: {checks}')


def stage_dist_exports(prefixes=()):
    """Distribution exports: per row and seed the smoothed ((64 p + 0.5) / 67) and the calibrated 6-class distributions
    of the 939 LARRY day-2 test sources at days 6 and 4 (de-duplicated calibration: the row's own temperature and class
    biases fitted on the calibration units without partners; old-scorer rows with the old calibration), and the 3-class
    distributions of the 1,239 CellTag-multi evaluation sources (cm_calibrated's calibration) -> FATE/record-exports
    (sources tables as CSV, distributions as NPZ, README-dist.md).  The later reading steps read these files here."""
    import pandas as pd
    sc = SC()
    c_f, E = sc.cf(), sc.ro().M()['ef']
    m = CH('s2xeX')
    rec_dir = FATE / 'record-exports'
    rec_dir.mkdir(parents=True, exist_ok=True)
    test_rows, _ = m.fate_sources()
    meta = m.metadata()
    with np.load(c_f.OUT / 'evalset.npz') as ev:
        clone_of, src_clone, neu_frac, ev_src = ev['clone_of'], ev['source_clone'], ev['clone_neu_fraction'], ev['source_rows']
    if not np.array_equal(ev_src, test_rows):
        raise SystemExit('evalset sources differ from the fate sources')
    Dm = sc.ro().D()
    flags = {}
    for T in (6.0, 4.0):
        sel = np.zeros(len(test_rows), dtype=bool)
        sel[np.asarray(Dm.weinreb_context('first', T)['sel']['src_index'])] = True
        flags[f'scored_day{int(T)}'] = sel
    sel6 = np.asarray(Dm.weinreb_context('first', 6.0)['sel']['src_index'])
    nm = np.zeros(len(test_rows), dtype=bool)
    nm[sel6[np.isfinite(neu_frac[src_clone[sel6]])]] = True
    with np.load(COSPAR_T3) as z:
        if not np.array_equal(z['sources'], test_rows):
            raise SystemExit('the CoSpar protocol sources differ from the fate sources')
        cos = np.zeros(len(test_rows), dtype=bool)
        cos[z['sel']] = True
    src_df = pd.DataFrame({'index': np.arange(len(test_rows)), 'metadata_row': test_rows,
                           'cell_id': meta['cell_id'].to_numpy()[test_rows], 'clone': clone_of[test_rows],
                           **flags, 'neu_mo_168': nm, 'cospar_protocol_252': cos})
    src_df.to_csv(rec_dir / 'weinreb-sources.csv', index=False)
    rows = sc.available_rows(prefixes)
    cal = sc.CalEval(pool_masks()['partner'])
    old_rows = ('D1-r2 (old scorer)', 'WOT (old scorer)')
    for T in (6.0, 4.0):
        arrays = {'classes': np.array(c_f.CLASSES)}
        for name, per in rows.items():
            for s_, a in per:
                tag = f'{name}|{"none" if s_ is None else s_}'
                sm = c_f.smooth_probs(a[f'test_t{int(T)}'], c_f.K)
                tb = (Dm.weinreb_calibrated(a, name.split(' (')[0], T, 'first') if name in old_rows else
                      cal.calibrated(a, name, T))['tb']
                arrays[f'{tag}|smoothed'] = sm.astype(np.float32)
                arrays[f'{tag}|calibrated'] = E.tb_apply(sm, tb).astype(np.float32)
                arrays[f'{tag}|temperature_a'] = np.array(tb['a'])
                arrays[f'{tag}|class_bias_b'] = np.asarray(tb['b'])
        np.savez_compressed(rec_dir / f'weinreb-dist-day{int(T)}.npz', **arrays)
    crow = c_rows()
    if crow:
        ct = CT(1)
        wf = ct.WF
        Dc, ss_ = wf.D(), wf.M()['ss']
        task = ct.task()
        cc = ct.ctx()
        scored = np.zeros(len(task.eval_rows), dtype=bool)
        scored[np.asarray(cc['src'])] = True
        pd.DataFrame({'index': np.arange(len(task.eval_rows)), 'export_row': task.eval_rows,
                      'clone': np.asarray(task.clone_pos)[task.eval_rows], 'scored_day21': scored}).to_csv(
            rec_dir / 'celltag-sources.csv', index=False)
        arrays = {'classes': np.array(list(task.classes))}
        for name, per in crow.items():
            for s_, a in per:
                tag = f'{name}|{"none" if s_ is None else s_}'
                tb = Dc.cm_calibrated('C', a)['tb']
                sm = c_f.smooth_probs(a['test'], ss_.K_SCORE)
                arrays[f'{tag}|smoothed'] = sm.astype(np.float32)
                arrays[f'{tag}|calibrated'] = E.tb_apply(sm, tb).astype(np.float32)
        np.savez_compressed(rec_dir / 'celltag-dist-day21.npz', **arrays)
    readme = [
        '# Exports of calibrated per-source fate distributions', '',
        'Written by `python -m experiments.fate.pipeline dist-exports` from the scored rows of the pipeline\'s score/ at the '
        'time of the run.', '',
        '- `weinreb-sources.csv`: one line per LARRY day-2 test source (939, the order of every array): `index`, '
        '`metadata_row` (benchmark metadata row), `cell_id`, `clone` (first-round key, -1 = none), `scored_day6` / '
        '`scored_day4` (the 250 / 315 sources of the 230 / 283 test clones), `neu_mo_168` (the Neu vs Mo sources), '
        '`cospar_protocol_252` (the cells of the CoSpar protocol).',
        '- `weinreb-dist-day6.npz`, `weinreb-dist-day4.npz`: keys `<row>|<seed>|smoothed` and `<row>|<seed>|calibrated` '
        '(939 x 6, classes in the key `classes`), `<row>|<seed>|temperature_a`, `<row>|<seed>|class_bias_b`; seed `none` for '
        'rows with one run. smoothed = (64 p + 0.5) / 67 of the class fractions of the 64 samples (transport rows: of the '
        'coupled cells\' annotations); calibrated = softmax(a log smoothed + b) with the row\'s own a, b fitted on the '
        'calibration units without the technical duplicates; rows named `(old scorer)` use the old calibration and '
        'reference set.',
        '- `celltag-sources.csv` and `celltag-dist-day21.npz`: the same for the 1,239 CellTag-multi evaluation sources '
        '(3 classes; `scored_day21` = the 375 sources of the 115 test clones; calibration = the diagnostics\' cm_calibrated).']
    (rec_dir / 'README-dist.md').write_text('\n'.join(readme) + '\n')
    log(f'distribution exports written: {len(rows)} LARRY rows, {len(crow)} CellTag-multi rows')


# ------------------------------------------------------------------------------------------------ command line


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='stage', required=True)
    p = sub.add_parser('encode')
    p.add_argument('--which', choices=('s2xe',), required=True)
    p.add_argument('--threads', type=int, default=8)
    sub.add_parser('reps')
    sub.add_parser('view')
    sub.add_parser('view26')
    p = sub.add_parser('enc-gpu')
    p.add_argument('--arms', nargs='+', default=list(ENC_ARMS))
    p = sub.add_parser('enc-probe')
    p.add_argument('--arm', required=True, choices=('s2xe',) + tuple(ENC_ARMS))
    p.add_argument('--threads', type=int, default=8)
    p = sub.add_parser('enc-score')
    p.add_argument('--threads', type=int, default=8)
    p = sub.add_parser('enc-c')
    p.add_argument('--arm', required=True, choices=tuple(ENC_ARMS))
    p.add_argument('--threads', type=int, default=8)
    p = sub.add_parser('enc-space')
    p.add_argument('--arm', required=True, choices=tuple(ENC_ARMS))
    p.add_argument('--threads', type=int, default=8)
    p = sub.add_parser('wot')
    p.add_argument('--threads', type=int, default=8)
    sub.add_parser('r11')
    p = sub.add_parser('population')
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--prefixes', nargs='*', default=[])
    sub.add_parser('exports')
    p = sub.add_parser('dist-exports')
    p.add_argument('--prefixes', nargs='*', default=[])
    p = sub.add_parser('diag')
    p.add_argument('--threads', type=int, default=8)
    p = sub.add_parser('truth-exports')
    p.add_argument('--threads', type=int, default=4)
    p = sub.add_parser('lam-fit')
    p.add_argument('--threads', type=int, default=4)
    sub.add_parser('lam-select')
    p = sub.add_parser('fig')
    p.add_argument('--task', required=True, choices=('t6', 't7', 't1', 't2', 't3'))
    p.add_argument('--space', default='s2xe', choices=('s2xe', 's2xa'))
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--extra', default=None, choices=('ranks23', 'all', 'fig4e'))
    p = sub.add_parser('grid-score')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--lam', default='L3', choices=LAM_TAGS)
    p = sub.add_parser('teacher-grid')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--lam', default=None, choices=LAM_TAGS)
    p = sub.add_parser('r50')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--threads', type=int, default=8)
    p = sub.add_parser('cospar-prep')
    p.add_argument('--threads', type=int, default=8)
    sub.add_parser('cospar-collect')
    p = sub.add_parser('score')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--prefixes', nargs='*', default=[])
    p = sub.add_parser('pt-register')
    p.add_argument('--prefix', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--note', required=True)
    p = sub.add_parser('recipe')
    p.add_argument('--prefix', default=None, help='a registered pretrained-start chain instead of the random-init arms')
    p = sub.add_parser('smoke')
    p.add_argument('--arm', required=True)
    p = sub.add_parser('job')
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p = sub.add_parser('tables')
    p.add_argument('--round', type=int, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--gate', action='store_true')
    p.add_argument('--prefix', default=None)
    p = sub.add_parser('classify')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--prefix', default=None)
    p = sub.add_parser('c', help='CellTag-multi stages (the self-coupling core\'s CellTag-multi code in the shared space)')
    p.add_argument('step', choices=('sources', 'wot', 'gt', 'smoke', 'smoke-tables', 'ready', 'job', 'tables', 'classify'))
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--arm', default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--gate', action='store_true')
    p.add_argument('--round', type=int, default=1, choices=(1, 2))
    p.add_argument('--lam', default=None, choices=LAM_TAGS)
    p = sub.add_parser('c-lam-select')
    sub.add_parser('c-score')
    sub.add_parser('bl-prep')
    sub.add_parser('sd-prep')
    p = sub.add_parser('sd-classify')
    p.add_argument('--threads', type=int, default=8)
    p = sub.add_parser('bl-train')
    p.add_argument('--framework', choices=BL_FRAMEWORKS, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p = sub.add_parser('bl-classify')
    p.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    {'encode': lambda: stage_encode(a.which, a.threads), 'reps': stage_reps,
     'view': stage_view, 'view26': stage_view26, 'enc-gpu': lambda: stage_enc_gpu(a.arms),
     'enc-space': lambda: stage_enc_space(a.arm, a.threads), 'enc-probe': lambda: stage_enc_probe(a.arm, a.threads),
     'enc-c': lambda: stage_enc_c(a.arm, a.threads), 'enc-score': lambda: stage_enc_score(a.threads), 'wot': lambda: stage_wot(a.threads),
     'r11': stage_r11, 'population': lambda: stage_population(a.threads, a.prefixes), 'exports': stage_exports, 'dist-exports': lambda: stage_dist_exports(a.prefixes), 'diag': lambda: stage_diag(a.threads),
     'fig': lambda: stage_fig(a.task, a.space, a.threads, a.extra),
     'lam-fit': lambda: stage_lam_fit(a.threads), 'lam-select': stage_lam_select,
     'truth-exports': lambda: stage_truth_exports(a.threads),
     'r50': lambda: stage_r50(a.seed, a.rounds, a.threads), 'teacher-grid': lambda: stage_teacher_grid(a.seed, a.lam), 'grid-score': lambda: stage_grid_score(a.threads, a.lam),
     'cospar-prep': lambda: stage_cospar_prep(a.threads), 'cospar-collect': stage_cospar_collect, 'score': lambda: stage_score(a.threads, a.prefixes),
     'pt-register': lambda: stage_pt_register(a.prefix, a.checkpoint, a.note),
     'recipe': lambda: stage_recipe(a.prefix), 'smoke': lambda: stage_smoke(a.arm),
     'job': lambda: stage_job(a.arm, a.seed), 'tables': lambda: stage_tables(a.round, a.seed, a.gate, a.prefix),
     'classify': lambda: stage_classify(a.threads, a.prefix), 'bl-prep': stage_bl_prep,
     'c-score': stage_c_score, 'sd-prep': stage_sd_prep,
     'sd-classify': lambda: stage_sd_classify(a.threads),
     'c': lambda: stage_c(a.step, a.threads, a.arm, a.seed, a.gate, a.round, a.lam), 'c-lam-select': stage_c_lam_select,
     'bl-train': lambda: stage_bl_train(a.framework, a.seeds), 'bl-classify': lambda: stage_bl_classify(a.threads)}[a.stage]()


if __name__ == '__main__':
    main()
