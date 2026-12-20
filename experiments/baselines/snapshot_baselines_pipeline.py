#!/usr/bin/env python3
"""The snapshot baselines in one encoder space: corpus cache, split data, and the accepted baseline commands.

Every baseline runs its accepted command (``experiments.baselines.accepted_commands``, the command lines of the
reported runs) with only the representation, the split data and the output directory replaced, so that each baseline
is retrained in the space of the arm (``--arm``, a key of CODECS) with the settings it was accepted with. Other modules
import the functions and constants of this one (``experiments.baselines.sde_baselines``,
``experiments.forecasting.pipeline``, ``experiments.forecasting.further_time_courses``,
``experiments.states.space_setup``). The stages of the command line:

  cache        CPU: the arm's encoder latent of every train and validation cell of the dynamics-pretraining corpus, in
               the layout of the reference latent cache (its index rows unchanged, 50,000 cells per shard); check: the
               same path re-encodes LARRY and must match the arm's earlier LARRY latents (max abs <= 1e-4)
  split        CPU: the split data of each study in the arm's space (experiments.baselines.split_data_export
               .export_one, reusing the study's train-split statistics), the input of PRESCIENT and PI-SDE
  baseline     one baseline x study x seed with its accepted command (OT-MFM, PI-SDE, PRESCIENT; needs --framework);
               PI-SDE / PRESCIENT then the checkpoint selection on the validation split and the test export
  adjacent     OT-CFM with adjacent time pairing, accepted command
  wfr          WFR-MFM (CPU), accepted command (LARRY and Veres)
  short        OT-CFM (adjacent) and OT-MFM, every study and seed
  baseline-argv, simple-argv   print the commands of baseline, and of adjacent and wfr
  score        CPU: one run of experiments.forecasting.unified_evaluator per study with every method and seed as
               cached predictions (the cut is the smallest cloud); energy distance added

Studies: weinreb (LARRY), veres, zesta. Outputs under $ENCV2_ROOT/p2 (default
``paths.work('encoder/objectives', 'p2')``, the work directory of experiments.encoder.alternative_objectives); every input outside it is read only.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np

from experiments.baselines import accepted_commands
from experiments.common import paths
from experiments.common.io import sha

WORK = paths.repo()
ROOT = Path(os.environ.get('ENCV2_ROOT', str(paths.work('encoder/objectives'))))
P2 = ROOT / 'p2'
T1WS = Path(os.environ.get('CWM_TIER1_WORKSPACE', str(P2 / 'tier1')))
BASE = paths.work('earlier_runs')                    # outputs of earlier runs (accepted representations and commands)
S0_RUN = paths.work('foundation_corpus')   # the dynamics-pretraining corpus and its latent cache
CATALOG = S0_RUN / 'catalog'
SCVI_CACHE = S0_RUN / 'latents' / 'scvi1024_l128_nogse140802_vae2'
SCVI_REPS = BASE / 'matched_preprocessing_v1/representations'
SHARD = 50_000

from experiments.encoder import alternative_objectives as E  # noqa: E402
C1 = E.C1
now, write_json, read_json = C1.now, C1.write_json, C1.read_json


def log(msg):
    print(f'[snapshot-baselines {time.strftime("%H:%M:%S")}] {msg}', flush=True)


# the encoder spaces: arm -> (codec name in the core registry, encoder checkpoint, tag of the arm's earlier latents)
CODECS = {'s2': ('n2n128', paths.work('encoder/base_codec') / 'ckpt' / 's2.pt', 's2'),
          'mk': ('mask128', ROOT / 'ckpt' / 'mk.pt', 'mk'),
          'ms': ('masksplit128', ROOT / 'ckpt' / 'ms.pt', 'ms'),
          's0': ('scvi128', C1.S0_CKPT, 's0'),                 # the variational-autoencoder space of the earlier runs
          's2x': ('n2nx128', E.S2X_CKPT, 's2x'),               # the earlier space (count splitting, expanded corpus)
          's2xe': ('n2nxe128', E.S2XE_CKPT, 's2xe')}           # the shared space: the encoder trained with the
                                                               # evaluation studies' unlabeled non-test cells


def codec_name(arm):
    return CODECS[arm][0]


def rep_root(arm):
    """The representation directory of the arm's space (the fine-tuning workspace's reps/<codec name>; in the
    earlier variational-autoencoder space, the earlier representations), read by every stage."""
    return SCVI_REPS if arm == 's0' else T1WS / 'reps' / codec_name(arm)


# ----------------------------------------------------------------------------------------------- corpus cache


def cache_dir(arm):
    return P2 / 'cache' / f'{arm}_corpus'


def cache(arm, device_name='cpu', threads=8):
    """The arm's encoder latent of every train and validation cell of the dynamics-pretraining corpus, in the layout
    of the reference latent cache (its index rows unchanged, one split per shard, 50,000 cells per shard); the test
    split is not encoded (the dynamics pretraining reads train and validation only).  Check: the same path re-encodes
    LARRY from the encoder's target pack and must match the arm's earlier LARRY latents (max abs <= 1e-4)."""
    import pandas as pd
    import torch
    started = time.time()
    out = cache_dir(arm)
    if (out / 'manifest.json').exists():
        raise SystemExit(f'{out} exists')
    torch.set_num_threads(threads)
    device = C1.torch_device(device_name)
    path = CODECS[arm][1]
    model, kind, ck = E.load_arm(path, device)
    ref = pd.read_parquet(SCVI_CACHE / 'index.parquet')
    ref_manifest = read_json(SCVI_CACHE / 'manifest.json')
    out.mkdir(parents=True, exist_ok=False)
    keep, per_split, finite = [], {}, True
    for split in ('train', 'val'):
        Cp = C1.Corpus(split)
        gid = Cp.meta['global_cell_id'].astype(np.int64)
        rows = ref[ref['foundation_split'].astype(str) == split]
        if not np.array_equal(rows['global_cell_id'].to_numpy(np.int64), gid):
            raise SystemExit(f'{split}: corpus cells differ from the reference cache index (order or membership)')
        pos, n_shards = 0, 0
        for shard_path, group in rows.groupby('shard_path', sort=False):
            r = group['row_in_shard'].to_numpy(np.int64)
            if not np.array_equal(r, np.arange(len(group))) or len(group) > SHARD:
                raise SystemExit(f'{shard_path}: rows not contiguous')
            block = np.arange(pos, pos + len(group))
            a, b = int(Cp.indptr[block[0]]), int(Cp.indptr[block[-1] + 1])
            import scipy.sparse as sp
            X = sp.csr_matrix((Cp.data[a:b].astype(np.float32), Cp.indices[a:b].astype(np.int32),
                               Cp.indptr[block[0]:block[-1] + 2] - a), shape=(len(block), Cp.G))
            z = C1.encode_csr(model, X, device)
            finite = finite and bool(np.isfinite(z).all())
            target = out / shard_path
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, z.astype(np.float32))
            pos += len(group)
            n_shards += 1
            log(f'{split} {shard_path}: {len(group)} cells, {time.time() - started:.0f}s')
        if pos != Cp.n:
            raise SystemExit(f'{split}: {pos} encoded, {Cp.n} packed')
        per_split[split] = {'n_cells': int(Cp.n), 'n_shards': n_shards}
        keep.append(rows)
        del Cp
    index = pd.concat(keep, ignore_index=True)
    index.to_parquet(out / 'index.parquet', index=False)
    T = C1.load_target('W')
    zw = C1.encode_csr(model, T['counts'], device)
    ph1 = np.load(E.LAT / CODECS[arm][2] / 'W.npz')['z']
    gate_w = float(np.abs(zw - ph1).max())
    train = index[index['foundation_split'].astype(str) == 'train']
    x = np.concatenate([np.load(out / p) for p in sorted(train['shard_path'].astype(str).unique())]).astype(np.float64)
    sd = x.std(0)
    manifest = {
        'config': {'checkpoint': str(path), 'catalog_dir': str(CATALOG), 'output_dir': str(out),
                   'splits': ['train', 'val'], 'shard_size': SHARD, 'device': str(device)},
        'checkpoint_config': {'architecture': 'strict_scvi1024', 'arm': ck.get('arm'), 'kind': kind, 'latent_dim': 128,
                              'encoder_uses_batch': False, 'checkpoint_sha256': sha(path),
                              'encoder_input': 'log1p(1e4 x / sum x) over the corpus vocabulary, nothing masked'},
        'latent_dim': 128, 'split_counts': {s: v['n_cells'] for s, v in per_split.items()}, 'n_cells': int(len(index)),
        'n_shards': int(index['shard_path'].nunique()), 'index': str(out / 'index.parquet'),
        'elapsed_s': float(time.time() - started),
        'layout': {'source': str(SCVI_CACHE / 'index.parquet'), 'source_sha256': sha(SCVI_CACHE / 'index.parquet'),
                   'source_manifest_split_counts': ref_manifest['split_counts'],
                   'rule': 'reference cache index rows of the train and val splits, unchanged; test split not encoded'},
        'per_split': per_split,
        'statistics': {'train_rows': int(len(x)), 'per_dim_std': {'min': float(sd.min()), 'median': float(np.median(sd)),
                                                                  'max': float(sd.max())},
                       'total_variance': float(x.var(0).sum())},
        'gate': {'weinreb_reencode_max_abs_vs_phase1_latents': gate_w, 'tolerance': 1e-4, 'finite': finite,
                 'pass': bool(gate_w <= 1e-4 and finite)},
        'environment': C1.env()}
    write_json(out / 'manifest.json', manifest)
    shards = sorted(str(p.relative_to(out)) for p in out.rglob('shard_*.npy'))
    write_json(P2 / 'cache' / f'{arm}-build.json', {'utc': now(), 'manifest_sha256': sha(out / 'manifest.json'),
                                                    'index_sha256': sha(out / 'index.parquet'),
                                                    'shards_sha256': {p: sha(out / p) for p in shards}})
    log(f'cache done in {time.time() - started:.0f}s; gate {manifest["gate"]}')
    if not manifest['gate']['pass']:
        raise SystemExit('cache gate failed')


# ----------------------------------------------------------------------------------------------- helpers

REP_NAME = {'weinreb': 'weinreb', 'veres': 'veres', 'zesta': 'zestaspatial'}


def opt(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


def child_env(arm):
    env = dict(os.environ)
    env.update(PYTHONPATH=f'{WORK / "src"}:{WORK}', PYTHONDONTWRITEBYTECODE='1',
               PYTHONUNBUFFERED='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               CWM_PAPER_BENCH_STANDARDIZE_METRICS='1', CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(rep_root(arm)),
               WANDB_MODE='disabled', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    return env


def run_logged(argv, env, log_path, cwd=WORK):
    log(f'run: {shlex.join(str(a) for a in argv)}')
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(log_path, 'a') as handle:
        handle.write(f'\n# {now()} {shlex.join(str(a) for a in argv)}\n')
        handle.flush()
        r = subprocess.run([str(a) for a in argv], cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f'command failed ({r.returncode}); see {log_path}')
    return time.time() - started


def export_dir(arm, label, bench):
    return P2 / 'exports' / arm / label / bench


# ----------------------------------------------------------------------------------------------- baselines

# study -> seed -> the file that holds the accepted manifest (experiments.baselines.accepted_commands); recorded with
# its sha256 in every launch record.  A caller may point a further study at an evaluation study's entry
# (BASELINE_MANIFESTS[study] = BASELINE_MANIFESTS['zesta']); manifest_worker then uses that study's manifest.
BASELINE_MANIFESTS = {bench: {seed: accepted_commands.ACCEPTED_FILE for seed in (0, 1, 2)}
                      for bench in ('weinreb', 'veres', 'zesta')}
FRAMEWORKS = ('otcfm', 'otmfm', 'pisde', 'prescient')


def split_dir(arm, bench):
    return P2 / 'split' / arm / bench / f'{REP_NAME[bench]}_scvi128'


def manifest_worker(bench, seed, framework):
    """(manifest, worker) of the accepted run of a study, seed and framework."""
    accepted = next((b for b in ('weinreb', 'veres', 'zesta') if BASELINE_MANIFESTS[b] is BASELINE_MANIFESTS[bench]),
                    bench)
    m = accepted_commands.manifest(accepted, seed)
    w = next(x for x in m['workers'] if x['framework'] == framework)
    return m, w


def split(arm, bench):
    """experiments.baselines.split_data_export.export_one on the arm's representation of the study, run in the
    accepted environment of the study's PI-SDE run, reusing the study's train-split statistics byte for byte."""
    m, w = manifest_worker(bench, 0, 'pisde')
    root = Path(w['root'])
    out = split_dir(arm, bench)
    if (out / 'manifest.json').exists():
        log(f'{out} exists')
        return
    code = (f'import sys; sys.path.insert(0, {str(root)!r}); '
            f'from experiments.baselines.split_data_export import export_one; '
            f'export_one({REP_NAME[bench]!r}, "scvi128", __import__("pathlib").Path({str(out)!r}), '
            f'__import__("pathlib").Path({str(rep_root(arm))!r}), reuse_export_statistics=True)')
    env = dict(os.environ, PYTHONPATH=f'{root / "src"}:{(m.get("runtime_dependencies") or {}).get("root", "")}',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    out.parent.mkdir(parents=True, exist_ok=True)
    run_logged([m['python'], '-c', code], env, out.parent / 'split.log', cwd=root)
    log(f'split data written: {out}')


def baseline_out(arm, framework, bench, seed):
    return P2 / 'baselines' / arm / framework / bench / f'seed{seed}'


def foreign(a, arm):
    """An argument that still points into the earlier runs' root (other than the arm's own representation root, which
    in the earlier variational-autoencoder space is the earlier export itself)."""
    return str(BASE) in str(a) and not str(a).startswith(str(rep_root(arm)))


def substitute(args, mapping):
    out = []
    for a in args:
        s = str(a)
        for old, new in mapping.items():
            if s == old or s.startswith(old + '/'):
                s = new + s[len(old):]
        out.append(s)
    return out


def baseline_argv(arm, framework, bench, seed):
    """(python, entrypoint, argv, env, cwd, record) of one accepted baseline run with the arm's paths.  The checkout
    root is on PYTHONPATH because the runners import experiments.common.paths."""
    m, w = manifest_worker(bench, seed, framework)
    root = Path(w['root'])
    mapping = {str(Path(m['representation'])): str(rep_root(arm) / REP_NAME[bench]),
               str(Path(m['split_data'])): str(split_dir(arm, bench)),
               str(Path(w['output_dir'])): str(baseline_out(arm, framework, bench, seed))}
    args = substitute(w['runner_args'], mapping)
    left = [a for a in args if foreign(a, arm)]
    if left:
        raise SystemExit(f'{framework} {bench} seed {seed}: unreplaced accepted paths {left}')
    if '--seed' in args and args[args.index('--seed') + 1] != str(seed):
        raise SystemExit(f'{framework} {bench} seed {seed}: --seed {args[args.index("--seed") + 1]}')
    env = dict(os.environ, **m['environment'],
               PYTHONPATH=os.pathsep.join([str(root / 'src'), str(root)] + ([m['runtime_dependencies']['root']]
                                                                            if m.get('runtime_dependencies') else [])))
    budget, cadence = dict(w['optimizer_budget']), w['checkpoint_cadence']
    if os.environ.get('ENCV2_P2_SMOKE'):                    # code-path test only (off by default): tiny budgets on CPU
        small = {'--train-epochs': '4', '--save-every': '2', '--evaluate-n': '64', '--ns': '16', '--pretrain_epochs': '2',
                 '--train_epochs': '4', '--save': '2', '--max-steps': '4', '--flow-steps': '4', '--geopath-steps': '2',
                 '--eval-every': '2'}
        if framework in ('otcfm', 'otmfm'):
            small['--device'] = 'cpu'
        args = [small.get(args[i - 1], a) if i else a for i, a in enumerate(args)]
        env['CUDA_VISIBLE_DEVICES'] = ''                    # PI-SDE / PRESCIENT fall back to CPU without CUDA
        budget = {k: 4 for k in budget}
        cadence = 2
    rec = {'manifest': str(BASELINE_MANIFESTS[bench][seed]), 'manifest_sha256': sha(BASELINE_MANIFESTS[bench][seed]),
           'framework': framework, 'root': str(root), 'entrypoint': w['entrypoint'],
           'accepted_args': w['runner_args'], 'args': args, 'path_mapping': mapping,
           'optimizer_budget': budget, 'checkpoint_cadence': cadence, 'smoke': bool(os.environ.get('ENCV2_P2_SMOKE'))}
    return m['python'], w['entrypoint'], args, env, root, rec


def trained(out, rec):
    """PI-SDE / PRESCIENT training finished: the last checkpoint of the accepted budget exists next to config.pt."""
    total = int(rec['optimizer_budget']['Adam'])
    return any((c.parent / f'train.epoch_{total:06d}.pt').exists() for c in out.rglob('config.pt'))


def baseline(arm, framework, bench, seed):
    """Train one baseline (OT-MFM, PI-SDE, PRESCIENT) with its accepted command in the arm's space; for PI-SDE and
    PRESCIENT then select the checkpoint on the validation split and export the test predictions
    (experiments.baselines.select_sde_checkpoint; the training-completion record it checks is written first, with the
    fields of the original training drivers)."""
    import torch
    out = baseline_out(arm, framework, bench, seed)
    pred = out / ('predictions.npz' if framework in ('otcfm', 'otmfm') else 'evaluation/predictions.npz')
    if pred.exists():
        log(f'{pred} exists')
        return
    python, entry, args, env, root, rec = baseline_argv(arm, framework, bench, seed)
    if out.exists() and framework in ('otcfm', 'otmfm'):
        raise SystemExit(f'{out} exists without predictions (interrupted)')
    if out.exists() and not trained(out, rec):              # interrupted or diverged: keep it aside, train once more
        dest = out.parent / f'attempt-{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}-seed{seed}'
        dest.mkdir()
        for p in [out, *(out.parent / f'seed{seed}{x}' for x in ('.log', '.launch.json', '-select.log'))]:
            if p.exists():
                shutil.move(str(p), str(dest / p.name))
        log(f'{out}: training did not finish; moved to {dest}, training again')
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out.parent / f'seed{seed}.launch.json', {'utc': now(), **rec, 'environment': C1.env()})
        run_logged([python, entry, *args], env, out.parent / f'seed{seed}.log', cwd=root)
    if framework in ('otcfm', 'otmfm'):
        if not pred.exists():
            raise SystemExit(f'{out}: no predictions.npz after training')
        return
    configs = list(out.rglob('config.pt'))
    if len(configs) != 1:
        raise SystemExit(f'{out}: expected one config.pt, found {len(configs)}')
    config_path = configs[0]
    config = torch.load(config_path, map_location='cpu', weights_only=False)
    cadence = int(rec['checkpoint_cadence'])
    total = int(rec['optimizer_budget']['Adam'])
    if config['seed'] != seed or config['train_epochs'] != total:
        raise SystemExit(f'{config_path}: seed {config["seed"]} epochs {config["train_epochs"]}')
    steps = list(range(cadence, total + 1, cadence))
    reps_dir = rep_root(arm) / REP_NAME[bench]
    train_data = Path(config['data_path'])
    completion = out / 'source-training-completion.json'
    write_json(completion, {'framework': framework, 'training_completed': True, 'effective_config': config,
                            'artifacts': [{'path': str(p), 'sha256': sha(p)} for p in sorted(out.rglob('*')) if p.is_file()],
                            'source_representations_sha256': sha(reps_dir / 'representations.npz'),
                            'source_metadata_sha256': sha(reps_dir / 'metadata.tsv'),
                            'train_data_path': str(train_data), 'train_data_sha256': sha(train_data),
                            'note': 'written by the snapshot-baseline pipeline (the fields of the training drivers)'})
    sel = [python, str(paths.repo('experiments', 'baselines', 'select_sde_checkpoint.py')), '--framework', framework,
           '--config', str(config_path), '--representation-dir', str(reps_dir),
           '--validation-data', str(split_dir(arm, bench) / 'val.pt'), '--test-data', str(split_dir(arm, bench) / 'test.pt'),
           '--training-completion', str(completion), '--output-dir', str(out / 'evaluation'),
           '--validation-seed', '20260906', '--test-seed', '0', '--training-seed', str(seed), '--validation-cells', '512',
           '--validation-space', 'raw', '--checkpoint-steps', *map(str, steps)]
    if rec['smoke']:
        sel += ['--device', 'cpu']
    run_logged(sel, env, out.parent / f'seed{seed}-select.log', cwd=root)


# ----------------------------------------------------------------------------------------------- OT-CFM adjacent, WFR-MFM

# output directories of the accepted OT-CFM (adjacent) and WFR-MFM runs: the accepted commands write there, and the
# path mapping replaces them with the arm's output directories
ADJ_RUNS = BASE / 'perf0910_baselines-intervention_v1/adjacent'
WFR_RUNS = BASE / 'perf0910_onestep-baseline_v1/runs'
WFR_ROOT = paths.repo()                                 # working directory of the WFR-MFM runs


def adjacent_argv(arm, bench, seed):
    """The accepted OT-CFM (adjacent) command (experiments.baselines.accepted_commands.otcfm_adjacent) with the arm's
    representation and output directory."""
    src = ADJ_RUNS / bench / f'seed{seed}'
    accepted = accepted_commands.otcfm_adjacent(bench, seed)
    if opt(accepted, '--time-pairing') != 'adjacent' or opt(accepted, '--seed') != str(seed):
        raise SystemExit(f'{src}: not the adjacent seed-{seed} command')
    old_rep = str(SCVI_REPS / REP_NAME[bench])
    mapping = {old_rep: str(rep_root(arm) / REP_NAME[bench]), str(src): str(baseline_out(arm, 'otcfm-adj', bench, seed))}
    argv = substitute(accepted, mapping)
    if any(foreign(a, arm) for a in argv):
        raise SystemExit(f'{src}: unreplaced accepted paths')
    runtime = Path(accepted[1]).parents[2]
    return argv, runtime, {'accepted_command': str(accepted_commands.ACCEPTED_FILE),
                           'accepted_sha256': sha(accepted_commands.ACCEPTED_FILE),
                           'accepted_argv': accepted, 'path_mapping': mapping}


def wfr_argv(arm, bench, seed):
    """The accepted command of our WFR-MFM reimplementation (experiments.baselines.accepted_commands.wfrmfm, CPU) with
    the arm's representation and output directory."""
    src = WFR_RUNS / bench / f'seed{seed}'
    accepted = accepted_commands.wfrmfm(bench, seed)
    mapping = {str(SCVI_REPS / REP_NAME[bench]): str(rep_root(arm) / REP_NAME[bench]),
               str(src): str(baseline_out(arm, 'wfrmfm', bench, seed))}
    argv = substitute(accepted, mapping)
    if any(foreign(a, arm) for a in argv) or opt(argv, '--seed') != str(seed):
        raise SystemExit(f'{src}: unexpected command')
    return argv, WFR_ROOT, {'accepted_command': str(accepted_commands.ACCEPTED_FILE),
                            'accepted_sha256': sha(accepted_commands.ACCEPTED_FILE),
                            'accepted_argv': accepted, 'path_mapping': mapping}


def simple_baseline(arm, kind, bench, seed):
    out = baseline_out(arm, kind, bench, seed)
    if (out / 'predictions.npz').exists():
        log(f'{out} done')
        return
    if out.exists():
        raise SystemExit(f'{out} exists without predictions (interrupted)')
    argv, cwd, rec = (adjacent_argv if kind == 'otcfm-adj' else wfr_argv)(arm, bench, seed)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4',
               MKL_NUM_THREADS='4', TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONPATH=f'{cwd / "src"}:{cwd}')
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out.parent / f'seed{seed}.launch.json', {'utc': now(), 'argv': argv, **rec, 'environment': C1.env()})
    run_logged(argv, env, out.parent / f'seed{seed}.log', cwd=cwd)


# ----------------------------------------------------------------------------------------------- joint scoring

# The method labels of the scores are the labels of the earlier scoring (they seed the CRC32 cut of every cloud):
# 'otcfm' holds the adjacent OT-CFM and 'wfrmfm_reimplementation' our WFR-MFM; 'stories-a005' names a ZESTA method
# whose predictions this repository does not produce (the label is skipped when its predictions are missing).
MANUSCRIPT_S0 = {   # the earlier table in the variational-autoencoder space: mean W2 over three seeds
    'weinreb': {'temporal': 5.1580, 'scratch': 5.1785, 'otcfm': 5.9323, 'otmfm': 6.1631, 'pisde': 5.7291,
                'prescient': 5.6573, 'wfrmfm_reimplementation': 5.7338},
    'veres': {'temporal': 6.3686, 'scratch': 6.6552, 'otcfm': 7.5483, 'otmfm': 8.1505, 'pisde': 6.6631,
              'prescient': 6.8536, 'wfrmfm_reimplementation': 7.6234},
    'zesta': {'temporal': 7.2536, 'scratch': 8.5126, 'otcfm': 8.9117, 'otmfm': 8.9216, 'pisde': 8.1468,
              'prescient': 8.2403, 'stories-a005': 7.9199}}


def prediction_patterns(arm, bench, tier1_run, variant=''):
    """method label -> directory pattern with {seed} holding predictions.npz (keys = target times); 'temporal' is the
    pretrained model's export under tier1_run.  variant 'rescue': PRESCIENT from prescient-rescue/<bench>/seed<s>/
    evaluation (links to the evaluations over the checkpoints saved before a diverged run stopped, and the regular
    ones)."""
    out = {}
    if tier1_run:
        out['temporal'] = str(Path(tier1_run) / 'exports' / 'table1' / bench / 'temporal' / 'seed{seed}')
    out['scratch'] = str(export_dir(arm, 'scratch', bench) / 'scratch' / 'seed{seed}')
    out['otcfm'] = str(P2 / 'baselines' / arm / 'otcfm-adj' / bench / 'seed{seed}')
    out['otmfm'] = str(P2 / 'baselines' / arm / 'otmfm' / bench / 'seed{seed}')
    out['pisde'] = str(P2 / 'baselines' / arm / 'pisde' / bench / 'seed{seed}' / 'evaluation')
    out['prescient'] = str(P2 / 'baselines' / arm / 'prescient' / bench / 'seed{seed}' / 'evaluation')
    if variant == 'rescue':
        out['prescient'] = str(P2 / 'baselines' / arm / 'prescient-rescue' / bench / 'seed{seed}' / 'evaluation')
    if bench != 'zesta':
        out['wfrmfm_reimplementation'] = str(P2 / 'baselines' / arm / 'wfrmfm' / bench / 'seed{seed}')
    else:
        out['stories-a005'] = str(P2 / 'baselines' / arm / 'stories' / bench / 'runs' / 'seed{seed}')
    return out


def score(arm, bench, tier1_run, seeds=(0, 1, 2), device='cpu', variant=''):
    """One run of experiments.forecasting.unified_evaluator with every available method (all seeds present) as cached
    predictions; writes scores/<arm>/<study>.json and the summary table <study>-table.json."""
    rep = rep_root(arm) / REP_NAME[bench]
    pats = prediction_patterns(arm, bench, tier1_run, variant)
    have = {k: p for k, p in pats.items() if all((Path(p.format(seed=s)) / 'predictions.npz').exists() for s in seeds)}
    missing = sorted(set(pats) - set(have))
    tag = f'{bench}-{variant}' if variant else bench
    out = P2 / 'scores' / arm / f'{tag}.json'
    argv = [sys.executable, paths.repo('experiments', 'forecasting', 'unified_evaluator.py'), '--representations',
            rep / 'representations.npz', '--metadata', rep / 'metadata.tsv', '--seeds', *map(str, seeds), '--k-samples',
            '8', '--max-target', '20000', '--out', out, '--device', device, '--energy-distance']
    for k, p in have.items():
        argv += ['--baseline', f'{k}={p}']
    write_json(out.with_suffix('.launch.json'), {'utc': now(), 'argv': [str(a) for a in argv], 'arms': have,
                                                  'missing': missing})
    run_logged(argv, child_env(arm), out.with_suffix('.log'))
    res = read_json(out)
    summary = res['summary']
    order = sorted(summary, key=lambda a: summary[a]['w2']['mean'])
    best_other = min((summary[a]['w2']['mean'] for a in summary if a not in ('temporal', 'scratch')), default=None)
    table = {'benchmark': bench, 'space': codec_name(arm), 'arms': {a: summary[a] for a in order},
             'rank_by_w2': order, 'missing_arms': missing,
             'margins': {'temporal_vs_best_external': (None if best_other is None or 'temporal' not in summary else
                                                       summary['temporal']['w2']['mean'] - best_other),
                         'temporal_vs_scratch': (summary['temporal']['w2']['mean'] - summary['scratch']['w2']['mean']
                                                 if {'temporal', 'scratch'} <= set(summary) else None)},
             'manuscript_s0': MANUSCRIPT_S0[bench]}
    table['claims'] = claims(res, bench)
    table['variant'] = variant or 'faithful'
    write_json(P2 / 'scores' / arm / f'{tag}-table.json', table)
    log(f'{bench}: rank {order}; claims {json.dumps(table["claims"])[:300]}')


# the statements of the earlier table in the variational-autoencoder space, written next to each score for
# comparison: lowest mean W2 in every column; relative margin to the strongest external method (8.8% LARRY, PRESCIENT;
# 4.4% Veres, PI-SDE; 8.4% ZESTA, STORIES); pretraining lowers mean W2 against the equal-capacity model trained from
# scratch (14.8% ZESTA, 4.3% Veres; LARRY 0.4%)
MANUSCRIPT_CLAIMS = {'weinreb': {'best_external': 'prescient', 'margin': 0.088, 'vs_scratch': 0.004},
                     'veres': {'best_external': 'pisde', 'margin': 0.044, 'vs_scratch': 0.043},
                     'zesta': {'best_external': 'stories-a005', 'margin': 0.084, 'vs_scratch': 0.148}}


def claims(res, bench):
    """Within the arm's space: rank of the pretrained model, its relative margin to the strongest external method, the
    pretrained - scratch difference (per-seed paired, t 95% interval over the three seeds), and the diagnostics."""
    import pandas as pd
    from scipy import stats
    df = pd.DataFrame(res['rows'])
    per_seed = df.groupby(['arm', 'seed'])[[c for c in ('w2', 'mmd', 'variance_ratio', 'energy') if c in df]].mean()
    arms = sorted(set(df['arm']))
    mean = {a: float(per_seed.loc[a]['w2'].mean()) for a in arms}
    out = {'arms_scored': arms, 'mean_w2': mean,
           'diagnostics': {a: {c: float(per_seed.loc[a][c].mean()) for c in per_seed.columns} for a in arms}}
    if 'temporal' not in mean:
        return {**out, 'status': 'pretrained arm missing'}
    external = {a: v for a, v in mean.items() if a not in ('temporal', 'scratch')}
    order = sorted(mean, key=mean.get)
    out['pretrained_rank'] = order.index('temporal') + 1
    out['lowest_in_column'] = order[0] == 'temporal'
    if external:
        best = min(external, key=external.get)
        out['best_external'] = {'arm': best, 'w2': external[best],
                                'relative_margin': (external[best] - mean['temporal']) / external[best],
                                'manuscript_best_external_s0': MANUSCRIPT_CLAIMS[bench]['best_external'],
                                'manuscript_margin_s0': MANUSCRIPT_CLAIMS[bench]['margin']}
        d = per_seed.loc[best]['w2'].to_numpy() - per_seed.loc['temporal']['w2'].to_numpy()
        out['best_external']['paired_seed_difference'] = {
            'mean': float(d.mean()), 'per_seed': d.tolist(),
            'ci95_t': [float(d.mean() - stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))),
                       float(d.mean() + stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))]}
    if 'scratch' in mean:
        d = per_seed.loc['scratch']['w2'].to_numpy() - per_seed.loc['temporal']['w2'].to_numpy()
        out['vs_scratch'] = {'scratch_w2': mean['scratch'],
                             'relative_reduction': (mean['scratch'] - mean['temporal']) / mean['scratch'],
                             'manuscript_s0': MANUSCRIPT_CLAIMS[bench]['vs_scratch'], 'paired_seed_difference': {
                                 'mean': float(d.mean()), 'per_seed': d.tolist(),
                                 'ci95_t': [float(d.mean() - stats.t.ppf(0.975, 2) * d.std(ddof=1) / np.sqrt(3)),
                                            float(d.mean() + stats.t.ppf(0.975, 2) * d.std(ddof=1) / np.sqrt(3))]}}
    return out


# ----------------------------------------------------------------------------------------------- job queue

# The job plan of a full run in one space (name, wall-time limit, stage arguments, dependencies), read by
# experiments.states.space_setup for the baseline jobs; limits are about 1.5 times the measured time per seed on one
# GPU, plus the export.  The stages prep, pretrain, scratch and stories of the plan belong to the earlier pipeline and
# are not part of this module.
P = ['prep']
QUEUE_SPEC = [
    ('prep', '00:45:00', ['prep', '--device', 'cuda', '--threads', '4'], []),
    ('pretrain', '04:30:00', ['pretrain'], P),
    ('short-weinreb', '01:15:00', ['short', '--bench', 'weinreb'], P),
    ('short-veres', '00:30:00', ['short', '--bench', 'veres'], P),
    ('short-zesta', '00:30:00', ['short', '--bench', 'zesta'], P),
    ('scratch-weinreb-s0', '01:45:00', ['scratch', '--bench', 'weinreb', '--seeds', '0'], P),
    ('scratch-veres-s0', '02:30:00', ['scratch', '--bench', 'veres', '--seeds', '0'], P),
    ('scratch-zesta-s0', '01:15:00', ['scratch', '--bench', 'zesta', '--seeds', '0'], P),
    ('pisde-zesta-s0', '05:00:00', ['baseline', '--bench', 'zesta', '--seeds', '0', '--framework', 'pisde'], P),
    ('pisde-zesta-s1', '05:00:00', ['baseline', '--bench', 'zesta', '--seeds', '1', '--framework', 'pisde'], P),
    ('pisde-zesta-s2', '05:00:00', ['baseline', '--bench', 'zesta', '--seeds', '2', '--framework', 'pisde'], P),
    ('prescient-weinreb', '01:45:00', ['baseline', '--bench', 'weinreb', '--framework', 'prescient'], P),
    ('prescient-veres', '02:45:00', ['baseline', '--bench', 'veres', '--framework', 'prescient'], P),
    ('prescient-zesta', '03:30:00', ['baseline', '--bench', 'zesta', '--framework', 'prescient'], P),
    ('pisde-weinreb', '01:30:00', ['baseline', '--bench', 'weinreb', '--framework', 'pisde'], P),
    ('pisde-veres-s0', '02:15:00', ['baseline', '--bench', 'veres', '--seeds', '0', '--framework', 'pisde'], P),
    ('pisde-veres-s1', '02:15:00', ['baseline', '--bench', 'veres', '--seeds', '1', '--framework', 'pisde'], P),
    ('pisde-veres-s2', '02:15:00', ['baseline', '--bench', 'veres', '--seeds', '2', '--framework', 'pisde'], P),
    ('scratch-weinreb-s1', '01:45:00', ['scratch', '--bench', 'weinreb', '--seeds', '1'], P),
    ('scratch-veres-s1', '02:30:00', ['scratch', '--bench', 'veres', '--seeds', '1'], P),
    ('scratch-zesta-s1', '01:15:00', ['scratch', '--bench', 'zesta', '--seeds', '1'], P),
    ('scratch-weinreb-s2', '01:45:00', ['scratch', '--bench', 'weinreb', '--seeds', '2'], P),
    ('scratch-veres-s2', '02:30:00', ['scratch', '--bench', 'veres', '--seeds', '2'], P),
    ('scratch-zesta-s2', '01:15:00', ['scratch', '--bench', 'zesta', '--seeds', '2'], P),
    ('stories-zesta', '03:00:00', ['stories'], P),
]


# ----------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['cache', 'split', 'baseline', 'baseline-argv', 'adjacent', 'wfr', 'simple-argv',
                                      'score', 'short'])
    ap.add_argument('--tier1-run', default=None,
                    help='score: the fine-tuning run directory of the pretrained model (its exports/table1/<study>/'
                         'temporal/seed<k>)')
    ap.add_argument('--arm', required=True, help='the encoder space, a key of CODECS')
    ap.add_argument('--bench', nargs='*', default=['weinreb', 'veres', 'zesta'])
    ap.add_argument('--seeds', type=int, nargs='*', default=[0, 1, 2])
    ap.add_argument('--framework', nargs='*', default=list(FRAMEWORKS))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--variant', default='', choices=['', 'rescue'], help="score: '' (faithful) or 'rescue'")
    args = ap.parse_args()
    arm = args.arm
    if args.stage == 'cache':
        cache(arm, args.device, args.threads)
    elif args.stage == 'split':
        for b in args.bench:
            split(arm, b)
    elif args.stage == 'baseline-argv':
        for b in args.bench:
            for s in args.seeds:
                for f in args.framework:
                    py, entry, a, _, root, rec = baseline_argv(arm, f, b, s)
                    print(f, b, s, shlex.join([py, entry, *a]))
    elif args.stage == 'baseline':
        failed = []
        for b in args.bench:
            for s in args.seeds:
                for f in args.framework:
                    try:                                    # one seed's failure does not stop the others
                        baseline(arm, f, b, s)
                    except (SystemExit, RuntimeError, OSError) as e:
                        failed.append(f'{f} {b} seed {s}: {e}')
                        log(f'FAILED {failed[-1]}')
        if failed:
            raise SystemExit('failed: ' + '; '.join(failed))
    elif args.stage in ('adjacent', 'wfr'):
        for b in args.bench:
            for s in args.seeds:
                simple_baseline(arm, 'otcfm-adj' if args.stage == 'adjacent' else 'wfrmfm', b, s)
    elif args.stage == 'short':                             # OT-CFM (adjacent) and OT-MFM, every seed: minutes each
        for b in args.bench:
            for s in args.seeds:
                simple_baseline(arm, 'otcfm-adj', b, s)
                baseline(arm, 'otmfm', b, s)
    elif args.stage == 'simple-argv':
        for b in args.bench:
            for s in args.seeds:
                print('adjacent', b, s, shlex.join(adjacent_argv(arm, b, s)[0]))
                if b != 'zesta':
                    print('wfr', b, s, shlex.join(wfr_argv(arm, b, s)[0]))
    elif args.stage == 'score':
        for b in args.bench:
            score(arm, b, args.tier1_run, tuple(args.seeds), 'cpu' if args.device == 'cpu' else args.device, args.variant)


if __name__ == '__main__':
    main()
