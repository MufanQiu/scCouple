#!/usr/bin/env python3
"""The dynamics pretraining corpus x2: the x1 cache (the cache of the six S0 time-series data sets plus scLTdb Ratz
2022, written by experiments/states/space_setup.py stage2-extra) plus scLTdb Marsolier 2022, encoded with the given
core codec, for pretraining with the horizon cap H = 19 days (the largest delta of the main transition table, so the
existing data sets keep their time scale).

Marsolier 2022 (human MDA-MB-468 under 5-FU; chemo-naive and days 33-214, each day sampled from one of three treatment
flasks): one leaf scLTdb:Marsolier_2022, the days pooled over the flasks (population snapshots of one protocol), so the
pairs within H are 33 -> 50, 50 -> 67, 67 -> 77 and 202 -> 214.  Only the days of those pairs enter the cache and the
catalog; chemo-naive (day 0) and day 171 have no partner within H and stay out (recorded).  The pack's train / valx cells
become train / val rows, as x1 did for Ratz.  The transition index is the core builder's (all ordered pairs) on the
extended catalog, and its x1 rows must equal the x1 index; the trainer's --max-transition-delta 19 then drops the
Marsolier pairs longer than 19 days before the time scale and tau_init are computed.

  verify-encoder   CPU: the core codec on the expanded pack's Ratz 2022 train cells equals the x1 cache rows
  build            CPU: cache_x2, catalog_x2, transitions_x2 and x2.json under $X2_OUT

X2_OUT, X2_X1_STAGE2 and X2_CODEC select the output directory, the x1 extension it builds on and the core codec that
encodes the Marsolier cells.  X2_CODEC defaults to n2nxe128, the released encoder, which the paper's run used (the
forecasting pipeline sets it); the earlier default, n2nx128, names an encoder that is not released.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time

import numpy as np

from experiments.common import paths

S2X = paths.work('encoder/expanded_corpus')                # the expanded corpus pack and its file list
OUT = Path(os.environ.get('X2_OUT', str(paths.work('pretraining/stage2_x2'))))
X1_STAGE2 = Path(os.environ.get('X2_X1_STAGE2', str(S2X / 'stage2')))
X1 = {'cache': X1_STAGE2 / 'cache_x1', 'catalog': X1_STAGE2 / 'catalog_x1',
      'transitions': X1_STAGE2 / 'transitions_x1', 'record': X1_STAGE2 / 'extended-x1.json'}
CODEC_NAME = os.environ.get('X2_CODEC', 'n2nxe128')                   # the encoder of the paper's run (released)
MAIN_TRANSITIONS = paths.work('foundation_corpus/dynamics/transition_train_all_ordered/transition_index.parquet')
PACK = S2X / 'codec' / 'data' / 'corpus'
MARSOLIER = 'Marsolier_2022_NatureGenetics_Persister'
RATZ = 'Ratz_2022_NatureNeuroscience.zip__Ratz_2022_NatureNeuroscience_RNA'
LEAF = 'scLTdb:Marsolier_2022'
H = 19.0
SHARD = 50_000


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=1, default=str) + '\n')


def log(msg):
    print(f'[stage2-x2 {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def pack_part(key, part, n_genes):
    """CSR of one part (train / valx) of a file of the expanded corpus pack and its local cell indices (x1's reader)."""
    import scipy.sparse as sp
    d = S2X / 'files' / key
    ip = np.load(d / f'{part}_indptr.npy')
    nnz = int(ip[-1])
    ind = np.fromfile(d / f'{part}_indices.int16', dtype='<i2', count=nnz).astype(np.int32)
    dat = np.fromfile(d / f'{part}_data.uint16', dtype='<u2', count=nnz).astype(np.float32)
    with np.load(d / f'{part}_meta.npz') as z:
        loc = z['local_cell_index']
    return sp.csr_matrix((dat, ind, ip), shape=(len(loc), n_genes)), loc


def codec():
    from cellworldmodel.foundation.codec import build_codec
    from experiments.common.weights import encoder_checkpoint, gene_vocabulary
    c = build_codec(CODEC_NAME, device='cpu', checkpoint=encoder_checkpoint(), gene_vocab=gene_vocabulary())
    pk = read_json(PACK / 'pack.json')
    if len(c.genes) != int(pk['n_genes']):
        raise SystemExit(f'codec vocabulary {len(c.genes)} genes, pack {pk["n_genes"]}')
    return c, pk


def gid_of(file_no, loc):
    return 10 ** 10 + int(file_no) * 10 ** 7 + np.asarray(loc, dtype=np.int64)     # x1's global cell id rule


def cmd_verify_encoder(args):
    """The core codec on the pack's Ratz 2022 train cells against the x1 cache rows of the same cells (x1 encoded them
    with the training code's own encoder call); the first --cells cells."""
    import pandas as pd
    c, pk = codec()
    f = pk['added_files'][RATZ]
    X, loc = pack_part(RATZ, 'train', pk['n_genes'])
    n = min(int(args.cells), X.shape[0])
    z = c.encode_mapped(X[:n])
    idx = pd.read_parquet(X1['cache'] / 'index.parquet')
    idx = idx.set_index('global_cell_id')
    rows = idx.loc[gid_of(f['file_no'], loc[:n])]
    ref = np.empty_like(z)
    for path, grp in rows.groupby('shard_path'):
        arr = np.load(X1['cache'] / path, mmap_mode='r')
        where = np.flatnonzero(rows['shard_path'].to_numpy() == path)
        ref[where] = arr[grp['row_in_shard'].to_numpy()]
    diff = float(np.abs(z - ref).max())
    rec = {'utc': now(), 'cells': n, 'max_abs_diff': diff, 'max_abs_value': float(np.abs(ref).max()),
           'passed': bool(diff <= 1e-4)}
    write_json(OUT / 'verify-encoder.json', rec)
    print(json.dumps(rec))
    if not rec['passed']:
        raise SystemExit('the core codec does not reproduce the x1 latents')


def marsolier_days():
    """Day of every cell of the h5ad (sample_id MM468_5FU<r>_day<d>; MM468_chemonaive = day 0) and its flask."""
    import h5py
    from cellworldmodel.foundation.h5ad_meta import read_obs_column
    plan = read_json(S2X / 'plan.json')
    path = plan['files'][MARSOLIER]['path']
    with h5py.File(path, 'r') as h:
        sid = np.asarray([str(x) for x in read_obs_column(h, 'sample_id')])
        barcodes = np.asarray([str(x) for x in read_obs_column(h, '_index')]) if '_index' in h['obs'] else None
    day = np.array([float(re.search(r'day(\d+)$', s).group(1)) if re.search(r'day(\d+)$', s) else
                    (0.0 if s == 'MM468_chemonaive' else np.nan) for s in sid])
    if np.isnan(day).any():
        raise SystemExit(f'unparsed sample ids {sorted(set(sid[np.isnan(day)]))}')
    return path, sid, day, barcodes


def cmd_build(args):
    import pandas as pd
    from cellworldmodel.foundation.dynamics_train import cap_transition_index
    from cellworldmodel.foundation.transition_index import build_transition_index, ordered_pairs, write_transition_index
    started = time.time()
    cache, cat, trd = OUT / 'cache_x2', OUT / 'catalog_x2', OUT / 'transitions_x2'
    if (trd / 'transition_index.parquet').exists():
        raise SystemExit(f'{trd} exists')
    if not (OUT / 'verify-encoder.json').is_file() or not read_json(OUT / 'verify-encoder.json')['passed']:
        raise SystemExit('run verify-encoder first')
    main = pd.read_parquet(MAIN_TRANSITIONS)
    if float(main['delta'].max()) != H:
        raise SystemExit(f'the main transition table\'s largest delta is {main["delta"].max()}, not {H}')
    c, pk = codec()
    f = pk['added_files'][MARSOLIER]
    path, sid, day, barcodes = marsolier_days()
    pooled = sorted(set(day.tolist()))
    pairs = ordered_pairs(pooled, 'all_ordered')
    kept_pairs = [(s, t) for s, t in pairs if t - s <= H]
    kept_days = sorted({x for p in kept_pairs for x in p})
    flask_of_day = {d: sorted({s.split('_')[1] for s in sid[day == d]}) for d in pooled}
    for d in (cache, cat, trd):
        d.mkdir(parents=True, exist_ok=True)
    x1_idx = pd.read_parquet(X1['cache'] / 'index.parquet')
    x1_cat = pd.read_parquet(X1['catalog'] / 'cell_index.parquet')
    shard_id = int(x1_idx['shard_id'].max()) + 1
    new_idx, new_cat, counts = [], [], {}
    for part, split in (('train', 'train'), ('valx', 'val')):
        X, loc = pack_part(MARSOLIER, part, pk['n_genes'])
        d = day[loc]
        for v in pooled:
            counts.setdefault(str(v), {})[split] = int((d == v).sum())
        sel = np.isin(d, kept_days)
        z = c.encode_mapped(X[np.flatnonzero(sel)]).astype(np.float32)
        if not np.isfinite(z).all():
            raise SystemExit(f'{part}: non-finite latents')
        loc_k, d_k = loc[sel], d[sel]
        gid = gid_of(f['file_no'], loc_k)
        for a in range(0, len(loc_k), SHARD):
            b = min(len(loc_k), a + SHARD)
            rel = f'marsolier_{split}/shard_{shard_id:06d}.npy'
            (cache / rel).parent.mkdir(parents=True, exist_ok=True)
            np.save(cache / rel, z[a:b])
            new_idx.append(pd.DataFrame({'global_cell_id': gid[a:b], 'foundation_split': split, 'leaf_dataset': LEAF,
                                         'top_dataset': 'scLTdb', 'timepoint': d_k[a:b], 'cell_type': '',
                                         'shard_id': shard_id, 'shard_path': rel, 'row_in_shard': np.arange(b - a)}))
            shard_id += 1
        new_cat.append(pd.DataFrame({
            'global_cell_id': gid, 'file_id': 1000 + int(f['file_no']), 'local_cell_index': loc_k,
            'barcode': barcodes[loc_k] if barcodes is not None else '', 'cell_type': '', 'cell_treatment': '',
            'time_of_sampling': sid[loc_k], 'timepoint': d_k, 'top_dataset': 'scLTdb', 'leaf_dataset': LEAF,
            'h5ad_path': path, 'foundation_split': split}))
        log(f'{part}: {int(sel.sum())} of {len(loc)} cells encoded (days {kept_days})')
    extra = pd.concat(new_idx, ignore_index=True)
    for name in ('train', 'val'):                        # the S0-dataset shards (through x1's links), never copied
        (cache / name).symlink_to((X1['cache'] / name).resolve(), target_is_directory=True)
    for name in ('scltdb_train', 'scltdb_val'):         # x1's Ratz shards, read only
        (cache / name).symlink_to(X1['cache'] / name, target_is_directory=True)
    index = pd.concat([x1_idx, extra[x1_idx.columns]], ignore_index=True)
    if index['global_cell_id'].duplicated().any():
        raise SystemExit('duplicate cell ids')
    index.to_parquet(cache / 'index.parquet', index=False)
    x1_manifest = read_json(X1['cache'] / 'manifest.json')
    added = {LEAF: {s: int((extra['foundation_split'] == s).sum()) for s in ('train', 'val')}}
    write_json(cache / 'manifest.json', {
        **x1_manifest, 'n_cells': int(len(index)), 'n_shards': int(index['shard_path'].nunique()),
        'index': str(cache / 'index.parquet'),
        'split_counts': {s: int((index['foundation_split'] == s).sum()) for s in ('train', 'val')},
        'extension_x2': {'base_cache': str(X1['cache']), 'base_manifest_sha256': sha(X1['cache'] / 'manifest.json'),
                         'added_leaves': added, 'max_transition_delta': H,
                         'rule': 'x1 rows unchanged; Marsolier 2022 train / valx cells of the expanded pack at the days '
                                 'of its pairs within H as train / val rows, shards marsolier_<split>/',
                         'codec': f'{CODEC_NAME} (core build_codec, encode_mapped on the pack rows; verify-encoder.json)'}})
    catalog = pd.concat([x1_cat, pd.concat(new_cat, ignore_index=True)[x1_cat.columns]], ignore_index=True)
    catalog.to_parquet(cat / 'cell_index.parquet', index=False)
    for name in ('gene_vocab.parquet', 'gene_vocab_manifest.json', 'h5ad_files.parquet', 'split_manifest.json',
                 'data_manifest.json'):
        (cat / name).symlink_to((X1['catalog'] / name).resolve())
    ld = pd.read_parquet(X1['catalog'] / 'leaf_datasets.parquet')
    m = catalog[catalog['leaf_dataset'] == LEAF]
    row = pd.DataFrame([{'top_dataset': 'scLTdb', 'leaf_dataset': LEAF, 'n_files': 1, 'n_cells': int(len(m)),
                         'min_time': float(m['timepoint'].min()), 'max_time': float(m['timepoint'].max())}])
    pd.concat([ld, row[ld.columns]], ignore_index=True).to_parquet(cat / 'leaf_datasets.parquet', index=False)
    tr = build_transition_index(cat)
    write_transition_index(tr, trd)
    x1_tr = pd.read_parquet(X1['transitions'] / 'transition_index.parquet')
    cols = ['leaf_dataset', 'source_t', 'target_t', 'delta', 'delta_norm', 'split', 'n_source', 'n_target']
    mine = tr.transitions[tr.transitions['leaf_dataset'] != LEAF][cols].sort_values(cols[:3]).reset_index(drop=True)
    same = mine.equals(x1_tr[cols].sort_values(cols[:3]).reset_index(drop=True))
    if not same:
        raise SystemExit('the x1 rows of the rebuilt transition index differ from the x1 index')
    capped, cap = cap_transition_index(tr.transitions, H)
    mars = tr.transitions[tr.transitions['leaf_dataset'] == LEAF]
    kept_rows = mars[mars['delta'] <= H]
    if sorted(zip(kept_rows['source_t'], kept_rows['target_t'])) != kept_pairs:
        raise SystemExit('the capped Marsolier pairs differ from the pairs within H')
    if any(d['leaf_dataset'] != LEAF for d in cap['dropped']):
        raise SystemExit('the cap drops a row of another leaf')
    tau = lambda x: max(float(np.median(x)) / np.log(2.0), 1e-6)          # noqa: E731 (dynamics_train's tau_init)
    rec = {
        'utc': now(), 'latent_cache_dir': str(cache), 'catalog_dir': str(cat), 'transition_index_dir': str(trd),
        'base': {k: str(v) for k, v in X1.items()}, 'base_record_sha256': sha(X1['record']),
        'max_transition_delta': H, 'h_source': {'path': str(MAIN_TRANSITIONS), 'sha256': sha(MAIN_TRANSITIONS),
                                                'rows': int(len(main)), 'max_delta': float(main['delta'].max()),
                                                'median_delta': float(main['delta'].median())},
        'marsolier': {
            'h5ad': path, 'pack_file': MARSOLIER, 'file_no': int(f['file_no']), 'leaf': LEAF,
            'days_pooled_over_flasks': pooled, 'flask_of_day': {str(k): v for k, v in flask_of_day.items()},
            'pairs_within_h': [list(p) for p in kept_pairs], 'days_kept': kept_days,
            'days_left_out': [d for d in pooled if d not in kept_days],
            'cells_per_day_and_split': counts,
            'cells_added': added[LEAF], 'pairs_in_index': int(len(mars)), 'pairs_kept_by_cap': int(len(kept_rows))},
        'n_transitions': int(len(tr.transitions)), 'x1_transition_rows_equal': bool(same),
        'transition_cap': {k: v for k, v in cap.items() if k != 'dropped'}, 'dropped_by_cap': cap['dropped'],
        'trainer_time_scales': {
            'main_s2x': {'max_delta': float(main['delta'].max()), 'median_delta': float(main['delta'].median()),
                         'tau_init': tau(main['delta'])},
            'x1': {'max_delta': float(x1_tr['delta'].max()), 'median_delta': float(x1_tr['delta'].median()),
                   'tau_init': tau(x1_tr['delta'])},
            'x2_capped': {'max_delta': float(capped['delta'].max()), 'median_delta': float(capped['delta'].median()),
                          'tau_init': tau(capped['delta'])},
            'x2_uncapped': {'max_delta': float(tr.transitions['delta'].max()),
                            'median_delta': float(tr.transitions['delta'].median())}},
        'files_sha256': {'index.parquet': sha(cache / 'index.parquet'), 'manifest.json': sha(cache / 'manifest.json'),
                         'cell_index.parquet': sha(cat / 'cell_index.parquet'),
                         'leaf_datasets.parquet': sha(cat / 'leaf_datasets.parquet'),
                         'transition_index.parquet': sha(trd / 'transition_index.parquet')},
        'seconds': round(time.time() - started, 1)}
    write_json(OUT / 'x2.json', rec)
    print(json.dumps({k: rec[k] for k in ('marsolier', 'n_transitions', 'transition_cap', 'trainer_time_scales')},
                     indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('verify-encoder')
    p.add_argument('--cells', type=int, default=4096)
    p.set_defaults(func=cmd_verify_encoder)
    sub.add_parser('build').set_defaults(func=cmd_build)
    args = ap.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
