#!/usr/bin/env python3
"""The dynamics corpus in an encoder's space: the latent cache of the six S0 time-series data sets extended with the
scLTdb time courses that pass the corpus rules.

  stage2-extra  the S0-data-set cache of an encoder (snapshot_baselines_pipeline cache, unchanged layout) plus the added
                leaves (STAGE2_ADD): their train / valx cells of the expanded corpus pack encoded into new shards, rows
                appended to the cache index and the catalog cell index (split train / val), and the transition index
                rebuilt from the extended catalog with the core builder (its S0 rows must equal the S0 transition
                index), in the formats the dynamics trainer reads

Run with ENCV2_ROOT=$S2X_ROOT/encv2, CWM_BOTTLENECK_ROOT=$S2X_ROOT/encv2 and CWM_TIER1_WORKSPACE=$S2X_ROOT/tier1ws
(the defaults); for another encoder's space set S2X_STAGE2_ROOT and pass --codec-arm.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.common import paths

S2X = Path(os.environ.get('S2X_ROOT', str(paths.work('encoder/expanded_corpus'))))
os.environ.setdefault('ENCV2_ROOT', str(S2X / 'encv2'))
os.environ.setdefault('CWM_BOTTLENECK_ROOT', str(S2X / 'encv2'))
os.environ.setdefault('CWM_TIER1_WORKSPACE', str(S2X / 'tier1ws'))
# With S2X_STAGE2_ROOT set, stage2-extra --codec-arm <codec of snapshot_baselines_pipeline.CODECS> writes the
# extension of that codec's space there (base cache = that arm's cache under ENCV2_ROOT); the expanded corpus pack, its
# file list and the files it encodes are still read from S2X_ROOT.  Unset (default): the s2x space.
STAGE2_ROOT = os.environ.get('S2X_STAGE2_ROOT')
if Path(os.environ['ENCV2_ROOT']) != S2X / 'encv2' and STAGE2_ROOT is None:
    raise SystemExit('ENCV2_ROOT must be $S2X_ROOT/encv2')
STAGE2 = Path(STAGE2_ROOT) if STAGE2_ROOT else S2X / 'stage2'
PACK = S2X / 'codec' / 'data' / 'corpus'
# scLTdb time courses that pass the corpus rules (R1-R7 of the expanded corpus) and are added to the dynamics corpus,
# with the obs column of their sampling time and its numeric value.  Not added (recorded in the manifest):
# Marsolier_2022 (passes the rules; its horizons of 33-214 days would set the trainer's time-delta scale, the largest
# horizon of the transition index, from 19 to 214 days for every dataset, and its days come from three separate
# treatment replicates; pretraining/dynamics_corpus_cache.py adds it with a horizon cap).
STAGE2_ADD = {'Ratz_2022': {'column': 'age', 'time': {'P11': 11.0, 'P12': 12.0, 'P14': 14.0},
                            'unit': 'postnatal day'}}
STAGE2_NOT_ADDED = {
    'Marsolier_2022': 'passes the corpus rules (human, verified integer counts, coverage 0.970); not added: its time labels '
                      '(sample_id MM468_5FU<r>_day33 ... day214 and MM468_chemonaive, three treatment replicates) give '
                      'horizons up to 214 days, and the trainer sets wdit_time_delta_scale to the largest horizon of the '
                      'transition index (19 days in the S0 corpus) and tau_init from the median horizon, so adding it would '
                      'rescale time for every dataset; available on request',
    'Shlyakhtina_2023': 'coverage 0.738-0.775 < 0.80 (R6)', 'Biddy_2018': 'downstream study (R2)',
    'Jindal_2023': 'downstream study (R2)', 'Weinreb_2020': 'downstream study (R2)', 'Oren_2021': 'downstream study (R2)',
    'Hu_2022': 'zebrafish (R1)'}

from experiments.baselines import snapshot_baselines_pipeline as P2  # noqa: E402  (after the environment is set)
E = P2.E
C1 = P2.C1
now, sha, read_json, write_json = C1.now, C1.sha, C1.read_json, C1.write_json


def log(msg):
    print(f'[space {time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ----------------------------------------------------------------------------------------------- Stage-2 corpus


def stage2_extra(device_name='cuda', tag='x1', arm='s2x'):
    """S0-data-set cache of an encoder (snapshot_baselines_pipeline cache, unchanged layout) + the STAGE2_ADD leaves:
    their train / valx cells of the expanded corpus pack encoded into new shards, rows appended to the cache index and
    the catalog cell index (split train / val), and the transition index rebuilt from the extended catalog with the
    core builder (its S0 rows must equal the S0 transition index).  ``arm`` (default s2x): the codec of
    snapshot_baselines_pipeline.CODECS whose S0-data-set cache is the base and whose checkpoint encodes the added
    leaves."""
    import pandas as pd
    import scipy.sparse as sp
    import h5py
    from cellworldmodel.foundation.h5ad_meta import read_obs_column
    from cellworldmodel.foundation.transition_index import build_transition_index, write_transition_index
    started = time.time()
    plain = P2.cache_dir(arm)
    if not (plain / 'manifest.json').exists():
        raise SystemExit(f'{plain}: the {arm} cache of the S0 datasets is not built')
    ckpt = P2.CODECS[arm][1]
    out_cache, out_cat, out_tr = STAGE2 / f'cache_{tag}', STAGE2 / f'catalog_{tag}', STAGE2 / f'transitions_{tag}'
    if (out_tr / 'transition_index.parquet').exists():
        raise SystemExit(f'{out_tr} exists')
    for d in (out_cache, out_cat, out_tr):
        d.mkdir(parents=True, exist_ok=True)
    device = C1.torch_device(device_name)
    model, kind, ck = E.load_arm(ckpt, device)
    pk = read_json(PACK / 'pack.json')
    plan = read_json(S2X / 'plan.json')
    base_idx = pd.read_parquet(plain / 'index.parquet')
    cat = pd.read_parquet(P2.CATALOG / 'cell_index.parquet')
    new_idx, new_cat, added = [], [], {}
    shard_id = int(base_idx['shard_id'].max()) + 1
    for key, f in pk['added_files'].items():
        st = f['study']
        if st not in STAGE2_ADD:
            continue
        rule = STAGE2_ADD[st]
        path = plan['files'][key]['path']
        with h5py.File(path, 'r') as h:
            labels = np.asarray([str(x) for x in read_obs_column(h, rule['column'])])
            barcodes = np.asarray([str(x) for x in read_obs_column(h, '_index')]) if '_index' in h['obs'] else None
        d = S2X / 'files' / key
        for part, split in (('train', 'train'), ('valx', 'val')):
            ip = np.load(d / f'{part}_indptr.npy')
            nnz = int(ip[-1])
            ind = np.fromfile(d / f'{part}_indices.int16', dtype='<i2', count=nnz).astype(np.int32)
            dat = np.fromfile(d / f'{part}_data.uint16', dtype='<u2', count=nnz).astype(np.float32)
            with np.load(d / f'{part}_meta.npz') as z:
                loc = z['local_cell_index']
            X = sp.csr_matrix((dat, ind, ip), shape=(len(loc), pk['n_genes']))
            z = C1.encode_csr(model, X, device).astype(np.float32)
            if not np.isfinite(z).all():
                raise SystemExit(f'{key} {part}: non-finite latents')
            lab = labels[loc]
            unknown = sorted(set(lab) - set(rule['time']))
            if unknown:
                raise SystemExit(f'{key}: time labels without a value {unknown}')
            gid = 10 ** 10 + f['file_no'] * 10 ** 7 + loc
            leaf = f'scLTdb:{st}'
            for a in range(0, len(loc), P2.SHARD):
                b = min(len(loc), a + P2.SHARD)
                rel = f'scltdb_{split}/shard_{shard_id:06d}.npy'
                (out_cache / rel).parent.mkdir(parents=True, exist_ok=True)
                np.save(out_cache / rel, z[a:b])
                new_idx.append(pd.DataFrame({'global_cell_id': gid[a:b], 'foundation_split': split, 'leaf_dataset': leaf,
                                             'top_dataset': 'scLTdb', 'timepoint': [rule['time'][x] for x in lab[a:b]],
                                             'cell_type': '', 'shard_id': shard_id, 'shard_path': rel,
                                             'row_in_shard': np.arange(b - a)}))
                shard_id += 1
            new_cat.append(pd.DataFrame({
                'global_cell_id': gid, 'file_id': 1000 + f['file_no'], 'local_cell_index': loc,
                'barcode': barcodes[loc] if barcodes is not None else '', 'cell_type': '', 'cell_treatment': '',
                'time_of_sampling': lab, 'timepoint': [rule['time'][x] for x in lab], 'top_dataset': 'scLTdb',
                'leaf_dataset': leaf, 'h5ad_path': path, 'foundation_split': split}))
            added.setdefault(leaf, {}).setdefault(split, 0)
            added[leaf][split] += int(len(loc))
            log(f'{key} {part}: {len(loc)} cells encoded')
    if not new_idx:
        raise SystemExit('no added leaf')
    extra_idx = pd.concat(new_idx, ignore_index=True)
    for s in ('train', 'val'):                               # the S0-dataset shards are shared, not copied
        link = out_cache / s
        if not link.exists():
            link.symlink_to(plain / s)
    index = pd.concat([base_idx, extra_idx[base_idx.columns]], ignore_index=True)
    if index['global_cell_id'].duplicated().any():
        raise SystemExit('duplicate cell ids')
    index.to_parquet(out_cache / 'index.parquet', index=False)
    bm = read_json(plain / 'manifest.json')
    write_json(out_cache / 'manifest.json', {
        **bm, 'latent_dim': 128, 'n_cells': int(len(index)), 'n_shards': int(index['shard_path'].nunique()),
        'index': str(out_cache / 'index.parquet'),
        'split_counts': {s: int((index['foundation_split'] == s).sum()) for s in ('train', 'val')},
        'extension': {'base_cache': str(plain), 'base_manifest_sha256': sha(plain / 'manifest.json'),
                      'added_leaves': added, 'rule': 'S0-dataset rows unchanged; scLTdb train / valx cells of the s2x '
                      'pack as train / val rows, shards scltdb_<split>/', 'not_added': STAGE2_NOT_ADDED,
                      'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt)}})
    ext_cat = pd.concat([cat, pd.concat(new_cat, ignore_index=True)[cat.columns]], ignore_index=True)
    ext_cat.to_parquet(out_cat / 'cell_index.parquet', index=False)
    for name in ('gene_vocab.parquet', 'gene_vocab_manifest.json', 'h5ad_files.parquet', 'split_manifest.json',
                 'data_manifest.json'):
        if not (out_cat / name).exists():
            (out_cat / name).symlink_to(P2.CATALOG / name)
    ld = pd.read_parquet(P2.CATALOG / 'leaf_datasets.parquet')
    extra_ld = (ext_cat[ext_cat['top_dataset'] == 'scLTdb'].groupby('leaf_dataset')
                .agg(n_files=('file_id', 'nunique'), n_cells=('global_cell_id', 'size'), min_time=('timepoint', 'min'),
                     max_time=('timepoint', 'max')).reset_index())
    extra_ld.insert(0, 'top_dataset', 'scLTdb')
    pd.concat([ld, extra_ld[ld.columns]], ignore_index=True).to_parquet(out_cat / 'leaf_datasets.parquet', index=False)
    tr = build_transition_index(out_cat)
    write_transition_index(tr, out_tr)
    base_tr = pd.read_parquet(P2.S0_RUN / 'dynamics/transition_train_all_ordered/transition_index.parquet')
    cols = ['leaf_dataset', 'source_t', 'target_t', 'delta', 'delta_norm', 'split', 'n_source', 'n_target']
    mine = tr.transitions[~tr.transitions['leaf_dataset'].str.startswith('scLTdb:')][cols].sort_values(cols[:3])
    same = mine.reset_index(drop=True).equals(base_tr[cols].sort_values(cols[:3]).reset_index(drop=True))
    if not same:
        raise SystemExit('the S0 rows of the rebuilt transition index differ from the S0 transition index')
    deltas = tr.transitions['delta'].to_numpy(float)
    rec = {'utc': now(), 'latent_cache_dir': str(out_cache), 'catalog_dir': str(out_cat),
           'transition_index_dir': str(out_tr), 'added_leaves': added, 'not_added': STAGE2_NOT_ADDED,
           'time_rules': STAGE2_ADD, 'n_transitions': int(len(tr.transitions)),
           'n_transitions_added': int(tr.transitions['leaf_dataset'].str.startswith('scLTdb:').sum()),
           's0_transition_rows_equal': bool(same),
           'trainer_time_scales': {'max_delta': float(deltas.max()), 'median_delta': float(np.median(deltas)),
                                   's0_max_delta': float(base_tr['delta'].max()),
                                   's0_median_delta': float(base_tr['delta'].median())},
           'files_sha256': {'index.parquet': sha(out_cache / 'index.parquet'),
                            'cell_index.parquet': sha(out_cat / 'cell_index.parquet'),
                            'transition_index.parquet': sha(out_tr / 'transition_index.parquet')},
           'seconds': round(time.time() - started, 1), 'environment': C1.env()}
    write_json(STAGE2 / f'extended-{tag}.json', rec)
    log(f'Stage-2 corpus {tag}: {json.dumps(added)}; transitions {rec["n_transitions"]} '
        f'(+{rec["n_transitions_added"]}); time scales {rec["trainer_time_scales"]}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['stage2-extra'])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--codec-arm', default='s2x', help='stage2-extra: the snapshot_baselines_pipeline codec whose space is '
                    'extended (another arm than s2x needs S2X_STAGE2_ROOT)')
    args = ap.parse_args()
    if args.codec_arm != 's2x' and STAGE2_ROOT is None:
        raise SystemExit('--codec-arm other than s2x writes its extension under S2X_STAGE2_ROOT; set it')
    if args.stage == 'stage2-extra':
        stage2_extra(args.device, arm=args.codec_arm)


if __name__ == '__main__':
    main()
