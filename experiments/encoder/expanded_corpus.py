#!/usr/bin/env python3
"""The expanded encoder corpus: the base corpus pack plus the scLTdb cells that pass the rules in RULES.

The base count-split encoder (count_splitting_codec arm s2) was trained on the corpus pack of the S0 catalog (train
1,453,534 cells, val 207,651, 6 leaves; LARRY GSE140802 and GSE275562 held out).  The expanded corpus keeps that pack
and adds the scLTdb cells (Zenodo 12176634, mouse and human) that pass the rules; the decision for every file is fixed
by `plan` before any file is read for counts.  Arm s2x is trained on this pack, and the shared encoder's corpus
(train_shared_encoder.py) is this pack plus the evaluation studies' fit cells.

  plan         write $S2X_ROOT/plan.json (rules, coverage cut, a priori decision per file) from the scLTdb inventory
               (configs/scltdb_inventory.json); refuses once a file is packed
  pack-file    CPU: scLTdb files -> integer counts on the 16,485-gene vocabulary + a record per file (files/<key>/)
  merge        CPU: the base corpus pack + every accepted file -> $S2X_ROOT/codec/data/corpus, same format:
               train = S0 train + scLTdb train cells, val = S0 val (unchanged, so the E3 / monitor cells stay those of
               s2), valx = scLTdb held-out cells (never trained on)
  composition  datasets, species, cells of the merged corpus (composition.json / .md)

Outputs under $S2X_ROOT (default <work>/encoder/expanded_corpus).  The scLTdb files are read from
paths.data('external/scltdb') (see the inventory's note).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import time
import zlib

import numpy as np

from experiments.common import paths


S2X = Path(os.environ.get('S2X_ROOT', str(paths.work('encoder/expanded_corpus'))))
STAGE1 = paths.work('encoder/base_codec')
BASE_PACK = STAGE1 / 'data' / 'corpus'
BASE_TARGETS = STAGE1 / 'data' / 'targets'
INVENTORY = paths.repo('configs', 'scltdb_inventory.json')
SCLTDB = paths.data('external/scltdb')                         # local copy of Zenodo 12176634
U16 = np.iinfo(np.uint16).max
SPLITS_X = ('train', 'valx')
TOTAL_COLUMNS = ('nCount_RNA', 'nCount_SCT', 'n_counts', 'total_counts', 'nUMI', 'UMI')   # recorded; R4 uses nCount_RNA

EXCLUDED_STUDIES = {                     # downstream evaluation studies and their system copies, by dataset
    'Weinreb_2020': 'downstream evaluation study (Weinreb; GSE140802 family held out of the S0 corpus)',
    'Jindal_2023': 'downstream evaluation study (CellTag-multi; both files)',
    'Biddy_2018': 'system copy of a downstream study (CellTag reprogramming, as CellTag-multi)',
    'Oren_2021': 'downstream evaluation study (Watermelon)',
    'Fennell_2021': 'excluded with the downstream evaluation studies',
}
SPECIES_IN = ('mouse', 'human')
COVERAGE_CUT = 0.80
MEDIAN_TOTAL_MAX = 100_000
PASS_FRACTION = 0.99
RULES = {
    'R0_source': 'scLTdb Zenodo 12176634 files as listed in configs/scltdb_inventory.json (104 rows; the one row '
                 'whose metadata could not be read, Shlyakhtina_2023 HA1ER_F12_clone_TRAIL, is tried with the same rules, '
                 'species human by its study)',
    'R1_species': 'mouse and human only (zebrafish and the 2 non-RNA unknown-species files out)',
    'R2_exclusion': 'by dataset: ' + '; '.join(f'{k} ({v})' for k, v in EXCLUDED_STUDIES.items()) +
                    '; and any study matching the evaluation studies (Weinreb, Veres, ZESTA, CellTag-multi, '
                    'Watermelon, GSE140802, GSE275562): no other scLTdb study matches',
    'R3_single_cells': 'spatial spot files (label contains "spatial" or "visium": Ratz_2022 spatial V9-V16, He_2022 '
                       'visium S1-S3) out: a spot mixes several cells',
    'R4_linear_counts': {
        'a_integer': 'every stored value of X is a non-negative integer (full scan) and for >= 99% of cells the row '
                     'sum equals the file\'s own raw total obs nCount_RNA within 0.5 (SCTransform-corrected counts '
                     'sum to nCount_SCT and fail); cells off by more are dropped',
        'b_recovered': 'X not integer: y = g(X) * N / S with g = expm1 (LogNormalize) or identity (linear-scaled), '
                       'route "total": N = obs nCount_RNA and S = 10,000 (LogNormalize) or the median row sum of X '
                       '(linear-scaled); route "min1" (only if "total" fails): N / S inferred per cell from its smallest '
                       'nonzero value, taken as a count of 1, y = g(X) / g(min nonzero of the cell); forms tried in '
                       'the order LogNormalize, linear-scaled.  A cell is recovered exactly when every stored y is '
                       'within max(0.05, 2e-6 y) of an integer >= 1 (float32 storage error is below 1e-6 y); a file passes when >= 99% of its cells are; '
                       'cells that are not recovered exactly are dropped',
    },
    'R5_molecule_counts': f'files whose median per-cell total after R4 exceeds {MEDIAN_TOTAL_MAX:,} out (plate-based read '
                          'counts; the count split assumes molecule counts)',
    'R6_coverage': f'genes mapped by upper-case symbol on the vocabulary\'s human_symbol / canonical_gene / gene_name / '
                   f'symbol keys with duplicate-slot sum (S0\'s external mapping export_representations.'
                   f'_map_to_foundation_matrix, the one the Veres export uses; the human_symbol column is the 1:1 '
                   f'ortholog of the mouse-human ortholog table); coverage = measured vocabulary '
                   f'slots / 16,485; files with coverage < {COVERAGE_CUT:.2f} out (cut stated before any file is mapped)',
    'R7_cells': 'cells with no count on the vocabulary dropped',
    'R8_leaves_split': 'one new leaf per study (scLTdb:<study>; the S0 leaves are datasets), codes appended after the 6 '
                       'S0 codes; each kept file split train / valx 7 : 1 by a fixed permutation (seed crc32(label)); '
                       'S0 val unchanged; valx is never trained on',
    'R9_saturation': 'counts above 65,535 saturate (as the S0 pack) and are counted',
    'recipe': 'unchanged s2 recipe (count_splitting_codec RECIPE: 6,000 steps x 2,048 cells, AdamW 1e-3, OneCycle, leaf-balanced '
              'sampler alpha 0.5 on the train split); only the corpus changes (and with it the number of decoder '
              'residual codes)',
}


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def log(msg):
    print(f'[expanded-corpus {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def codec():
    from experiments.encoder import count_splitting_codec as c
    return c


def study_of(label):
    m = re.match(r'([A-Za-z\-]+_\d{4})', label.split('::')[-1])
    return m.group(1) if m else label


def key_of(label):
    return re.sub(r'[^A-Za-z0-9_.\-]+', '__', label.replace('.h5ad', ''))


def inventory_rows():
    rows = json.loads(INVENTORY.read_text())['rows']
    for r in rows:                                            # inventory paths are relative to the local scLTdb copy
        r['path'] = str(SCLTDB / r['path'])
    return rows


# ----------------------------------------------------------------------------------------------- plan


def plan():
    c = codec()
    out = S2X / 'plan.json'
    if any((S2X / 'files').glob('*/file.json')):
        raise SystemExit('files are packed; the plan is bound')
    rows = inventory_rows()
    species_of_study = {}
    for r in rows:
        if r.get('species'):
            species_of_study.setdefault(study_of(r['label']), r['species'])
    files, counts = {}, {}
    for r in rows:
        label = r['label']
        study = study_of(label)
        species = r.get('species') or species_of_study.get(study, 'unknown')
        reason = None
        if species not in SPECIES_IN:
            reason = f'R1 species {species}'
        elif study in EXCLUDED_STUDIES:
            reason = f'R2 {EXCLUDED_STUDIES[study]}'
        elif re.search(r'spatial|visium', label, re.I):
            reason = 'R3 spatial spots'
        files[key_of(label)] = {'label': label, 'path': r['path'], 'study': study, 'species': species,
                                'species_from': 'inventory' if r.get('species') else 'study',
                                'n_cells_inventory': r.get('n_cells'), 'file_sha256_inventory': r.get('file_sha256'),
                                'time_points': r.get('time_points'),
                                'inventory_form': (r.get('linear_expression') or {}).get('chosen'),
                                'a_priori': 'candidate' if reason is None else 'out', 'a_priori_reason': reason}
        k = (species, 'candidate' if reason is None else (reason.split()[0]))
        counts.setdefault(k, [0, 0])
        counts[k][0] += 1
        counts[k][1] += int(r.get('n_cells') or 0)
    stage2 = [{'key': k, 'label': f['label'], 'species': f['species'], 'time_points': f['time_points'],
               'a_priori': f['a_priori'], 'a_priori_reason': f['a_priori_reason']}
              for k, f in files.items()
              if isinstance(f['time_points'], list) and len(f['time_points']) >= 2]
    rec = {'utc': now(), 'bound_before': 'any scLTdb file is read for counts or mapped (only metadata probed: obs '
                                         'column names, var names, layers); the inventory\'s per-file evidence '
                                         '(integer flag, row-sum min / median / max, form, time points) was read before',
           'rules': RULES, 'coverage_cut': COVERAGE_CUT, 'median_total_max': MEDIAN_TOTAL_MAX,
           'pass_fraction': PASS_FRACTION, 'base_pack': str(BASE_PACK / 'pack.json'),
           'base_pack_sha256': c.sha(BASE_PACK / 'pack.json'), 'inventory': str(INVENTORY),
           'inventory_sha256': c.sha(INVENTORY), 'files': files,
           'a_priori_counts': {f'{s}|{k}': {'files': v[0], 'cells': v[1]} for (s, k), v in sorted(counts.items())},
           'stage2_time_course_candidates': stage2,
           'stage2_rule': 'a scLTdb file with >= 2 time points joins the Stage-2 corpus only if it passes R1-R7 here'}
    c.write_json(out, rec)
    log(f'plan written {out}: ' + json.dumps(rec['a_priori_counts']))


# ----------------------------------------------------------------------------------------------- pack one file


def read_h5ad(path):
    """X as CSR float64, gene names, obs nCount_RNA (None if absent) and nCount_SCT, the X encoding."""
    import h5py
    import scipy.sparse as sp
    from cellworldmodel.foundation.h5ad_meta import read_var_names
    with h5py.File(path, 'r') as h:
        X = h['X']
        if isinstance(X, h5py.Dataset):
            M = sp.csr_matrix(np.asarray(X[:], dtype=np.float64))
            enc = 'dense'
        else:
            enc = X.attrs.get('encoding-type', 'csr_matrix')
            enc = enc.decode() if isinstance(enc, bytes) else str(enc)
            shape = tuple(int(s) for s in X.attrs['shape'])
            parts = (np.asarray(X['data'][:], dtype=np.float64), np.asarray(X['indices'][:], dtype=np.int64),
                     np.asarray(X['indptr'][:], dtype=np.int64))
            M = (sp.csc_matrix(parts, shape=shape) if enc.startswith('csc') else sp.csr_matrix(parts, shape=shape))
            M = sp.csr_matrix(M)
        M.sum_duplicates()
        M.sort_indices()
        M.eliminate_zeros()
        genes = [str(g) for g in read_var_names(h, preferred_keys=('_index',))]
        obs = h['obs']
        cols = {}
        for k in TOTAL_COLUMNS:
            if k in obs and isinstance(obs[k], h5py.Dataset):
                cols[k] = np.asarray(obs[k][:], dtype=np.float64)
    if len(genes) != M.shape[1]:
        raise SystemExit(f'{path}: {len(genes)} gene names for {M.shape[1]} columns')
    return M, genes, cols, enc


def row_ids(M):
    return np.repeat(np.arange(M.shape[0]), np.diff(M.indptr))


def cell_all(ok, rows, n):
    """Per cell: every stored entry ok (cells without stored entries count as not ok)."""
    bad = np.bincount(rows[~ok], minlength=n)
    nnz = np.bincount(rows, minlength=n)
    return (bad == 0) & (nnz > 0)


def try_recover(M, N):
    """R4b attempts in the fixed order; returns (y values aligned with M.data or None, per-cell ok, attempts)."""
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):   # expm1 of linear values overflows: that form fails
        return _try_recover(M, N)


def _try_recover(M, N):
    rows = row_ids(M)
    n = M.shape[0]
    attempts = []
    nnz = np.diff(M.indptr)
    for form in ('lognormalize', 'linear'):
        g = np.expm1(M.data) if form == 'lognormalize' else M.data.copy()
        row_sum = np.bincount(rows, weights=M.data, minlength=n)
        for route in ('total', 'min1'):
            if route == 'total':
                if N is None:
                    attempts.append({'form': form, 'route': route, 'skipped': 'no nCount_RNA'})
                    continue
                S = 1e4 if form == 'lognormalize' else float(np.median(row_sum[nnz > 0]))
                y = g * (N[rows] / S)
                extra = {'S': S}
            else:
                m = np.full(n, np.nan)
                if M.nnz:
                    m[nnz > 0] = np.minimum.reduceat(g, M.indptr[:-1][nnz > 0])
                m[~(m > 0)] = np.nan
                y = g / m[rows]
                extra = {}
            r = np.rint(y)
            ok = np.isfinite(y) & (np.abs(y - r) <= np.maximum(0.05, 2e-6 * np.abs(y))) & (r >= 1)
            cok = cell_all(ok, rows, n)
            frac = float(cok.mean())
            attempts.append({'form': form, 'route': route, 'cells_exact_fraction': frac,
                             'entries_exact_fraction': float(ok.mean()), **extra})
            if frac >= PASS_FRACTION:
                return np.rint(np.where(np.isfinite(y), y, 0.0)), cok, attempts
    return None, None, attempts


def pack_one(key, force=False):
    import scipy.sparse as sp
    c = codec()
    P = json.loads((S2X / 'plan.json').read_text())
    f = P['files'][key]
    out = S2X / 'files' / key
    if (out / 'file.json').exists() and not force:
        log(f'{key} packed')
        return
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    rec = {'utc': now(), 'key': key, **{k: f[k] for k in ('label', 'path', 'study', 'species')},
           'plan_sha256': c.sha(S2X / 'plan.json'), 'environment': c.env()}
    if f['a_priori'] != 'candidate':
        rec.update(decision='out', rule=f['a_priori_reason'])
        c.write_json(out / 'file.json', rec)
        return
    rec['file_sha256'] = c.sha(f['path'])
    rec['file_sha256_matches_inventory'] = (f['file_sha256_inventory'] is None or
                                            rec['file_sha256'] == f['file_sha256_inventory'])
    try:
        M, genes, cols, enc = read_h5ad(f['path'])
    except Exception as e:                                   # noqa: BLE001
        rec.update(decision='out', rule=f'unreadable: {type(e).__name__}: {e}'[:300])
        c.write_json(out / 'file.json', rec)
        return
    n = M.shape[0]
    N = cols.get('nCount_RNA')
    rec.update(encoding=enc, n_cells=n, n_genes_file=len(genes), nnz=int(M.nnz), has_nCount_RNA=N is not None,
               has_nCount_SCT='nCount_SCT' in cols, x_min=float(M.data.min()) if M.nnz else None,
               x_max=float(M.data.max()) if M.nnz else None)
    rows = row_ids(M)
    integer = bool(M.nnz and (M.data >= 0).all() and (np.abs(M.data - np.rint(M.data)) <= 1e-6).all())
    rec['x_integer'] = integer
    if integer:                                               # R4a
        tot = np.bincount(rows, weights=M.data, minlength=n)
        if N is None:
            rec.update(decision='out', rule='R4a no nCount_RNA to verify the integer X against')
            c.write_json(out / 'file.json', rec)
            return
        match = np.abs(tot - N) <= 0.5
        rec['r4a'] = {'cells_total_matches_nCount_RNA': float(match.mean()),
                      'ratio_sum_over_nCount_RNA_q': np.quantile(tot / np.maximum(N, 1e-9), [0.01, 0.5, 0.99]).tolist()}
        if 'nCount_SCT' in cols:
            rec['r4a']['cells_total_matches_nCount_SCT'] = float((np.abs(tot - cols['nCount_SCT']) <= 0.5).mean())
        if match.mean() < PASS_FRACTION:
            rec.update(decision='out', rule='R4a integer X whose row sums do not equal nCount_RNA')
            c.write_json(out / 'file.json', rec)
            return
        keep = match & (np.diff(M.indptr) > 0)
        K = sp.csr_matrix((np.rint(M.data), M.indices, M.indptr), shape=M.shape)
        rec['form'] = {'form': 'counts', 'route': 'integer X verified against nCount_RNA'}
        rec['dropped_r4'] = int((~match).sum())
    else:                                                     # R4b
        y, cok, attempts = try_recover(M, N)
        rec['r4b_attempts'] = attempts
        if y is None:
            rec.update(decision='out', rule='R4b no form / route recovers integer counts exactly in >= 99% of cells')
            c.write_json(out / 'file.json', rec)
            return
        K = sp.csr_matrix((y, M.indices, M.indptr), shape=M.shape)
        keep = cok
        rec['form'] = attempts[-1]
        rec['dropped_r4'] = int((~cok).sum())
        tk = np.asarray(K.sum(1)).ravel()
        rec['recovered_total_vs_obs'] = {                    # recorded only (decisions use R4b integrality)
            col: {'equal_fraction': float((np.abs(tk - v) <= 0.5)[keep].mean()) if keep.any() else None,
                  'ratio_q': np.quantile((tk / np.maximum(v, 1e-9))[keep], [0.01, 0.5, 0.99]).tolist()
                  if keep.any() else None} for col, v in cols.items()}
    del M
    tot_all = np.asarray(K.sum(1)).ravel()
    med = float(np.median(tot_all[keep])) if keep.any() else 0.0
    rec['median_total_kept'] = med
    if med > MEDIAN_TOTAL_MAX:
        rec.update(decision='out', rule=f'R5 median per-cell total {med:,.0f} > {MEDIAN_TOTAL_MAX:,}')
        c.write_json(out / 'file.json', rec)
        return
    Kv, mask, audit = c.map_to_vocab(K, genes)
    if Kv.nnz and np.abs(Kv.data - np.rint(Kv.data)).max() > 1e-3:
        raise SystemExit(f'{key}: mapped counts are not integers')
    Kv.data = np.rint(Kv.data)
    coverage = float(mask.sum() / len(mask))
    rec.update(coverage=coverage, measured_slots=int(mask.sum()), mapping_audit=audit,
               slots_with_any_count=int((np.bincount(Kv.indices, minlength=Kv.shape[1]) > 0).sum()))
    if coverage < COVERAGE_CUT:
        rec.update(decision='out', rule=f'R6 coverage {coverage:.3f} < {COVERAGE_CUT}')
        c.write_json(out / 'file.json', rec)
        return
    tot_v = np.asarray(Kv.sum(1)).ravel()
    zero = tot_v <= 0
    rec['dropped_r7_zero_vocab'] = int((zero & keep).sum())
    keep = keep & ~zero
    kept = np.flatnonzero(keep)
    perm = np.random.default_rng(zlib.crc32(f['label'].encode())).permutation(len(kept))
    n_valx = len(kept) // 8
    split_of = np.zeros(len(kept), dtype=np.int8)
    split_of[perm[:n_valx]] = 1
    rec['splits'] = {}
    sat_total = 0
    for si, s in enumerate(SPLITS_X):
        rws = kept[split_of == si]
        sub = Kv[rws]
        sub.sort_indices()
        sat = int((sub.data > U16).sum())
        sat_total += sat
        sub.indices.astype('<i2').tofile(out / f'{s}_indices.int16')
        np.minimum(sub.data, U16).astype('<u2').tofile(out / f'{s}_data.uint16')
        np.save(out / f'{s}_indptr.npy', sub.indptr.astype(np.int64))
        np.savez(out / f'{s}_meta.npz', local_cell_index=rws.astype(np.int64), total_all=tot_all[rws].astype(np.int64),
                 total_vocab=tot_v[rws].astype(np.int64))
        rec['splits'][s] = {'n_cells': int(len(rws)), 'nnz': int(sub.nnz), 'saturated_values': sat,
                            'total_vocab_median': float(np.median(tot_v[rws])) if len(rws) else None,
                            'files_sha256': {p.name: c.sha(p) for p in sorted(out.glob(f'{s}_*'))}}
    rec.update(decision='accepted', rule=None, n_kept=int(len(kept)), saturated_values=sat_total,
               vocab_share_median=float(np.median(tot_v[kept] / np.maximum(tot_all[kept], 1))),
               seconds=round(time.time() - started, 1))
    c.write_json(out / 'file.json', rec)
    log(f'{key}: accepted {len(kept)} / {n} cells, coverage {coverage:.3f}, form {rec["form"]}')


# ----------------------------------------------------------------------------------------------- merge


def merge():
    c = codec()
    P = json.loads((S2X / 'plan.json').read_text())
    recs = {}
    for key in P['files']:
        p = S2X / 'files' / key / 'file.json'
        if not p.exists():
            raise SystemExit(f'{key} not packed')
        recs[key] = json.loads(p.read_text())
    acc = [k for k in P['files'] if recs[k]['decision'] == 'accepted']
    base = json.loads((BASE_PACK / 'pack.json').read_text())
    root = S2X / 'codec' / 'data'
    out = root / 'corpus'
    if (out / 'pack.json').exists():
        raise SystemExit(f'{out} is merged')
    out.mkdir(parents=True, exist_ok=True)
    tg = root / 'targets'
    if not tg.exists():
        tg.symlink_to(BASE_TARGETS)                          # W / C / M packs, corpus val E3 cells
    leaf_code = dict(base['leaf_code'])
    for st in sorted({recs[k]['study'] for k in acc}):
        leaf_code[f'scLTdb:{st}'] = len(leaf_code)
    species_code = {'mouse': 0, 'human': 1}
    file_no = {k: i for i, k in enumerate(acc)}
    rec = {'utc': now(), 'corpus_tag': 's2x', 'n_genes': base['n_genes'], 'leaf_code': leaf_code,
           'base_pack': str(BASE_PACK / 'pack.json'), 'base_pack_sha256': c.sha(BASE_PACK / 'pack.json'),
           'plan_sha256': c.sha(S2X / 'plan.json'), 'added_files': {}, 'splits': {},
           'meta_note': 'global_cell_id of scLTdb cells = 10**10 + file number * 10**7 + row in the h5ad; file_id = '
                        '1000 + file number; species 0 mouse / 1 human'}
    for k in acc:
        r = recs[k]
        rec['added_files'][k] = {'file_no': file_no[k], 'label': r['label'], 'study': r['study'], 'species': r['species'],
                                 'leaf': f'scLTdb:{r["study"]}', 'n_train': r['splits']['train']['n_cells'],
                                 'n_valx': r['splits']['valx']['n_cells'], 'coverage': r['coverage'], 'form': r['form']}
    # train: the S0 pack, then the files in plan order; val: the S0 val split copied unchanged; valx: scLTdb held out
    for s in ('indices.int16', 'data.uint16', 'indptr.npy', 'meta.npz'):
        shutil.copyfile(BASE_PACK / f'val_{s}', out / f'val_{s}')
    rec['splits']['val'] = {**{q: v for q, v in base['splits']['val'].items()},
                            'files_sha256': {p.name: c.sha(p) for p in sorted(out.glob('val_*'))}}
    for s, parts in (('train', ['base'] + acc), ('valx', acc)):
        with open(out / f'{s}_indices.int16', 'wb') as fi, open(out / f'{s}_data.uint16', 'wb') as fd:
            ips, off = [np.zeros(1, np.int64)], 0
            meta = {k: [] for k in ('global_cell_id', 'file_id', 'leaf', 'total_all', 'total_vocab', 'species')}
            for part in parts:
                if part == 'base':
                    d, sp_ = BASE_PACK, s
                    ip = np.load(d / f'{sp_}_indptr.npy')
                    with np.load(d / f'{sp_}_meta.npz') as z:
                        m = {q: z[q] for q in z.files}
                    m['species'] = np.zeros(len(ip) - 1, dtype=np.int8)
                else:
                    d, sp_ = S2X / 'files' / part, ('train' if s == 'train' else 'valx')
                    ip = np.load(d / f'{sp_}_indptr.npy')
                    with np.load(d / f'{sp_}_meta.npz') as z:
                        loc = z['local_cell_index']
                        m = {'global_cell_id': 10 ** 10 + file_no[part] * 10 ** 7 + loc,
                             'file_id': np.full(len(loc), 1000 + file_no[part], dtype=np.int32),
                             'leaf': np.full(len(loc), leaf_code[f'scLTdb:{recs[part]["study"]}'], dtype=np.int16),
                             'total_all': z['total_all'], 'total_vocab': z['total_vocab'],
                             'species': np.full(len(loc), species_code[recs[part]['species']], dtype=np.int8)}
                with open(d / f'{sp_}_indices.int16', 'rb') as g:
                    shutil.copyfileobj(g, fi, 1 << 26)
                with open(d / f'{sp_}_data.uint16', 'rb') as g:
                    shutil.copyfileobj(g, fd, 1 << 26)
                ips.append(ip[1:] + off)
                off += int(ip[-1])
                for q in meta:
                    meta[q].append(np.asarray(m[q]))
                log(f'{s}: {part} {len(ip) - 1} cells')
        ip = np.concatenate(ips)
        np.save(out / f'{s}_indptr.npy', ip)
        arrays = {q: np.concatenate(v) for q, v in meta.items()}
        arrays['file_id'] = arrays['file_id'].astype(np.int32)
        arrays['leaf'] = arrays['leaf'].astype(np.int16)
        np.savez(out / f'{s}_meta.npz', **arrays)
        nnz = int(ip[-1])
        if (out / f'{s}_indices.int16').stat().st_size != 2 * nnz or (out / f'{s}_data.uint16').stat().st_size != 2 * nnz:
            raise SystemExit(f'{s}: file sizes do not match nnz {nnz}')
        inv_leaf = {v: k for k, v in leaf_code.items()}
        rec['splits'][s] = {'n_cells': int(len(ip) - 1), 'nnz': nnz,
                            'cells_per_leaf': {inv_leaf[int(q)]: int((arrays['leaf'] == q).sum())
                                               for q in np.unique(arrays['leaf'])},
                            'cells_per_species': {sp: int((arrays['species'] == q).sum()) for sp, q in species_code.items()},
                            'total_vocab_median': float(np.median(arrays['total_vocab'])),
                            'files_sha256': {p.name: c.sha(p) for p in sorted(out.glob(f'{s}_*'))}}
    if rec['splits']['val']['files_sha256'] != {k: v for k, v in base['splits']['val']['files_sha256'].items()}:
        raise SystemExit('val split differs from the S0 pack')
    c.write_json(out / 'pack.json', rec)
    log('merged: ' + json.dumps({s: rec['splits'][s]['n_cells'] for s in rec['splits']}))
    composition()


def composition():
    """Datasets, species and cells of the merged corpus (and the sampler's share and draws per cell, s2 vs s2x)."""
    c = codec()
    P = json.loads((S2X / 'plan.json').read_text())
    pk = json.loads((S2X / 'codec/data/corpus/pack.json').read_text())
    base = json.loads((BASE_PACK / 'pack.json').read_text())
    draws = 6000 * 2048
    tr = pk['splits']['train']['cells_per_leaf']
    w = {l: n ** 0.5 for l, n in tr.items()}
    w0 = {l: n ** 0.5 for l, n in base['splits']['train']['cells_per_leaf'].items()}
    leaves = []
    for l, n in tr.items():
        row = {'leaf': l, 'train_cells': n, 'share_s2x': w[l] / sum(w.values()),
               'draws_per_cell_s2x': draws * w[l] / sum(w.values()) / n}
        if l in w0:
            row.update(share_s2=w0[l] / sum(w0.values()), draws_per_cell_s2=draws * w0[l] / sum(w0.values()) / n)
        leaves.append(row)
    recs = {k: json.loads((S2X / 'files' / k / 'file.json').read_text()) for k in P['files']}
    files = [{'key': k, 'label': r['label'], 'study': r['study'], 'species': r['species'], 'decision': r['decision'],
              'rule': r.get('rule'), 'n_cells_file': r.get('n_cells', P['files'][k]['n_cells_inventory']),
              'n_kept': r.get('n_kept', 0), 'coverage': r.get('coverage'), 'form': (r.get('form') or {}).get('form'),
              'route': (r.get('form') or {}).get('route')} for k, r in recs.items()]
    out = {'utc': now(), 'pack_sha256': c.sha(S2X / 'codec/data/corpus/pack.json'), 'leaves': leaves, 'files': files,
           'splits': {s: {q: v for q, v in d.items() if q != 'files_sha256'} for s, d in pk['splits'].items()}}
    c.write_json(S2X / 'composition.json', out)
    lines = ['| leaf | train cells | sampler share s2 | s2x | draws per cell s2 | s2x |', '|---|---:|---:|---:|---:|---:|']
    for r in leaves:
        lines.append(f"| {r['leaf']} | {r['train_cells']:,} | {r.get('share_s2', 0):.3f} | {r['share_s2x']:.3f} | "
                     f"{r.get('draws_per_cell_s2', float('nan')):.1f} | {r['draws_per_cell_s2x']:.1f} |")
    (S2X / 'composition.md').write_text('\n'.join(lines) + '\n')
    log('composition written')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['plan', 'pack-file', 'merge', 'composition'])
    ap.add_argument('--keys', nargs='*', default=[])
    ap.add_argument('--all-candidates', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if args.stage == 'plan':
        plan()
    elif args.stage == 'pack-file':
        keys = list(args.keys)
        if args.all_candidates:
            keys = list(json.loads((S2X / 'plan.json').read_text())['files'])
        for k in keys:
            pack_one(k, force=args.force)
    elif args.stage == 'merge':
        merge()
    elif args.stage == 'composition':
        composition()


if __name__ == '__main__':
    main()
