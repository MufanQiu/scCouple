#!/usr/bin/env python3
"""The shared encoder: one count-split encoder whose corpus includes the evaluation studies' unlabeled non-test cells.

The encoder corpus is the expanded corpus pack (arm s2x's) plus two leaves, the fit cells of LARRY and CellTag-multi:
non-test cells, no test cell, no label of any kind.  With SHAREDENC_AMENDMENT=1 (the setting of every result in the
paper), the LARRY leaf also leaves out every fit cell that has a technical-duplicate partner (a cell with the same
cell barcode in the same library group) among the test-split, test-clone or excluded-clone cells.  The encoder is
trained with arm s2x's recipe (count_splitting_codec.train, arm s2xe: 6,000 updates x 2,048 cells, AdamW lr 1e-3,
OneCycle, thinning fraction p in [0.3, 0.95]) and encoded with alternative_objectives.encode.

Stages (outputs under $SHAREDENC_WS, default <work>/encoder/shared; inputs of other steps are read only):
  corpus  CPU: the expanded corpus pack + the W and C fit rows -> $WS/codec/data/corpus (corpus_tag s2xe, 23 leaves)
          with the corpus checks (prefix = the expanded pack byte for byte, new rows = the target-pack rows, fit
          digests = the earlier per-study adaptations', no test-split or test-clone cell); a second root $WS/gate links
          the expanded pack unchanged
  gpu     GPU: train (task 'gate': arm s2x on the expanded pack, a retraining check; s2xe#<seed>), then encode every
          checkpoint
  status  which checkpoints and encodings exist
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json

WS = Path(os.environ.get('SHAREDENC_WS', str(paths.work('encoder/shared'))))
os.environ['FMENC_WS'] = str(WS)                           # workspace of the fate-scoring helpers (p1/bd under WS)

# read-only inputs
STAGE1 = paths.work('encoder/base_codec')
TARGETS = STAGE1 / 'data' / 'targets'                      # W, C, M packs (fit rows), corpus-validation E3 cells
X = paths.work('encoder/expanded_corpus')                  # the expanded corpus pack (arm s2x) and its adaptations
S2X_PACK = X / 'codec' / 'data' / 'corpus'
S2X_PACK_SHA = '1f8b167fc0ceaeb3856a4e43802810834323affb95c05a84f69931a66344ad69'
S2XA_W_REC = [X / 'encv2' / 'ckpt' / f's2xa-adapt-W-seed{s}.json' for s in (0, 1, 2)]
WF_C = paths.work('self_coupling_core', 's2xaC', 'encv2')
S2XA_C_REC = WF_C / 'ckpt' / 's2xa-adapt-C-seed0.json'
DUP = paths.work('states/technical_duplicates/out')    # pair files of experiments/states/technical_duplicates.py
AMENDMENT = int(os.environ.get('SHAREDENC_AMENDMENT', '0'))   # 1: LARRY leaf without technical duplicates of test cells

# this encoder
ARM, SEEDS = 's2xe', (0, 1, 2)
NEW_LEAVES = (('W', 'eval:Weinreb_2020'), ('C', 'eval:CellTag-multi'))
CODEC_NEW = WS / 'codec'                                   # data/corpus = the new pack; data/targets -> the base codec's
CODEC_GATE = WS / 'gate'                                   # data/corpus -> the expanded pack (unchanged); ckpt = s2x retrained
ENC = WS / 'encv2'                                         # alternative_objectives ROOT (out/latent/<checkpoint stem>)
NAMES = {'s2xe#0': 's2xe', 's2xe#1': 's2xe-seed1', 's2xe#2': 's2xe-seed2', 'gate': 's2x-off'}


def log(msg):
    print(f'[shared-encoder {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_prefix_and_full(path, prefix):
    """(sha256 of the first `prefix` bytes, sha256 of the whole file) in one read."""
    h = hashlib.sha256()
    head = None
    done = 0
    with open(path, 'rb') as f:
        while True:
            want = (1 << 24) if head is not None else min(1 << 24, prefix - done)
            if head is None and want == 0:
                head = h.copy().hexdigest()
                continue
            chunk = f.read(want)
            if not chunk:
                break
            h.update(chunk)
            done += len(chunk)
    if head is None:                                      # the file is not longer than the prefix
        head = h.copy().hexdigest() if done == prefix else None
    return head, h.hexdigest()


def codec():
    """count_splitting_codec with CODEC_ROOT = the base codec (as alternative_objectives imports it); DATA / CKPT / OUT
    are set per task below."""
    os.environ['CODEC_ROOT'] = str(STAGE1)
    from experiments.encoder import count_splitting_codec
    return count_splitting_codec


def encv2():
    os.environ['ENCV2_ROOT'] = str(ENC)
    from experiments.encoder import alternative_objectives
    return alternative_objectives


def helpers():
    """(foundation_encoder_screen, foundation_encoder_screen_celltag_multi); imported late (the fate-scoring helpers
    pin the root of the OT fate baseline at import)."""
    from experiments.encoder import foundation_encoder_screen as F
    from experiments.encoder import foundation_encoder_screen_celltag_multi as FC
    if F.WS != WS:
        raise SystemExit(f'helper workspace {F.WS} is not this encoder\'s {WS}')
    F.PT.ensure_bd_root()
    return F, FC


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c1 = codec()
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(c1.clean(value), indent=1, ensure_ascii=False) + '\n')
    tmp.replace(path)


def ckpt_of(task):
    c1 = codec()
    if task == 'gate':
        return CODEC_GATE / 'ckpt' / 's2x.pt'
    seed = int(task.split('#')[1])
    return CODEC_NEW / 'ckpt' / c1.arm_ckpt_path(ARM, None, None, seed).name


def lat_dir(task):
    return ENC / 'out' / 'latent' / ckpt_of(task).stem


# ------------------------------------------------------------------------------------------------ corpus


def fit_rows_checked(c1, tpack):
    """W and C fit rows of the base codec target packs, checked against the pack records and the earlier per-study
    adaptations (their checkpoint records)."""
    out = {}
    for name, _leaf in NEW_LEAVES:
        if sha(TARGETS / f'{name}.npz') != tpack['targets'][name]['npz_sha256']:
            raise SystemExit(f'{name}.npz differs from targets/pack.json')
        T = c1.load_target(name)
        fit = np.asarray(T['fit'], dtype=np.int64)
        d = c1.digest(fit)
        recs = S2XA_W_REC if name == 'W' else [S2XA_C_REC]
        adapt = [read_json(p)['data'] for p in recs]
        checks = {'n_fit': int(len(fit)), 'fit_digest': d, 'pack_record_fit_digest': tpack['targets'][name]['fit_digest'],
                  's2xa_fit_digests': [a['fit_digest'] for a in adapt], 's2xa_n_fit': [a['n_fit_cells'] for a in adapt],
                  'unique_sorted': bool(np.all(np.diff(fit) > 0))}
        if not (d == checks['pack_record_fit_digest'] and all(x == d for x in checks['s2xa_fit_digests'])
                and checks['unique_sorted']):
            raise SystemExit(f'{name}: fit rows are not the adaptation cells: {checks}')
        K = T['counts'][fit].tocsr()
        K.sort_indices()
        if K.nnz and (np.abs(K.data - np.rint(K.data)).max() > 0 or K.data.min() < 1 or K.data.max() > 65535):
            raise SystemExit(f'{name}: fit counts are not integers in [1, 65535]')
        if K.shape[1] != 16485 or (np.asarray(K.sum(1)).ravel() <= 0).any():
            raise SystemExit(f'{name}: unexpected fit matrix {K.shape} or a cell without vocabulary counts')
        out[name] = {'fit': fit, 'K': K, 'checks': checks}
    return out


def test_cell_checks(fits):
    """No fit cell is a test-split cell or a cell of a test clone (LARRY: the clone-fate exclusion clones, i.e. every
    clone with a test-split day-2 cell, a superset of the day-4 and day-6 test clones; CellTag-multi: clone split 'test',
    and the day-21 test sources)."""
    F, FC = helpers()
    PT = F.PT
    M = PT.M()
    cf = M['cf']
    out = {}
    # Weinreb
    meta = cf.metadata()
    split = meta['split'].astype(str).to_numpy()
    fit = fits['W']['fit']
    with np.load(PT.P2().CF_EVALSET) as ev:
        clone_of, excl, src = ev['clone_of'], ev['exclusion_clones'], ev['source_rows']
    test_rows, val_rows = PT.P2().fate_sources()
    in_test_clone = (clone_of[fit] >= 0) & np.isin(clone_of[fit], excl)
    Dm = PT.D()
    test_clones = {}
    for T in F.ENDS:
        c = Dm.weinreb_context('first', T)
        test_clones[f'day{int(T)}'] = int(c['n'])
    out['W'] = {'fit_cells': int(len(fit)), 'split_of_fit': {s: int((split[fit] == s).sum()) for s in np.unique(split)},
                'fit_cells_in_test_split': int((split[fit] == 'test').sum()),
                'fit_cells_of_exclusion_clones': int(in_test_clone.sum()), 'exclusion_clones': int(len(excl)),
                'fit_cells_among_test_sources': int(np.isin(fit, test_rows).sum()),
                'fit_cells_among_calibration_sources': int(np.isin(fit, val_rows).sum()),
                'test_clones_scored': test_clones,
                'note': 'calibration (validation) sources are train-split cells and may be fit cells, as in the per-study adaptations'}
    # CellTag-multi
    S, _ = FC.system_c()
    task = S.task
    fitc = fits['C']['fit']
    meta_c = task.meta
    csplit = meta_c['clone_split'].astype(str).to_numpy() if 'clone_split' in meta_c else None
    sel = task.selection(task.spec['primary'], 2)
    test_src_rows = np.asarray(task.eval_rows)[sel['src']]        # selection() returns positions in eval_rows
    out['C'] = {'fit_cells': int(len(fitc)),
                'split_of_fit': {s: int((task.split[fitc] == s).sum()) for s in np.unique(task.split)},
                'fit_cells_in_test_split': int((task.split[fitc] == 'test').sum()),
                'fit_cells_of_test_clones': None if csplit is None else int((csplit[fitc] == 'test').sum()),
                'fit_cells_among_test_sources': int(np.isin(fitc, test_src_rows).sum()),
                'test_sources': int(len(test_src_rows)),
                'test_sources_in_test_split': int((task.split[test_src_rows] == 'test').sum()),
                'fit_cells_among_ot_sources': int(np.isin(fitc, task.ot_sources()).sum()),
                'test_clones_scored': int(sel['n_units'])}
    bad = (out['W']['fit_cells_in_test_split'] or out['W']['fit_cells_of_exclusion_clones']
           or out['W']['fit_cells_among_test_sources'] or out['C']['fit_cells_in_test_split']
           or (out['C']['fit_cells_of_test_clones'] or 0) or out['C']['fit_cells_among_test_sources']
           or out['C']['fit_cells_among_ot_sources'] or out['C']['test_sources_in_test_split'] != out['C']['test_sources'])
    out['pass'] = not bad and csplit is not None
    return out


def dedup_w(fit):
    """Technical duplicates (SHAREDENC_AMENDMENT=1): the LARRY fit cells with a technical-duplicate partner among the
    test-split, test-clone or excluded-clone cells, by the pair files of experiments/states/technical_duplicates.py
    (out/pairs.npz: every pair of cells sharing a cell barcode, with the category of their library relation; W = same
    library group = same experiment, day and well).  Removal set: the fit member of every within-group pair whose other
    member is such a cell (the widest definition, which is also the count of 'test cells with a train copy'; the per-pair
    dispersion rule has sensitivity 0.61 on exact splits, so it would leave most copies in).  Also counted, not used: the
    narrower definitions A1 (same-clone pairs, DC) and A4 (pairs the per-pair rule calls duplicate-like, phi below the 5%
    quantile of the depth-matched sister controls).  Returns (kept fit rows, report)."""
    F, _ = helpers()
    PT = F.PT
    cf = PT.M()['cf']
    split = cf.metadata()['split'].astype(str).to_numpy()
    with np.load(PT.P2().CF_EVALSET) as ev:
        clone_of, excl, src = ev['clone_of'], ev['exclusion_clones'], ev['source_rows']
        desc = {T: ev[f'desc_t{T}'] for T in (6, 4)}
    tclones = {}
    for T in (6, 4):
        cl = np.unique(clone_of[src])
        tclones[T] = cl[desc[T][cl].sum(1) >= 2]
    Dm = PT.D()
    n_scored = {T: int(Dm.weinreb_context('first', float(T))['n']) for T in (6, 4)}
    if any(len(tclones[T]) != n_scored[T] for T in (6, 4)):
        raise SystemExit(f'test clones {[len(tclones[T]) for T in (6, 4)]} differ from the scorer {n_scored}')
    n = len(split)
    barcoded = clone_of >= 0
    is_test = split == 'test'
    is_tclone = barcoded & np.isin(clone_of, np.union1d(tclones[6], tclones[4]))
    is_excl = barcoded & np.isin(clone_of, excl)
    target = is_test | is_tclone | is_excl
    pj = read_json(DUP / 'pairs.json')
    if not pj.get('pass'):
        raise SystemExit('the technical-duplicate pairs.json did not pass its checks')
    with np.load(DUP / 'pairs.npz') as z:
        pi, pjx, cat, status = z['i'], z['j'], z['cat'], z['status']
    w = cat == list(pj['categories']).index('W')
    a, b = pi[w].astype(np.int64), pjx[w].astype(np.int64)
    st = status[w]
    # narrower definitions on the same pairs: A1 = DC pairs (expr-pairs DC|i, DC|j); A4 = phi below the per-pair cut
    ex = read_json(DUP / 'expr.json')
    cut = float(ex['per_pair_rule']['cut_phi'])
    phi_col = 8                                            # technical_duplicates.STAT_COLS.index('phi')
    key = lambda x, y: np.minimum(x, y) * n + np.maximum(x, y)      # noqa: E731
    with np.load(DUP / 'expr-pairs.npz') as z:
        dc = set(key(z['DC|i'], z['DC|j']).tolist())
        flagged = set()
        for cls in ('DC', 'W-DCl', 'W-OB', 'W-NB'):
            ki = key(z[f'{cls}|i'], z[f'{cls}|j'])
            flagged |= set(ki[z[f'{cls}|stats'][:, phi_col] < cut].tolist())
    kab = key(a, b)
    in_fit = np.zeros(n, bool)
    in_fit[fit] = True
    removed = {'A5': set(), 'A1': set(), 'A4': set()}
    reason = {'test_split': set(), 'test_clone': set(), 'excluded_clone': set()}
    pairs_used = 0
    for x, y, k in zip(np.r_[a, b], np.r_[b, a], np.r_[kab, kab]):
        if in_fit[x] and target[y]:
            pairs_used += 1
            removed['A5'].add(int(x))
            if k in dc:
                removed['A1'].add(int(x))
            if k in flagged:
                removed['A4'].add(int(x))
            if is_test[y]:
                reason['test_split'].add(int(x))
            if is_tclone[y]:
                reason['test_clone'].add(int(x))
            if is_excl[y]:
                reason['excluded_clone'].add(int(x))
    rem = np.array(sorted(removed['A5']), dtype=np.int64)
    keep = np.setdiff1d(fit, rem)
    t = cf.metadata()['time'].to_numpy(dtype=float)
    stat_names = list(pj['status'])
    report = {'rule': dedup_w.__doc__, 'dupbarcode_files': {f: sha(DUP / f) for f in ('pairs.npz', 'pairs.json', 'expr-pairs.npz', 'expr.json')},
              'within_group_pairs': int(w.sum()), 'pairs_with_fit_cell_and_target_partner': pairs_used,
              'fit_cells_before': int(len(fit)), 'removed': int(len(rem)), 'fit_cells_after': int(len(keep)),
              'removed_by_reason': {k: int(len(v)) for k, v in reason.items()},
              'removed_by_day': {f'{d:g}': int(np.isclose(t[rem], d).sum()) for d in (2.0, 4.0, 6.0)},
              'removed_by_pair_status': {s: int(len({int(x) for x, y, q in zip(np.r_[a, b], np.r_[b, a], np.r_[st, st])
                                                     if in_fit[x] and target[y] and stat_names[q] == s})) for s in stat_names},
              'narrower_definitions_not_used': {'A1_dc_pairs': int(len(removed['A1'])), 'A4_per_pair_rule': int(len(removed['A4'])),
                                                'per_pair_cut_phi': cut},
              'test_clones': {'day6': int(len(tclones[6])), 'day4': int(len(tclones[4]))}}
    # the day-6 primary test sources and every target cell: partners removed / left
    s6 = src[desc[6][clone_of[src]].sum(1) >= 2]
    rem_set, keep_set = set(rem.tolist()), set(keep.tolist())
    partners = {}
    for x, y in zip(np.r_[a, b], np.r_[b, a]):
        partners.setdefault(int(x), set()).add(int(y))
    report['day6_primary_sources'] = int(len(s6))
    report['day6_primary_sources_with_a_removed_partner'] = int(sum(1 for s in s6 if partners.get(int(s), set()) & rem_set))
    report['day6_primary_sources_with_a_partner_left_in_fit'] = int(sum(1 for s in s6 if partners.get(int(s), set()) & keep_set))
    report['target_cells_with_a_partner_left_in_fit'] = int(sum(1 for x in np.flatnonzero(target)
                                                               if partners.get(int(x), set()) & keep_set))
    return keep, report


def totals_all(name, fit):
    """Each fit cell's molecule total over all of the study's genes (pack meta total_all; the counts pack_targets
    mapped to the vocabulary: LARRY release -> count_recovery.to_counts, CellTag-multi stored counts)."""
    import scipy.sparse as sp
    F, _ = helpers()
    D = F.PT.D()
    S = D.System(name)
    if name == 'W':
        from experiments.encoder import count_recovery as o2c
        K = o2c.to_counts(S.x, 'W')
    else:
        K = sp.csr_matrix(S.x, dtype=np.float32)
    return np.rint(np.asarray(K.sum(1)).ravel()[fit]).astype(np.int64)


def stage_corpus():
    c1 = codec()
    final = CODEC_NEW / 'data' / 'corpus'
    if final.exists():
        raise SystemExit(f'{final} is built')
    out = final.with_name('corpus.partial')                 # renamed to corpus/ once every check passed
    if sha(S2X_PACK / 'pack.json') != S2X_PACK_SHA:
        raise SystemExit('the expanded corpus pack changed')
    base = read_json(S2X_PACK / 'pack.json')
    tpack = read_json(TARGETS / 'pack.json')
    started = time.time()
    fits = fit_rows_checked(c1, tpack)
    tests = test_cell_checks(fits)
    log(f'test-cell checks: {json.dumps(tests)}')
    if not tests['pass']:
        raise SystemExit('a fit cell is a test cell')
    dedup = None
    if AMENDMENT == 1:                                     # LARRY leaf without technical duplicates of test cells
        keep, dedup = dedup_w(fits['W']['fit'])
        pos = np.searchsorted(fits['W']['fit'], keep)
        if not np.array_equal(fits['W']['fit'][pos], keep):
            raise SystemExit('kept rows are not fit rows')
        fits['W']['K'] = fits['W']['K'][pos]
        fits['W']['fit'] = keep
        dedup['fit_digest_after'] = c1.digest(keep)
        log(f'technical duplicates: removed {dedup["removed"]} LARRY fit cells: {json.dumps(dedup["removed_by_reason"])}')
    for name, _ in NEW_LEAVES:
        fits[name]['total_all'] = totals_all(name, fits[name]['fit'])
    # gate root: the expanded pack itself (the off condition of the two new leaves), same targets
    for root, corpus in ((CODEC_GATE, S2X_PACK), (CODEC_NEW, None)):
        (root / 'data').mkdir(parents=True, exist_ok=True)
        if not (root / 'data' / 'targets').exists():
            (root / 'data' / 'targets').symlink_to(TARGETS)
        if corpus is not None and not (root / 'data' / 'corpus').exists():
            (root / 'data' / 'corpus').symlink_to(corpus)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    leaf_code = dict(base['leaf_code'])
    for _, leaf in NEW_LEAVES:
        leaf_code[leaf] = len(leaf_code)
    for s in ('val', 'valx'):                                # unchanged (E3 / monitor cells stay those of s2 and s2x)
        for f in ('indices.int16', 'data.uint16', 'indptr.npy', 'meta.npz'):
            shutil.copyfile(S2X_PACK / f'{s}_{f}', out / f'{s}_{f}')
    ip_base = np.load(S2X_PACK / 'train_indptr.npy')
    with np.load(S2X_PACK / 'train_meta.npz') as z:
        meta_base = {k: z[k] for k in z.files}
    with open(out / 'train_indices.int16', 'wb') as fi, open(out / 'train_data.uint16', 'wb') as fd:
        for f, dst in (('train_indices.int16', fi), ('train_data.uint16', fd)):
            with open(S2X_PACK / f, 'rb') as g:
                shutil.copyfileobj(g, dst, 1 << 26)
        ips, off = [ip_base], int(ip_base[-1])
        meta = {k: [v] for k, v in meta_base.items()}
        for no, (name, leaf) in enumerate(NEW_LEAVES):
            K, fit = fits[name]['K'], fits[name]['fit']
            fi.write(K.indices.astype('<i2').tobytes())
            fd.write(np.rint(K.data).astype('<u2').tobytes())
            ips.append(K.indptr[1:].astype(np.int64) + off)
            off += int(K.nnz)
            n = len(fit)
            new_meta = {'global_cell_id': 2 * 10 ** 10 + no * 10 ** 7 + fit, 'file_id': np.full(n, 2000 + no, np.int32),
                        'leaf': np.full(n, leaf_code[leaf], np.int16), 'total_all': fits[name]['total_all'],
                        'total_vocab': np.rint(np.asarray(K.sum(1)).ravel()).astype(np.int64),
                        'species': np.zeros(n, np.int8)}
            for k in meta:
                meta[k].append(np.asarray(new_meta[k]).astype(meta_base[k].dtype))
            log(f'train: {leaf} {n} cells, nnz {K.nnz}')
    ip = np.concatenate(ips)
    np.save(out / 'train_indptr.npy', ip)
    arrays = {k: np.concatenate(v) for k, v in meta.items()}
    np.savez(out / 'train_meta.npz', **arrays)
    nnz = int(ip[-1])
    for f in ('train_indices.int16', 'train_data.uint16'):
        if (out / f).stat().st_size != 2 * nnz:
            raise SystemExit(f'{f}: size does not match nnz {nnz}')
    inv = {v: k for k, v in leaf_code.items()}
    n_base = len(ip_base) - 1
    # corpus checks (read back from disk): the first n_base rows are the expanded pack byte for byte (the off condition
    # of the two leaves); val / valx unchanged; every new row equals its target-pack row
    full_sha = {}
    checks = {'s2x_train_indices_sha256': base['splits']['train']['files_sha256']['train_indices.int16'],
              's2x_train_data_sha256': base['splits']['train']['files_sha256']['train_data.uint16'],
              'indptr_prefix_equal': bool(np.array_equal(ip[:n_base + 1], ip_base)),
              'meta_prefix_equal': {k: bool(np.array_equal(arrays[k][:n_base], meta_base[k])) for k in meta_base}}
    for f, key in (('train_indices.int16', 'indices'), ('train_data.uint16', 'data')):
        head, whole = sha_prefix_and_full(out / f, (S2X_PACK / f).stat().st_size)
        checks[f'train_{key}_prefix_sha256'] = head
        full_sha[f] = whole
    checks['prefix_equal'] = bool(checks['train_indices_prefix_sha256'] == checks['s2x_train_indices_sha256']
                                  and checks['train_data_prefix_sha256'] == checks['s2x_train_data_sha256']
                                  and checks['indptr_prefix_equal'] and all(checks['meta_prefix_equal'].values()))
    checks['val_valx_equal'] = {f.name: sha(f) == sha(S2X_PACK / f.name) for f in sorted(out.glob('val*_*'))}
    ip_disk = np.load(out / 'train_indptr.npy')
    row = n_base
    for name, leaf in NEW_LEAVES:
        K = fits[name]['K']
        a, b = int(ip_disk[row]), int(ip_disk[row + K.shape[0]])
        ind = np.fromfile(out / 'train_indices.int16', dtype='<i2', count=b - a, offset=2 * a)
        dat = np.fromfile(out / 'train_data.uint16', dtype='<u2', count=b - a, offset=2 * a)
        same = (np.array_equal(ip_disk[row:row + K.shape[0] + 1] - a, K.indptr)
                and np.array_equal(ind.astype(np.int64), K.indices)
                and np.array_equal(dat.astype(np.int64), np.rint(K.data).astype(np.int64)))
        checks[f'{name}_rows_equal_target_pack'] = bool(same)
        row += K.shape[0]
    checks['rows_total'] = int(row)
    rec = {'utc': now(), 'corpus_tag': ARM, 'n_genes': base['n_genes'], 'leaf_code': leaf_code,
           'base_pack': str(S2X_PACK / 'pack.json'), 'base_pack_sha256': S2X_PACK_SHA,
           'added_leaves': {leaf: {'target': name, 'source': str(TARGETS / f'{name}.npz'),
                                   'source_sha256': tpack['targets'][name]['npz_sha256'], **fits[name]['checks'],
                                   'nnz': int(fits[name]['K'].nnz),
                                   'total_vocab_median': float(np.median(np.asarray(fits[name]['K'].sum(1)))),
                                   'vocab_share_median': float(np.median(np.asarray(fits[name]['K'].sum(1)).ravel()
                                                                         / np.maximum(fits[name]['total_all'], 1)))}
                            for name, leaf in NEW_LEAVES},
           'meta_note': 'new rows: global_cell_id = 2 * 10**10 + target number * 10**7 + row in the target pack (W 0, '
                        'C 1); file_id 2000 + target number; species 0 (mouse)',
           'test_cell_checks': tests, 'checks': checks, 'amendment': AMENDMENT, 'amendment_1_dedup': dedup,
           'splits': {'train': {'n_cells': int(len(ip) - 1), 'nnz': nnz,
                                'cells_per_leaf': {inv[int(q)]: int((arrays['leaf'] == q).sum())
                                                   for q in np.unique(arrays['leaf'])},
                                'files_sha256': {p.name: full_sha.get(p.name) or sha(p)
                                                 for p in sorted(out.glob('train_*'))}},
                      'val': base['splits']['val'], 'valx': base['splits']['valx']},
           'seconds': round(time.time() - started, 1), 'environment': c1.env()}
    ok = checks['prefix_equal'] and all(checks['val_valx_equal'].values()) and all(
        checks[f'{n}_rows_equal_target_pack'] for n, _ in NEW_LEAVES)
    if not ok:
        write_json(out / 'pack-failed.json', rec)
        raise SystemExit(f'corpus checks failed: {checks}')
    write_json(out / 'pack.json', rec)
    out.rename(final)
    composition(rec, base)
    log(f'corpus built in {rec["seconds"]}s: {rec["splits"]["train"]["n_cells"]} train cells, {len(leaf_code)} leaves')


def composition(rec, base):
    """Sampler share and draws per cell of each leaf (6,000 x 2,048 draws, leaf weights n^0.5), s2x vs s2xe."""
    draws = 6000 * 2048
    new = rec['splits']['train']['cells_per_leaf']
    old = base['splits']['train']['cells_per_leaf']
    wn, wo = {k: v ** 0.5 for k, v in new.items()}, {k: v ** 0.5 for k, v in old.items()}
    rows = []
    for k, v in new.items():
        r = {'leaf': k, 'train_cells': v, 'share_s2xe': wn[k] / sum(wn.values()),
             'draws_per_cell_s2xe': draws * wn[k] / sum(wn.values()) / v}
        if k in wo:
            r.update(share_s2x=wo[k] / sum(wo.values()), draws_per_cell_s2x=draws * wo[k] / sum(wo.values()) / v)
        rows.append(r)
    write_json(WS / 'composition.json', {'utc': now(), 'leaves': rows,
                                         'adaptation_draws_per_cell': {'W': 1000 * 1024 / new['eval:Weinreb_2020'],
                                                                       'C': 1000 * 1024 / new['eval:CellTag-multi']}})


# ------------------------------------------------------------------------------------------------ GPU


def stage_gpu(tasks):
    """Train (count_splitting_codec.train, arm s2x's recipe) and encode (alternative_objectives.encode) each task;
    resumable."""
    c1 = codec()
    for task in tasks:
        arm, seed, root = ('s2x', 0, CODEC_GATE) if task == 'gate' else (ARM, int(task.split('#')[1]), CODEC_NEW)
        c1.DATA, c1.CKPT, c1.OUT = root / 'data', root / 'ckpt', root / 'out'
        waited = time.time()
        while not (c1.DATA / 'corpus' / 'pack.json').exists() and time.time() - waited < 1800:
            time.sleep(30)                                  # the CPU corpus stage may still be running
        if not (c1.DATA / 'corpus' / 'pack.json').exists():
            raise SystemExit(f'{c1.DATA / "corpus"} is not built')
        if not ckpt_of(task).exists():
            log(f'train {task}: arm {arm} seed {seed} on {c1.DATA / "corpus"}')
            path = c1.train(arm, 'cuda', seed=seed)
            if path != ckpt_of(task):
                raise SystemExit(f'unexpected checkpoint {path}')
    ev = encv2()                                            # sets c1.CKPT / c1.OUT to its own root (after training)
    c1.DATA = STAGE1 / 'data'                               # the base codec's data root (targets, E3 sets)
    for task in tasks:
        if not (lat_dir(task) / 'encode.json').exists():
            log(f'encode {task}: {ckpt_of(task)}')
            ev.encode(ckpt_of(task), 'cuda')


# ------------------------------------------------------------------------------------------------ status


def stage_status():
    out = {'corpus': (CODEC_NEW / 'data' / 'corpus' / 'pack.json').exists()}
    for task in NAMES:
        out[task] = {'ckpt': ckpt_of(task).exists(), 'encode': (lat_dir(task) / 'encode.json').exists()}
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['corpus', 'gpu', 'status'])
    ap.add_argument('--tasks', nargs='*', default=['gate'] + [f'{ARM}#{s}' for s in SEEDS])
    a = ap.parse_args()
    if a.stage == 'corpus':
        stage_corpus()
    elif a.stage == 'gpu':
        stage_gpu(a.tasks)
    else:
        stage_status()


if __name__ == '__main__':
    main()
