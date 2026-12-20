"""Sequencing-depth robustness of the four encoder objectives (Extended Data Fig. 1): cell-type accuracy of held-out
cells thinned to low depth, and the collapse of shallow cells towards the code of an empty cell, for the four encoders
trained once (seed 0) on the shared-encoder corpus (the encoder corpus plus the LARRY and CellTag-multi non-test cells,
minus the technical duplicates of test cells).

The depth protocol of alternative_objectives is reused unchanged: its design (data/depth/{W,C,M}.npz: high-UMI
held-out cells, five replicates, task samples, thinning seeds) and its measurement (depth_measure).  Only the encoders
change:
  s2xe   count splitting (the shared encoder, seed 0; the encoder of every result)
  s1xe   count VAE
  s0rxe  Gaussian reconstruction
  mkxe   masked genes (the mk objective of alternative_objectives)
The three comparison encoders are trained by the per-cell fate pipeline on the same corpus with the same recipe.  The
gate encoder s2 (the count-split encoder of the base codec on the time-series corpus, seed 0) runs the same path and is
compared with the earlier depth output of that encoder.

Stages:
  overlap  CPU: the design's held-out cells against the shared-encoder corpus pack (rows of its two evaluation leaves)
           and their technical-duplicate partners in it (category W pairs) -> out/overlap.json
  job      GPU: per target, the gate encoder and the four encoders through depth_measure (resumable), then gate G0 (s2
           against the earlier output) and G1 (full-depth codes against each encoder's saved latents)
  score    CPU: D, the relative distance to the empty cell's code at 10 UMIs, paired cell-bootstrap contrasts, curves
           -> out/results.json, out/panel-a.csv, out/panel-b.csv, out/contrasts.csv, out/fig-encdepth.png
  perdepth CPU (descriptive): annotation accuracy contrasts per depth -> out/perdepth.json, .csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now

WS = Path(os.environ.get('ENCDEPTH_ROOT', str(paths.work('encoder/depth_robustness'))))
OUT = WS / 'out'
ENCV2 = paths.work('encoder/objectives')                   # read only: the depth design and s2's depth outputs
DESIGN = ENCV2 / 'data' / 'depth'
DESIGN_SHA = {'W': 'e786d7266f4db556992243b48308b21cc892673083f4f4c9a866cfd7f73f27b6',   # the published depth design
              'C': '7dfe228851c918067910875705c19777bcc725dc64b296f4cb3e4509f784b836',
              'M': '4e21326e01da9bc2e4b7808ff57bce6687465ad9f593d3fab448f965677e481f'}
FATE_ENC = paths.work('fate/enc')                          # the comparison encoders
SHAREDENC = paths.work('encoder/shared')
PACK = SHAREDENC / 'codec' / 'data' / 'corpus'
DUP = paths.work('states/technical_duplicates/out')
ENCODERS = {   # tag: (checkpoint, sha256, directory holding <tag>/{W,C,M}.npz full-depth codes, objective)
    's2xe': (SHAREDENC / 'codec' / 'ckpt' / 's2xe.pt',
             '48667e6b8a1729ef18711c507812a29b7d86c353ed7624276277f3eb1aa74877',
             SHAREDENC / 'encv2' / 'out' / 'latent', 'count splitting'),
    's1xe': (FATE_ENC / 'ckpt' / 's1xe.pt', '639e79e26cb623107400e1bc9e2cc0ab69d4cb60822cf5be5ac91a733251e7e9',
             FATE_ENC / 'out' / 'latent', 'count VAE'),
    's0rxe': (FATE_ENC / 'ckpt' / 's0rxe.pt', 'a3be2288871c10bbe8fc75601564f54e91522922d2ce439679bb4f5d596156df',
              FATE_ENC / 'out' / 'latent', 'Gaussian reconstruction'),
    'mkxe': (FATE_ENC / 'encv2' / 'ckpt' / 'mkxe.pt', '0a59997bba1442072904f8f59c8a2198617ae26d5aa3ab67575a64454fdccfa3',
             FATE_ENC / 'encv2' / 'out' / 'latent', 'masked genes'),
}
GATE = ('s2', paths.work('encoder/base_codec/ckpt/s2.pt'), '652fcc54dd12289c6aeeb6417a07b75ca9ab218eab14a70ed3152636ee362f9e',
        ENCV2 / 'out' / 'latent', 'count splitting, time-series corpus (s2, gate)')
GATE_REF = ENCV2 / 'out' / 'depth' / 's2'
MAIN = 's2xe'
OTHERS = ('s1xe', 's0rxe', 'mkxe')
LEAVES = {'W': ('eval:Weinreb_2020', 0), 'C': ('eval:CellTag-multi', 1)}   # corpus id = 2e10 + no * 1e7 + row
LEAF_BASE, LEAF_STEP = 2 * 10 ** 10, 10 ** 7
N_BOOT, BOOT_SEED = 2000, 20261002                           # the depth protocol's cell bootstrap (seed + target index)
G0_TOL = {'accuracy_per_column': 0.01, 'D_target': 0.002}
G1_TOL, G1_CELLS = 1e-3, 2000


def encv2():
    """alternative_objectives rooted in this workspace (it writes only under WS/encv2), reading the published depth
    design."""
    os.environ['ENCV2_ROOT'] = str(WS / 'encv2')
    from experiments.encoder import alternative_objectives as ev
    if Path(ev.ROOT) != WS / 'encv2':
        raise SystemExit(f'encv2 root {ev.ROOT} is not {WS / "encv2"}')
    ev.DEPTH = DESIGN
    ev.load_arm = load_arm
    return ev


EV = None


def ev_():
    global EV
    if EV is None:
        EV = encv2()
    return EV


def C1():
    return ev_().C1


def log(msg):
    print(f'[depth {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def load_arm(path, device):
    """(model, kind, ckpt) for a codec checkpoint (split, nb, gauss: codec build_model) or a mask checkpoint
    (alternative_objectives.build with the mask projection); the loaders of the two modules merged."""
    import torch
    ev = ev_()
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck['kind'] in ev.MASK_KINDS:
        model = ev.build(ck['kind'], ck['n_batches'], ck['G'])
    else:
        model = ev.C1.build_model(ck['kind'], ck['latent'], ck['n_batches'], ck['G'])
    model.load_state_dict(ck['state_dict'])
    return model.to(device).eval(), ck['kind'], ck


DESIGN_USED = WS / 'design'                                # the design without the flagged cells (overlap stage)


def design(name, used=False):
    with np.load((DESIGN_USED if used else DESIGN) / f'{name}.npz') as z:
        out = {k: z[k] for k in z.files}
    out.setdefault('excluded', np.zeros(0, np.int64))      # C, M: the used design is the published file unchanged
    return out


def write_design(name, excluded_rows):
    """The design used for the shared-corpus encoders: the published arrays with the flagged cells (target-pack rows)
    removed from every task sample (so from every nearest-neighbour pool) and marked in 'excluded' (design positions,
    dropped from the scored union); a clone group left with < 2 cells at its time point leaves the clone task.  The
    replicate unions are unchanged, so the thinned counts are the same draws as the published design's."""
    c1 = C1()
    des = design(name)
    drop = np.zeros(len(des['rows']), bool)
    if len(excluded_rows):
        pos = np.searchsorted(des['rows'], excluded_rows)
        if not np.array_equal(des['rows'][pos], excluded_rows):
            raise SystemExit(f'{name}: flagged rows are not design cells')
        drop[pos] = True
    out = dict(des)
    out['excluded'] = np.flatnonzero(drop)
    tasks = {}
    for r in range(5):
        union = des[f'r{r}_union']
        for t in ('annotation', 'time', 'sample', 'clone'):
            p = des[f'r{r}_{t}']
            p = p[~drop[union[p]]]
            if t == 'clone' and len(p):
                key = des['label_clone'][union[p]] * 1000 + des['label_time'][union[p]]
                u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
                p = p[cnt[inv] >= 2]
            out[f'r{r}_{t}'] = p
        tasks[f'r{r}'] = {t: int(len(out[f'r{r}_{t}'])) for t in ('annotation', 'time', 'sample', 'clone')} | {
            'union_scored': int((~drop[union]).sum()), 'union_thinned': int(len(union))}
    DESIGN_USED.mkdir(parents=True, exist_ok=True)
    path = DESIGN_USED / f'{name}.npz'
    if len(excluded_rows):
        np.savez(path, **out)
    else:                                                  # unchanged: the same bytes as the published design
        import shutil
        shutil.copyfile(DESIGN / f'{name}.npz', path)
    return {'n_excluded': int(drop.sum()), 'n_cells_used': int((~drop).sum()), 'tasks_used': tasks,
            'design_used': str(path), 'design_used_sha256': c1.sha(path)}


# ------------------------------------------------------------------------------------------------ overlap


def stage_overlap():
    """Held-out cells of the design against the shared-encoder corpus: (1) rows of the corpus's LARRY and CellTag-multi
    leaves (global_cell_id = 2e10 + target number * 1e7 + target-pack row), (2) design cells with a same-library-group
    same-barcode partner (technical-duplicate W pairs, the corpus's removal definition) among those corpus rows; (3) M:
    no leaf of its study.  Also: design cells are non-fit cells of the target pack; the corpus rows are fit cells."""
    c1 = C1()
    pack = json.loads((PACK / 'pack.json').read_text())
    leaf_code = pack['leaf_code']
    with np.load(PACK / 'train_meta.npz') as z:
        gid, leaf = z['global_cell_id'], z['leaf']
    rec = {'utc': now(), 'pack': str(PACK / 'pack.json'), 'pack_sha256': c1.sha(PACK / 'pack.json'),
           'train_meta_sha256': c1.sha(PACK / 'train_meta.npz'), 'corpus_tag': pack['corpus_tag'],
           'n_train_cells': int(len(gid)), 'leaf_code': leaf_code, 'targets': {}}
    other = {}
    for split in ('val', 'valx'):
        with np.load(PACK / f'{split}_meta.npz') as z:
            other[split] = sorted(int(x) for x in np.unique(z['leaf']))
    rec['leaves_of_untrained_splits'] = other
    corpus_rows = {}
    for name in ('W', 'C', 'M'):
        des = design(name)
        if c1.sha(DESIGN / f'{name}.npz') != DESIGN_SHA[name]:
            raise SystemExit(f'design {name} differs from the published depth design')
        with np.load(c1.DATA / 'targets' / f'{name}.npz') as z:     # the target pack (fit rows and shape only)
            T = {'fit': z['fit'], 'shape': tuple(int(x) for x in z['shape'])}
        n_rows = T['shape'][0]
        rows = des['rows'].astype(np.int64)
        info = {'n_target_rows': int(n_rows), 'n_design_cells': int(len(rows)),
                'design_cells_in_target_fit': int(np.isin(rows, T['fit']).sum())}
        if name in LEAVES:
            leaf_name, no = LEAVES[name]
            ids = gid[leaf == leaf_code[leaf_name]]
            r = ids - (LEAF_BASE + no * LEAF_STEP)
            if (r < 0).any() or (r >= n_rows).any():
                raise SystemExit(f'{leaf_name}: global ids outside the target-pack block')
            corpus_rows[name] = r
            info.update({'corpus_leaf': leaf_name, 'corpus_rows': int(len(r)),
                         'corpus_rows_all_in_target_fit': bool(np.isin(r, T['fit']).all()),
                         'design_cells_in_corpus': int(np.isin(rows, r).sum())})
        else:
            info.update({'corpus_leaf': None, 'design_cells_in_corpus': 0,
                         'note': 'M is the Watermelon study (Oren_2021): excluded by data set from the encoder corpus '
                                 '(an evaluation study) and not one of the two added evaluation leaves'})
        info['excluded'] = []
        rec['targets'][name] = info
    # technical-duplicate partners (LARRY only: the technical-duplicate pairs cover no CellTag-multi or Watermelon file)
    pj = json.loads((DUP / 'pairs.json').read_text())
    if not pj.get('pass') or pj['n_cells'] != rec['targets']['W']['n_target_rows']:
        raise SystemExit('the technical-duplicate pairs do not match the LARRY target pack')
    with np.load(DUP / 'pairs.npz') as z:
        pi, pjx, cat = z['i'].astype(np.int64), z['j'].astype(np.int64), z['cat']
    cats = list(pj['categories'])
    rows = design('W')['rows'].astype(np.int64)
    in_corpus = np.zeros(pj['n_cells'], bool)
    in_corpus[corpus_rows['W']] = True
    is_design = np.zeros(pj['n_cells'], bool)
    is_design[rows] = True
    part = {}
    for c in cats:
        m = cat == cats.index(c)
        a, b = np.r_[pi[m], pjx[m]], np.r_[pjx[m], pi[m]]
        hit = is_design[a] & in_corpus[b]
        part[c] = np.unique(a[hit])
    flagged = part['W']
    rec['targets']['W'].update({
        'partner_rule': 'design cell with a same-library-group same-barcode partner (technical-duplicate category W, '
                        'the shared-encoder corpus definition) among the corpus rows',
        'design_cells_with_partner_in_corpus': {c: int(len(v)) for c, v in part.items()},
        'excluded': [int(x) for x in flagged]})
    rec['targets']['C']['partner_rule'] = ('not checkable: the technical-duplicate pairs cover no CellTag-multi file '
                                           '(no CellTag-multi cell removed from the corpus)')
    rec['dupbarcode'] = {f: c1.sha(DUP / f) for f in ('pairs.npz', 'pairs.json')}
    for name, info in rec['targets'].items():
        info.update(write_design(name, np.array(info['excluded'], np.int64)))
    c1.write_json(OUT / 'overlap.json', rec)
    log(json.dumps({n: {k: v for k, v in i.items() if k not in ('excluded', 'tasks_used')}
                    for n, i in rec['targets'].items()}))


# ------------------------------------------------------------------------------------------------ reading rule


# the reading rule written into results.json
CLAIM_CHECK = ('the depth-robustness claim holds on this corpus if the D contrasts s2xe - s0rxe and s2xe - mkxe (count '
               'splitting minus Gaussian reconstruction and minus masked genes) are both above 0; it does not hold if '
               'either is below 0; otherwise it is not established')


# ------------------------------------------------------------------------------------------------ GPU job


def run_list():
    return [GATE[:4]] + [(t, *ENCODERS[t][:3]) for t in ENCODERS]


def stage_job(device_name):
    import torch
    ev = ev_()
    c1 = ev.C1
    overlap = c1.read_json(OUT / 'overlap.json')
    from experiments.common.weights import same_weights
    for tag, ckpt, digest, _ in run_list():
        if not same_weights(ckpt, digest):
            raise SystemExit(f'{ckpt} differs from the recorded sha256')
    for name in ('W', 'C', 'M'):
        if c1.sha(DESIGN / f'{name}.npz') != DESIGN_SHA[name]:
            raise SystemExit(f'design {name} changed')
        if c1.sha(DESIGN_USED / f'{name}.npz') != overlap['targets'][name]['design_used_sha256']:
            raise SystemExit(f'used design {name} differs from the overlap record')
    started = time.time()
    for name in ('W', 'C', 'M'):                       # one target at a time: its counts and thinnings, then freed
        ev.TARGETS = (name,)
        for tag, ckpt, _, lat in run_list():
            ev.LAT = lat
            ev.DEPTH = DESIGN if tag == GATE[0] else DESIGN_USED    # the gate encoder on the published design
            t0 = time.time()
            ev.depth_measure(ckpt, device_name)
            log(f'{tag} {name} {time.time() - t0:.0f}s')
        ev._THIN.clear()
        ev.target_data.cache_clear()
    gate_g1(device_name)
    gate_g0()
    log(f'job done {time.time() - started:.0f}s')


def gate_g1(device_name):
    import torch
    ev = ev_()
    c1 = ev.C1
    device = c1.torch_device(device_name)
    out = {'utc': now(), 'tolerance': G1_TOL, 'cells': G1_CELLS, 'rows': {}}
    for name in ('W', 'C', 'M'):
        des = design(name)
        rows = des['rows'][des['r0_union'][:G1_CELLS]]
        K = ev.target_data(name)['counts'][rows]
        for tag, ckpt, _, lat in run_list():
            model, _, _ = load_arm(ckpt, device)
            Z = c1.encode_csr(model, K, device)
            ref = np.load(lat / tag / f'{name}.npz')['z'][rows]
            d = float(np.abs(Z - ref).max())
            out['rows'][f'{tag} {name}'] = {'max_abs': d, 'ref_rms': float(np.sqrt((ref ** 2).sum(1).mean())),
                                            'pass': d <= G1_TOL}
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        ev.target_data.cache_clear()
    out['pass'] = all(r['pass'] for r in out['rows'].values())
    c1.write_json(OUT / 'gate-g1.json', out)
    log(f'G1 pass {out["pass"]}: max {max(r["max_abs"] for r in out["rows"].values()):.2e}')


def gate_g0():
    ev = ev_()
    c1 = ev.C1
    out = {'utc': now(), 'tolerance': G0_TOL, 'reference': str(GATE_REF), 'targets': {}}
    for name in ('W', 'C', 'M'):
        a = c1.read_json(ev.OUT / 'depth' / 's2' / f'{name}.json')
        b = c1.read_json(GATE_REF / f'{name}.json')
        diffs = {}
        for col, s in a['summary'].items():
            for k, v in s.items():
                if k.startswith(('raw_', 'z_')):
                    diffs[f'{col} {k}'] = abs(v - b['summary'][col][k])
        Da = np.mean([a['summary'][f'r{r}_{d}']['raw_annotation'] for r in range(5) for d in ev.DEPTHS])
        Db = np.mean([b['summary'][f'r{r}_{d}']['raw_annotation'] for r in range(5) for d in ev.DEPTHS])
        za, zb = np.load(ev.OUT / 'depth' / 's2' / f'{name}.npz'), np.load(GATE_REF / f'{name}.npz')
        same = [float((za[k] == zb[k]).mean()) for k in za.files if k.endswith(('_annotation', '_time', '_sample',
                                                                                 '_clone'))]
        bias = max(float(np.abs(za[k] - zb[k]).max()) for k in za.files if k.endswith('_bias_rel'))
        out['targets'][name] = {
            'design_sha256_equal': a['design_sha256'] == b['design_sha256'],
            'thinned_digests_equal': a['thinned_digests'] == b['thinned_digests'],
            'max_abs_accuracy': max(diffs.values()), 'D_target': [float(Da), float(Db)], 'D_abs_diff': float(abs(Da - Db)),
            'nn_indicator_agreement_min': min(same), 'bias_rel_max_abs': bias,
            'gpu': [a['environment'].get('gpu'), b['environment'].get('gpu')]}
        t = out['targets'][name]
        t['pass'] = bool(t['design_sha256_equal'] and t['thinned_digests_equal']
                         and t['max_abs_accuracy'] <= G0_TOL['accuracy_per_column']
                         and t['D_abs_diff'] <= G0_TOL['D_target'])
    out['pass'] = all(t['pass'] for t in out['targets'].values())
    c1.write_json(OUT / 'gate-g0.json', out)
    log(f'G0 pass {out["pass"]}: ' + json.dumps({n: {k: t[k] for k in ('max_abs_accuracy', 'D_abs_diff')}
                                                 for n, t in out['targets'].items()}))


# ------------------------------------------------------------------------------------------------ scoring


DEPTHS = (3000, 1000, 300, 100, 30, 10)
TASKS = ('annotation', 'time', 'sample', 'clone')
TAGS = (MAIN,) + OTHERS + ('s2',)


def depth_dir(tag):
    return WS / 'encv2' / 'out' / 'depth' / tag


def matrix(tag, name, key, cols, over='task', task='annotation'):
    """(V, S) per design cell x column (replicate, depth): the per-cell value of array r{r}_{d}_{key} (0 where not
    sampled) and the sampled mask; over='task' indexes the task's cells, over='union' the replicate union.  The flagged
    cells (used design 'excluded') are never scored; the gate encoder's arrays follow the published design."""
    des = design(name, used=tag != GATE[0])
    z = np.load(depth_dir(tag) / f'{name}.npz')
    n = len(des['rows'])
    V = np.zeros((n, len(cols)), np.float64)
    S = np.zeros((n, len(cols)), np.float64)
    for j, (r, d) in enumerate(cols):
        k = f'r{r}_{d}_{key}'
        if k not in z.files:
            continue
        cells = des[f'r{r}_union'][des[f'r{r}_{task}']] if over == 'task' else des[f'r{r}_union']
        V[cells, j] = z[k]
        S[cells, j] = 1.0
    S[design(name, used=True)['excluded']] = 0.0
    return V, S


def est_boot(V, S, W):
    """Column means over sampled cells and their bootstrap draws (B x columns)."""
    est = (V * S).sum(0) / np.maximum(S.sum(0), 1)
    boot = (W @ (V * S)) / np.maximum(W @ S, 1e-12)
    return est, boot


def interval(x):
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]


def p_above(draws):
    return float((1 + np.sum(draws <= 0)) / (len(draws) + 1))


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def stage_score():
    c1 = C1()
    g0, g1 = c1.read_json(OUT / 'gate-g0.json'), c1.read_json(OUT / 'gate-g1.json')
    cols6 = [(r, d) for r in range(5) for d in DEPTHS]
    res = {'utc': now(), 'gates': {'G0': g0['pass'], 'G1': g1['pass']},
           'per_target': {}, 'summary': {}, 'contrasts': {}, 'curves': {}, 'cells': {}}
    draws = {}                                          # reading -> tag -> (estimate, B draws), mean over targets
    per = {}                                            # reading -> target -> tag -> (estimate, draws)
    for ti, name in enumerate(('W', 'C', 'M')):
        des = design(name, used=True)
        n = len(des['rows'])
        keep = np.setdiff1d(np.arange(n), des['excluded'])
        res['cells'][name] = {'n_design_cells': int(n), 'n_excluded': int(len(des['excluded'])),
                              'n_cells_used': int(len(keep)),
                              'per_replicate': {f'r{r}': {t: int(len(des[f'r{r}_{t}'])) for t in TASKS}
                                                | {'union_thinned': int(len(des[f'r{r}_union'])),
                                                   'union_scored': int(np.isin(des[f'r{r}_union'], keep).sum())}
                                                for r in range(5)}}
        rng = np.random.default_rng(BOOT_SEED + ti)            # multinomial weights over the cells used
        W = np.zeros((N_BOOT, n), np.float64)
        W[:, keep] = rng.multinomial(len(keep), np.full(len(keep), 1.0 / len(keep)), size=N_BOOT)
        for tag in TAGS:
            V, S = matrix(tag, name, 'raw_annotation', cols6)
            e, b = est_boot(V, S, W)
            D, Db = float(e.mean()), b.mean(1)
            Vf, Sf = matrix(tag, name, 'raw_annotation', [(r, 'full') for r in range(5)])
            ef, bf = est_boot(Vf, Sf, W)
            loss, lossb = float(ef.mean()) - D, bf.mean(1) - Db
            Vb, Sb = matrix(tag, name, 'bias_rel', [(r, 10) for r in range(5)], over='union')
            eb, bb = est_boot(Vb, Sb, W)
            for reading, (x, xb) in {'D': (D, Db), 'neg_loss': (-loss, -lossb),
                                     'collapse10': (float(eb.mean()), bb.mean(1))}.items():
                per.setdefault(reading, {}).setdefault(name, {})[tag] = (x, xb)
            res['per_target'].setdefault(name, {})[tag] = {
                'D': {'estimate': D, 'ci95': interval(Db)}, 'full_depth_accuracy': {'estimate': float(ef.mean()),
                                                                                    'ci95': interval(bf.mean(1))},
                'loss_full_minus_D': {'estimate': loss, 'ci95': interval(lossb)},
                'collapse10': {'estimate': float(eb.mean()), 'ci95': interval(bb.mean(1))}}
            # curves: every task and space per depth (replicate mean with interval), bias and displacement
            cur = {}
            for space in ('raw', 'z'):
                for task in TASKS:
                    if not len(des['r0_' + task]):
                        continue
                    row = {}
                    for d in ('full',) + DEPTHS:
                        V, S = matrix(tag, name, f'{space}_{task}', [(r, d) for r in range(5)], task=task)
                        e, b = est_boot(V, S, W)
                        row[str(d)] = {'estimate': float(e.mean()), 'ci95': interval(b.mean(1)),
                                       'n_cells_per_replicate': float(S.sum(0).mean())}
                    cur[f'{space}_{task}'] = row
            for key in ('bias_rel', 'bias', 'disp_rel'):
                row = {}
                for d in ('full',) + DEPTHS:
                    V, S = matrix(tag, name, key, [(r, d) for r in range(5)], over='union')
                    e, b = est_boot(V, S, W)
                    row[str(d)] = {'estimate': float(e.mean()), 'ci95': interval(b.mean(1)),
                                   'n_cells_per_replicate': float(S.sum(0).mean())}
                cur[key] = row
            rec = c1.read_json(depth_dir(tag) / f'{name}.json')
            cur['empty_cell_code_norm'] = rec['bias_code_norm']
            cur['mean_total_per_depth'] = {str(d): float(np.mean([rec['summary'][f'r{r}_{d}']['mean_total']
                                                                  for r in range(5)])) for d in ('full',) + DEPTHS}
            res['curves'].setdefault(name, {})[tag] = cur
            log(f'{name} {tag}: D {D:.3f}, collapse10 {eb.mean():.3f}')
    for reading, by_t in per.items():
        for tag in TAGS:
            x = float(np.mean([by_t[n][tag][0] for n in ('W', 'C', 'M')]))
            xb = np.mean([by_t[n][tag][1] for n in ('W', 'C', 'M')], 0)
            draws.setdefault(reading, {})[tag] = (x, xb)
            res['summary'].setdefault(reading, {})[tag] = {'estimate': x, 'ci95': interval(xb)}
        rows, ps = {}, []
        for o in OTHERS + ('s2',):
            for scope in ('W', 'C', 'M', 'mean'):
                a, b = (draws[reading][MAIN], draws[reading][o]) if scope == 'mean' else (by_t[scope][MAIN],
                                                                                         by_t[scope][o])
                d = a[1] - b[1]
                rows[f'{MAIN} - {o} | {scope}'] = {'estimate': a[0] - b[0], 'ci95': interval(d), 'p_one_sided': p_above(d),
                                                   'reading': ('above' if np.quantile(d, 0.025) > 0 else 'below'
                                                               if np.quantile(d, 0.975) < 0 else 'not established')}
        for i, h in zip(OTHERS, holm([rows[f'{MAIN} - {o} | mean']['p_one_sided'] for o in OTHERS])):
            rows[f'{MAIN} - {i} | mean']['p_holm'] = h
        res['contrasts'][reading] = rows
    c = res['contrasts']['D']
    ok = [c[f'{MAIN} - {o} | mean']['reading'] for o in ('s0rxe', 'mkxe')]
    res['claim_check'] = {'rule': CLAIM_CHECK, 'readings': dict(zip(('s0rxe', 'mkxe'), ok)),
                          'holds': 'holds' if all(r == 'above' for r in ok) else 'does not hold'
                          if any(r == 'below' for r in ok) else 'not established'}
    c1.write_json(OUT / 'results.json', res)
    write_csvs(res)
    figure(res)
    log(json.dumps({'D': {t: round(v['estimate'], 4) for t, v in res['summary']['D'].items()},
                    'collapse10': {t: round(v['estimate'], 3) for t, v in res['summary']['collapse10'].items()},
                    'claim': res['claim_check']['holds']}))


def stage_perdepth():
    """Descriptive: annotation accuracy per depth (full and the six depths), mean over W, C, M, and the paired
    contrasts of the count-splitting encoder minus each other encoder per depth, the same cell bootstrap as score ->
    out/perdepth.json, .csv."""
    c1 = C1()
    xs = ('full',) + DEPTHS
    per = {}
    for ti, name in enumerate(('W', 'C', 'M')):
        des = design(name, used=True)
        n = len(des['rows'])
        keep = np.setdiff1d(np.arange(n), des['excluded'])
        rng = np.random.default_rng(BOOT_SEED + ti)
        W = np.zeros((N_BOOT, n), np.float64)
        W[:, keep] = rng.multinomial(len(keep), np.full(len(keep), 1.0 / len(keep)), size=N_BOOT)
        for tag in TAGS:
            for d in xs:
                e, b = est_boot(*matrix(tag, name, 'raw_annotation', [(r, d) for r in range(5)]), W)
                per.setdefault((tag, str(d)), []).append((float(e.mean()), b.mean(1)))
    out = {'utc': now(), 'note': stage_perdepth.__doc__, 'accuracy': {}, 'contrasts': {}}
    rows = []
    for d in map(str, xs):
        m = {t: (np.mean([x[0] for x in per[(t, d)]]), np.mean([x[1] for x in per[(t, d)]], 0)) for t in TAGS}
        out['accuracy'][d] = {t: {'estimate': float(v[0]), 'ci95': interval(v[1])} for t, v in m.items()}
        for o in OTHERS + ('s2',):
            diff = m[MAIN][1] - m[o][1]
            lo, hi = interval(diff)
            v = {'estimate': float(m[MAIN][0] - m[o][0]), 'ci95': [lo, hi], 'p_one_sided': p_above(diff),
                 'reading': 'above' if lo > 0 else 'below' if hi < 0 else 'not established'}
            out['contrasts'][f'{MAIN} - {o} | {d}'] = v
            rows.append([f'{MAIN} - {o}', d, f'{v["estimate"]:+.4f}', f'{lo:+.4f}', f'{hi:+.4f}',
                         f'{v["p_one_sided"]:.4f}', v['reading']])
    c1.write_json(OUT / 'perdepth.json', out)
    with open(OUT / 'perdepth.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['contrast', 'depth', 'difference', 'ci_lo', 'ci_hi', 'p_one_sided', 'reading'])
        w.writerows(rows)
    log(json.dumps({k: (round(v['estimate'], 3), v['reading']) for k, v in out['contrasts'].items()}))


NAMES = {**{t: v[3] for t, v in ENCODERS.items()}, 's2': GATE[4]}


def write_csvs(res):
    with open(OUT / 'panel-a.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['encoder', 'objective', 'corpus', 'target', 'task', 'space', 'depth', 'mean_umi', 'accuracy',
                    'ci_lo', 'ci_hi', 'cells_per_replicate'])
        for name, by in res['curves'].items():
            for tag, cur in by.items():
                for key, row in cur.items():
                    if not key.startswith(('raw_', 'z_')):
                        continue
                    space, task = key.split('_', 1)
                    for d, v in row.items():
                        w.writerow([tag, NAMES[tag], 's2xe' if tag != 's2' else 'time-series corpus', name,
                                    task, space, d, f'{cur["mean_total_per_depth"][d]:.1f}', f'{v["estimate"]:.4f}',
                                    f'{v["ci95"][0]:.4f}', f'{v["ci95"][1]:.4f}', f'{v["n_cells_per_replicate"]:.0f}'])
    with open(OUT / 'panel-b.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['encoder', 'objective', 'corpus', 'target', 'depth', 'mean_umi', 'rel_dist_empty', 'rel_lo',
                    'rel_hi', 'dist_empty', 'dist_lo', 'dist_hi', 'displacement_rel', 'disp_lo', 'disp_hi',
                    'empty_code_norm', 'cells_per_replicate'])
        for name, by in res['curves'].items():
            for tag, cur in by.items():
                for d in cur['bias_rel']:
                    a, b, c = cur['bias_rel'][d], cur['bias'][d], cur['disp_rel'][d]
                    w.writerow([tag, NAMES[tag], 's2xe' if tag != 's2' else 'time-series corpus', name, d,
                                f'{cur["mean_total_per_depth"][d]:.1f}',
                                *[f'{x:.4f}' for x in (a['estimate'], *a['ci95'], b['estimate'], *b['ci95'],
                                                        c['estimate'], *c['ci95'], cur['empty_cell_code_norm'])],
                                f'{a["n_cells_per_replicate"]:.0f}'])
    with open(OUT / 'contrasts.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['reading', 'contrast', 'scope', 'difference', 'ci_lo', 'ci_hi', 'p_one_sided', 'p_holm', 'reading_'])
        for reading, rows in res['contrasts'].items():
            for k, v in rows.items():
                con, scope = k.split(' | ')
                w.writerow([reading, con, scope, f'{v["estimate"]:+.4f}', f'{v["ci95"][0]:+.4f}', f'{v["ci95"][1]:+.4f}',
                            f'{v["p_one_sided"]:.4f}', f'{v["p_holm"]:.4f}' if 'p_holm' in v else '', v['reading']])


def figure(res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'s2xe': '#1b6ca8', 's1xe': '#7a5195', 's0rxe': '#d1495b', 'mkxe': '#edae49', 's2': '#888888'}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    xs = ('full',) + DEPTHS
    for j, name in enumerate(('W', 'C', 'M')):
        for tag in TAGS:
            cur = res['curves'][name][tag]
            for i, key in enumerate(('raw_annotation', 'bias_rel')):
                y = [cur[key][str(d)]['estimate'] for d in xs]
                lo = [cur[key][str(d)]['ci95'][0] for d in xs]
                hi = [cur[key][str(d)]['ci95'][1] for d in xs]
                ax = axes[i, j]
                ls = '--' if tag == 's2' else '-'
                ax.plot(range(len(xs)), y, ls, color=colors[tag], marker='o', ms=3, label=f'{tag} ({NAMES[tag]})')
                ax.fill_between(range(len(xs)), lo, hi, color=colors[tag], alpha=0.15, lw=0)
        axes[0, j].set_title(f'{name}: annotation nearest-neighbour accuracy')
        axes[1, j].set_title(f'{name}: |z_d - z_0| / |z_full - z_0|')
        axes[1, j].axhline(1.0, color='k', lw=0.5)
        for i in range(2):
            axes[i, j].set_xticks(range(len(xs)), [str(d) for d in xs])
            axes[i, j].set_xlabel('expected UMIs per cell')
    axes[0, 0].legend(fontsize=7)
    fig.suptitle('Depth robustness (top) and empty-cell collapse (bottom), encoders trained on the shared-encoder '
                 'corpus (gate encoder s2 dashed)')
    fig.savefig(OUT / 'fig-encdepth.png', dpi=150)
    fig.savefig(OUT / 'fig-encdepth.svg')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['overlap', 'job', 'score', 'perdepth'])
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    {'overlap': stage_overlap, 'job': lambda: stage_job(a.device), 'score': stage_score,
     'perdepth': stage_perdepth}[a.stage]()


if __name__ == '__main__':
    main()
