"""Helpers of the per-cell fate evaluation on LARRY, reused by the shared-encoder corpus checks.

This module keeps the pieces the encoder checks import:

  wot_arrays        WOT (the OT fate baseline's ``wot`` variant, its LARRY branch unchanged) on a given representation
                    of every LARRY cell; day-4 and day-6 class fractions of each test and validation source
  reference_rows    the reference cells of a probe at endpoint T: day-2 training cells of clones that are neither
                    test nor validation clones, with their clones' descendant class fractions
  feature_space     a representation or generator features of a feature set, z-scored with the train-split statistics
  fit_probe         a multinomial logistic regression (``soft_logreg``) or a one-hidden-layer MLP (``soft_mlp``) fitted
                    on soft labels over a grid, chosen by the validation sources' uncalibrated log score
  contrast, reading the paired clone-level difference of two rows and its reading

Workspace: ``WS`` (from the environment; default: this module's work directory).  Its p1/bd directory is the root of
the OT fate baseline for these checks (the baseline's root variable is set to it when unset and must equal it), with a
read-only link to the baseline's vendor directory (``ensure_bd_root``).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path

import numpy as np

from experiments.common import paths
from experiments.common.io import read_json

WS = Path(os.environ.get('PTFATE_WS', str(paths.work('fate', 'premise_checks'))))
P1 = WS / 'p1'
BD_ROOT = P1 / 'bd'                       # the OT fate baseline's root for these checks (vendor linked read only)
os.environ.setdefault('CWM_BOTTLENECK_ROOT', str(BD_ROOT))
if Path(os.environ['CWM_BOTTLENECK_ROOT']) != BD_ROOT:
    raise SystemExit("CWM_BOTTLENECK_ROOT must be this module's root of the OT fate baseline")

ENCV2_S2X = paths.work('encoder/expanded_corpus') / 'encv2'
S2X_LATENT = ENCV2_S2X / 'out/latent/s2x/W.npz'                       # shared-space representation (raw), read only
S2X_WOT_REF = ENCV2_S2X / 'out/e1/ot/W/s2x#0__wot.npz'                # shared-space WOT coupling, read only
REPS = paths.work('earlier_runs', 'shared_space_pretraining') / 'reps/n2nx128/weinreb'   # shared-space representations
S2XA_REP = paths.work('sde_baselines') / 's2xa/tier1ws/reps/n2nx128a/weinreb'   # adapted space
ENDS = (6.0, 4.0)
SOURCE_TIME = 2.0
DRAW_SEED, N_DRAWS, FRACTION = 20261013, 10, 0.10
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
WD_GRID = (1e-4, 1e-3, 1e-2, 1e-1)


def sha(path, chunk=1 << 22):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def P2():
    return importlib.import_module('experiments.fate.per_source_objective')


def D():
    return P2().D()


def M():
    return D().mods()


def clean(v):
    return P2().clean(v)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(clean(value), indent=1, allow_nan=False) + '\n')
    tmp.replace(path)


def limit_threads(n):
    return P2().limit_threads(n)


def env():
    return P2().env()


def ensure_bd_root():
    """This module's root of the OT fate baseline: its own out/ and a read-only link to the baseline's vendor
    directory."""
    BD_ROOT.mkdir(parents=True, exist_ok=True)
    vendor = BD_ROOT / 'vendor'
    if not vendor.exists():
        vendor.symlink_to(str(paths.work('fate', 'ot_fate_baseline', 'vendor')))


def contrast(cf, a_scores, b_scores, weights):
    """IG(a) - IG(b) from per-clone loss scores (IG = g - s, so the difference is s_b - s_a)."""
    return cf.paired_clone_test(b_scores - a_scores, weights)


def reading(t, per_rep=None):
    lo, hi = t['ci95']
    signs = None if per_rep is None else [float(x) for x in per_rep]
    if lo > 0 and (signs is None or all(x > 0 for x in signs)):
        return 'established above 0'
    if hi < 0 and (signs is None or all(x < 0 for x in signs)):
        return 'established below 0'
    return 'level (not established)'


def s2x_raw():
    with np.load(S2X_LATENT) as z:
        return z['z'].astype(np.float64)


_CTX = {}


def wot_arrays(X):
    """The OT fate baseline's ot_one for LARRY (variant wot) on the given representation X (its LARRY branch,
    unchanged)."""
    Mm = M()
    diag, ef = Mm['diag'], Mm['ef']
    if not _CTX:
        _CTX['ctx'] = diag.Context()
        _CTX['g'] = _CTX['ctx'].growth()
        _CTX['evs'] = ef.load_evalsets()[0]
    ctx, g, evs = _CTX['ctx'], _CTX['g'], _CTX['evs']
    ctx.zs = X
    vctx = ef.val_context(ctx, evs)
    vctx.zs = X
    params = diag.PARAMETERS['wot']
    test, _ = diag.wot(ctx, g, diag.SEED, diag.SEED + 1, params)
    val, _ = diag.wot(vctx, g, diag.SEED, diag.SEED + 1, params)
    return {'test_t4': test['t4'], 'test_t6': test['t6'], 'val_t4': val['t4'], 'val_t6': val['t6'],
            'test_source_rows': ctx.ev['source_rows'], 'val_source_rows': evs['val']['source_rows']}


def reference_rows(T):
    """The reference cells of the lineage-label regression at endpoint T: day-2 training cells of clones that are
    neither test nor validation clones with descendants at T (intersection of the two evalsets' ref_rows)."""
    S = P2()
    ev, vv = dict(np.load(S.CF_EVALSET)), dict(np.load(S.EF_VAL))
    tag = f't{int(T)}'
    ref = np.intersect1d(ev[f'ref_rows_{tag}'], vv[f'ref_rows_{tag}'])
    meta = S.metadata()
    split = meta['split'].astype(str).to_numpy()
    tvec = meta['time'].astype(float).to_numpy()
    if not ((split[ref] == 'train').all() and np.isclose(tvec[ref], SOURCE_TIME).all()):
        raise SystemExit('a reference row is not a training-split day-2 cell')
    if set(ev['clone_of'][ref].tolist()) & set(ev['exclusion_clones'].tolist()):
        raise SystemExit('a reference row belongs to a test clone')
    desc = ev[f'desc_{tag}'][ev['clone_of'][ref]].astype(np.float64)
    return ref, desc / desc.sum(1, keepdims=True), ev['clone_of'][ref]


def tier1_reps():
    with np.load(REPS / 'representations.npz') as z:
        return z['scvi128'].astype(np.float32)


def soft_logreg(X, Y, C, seed=0):
    ev3 = importlib.import_module('experiments.fate.lineage_supervised_regression')
    return ev3.soft_logreg(X, Y, C, seed)


def soft_mlp(X, Y, wd, seed=0, hidden=256, epochs=300, lr=1e-3):
    import torch
    torch.manual_seed(seed)
    Xt, Yt = torch.from_numpy(X.astype(np.float32)), torch.from_numpy(Y.astype(np.float32))
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, Y.shape[1]))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        loss = -(Yt * torch.log_softmax(net(Xt), 1)).sum(1).mean()
        loss.backward()
        opt.step()
    net.eval()

    def predict(Z):
        with torch.no_grad():
            return torch.softmax(net(torch.from_numpy(Z.astype(np.float32))), 1).numpy().astype(np.float64)
    return predict, {'final_train_loss': float(loss.item())}


def feature_space(name, T, layer):
    """(rows -> feature matrix lookup, train-split z-scores) of a feature set at endpoint T."""
    S = P2()
    meta = S.metadata()
    split = meta['split'].astype(str).to_numpy()
    if name in ('s2x', 's2xa'):
        if name == 's2x':
            z = tier1_reps()
        else:
            with np.load(S2XA_REP / 'representations.npz') as f:
                z = f['scvi128'].astype(np.float32)
        mu, sd = S.standardization(z, split)
        zs = ((z - mu) / sd).astype(np.float32)
        return lambda rows: zs[rows]
    path = P1 / 'p1a' / 'features' / f'{name}.npz'
    rec = read_json(path.with_suffix('.json'))
    if sha(path) != rec['sha256']:
        raise SystemExit(f'{path} changed')
    with np.load(path) as f:
        rows_all, F = f['rows'], f[f'{layer}_t{int(T)}']
    pos = {int(r): i for i, r in enumerate(rows_all)}
    tr = np.array([i for i, r in enumerate(rows_all) if split[r] == 'train'])
    mu = F[tr].mean(0, keepdims=True)
    sd = np.maximum(F[tr].std(0, keepdims=True), 1e-6)
    Fs = ((F - mu) / sd).astype(np.float32)
    return lambda rows: Fs[[pos[int(r)] for r in rows]]


def fit_probe(kind, Xtr, Y, Xval, v, cf, ef):
    """Fit on (Xtr, Y) over the grid; choose by the validation sources' uncalibrated log score (the rule of the
    lineage-label regression)."""
    grid = []
    for h in (C_GRID if kind == 'LR' else WD_GRID):
        predict, info = soft_logreg(Xtr, Y, h) if kind == 'LR' else soft_mlp(Xtr, Y, h)
        pv = predict(Xval)
        vphat = ef.smooth(pv[v['vsel']['src_index']])
        score = float((v['vw'] * cf.cross_entropy(v['vq'], vphat)).sum())
        grid.append({'h': h, 'val_log_score_raw': score, **info, 'predict': predict})
    best = min(grid, key=lambda g: (g['val_log_score_raw'], -g['h']))
    return best['predict'], [{k: x for k, x in g.items() if k != 'predict'} for g in grid], best['h']
