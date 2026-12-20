"""CPU computations behind the LARRY fate figures, used as a library by the fate figure code.

The fate figure code loads this module once per coordinate space and points its readers (``WF``, ``AV1``, ``FP``) at
that space before calling its functions:

  row_arrays, sample_arrays   six-class fractions and the 64 samples per source of each compared row
  spring_and_order            SPRING coordinates of every LARRY cell in metadata order, checked row by row against the
                              metadata (cell type and time point)
  cd34_arrays, cd34_smooth    Cd34 expression (stored value and log1p CP10k) and the smoothed Cd34-high day-2 region
  clone_weights, r_block,     clone-bootstrap Pearson r of each row's predicted neutrophil share against the clonal
  contrasts                   truth, and the paired differences between rows
  stage_t2                    the per-source table of the SPRING fate map (coordinates, truth, every row's prediction)
  choose_examples             the fixed rules that choose bipotent and unipotent example sources from clone counts

``bound`` and ``verify`` check a recorded input binding; the fate figure code replaces both with its own before it
calls ``stage_t2``.  CPU only; nothing is trained or sampled.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import git_head, npz, now, read_json, sha

WORK = paths.repo()
ROOT = Path(os.environ.get('FIGCPU_ROOT', str(paths.work('figure_cpu_analyses'))))
OUT = ROOT / 'out'
PLAN_PATH = paths.data('readings', 'figure_cpu_analyses', 'plan.json')
BINDING = ROOT / 'binding.json'
SEEDS = (0, 1, 2)
N_BOOT, BOOT_SEED = 2000, 20260924                 # clone-fate bootstrap defaults (the scorer's resamples)
K = 64

WF_S2XA = paths.work('self_coupling_core', 's2xa')
EV3_FATE = paths.work('sde_baselines', 's2xa', 'fate')
EV3_BASE = paths.work('sde_baselines', 's2xa', 'encv2', 'p2', 'baselines', 's2xa')
EV3 = {'OT-CFM': ('otcfm', 'otcfm-adj'), 'PRESCIENT': ('prescient', 'prescient'), 'PI-SDE': ('pisde', 'pisde')}
ASSIGN = paths.work('per_cell_scoring')
COSPAR = paths.work('cospar')
SCD = paths.work('scdiffeq', 'a2')
ORTHOLOG = paths.data('processed', 'larry', 'counts.h5ad')

BASELINES = ('OT-CFM', 'PRESCIENT', 'PI-SDE', 'scDiffEq')
T1_ROWS = BASELINES + ('CoSpar-SPD', 'WOT', 'D1-r2')
COMPARATORS = ('D1-r2', 'WOT')


def log(msg):
    print(f'[figure-cpu {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value, exist_ok=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not exist_ok and path.exists():
        raise SystemExit(f'{path} exists')
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def env():
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'threads': os.environ.get('OMP_NUM_THREADS'), 'runtime': str(WORK), 'runtime_head': git_head(WORK),
           'core_head': git_head(WORK / 'src' / 'cellworldmodel'), 'script_sha256': sha(Path(__file__).resolve()),
           'slurm_job': os.environ.get('SLURM_JOB_ID')}
    for mod in ('scipy', 'sklearn', 'umap', 'matplotlib'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # noqa: BLE001
            out[mod] = None
    return out


def ci(boot):
    boot = np.asarray(boot, dtype=np.float64)
    return [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]


# ------------------------------------------------------------------------------------------------ reused modules

_M = {}


def WF():
    """The self-coupling core module in its default space (read only: readers, classifier, WOT chain, metadata)."""
    if 'wf' not in _M:
        space = os.environ.setdefault('CWM_WOTFREE_SPACE', 's2xa')
        if space != 's2xa' or 'CWM_WOTFREE_ROOT' in os.environ:
            raise SystemExit('the self-coupling core must read its own workspace in its default space')
        from experiments.self_coupling import core
        _M['wf'] = core
    return _M['wf']


def AV1():
    if 'av' not in _M:
        if 'ASSIGN_ROOT' in os.environ:
            raise SystemExit('ASSIGN_ROOT must be unset: the per-cell scoring step is read from its own workspace')
        from experiments.fate import per_cell_scoring
        _M['av'] = per_cell_scoring
    return _M['av']


def CS1():
    """The CoSpar scoring module (its cell sets and CoSpar fate arrays; its own binding is checked on every read)."""
    if 'cs' not in _M:
        if 'COSPAR_ROOT' in os.environ:
            raise SystemExit('COSPAR_ROOT must be unset: the CoSpar scoring step is read from its own workspace')
        from experiments.baselines import cospar_scoring
        _M['cs'] = cospar_scoring
    return _M['cs']


def FP():
    """The population scoring helpers (table1_context, load_cloud, the joint scoring arm paths)."""
    if 'fp' not in _M:
        if 'FIGPREP_ROOT' in os.environ:
            raise SystemExit('FIGPREP_ROOT must be unset: the scoring helpers read their own workspace')
        from experiments.analyses import figure_numbers
        _M['fp'] = figure_numbers
    return _M['fp']


def cf():
    return WF().M()['cf']


# ------------------------------------------------------------------------------------------------ inputs


def ev3_fate64(name, s):
    return EV3_BASE / EV3[name][1] / 'weinreb' / f'seed{s}' / 'fate64' / 'fate64.npz'


def bound():
    rec = read_json(BINDING)
    if sha(PLAN_PATH) != rec['plan_sha256']:
        raise SystemExit('plan.json changed after binding')
    return rec


def verify(prefixes=None):
    rec = bound()['inputs']
    keys = [k for k in rec if prefixes is None or any(k.startswith(p) for p in prefixes)]
    for k in keys:
        if sha(rec[k]['path']) != rec[k]['sha256']:
            raise SystemExit(f'input {k} changed after binding: {rec[k]["path"]}')
    return {k: rec[k]['sha256'] for k in keys}


# ------------------------------------------------------------------------------------------------ shared readers


def row_arrays(name):
    """[(seed, arrays)]: the six-class fractions test_t4 / test_t6 (and val) of the 939 exported test sources."""
    A = AV1()
    if name in EV3 or name in ('WOT', 'D1-r2'):
        return A.row_arrays(name)
    if name == 'scDiffEq':
        return [(s, A.fate_keys(npz(SCD / 'out' / 'fate' / f'best-s{s}-fate.npz'))) for s in SEEDS]
    if name == 'CoSpar-SPD':
        a, _ = CS1().cospar_arrays(name)
        return [(None, a)]
    raise SystemExit(f'unknown row {name}')


def evalset():
    return npz(cf().OUT / 'evalset.npz')


def spring_and_order():
    """SPRING coordinates of every LARRY cell in the metadata order, and the order check: the h5ad's cell types and time
    points equal the metadata row by row."""
    import h5py
    meta = WF().metadata()

    def col(g):
        if isinstance(g, h5py.Group):
            cats = np.array([c.decode() if isinstance(c, bytes) else c for c in g['categories'][:]])
            return cats[g['codes'][:]]
        v = g[:]
        return np.array([x.decode() if isinstance(x, bytes) else x for x in v])

    with h5py.File(ORTHOLOG, 'r') as f:
        sp = np.stack([f['obs']['SPRING-x'][:], f['obs']['SPRING-y'][:]], 1).astype(np.float64)
        ctype = col(f['obs']['cell_type'])
        tp = col(f['obs']['timepoint']).astype(float)
    gate = {'n_rows': int(len(sp)), 'metadata_rows': int(len(meta)),
            'cell_type_equal': bool(len(sp) == len(meta) and np.array_equal(ctype, meta['cell_type'].astype(str).to_numpy())),
            'time_equal': bool(len(sp) == len(meta) and np.allclose(tp, meta['time'].astype(float).to_numpy()))}
    gate['pass'] = gate['cell_type_equal'] and gate['time_equal']
    if not gate['pass']:
        raise SystemExit(f'cell order check failed: {gate}')
    return sp, gate


def cd34_arrays(chunk=5000):
    """Cd34 of every cell from the h5ad's CSR in row chunks: the stored normalized value and log1p(CP10k) of it (the
    normalization of the self-coupling core's expression reader)."""
    import h5py
    with h5py.File(ORTHOLOG, 'r') as f:
        names = [v.decode() if isinstance(v, bytes) else v for v in f['var']['_index'][:]]
        j = names.index('Cd34')
        indptr = f['X']['indptr'][:]
        n = len(indptr) - 1
        val = np.zeros(n, dtype=np.float64)
        total = np.zeros(n, dtype=np.float64)
        for a in range(0, n, chunk):
            b = min(n, a + chunk)
            lo, hi = indptr[a], indptr[b]
            idx = f['X']['indices'][lo:hi]
            dat = f['X']['data'][lo:hi].astype(np.float64)
            rowid = np.repeat(np.arange(a, b), np.diff(indptr[a:b + 1]))
            np.add.at(total, rowid, dat)
            hit = idx == j
            val[rowid[hit]] = dat[hit]
    scale = np.divide(1e4, total, out=np.zeros_like(total), where=total > 0)
    return {'norm': val, 'log': np.log1p(val * scale), 'detected': val > 0, 'gene_index': j}


def cd34_smooth(sp, cd, t, k=20):
    """Mean log1p(CP10k) Cd34 over each day-2 cell and its k nearest day-2 neighbours on the SPRING layout; the top
    share equal to the day-2 detection rate is the Cd34-high region."""
    from sklearn.neighbors import NearestNeighbors
    d2 = np.where(np.isclose(t, 2.0))[0]
    nn = NearestNeighbors(n_neighbors=k + 1).fit(sp[d2])
    idx = nn.kneighbors(sp[d2], return_distance=False)
    sm = np.full(len(t), np.nan)
    sm[d2] = cd['log'][d2][idx].mean(1)
    rate = float(cd['detected'][d2].mean())
    thr = float(np.quantile(sm[d2], 1.0 - rate))
    high = np.zeros(len(t), dtype=bool)
    high[d2] = sm[d2] >= thr
    return sm, high, {'k': k, 'day2_detection_rate': rate, 'threshold': thr, 'n_day2': int(len(d2)),
                      'n_day2_high': int(high[d2].sum())}


# ------------------------------------------------------------------------------------------------ Pearson r per row


def clone_weights(clones):
    """Per-cell multiplicities of the clone bootstrap (bootstrap_weights of the clone-fate metrics, seed 20260924)."""
    u, pos = np.unique(clones, return_inverse=True)
    return cf().bootstrap_weights(len(u), N_BOOT, BOOT_SEED)[:, pos], int(len(u))


def r_block(scores, idx, y, Wb):
    """{row: (per-seed r, seed-mean bootstrap r)} on cells idx with truth y and resample weights Wb."""
    c_f = cf()
    out = {}
    for name, sc in scores.items():
        per = {s: float(c_f.weighted_pearson(x[idx], y, np.ones(len(idx)))[0]) for s, x in sc.items()}
        boot = np.mean([c_f.weighted_pearson(x[idx], y, Wb) for x in sc.values()], 0)
        out[name] = (per, boot)
    return out


def contrasts(block, rows, refs):
    A = AV1()
    out = {}
    for Y in refs:
        for X in rows:
            if X == Y or X not in block or Y not in block:
                continue
            py, by = block[Y]
            px, bx = block[X]
            est = float(np.mean(list(py.values())) - np.mean(list(px.values())))
            lo, hi = ci(by - bx)
            pairs = A.pair_seeds(list(py), list(px))
            multi = pairs != [(None, None)]
            ps = [float(py[a] - px[b]) for a, b in pairs]
            out[f'{Y} - {X}'] = {'difference': est, 'ci95': [lo, hi], 'per_seed': ps,
                                 'reading': A.reading(lo, hi, ps if multi else None)}
    return out


# ------------------------------------------------------------------------------------------------ SPRING fate map table


def stage_t2():
    """Per-source table of the SPRING fate map: fig3a-cells.csv (coordinates, Cd34, relatives, clonal truth and every
    row's predicted neutrophil share, per seed and averaged), fig3a-background.npz (day-2 SPRING background) and t2.json
    (zoom window, counts, Pearson r of each frame); reads the outputs of the Pearson-r step in OUT."""
    rec = bound()
    verify(['cf:', 'ortholog', 'wf:metadata'])
    t1 = read_json(OUT / 't1.json')
    z = npz(OUT / 't1-cells.npz')
    ev = evalset()
    meta = WF().metadata()
    t = meta['time'].astype(float).to_numpy()
    sp, _ = spring_and_order()
    src, sclone, truth = z['src'], z['clone'], z['truth']
    fine = ev['fine_label']
    c_f = cf()
    NEU_I, MO_I = c_f.CELLTYPES.index('Neutrophil'), c_f.CELLTYPES.index('Monocyte')
    n_neu = ev['desc_fine_t4'][sclone, NEU_I] + ev['desc_fine_t6'][sclone, NEU_I]
    n_mo = ev['desc_fine_t4'][sclone, MO_I] + ev['desc_fine_t6'][sclone, MO_I]
    fin = np.isfinite(truth)
    det = z['cd34_norm'] > 0
    c = WF().D().weinreb_context('first', 6.0)
    in168 = np.zeros(len(src), dtype=bool)
    tr = truth[c['sel']['src_index']]
    in168[c['sel']['src_index'][np.isfinite(tr)]] = True
    cols = ['source_pos', 'row', 'clone', 'spring_x', 'spring_y', 'cd34_norm', 'cd34_detected', 'cd34_smooth',
            'cd34_smooth_high', 'n_neu_relatives_d4d6', 'n_mo_relatives_d4d6', 'truth_neu_share', 'in_all', 'in_cd34',
            'in_paper168']
    score_keys = {}
    for k in z:
        if k.startswith('score|'):
            _, name, s = k.split('|')
            score_keys.setdefault(name, []).append((s, k))
    for name in T1_ROWS:
        cols.append(f'{name}_neu')
        cols += [f'{name}_neu_s{s}' for s, _ in score_keys[name] if s != 'None']
    path = OUT / 'fig3a-cells.csv'
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(len(src)):
            r = src[i]
            row = [i, int(r), int(sclone[i]), f'{sp[r, 0]:.3f}', f'{sp[r, 1]:.3f}', f'{z["cd34_norm"][i]:.5g}',
                   int(det[i]), f'{z["cd34_smooth"][i]:.5g}', int(z['cd34_high'][i]), int(n_neu[i]), int(n_mo[i]),
                   f'{truth[i]:.6f}' if fin[i] else '', int(fin[i]), int(fin[i] and det[i]), int(in168[i])]
            for name in T1_ROWS:
                vals = [z[k][i] for _, k in score_keys[name]]
                row.append(f'{np.mean(vals):.6f}')
                row += [f'{z[k][i]:.6f}' for s, k in score_keys[name] if s != 'None']
            w.writerow(row)
    d2 = np.where(np.isclose(t, 2.0))[0]
    np.savez_compressed(OUT / 'fig3a-background.npz', day2_rows=d2.astype(np.int32),
                        day2_spring=sp[d2].astype(np.float32))
    cd = np.where(fin & det)[0]
    q = {ax: np.quantile(sp[src[cd], ax], [0.025, 0.975]) for ax in (0, 1)}
    zoom = {}
    for ax, name in ((0, 'x'), (1, 'y')):
        lo, hi = q[ax]
        pad = 0.1 * (hi - lo)
        zoom[name] = [float(lo - pad), float(hi + pad)]
    out = {'utc': now(), 'plan_sha256': rec['plan_sha256'], 'csv': str(path), 'csv_sha256': sha(path),
           'background_sha256': sha(OUT / 'fig3a-background.npz'), 'columns': cols, 'zoom': zoom,
           'n': {'sources': int(len(src)), 'all': int(fin.sum()), 'cd34': int(len(cd)), 'day2_background': int(len(d2))},
           'r_in_frames': {key: {name: t1['larry'][key]['rows'][name]['r'] for name in T1_ROWS} for key in ('all', 'cd34')},
           'environment': env()}
    write_json(OUT / 't2.json', out)
    log(f't2 written: {path.name} ({len(src)} rows), zoom {zoom}')


# ------------------------------------------------------------------------------------------------ example sources


def choose_examples(ev, sel_index, src, sclone):
    """The fixed rules: bipotent and unipotent day-2 sources among the 250 day-6 analysis sources (clone counts only).
    """
    c_f = cf()
    NEU_I, MO_I = c_f.CELLTYPES.index('Neutrophil'), c_f.CELLTYPES.index('Monocyte')
    comp = ev['desc_fine_t4'] + ev['desc_fine_t6']
    mature = [i for i, n in enumerate(c_f.CELLTYPES) if n != 'Undifferentiated']
    cand = []
    for i in sel_index:
        cl = int(sclone[i])
        neu, mo = int(comp[cl, NEU_I]), int(comp[cl, MO_I])
        mat = int(comp[cl, mature].sum())
        cand.append({'source_pos': int(i), 'row': int(src[i]), 'clone': cl, 'neu': neu, 'mo': mo, 'mature': mat,
                     'undifferentiated': int(comp[cl, c_f.CELLTYPES.index('Undifferentiated')])})
    bip = [d for d in cand if d['neu'] >= 1 and d['mo'] >= 1 and 0.25 <= d['neu'] / (d['neu'] + d['mo']) <= 0.75
           and (d['neu'] + d['mo']) >= 0.9 * d['mature']]
    uni = [d for d in cand if d['mature'] >= 1 and (d['neu'] == d['mature'] or d['mo'] == d['mature'])]

    def ranked(lst, key):
        seen, out = set(), []
        for d in sorted(lst, key=key):
            if d['clone'] in seen:
                continue
            seen.add(d['clone'])
            out.append(d)
        return out

    rb = ranked(bip, lambda d: (-(d['neu'] + d['mo']), d['row']))
    ru = ranked(uni, lambda d: (-d['mature'], d['row']))
    if not rb or not ru:
        raise SystemExit('a rule selects no source')
    return {'bipotent': rb[:3], 'unipotent': ru[:3], 'n_candidates': len(cand), 'n_bipotent': len(rb),
            'n_unipotent': len(ru)}


def sample_arrays(name, s=0):
    """(test rows, day-4 samples, day-6 samples) of a sampled row, (939, 64, 128) each."""
    if name in EV3:
        z = npz(ev3_fate64(name, s))
        r, a4, a6 = z['test_rows'], z['test_t4'], z['test_t6']
    elif name == 'D1-r2':
        z = npz(WF_S2XA / 'exports' / f'D1-r2-s{s}' / 'fate64.npz')
        r, a4, a6 = z['test_rows'], z['test_t4'], z['test_t6']
    elif name == 'scDiffEq':
        z = npz(SCD / 'runs' / f'seed{s}' / 'samples-best.npz')
        r, a4, a6 = z['fate_test_rows'], z['fate_test_t4'], z['fate_test_t6']
    else:
        raise SystemExit(name)
    n = len(r)
    return r, a4.reshape(n, K, -1), a6.reshape(n, K, -1)


