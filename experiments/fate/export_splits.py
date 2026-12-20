"""Cell-level evaluation splits of the studies, with the per-cell fate scorer's test and calibration units.

The per-cell fate scorer derives its units each time it runs; this script writes them as tables, taking every unit from
the scorer's own objects (``experiments.fate.pipeline`` and ``experiments.fate.scoring``):

  LARRY test units          the test side of the scorer's calibrated evaluation (``CalEval``), equal to the OT fate
                            baseline's ``weinreb_context('first', T)``, for days 6 and 4
  LARRY calibration units   the calibration side of ``CalEval(pool_masks()['partner'])``: validation units, without
                            the technical-duplicate partners of target cells
  CellTag-multi             ``ctx()`` of the CellTag-multi chain (round 1): scored source cells, calibration rows
  training view             ``FATE/out/pool-masks.npz`` and the kept rows of the LARRY training view
  forecasting splits        ``metadata.tsv`` of the study representations the forecasting pipeline reads

Public identifiers come from the source h5ad files (obs) and, for LARRY, the GEO metadata and clone matrix, with
row-by-row checks.  Writes the tables and ``export.json`` (inputs with SHA-256, counts, checks) to the output folder; no
expression values.  The dataset repository holds these tables as ``splits/<study>/cells.tsv``, ``splits/<study>/
clones.tsv`` and ``splits/larry/technical_duplicates.tsv`` (see ``experiments.fate.split_check``).

  python -m experiments.fate.export_splits <output folder>
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from experiments.common import paths
from experiments.fate import pipeline as D

FATE = D.FATE
DYN_REPS = paths.work('forecasting', 'space', 'tier1ws', 'reps', 'n2nxe128')
H5AD = {'weinreb': paths.data('processed', 'larry', 'counts.h5ad'),
        'veres': paths.data('processed', 'veres', 'counts.h5ad'),
        'zesta': paths.data('external', 'zesta', 'spatial_sixtime_slice_stereoseq.h5ad')}
GEO_MTX = paths.data('external', 'larry_geo', 'GSM4185642_stateFate_inVitro_clone_matrix.mtx.gz')
inputs, checks, counts = {}, {}, {}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def note(p):
    inputs[str(p)] = sha(p)
    return p


def check(name, ok):
    checks[name] = bool(ok)
    if not ok:
        raise SystemExit(f'check failed: {name}')


def obs_columns(path, cols):
    """obs columns of an h5ad without anndata (categoricals of both encodings), and the obs index."""
    out = {}
    with h5py.File(note(path), 'r') as f:
        obs = f['obs']
        idx = obs.attrs.get('_index', '_index')
        for c in [idx] + cols:
            g = obs[c]
            if isinstance(g, h5py.Group):
                cats, codes = g['categories'][:], g['codes'][:]
            elif '__categories' in obs and c in obs['__categories']:
                cats, codes = obs['__categories'][c][:], g[:]
            else:
                v = g[:]
                out[c] = np.array([x.decode() if isinstance(x, bytes) else x for x in v], dtype=object) \
                    if v.dtype.kind in 'OSU' else v
                continue
            cats = np.array([x.decode() if isinstance(x, bytes) else x for x in cats], dtype=object)
            out[c] = np.where(codes >= 0, cats[np.maximum(codes, 0)], None)
        out['_index'] = out.pop(idx)
    return out


def write(df, name):
    p = OUT / name
    df.to_csv(p, sep='\t', index=False)
    counts[name] = {'rows': int(len(df)), 'bytes': p.stat().st_size, 'sha256': sha(p)}


def weinreb():
    from scipy.io import mmread
    sc = D.SC()
    c_f = sc.cf()
    DB = sc.DB()
    ev = dict(np.load(note(c_f.OUT / 'evalset.npz')))
    meta = pd.read_csv(note(DB.REP_META), sep='\t')
    n = len(meta)
    check('weinreb benchmark cell_id = row', np.array_equal(meta['cell_id'].to_numpy(), np.arange(n)))
    obs = obs_columns(H5AD['weinreb'], ['Library', 'Cell barcode', 'Time point', 'cell_type'])
    check('weinreb h5ad rows = benchmark rows', len(obs['_index']) == n)
    check('weinreb benchmark time = h5ad Time point', np.allclose(meta['time'].to_numpy(float), obs['Time point'].astype(float)))
    check('weinreb benchmark cell_type = h5ad cell_type', np.array_equal(meta['cell_type'].astype(str).to_numpy(),
                                                                        obs['cell_type'].astype(str)))
    geo_meta_path = DB.GEO_FILES['metadata.txt.gz']
    geo = pd.read_csv(note(geo_meta_path), sep='\t')
    check('weinreb GEO metadata rows = h5ad rows', len(geo) == n)
    check('weinreb GEO Library and Cell barcode = h5ad obs, row by row',
          np.array_equal(geo['Library'].astype(str).to_numpy(), obs['Library'].astype(str))
          and np.array_equal(geo['Cell barcode'].astype(str).to_numpy(), obs['Cell barcode'].astype(str)))
    mtx = mmread(str(note(GEO_MTX))).tocsr()
    per = np.diff(mtx.indptr)
    check('weinreb at most one clone per cell', per.max() <= 1)
    clone = np.full(mtx.shape[0], -1, dtype=np.int64)
    clone[np.repeat(np.arange(mtx.shape[0]), per)] = mtx.indices
    check('weinreb evaluation clone_of = GEO clone matrix column', np.array_equal(ev['clone_of'], clone))
    pm = D.pool_masks()
    inputs[str(FATE / 'out' / 'pool-masks.npz')] = sha(FATE / 'out' / 'pool-masks.npz')
    kept = np.load(note(FATE / 'W' / 'reps' / 'weinrebs2xex' / 'kept_rows.npy'))
    view = pd.read_csv(note(FATE / 'W' / 'reps' / 'weinrebs2xex' / 'metadata.tsv'), sep='\t')
    check('weinreb view metadata = benchmark rows at kept_rows', np.array_equal(view['cell_id'].to_numpy(), kept)
          and np.array_equal(view['split'].to_numpy(), meta['split'].to_numpy()[kept]))
    partner = pm['partner']
    in_view = np.zeros(n, dtype=bool)
    in_view[kept] = True
    # pool masks: target = test-split cells and cells of the exclusion clones; in_x = cells of the exclusion clones;
    # partner = technical-duplicate partners of target cells; drop = the train / validation cells of in_x or partner
    check('weinreb removed rows = pool mask drop', np.array_equal(~in_view, pm['drop']))
    check('weinreb removed rows are train or validation cells', np.isin(meta['split'].to_numpy()[~in_view], ['train', 'val']).all())
    check('weinreb drop = (in_x or partner) outside the test split',
          np.array_equal(pm['drop'], (pm['in_x'] | partner) & (meta['split'].to_numpy() != 'test')))
    status = np.where(in_view, 'kept', np.where(pm['in_x'], 'removed: excluded clone', 'removed: technical-duplicate partner'))
    counts['weinreb_mask_keys'] = {k: [list(v.shape), str(v.dtype), int(v.sum()) if v.dtype == bool else None]
                                   for k, v in pm.items()}
    # forecasting: the forecasting pipeline's LARRY representation has the same rows and splits as the training view
    dyn = pd.read_csv(note(DYN_REPS / 'weinreb' / 'metadata.tsv'), sep='\t')
    check('weinreb forecasting rows and splits = training view', np.array_equal(dyn['cell_id'].to_numpy(), kept)
          and np.array_equal(dyn['split'].to_numpy(), view['split'].to_numpy()))
    # fate units
    cal = sc.CalEval(partner)
    Dm = sc.ro().D()
    units, test_src, cal_src = [], {}, {}
    val = cal.E.val
    for T in (6.0, 4.0):
        c, cv = cal.ctx(T)
        ctest = Dm.weinreb_context('first', T)
        check(f'weinreb day {int(T)} CalEval test side = diag weinreb_context',
              np.array_equal(c['sel']['src_index'], ctest['sel']['src_index']))
        s_idx = np.asarray(c['sel']['src_index'])
        rows, scl = ev['source_rows'][s_idx], ev['source_clone'][s_idx]
        clones = np.asarray(c['sel']['clones'])
        check(f'weinreb day {int(T)} test sources lie in their clones', set(scl.tolist()) == set(clones.tolist())
              and np.array_equal(clone[rows], scl))
        check(f'weinreb day {int(T)} test sources are day-2 test-split cells',
              (meta['split'].to_numpy()[rows] == 'test').all() and np.allclose(meta['time'].to_numpy()[rows], 2.0))
        v_idx = np.asarray(cv['vsrc_index'])
        vrows, vcl = val['source_rows'][v_idx], val['source_clone'][v_idx]
        vunits = np.asarray(cv['vclones'])
        # the calibration side counts validation units of the calibration evaluation set (5,906; each lies in one GEO
        # clone, a few GEO clones hold two units): map every unit to its GEO clone through its cells
        uc = {}
        for u, k in zip(val['clone_of'][val['clone_of'] >= 0], clone[val['clone_of'] >= 0]):
            if uc.setdefault(int(u), int(k)) != int(k):
                raise SystemExit(f'validation unit {u} spans two GEO clones')
        check(f'weinreb day {int(T)} calibration sources lie in their units', np.array_equal(val['clone_of'][vrows], vcl)
              and set(vcl.tolist()) == set(vunits.tolist()))
        vclones = np.array([uc[int(u)] for u in vunits], dtype=np.int64)
        check(f'weinreb day {int(T)} calibration unit -> GEO clone = clone of its sources',
              all(uc[int(u)] == int(k) for u, k in zip(vcl, clone[vrows])))
        check(f'weinreb day {int(T)} calibration sources are day-2 validation cells kept in the view',
              (meta['split'].to_numpy()[vrows] == 'val').all() and np.allclose(meta['time'].to_numpy()[vrows], 2.0)
              and in_view[vrows].all())
        check(f'weinreb day {int(T)} test and calibration clones disjoint', not set(clones.tolist()) & set(vclones.tolist()))
        for k in clones:
            units.append({'day': int(T), 'role': 'test', 'clone': int(k), 'validation_unit': '',
                          'n_source_cells': int((clone[rows] == k).sum())})
        for u, k in zip(vunits, vclones):
            units.append({'day': int(T), 'role': 'calibration', 'clone': int(k), 'validation_unit': int(u),
                          'n_source_cells': int((vcl == u).sum())})
        test_src[T], cal_src[T] = rows, vrows
        counts[f'weinreb_day{int(T)}'] = {'test_clones': int(len(clones)), 'test_sources': int(len(rows)),
                                          'calibration_units': int(len(vunits)),
                                          'calibration_geo_clones': int(len(set(vclones.tolist()))),
                                          'calibration_sources': int(len(vrows))}

    def days(src):
        lab = np.full(n, '', dtype=object)
        for T in (6.0, 4.0):
            m = np.zeros(n, dtype=bool)
            m[src[T]] = True
            lab = np.where(m, np.where(lab == '', str(int(T)), lab + ',' + str(int(T))), lab)
        return lab
    split = meta['split'].map({'train': 'train', 'val': 'validation', 'test': 'test'}).to_numpy()
    write(pd.DataFrame({'geo_row': np.arange(n), 'library': obs['Library'], 'cell_barcode': obs['Cell barcode'],
                        'day': meta['time'].to_numpy(float), 'clone': clone, 'split': split, 'training_view': status,
                        'test_source_for_day': days(test_src), 'calibration_source_for_day': days(cal_src)}),
          'weinreb-cells.tsv')
    write(pd.DataFrame(units), 'weinreb-fate-units.tsv')
    # the duplicate pairs behind the partner removal: same-library-group, same-barcode pairs of the technical-duplicate
    # step (pairs.npz category 0, LARRY) with a target member (test-split cell or cell of an exclusion clone), as
    # targets_and_partners builds them
    pairs = dict(np.load(note(DB.OUT / 'pairs.npz')))
    pi, pj, cat = pairs['i'].astype(np.int64), pairs['j'].astype(np.int64), pairs['cat']
    target = pm['target']
    used = (cat == 0) & (target[pi] | target[pj])
    re = np.zeros(n, dtype=bool)
    re[pi[(cat == 0) & target[pj]]] = True
    re[pj[(cat == 0) & target[pi]]] = True
    check('weinreb partner mask = members of W pairs with a target partner', np.array_equal(re, partner))
    counts['weinreb_w_pairs_with_target'] = int(used.sum())
    pdf = pd.DataFrame({'geo_row_a': pi[used], 'geo_row_b': pj[used], 'clone_a': clone[pi[used]], 'clone_b': clone[pj[used]],
                        'library_a': obs['Library'][pi[used]], 'cell_barcode_a': obs['Cell barcode'][pi[used]],
                        'library_b': obs['Library'][pj[used]], 'cell_barcode_b': obs['Cell barcode'][pj[used]]})
    write(pdf, 'weinreb-duplicate-pairs.tsv')


def celltag():
    ct = D.CT(1)
    cc = ct.ctx()
    t = cc['task']
    meta_path = FATE / 'C' / 'reps' / 'celltags2xe' / 'metadata.tsv'
    meta = pd.read_csv(note(meta_path), sep='\t', dtype=str, keep_default_na=False)
    n = len(meta)
    src = np.load(note(FATE / 'C' / 'out' / 'c-sources.npz'))
    check('celltag sources file = task eval rows', np.array_equal(src['eval_rows'], t.eval_rows)
          and np.array_equal(src['cal_rows'], cc['cal']['rows']))
    counts['celltag_ctx_keys'] = sorted(cc.keys())
    counts['celltag_cal_keys'] = sorted(cc['cal'].keys())
    sel = np.asarray(cc['src'])
    test_rows = np.asarray(t.eval_rows)[sel]
    clone = meta['clone'].to_numpy()
    cs = meta['clone_split'].to_numpy()
    check('celltag scored sources lie in test clones', (cs[test_rows] == 'test').all() and (clone[test_rows] != '').all())
    tclones = np.unique(clone[test_rows])
    check('celltag test clones = 115', len(tclones) == int(cc['n']))
    cal_rows = np.asarray(cc['cal']['rows'])
    cal_cl = np.unique(clone[cal_rows]) if (clone[cal_rows] != '').all() else None
    check('celltag calibration rows have clones outside the test clones', cal_cl is not None
          and not set(cal_cl.tolist()) & set(tclones.tolist()))
    counts['celltag'] = {'cells': int(n), 'eval_sources': int(len(t.eval_rows)), 'scored_sources': int(len(test_rows)),
                         'test_clones': int(len(tclones)), 'calibration_sources': int(len(cal_rows)),
                         'calibration_clones': int(len(cal_cl)),
                         'calibration_clone_split': {k: int(v) for k, v in zip(*np.unique(cs[cal_rows], return_counts=True))}}
    role_t = np.zeros(n, dtype=bool)
    role_t[test_rows] = True
    role_c = np.zeros(n, dtype=bool)
    role_c[cal_rows] = True
    split = meta['split'].map({'train': 'train', 'val': 'validation', 'test': 'test'}).to_numpy()
    write(pd.DataFrame({'cell_id': meta['cell_id'], 'day': meta['time'].astype(float), 'sample': meta['sample'],
                        'split': split, 'clone': clone, 'clone_split': cs,
                        'test_source_day21': np.where(role_t, 'yes', ''),
                        'calibration_source_day21': np.where(role_c, 'yes', '')}), 'celltag-multi-cells.tsv')
    units = [{'day': 21, 'role': 'test', 'clone': k, 'n_source_cells': int((clone[test_rows] == k).sum())} for k in tclones]
    units += [{'day': 21, 'role': 'calibration', 'clone': k, 'n_source_cells': int((clone[cal_rows] == k).sum())}
              for k in cal_cl]
    write(pd.DataFrame(units), 'celltag-multi-fate-units.tsv')


def veres():
    meta = pd.read_csv(note(DYN_REPS / 'veres' / 'metadata.tsv'), sep='\t')
    n = len(meta)
    obs = obs_columns(H5AD['veres'], ['# library.barcode', 'Time point', 'cell_type'])
    check('veres cell_id = row = h5ad row', np.array_equal(meta['cell_id'].to_numpy(), np.arange(n))
          and len(obs['_index']) == n)
    check('veres time and cell_type = h5ad', np.allclose(meta['time'].to_numpy(float), obs['Time point'].astype(float))
          and np.array_equal(meta['cell_type'].astype(str).to_numpy(), obs['cell_type'].astype(str)))
    split = meta['split'].map({'train': 'train', 'val': 'validation', 'test': 'test'}).to_numpy()
    counts['veres'] = {k: int(v) for k, v in zip(*np.unique(split.astype(str), return_counts=True))}
    write(pd.DataFrame({'row': np.arange(n), 'library_barcode': obs['# library.barcode'],
                        'day': meta['time'].to_numpy(float), 'split': split}), 'veres-cells.tsv')


def zesta():
    meta = pd.read_csv(note(DYN_REPS / 'zestaspatial' / 'metadata.tsv'), sep='\t')
    n = len(meta)
    obs = obs_columns(H5AD['zesta'], ['slice', 'time', 'spatial_x', 'spatial_y', 'orig.ident'])
    n_h5 = len(obs['_index'])
    counts['zesta_h5ad_rows'] = int(n_h5)
    ids = meta['cell_id'].to_numpy()
    check('zesta cell_id indexes h5ad rows', ids.min() >= 0 and ids.max() < n_h5 and len(np.unique(ids)) == n)
    check('zesta slice, time and coordinates = h5ad at cell_id',
          np.array_equal(meta['slice'].astype(str).to_numpy(), obs['slice'][ids].astype(str))
          and np.allclose(meta['spatial_x'].to_numpy(float), obs['spatial_x'][ids].astype(float))
          and np.allclose(meta['spatial_y'].to_numpy(float), obs['spatial_y'][ids].astype(float)))
    split = meta['split'].map({'train': 'train', 'val': 'validation', 'test': 'test'}).to_numpy()
    counts['zesta'] = {k: int(v) for k, v in zip(*np.unique(split.astype(str), return_counts=True))}
    counts['zesta_time_h5ad_vs_meta_example'] = [str(obs['time'][ids[0]]), float(meta['time'].iloc[0])]
    write(pd.DataFrame({'h5ad_row': ids, 'bin_id': obs['_index'][ids], 'sample': obs['orig.ident'][ids],
                        'slice': meta['slice'], 'hpf': meta['time'].to_numpy(float), 'split': split}),
          'zesta-bins.tsv')


if __name__ == '__main__':
    OUT = Path(sys.argv[1])
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (weinreb, celltag, veres, zesta):
        f()
        print(f.__name__, 'done', flush=True)
    rec = {'script': 'experiments.fate.export_splits', 'runtime': str(paths.repo()),
           'runtime_head': D.git_head(paths.repo()), 'inputs_sha256': inputs, 'checks': checks, 'counts': counts}
    (OUT / 'export.json').write_text(json.dumps(rec, indent=1) + '\n')
    print(json.dumps({'checks': len(checks), 'all_pass': all(checks.values()), 'counts': counts}, indent=1)[:6000])
