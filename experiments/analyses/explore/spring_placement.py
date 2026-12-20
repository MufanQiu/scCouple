"""Placement of generated samples on the LARRY SPRING layout (map analyses A and C of the main chain).

1. Rebuild the classifier's reference set and z-scoring (see spring_inputs) from the inputs and check them: metadata
   sha256, representations sha256 (build.json), SPRING row order (the SPRING h5ad's cell types and time points equal
   the metadata row by row, as figure_cpu_analyses.spring_and_order), pool-masks sha256 (view.json), 84,219 reference
   cells, and equality with the training rows of the fate pipeline's training view (kept_rows.npy).
2. Check A: re-place round 2 of the main chain (seed 0) for the 250 day-6 scored sources at days 4 and 6 and compare
   the nearest reference rows with fig3c-points-all.csv.gz (the fate figure's placements, copied from the main-chain
   exports); pass at >= 99.9% of the 32,000 samples. Stop if it fails.
3. Place round 0 (seed 0) for the same 250 sources -> out/A_round0_points.csv.gz (the same column format; fine and
   coarse labels from the saved round-0 labels).
4. Question C: place all 939 x 64 seed-0 samples of round 0, round 2, PRESCIENT, PI-SDE, OT-CFM at days 4 and 6
   -> out/C_placed.npz (nearest reference row and distance per sample). PRESCIENT, PI-SDE and OT-CFM placements of the
   250 sources are also compared with the fate figure's points (provenance of the files read).
5. out/cells.npz: SPRING, time, split and coarse class of every Weinreb cell, and the reference rows (for plots).
"""
import gzip
import csv
import os
import time

import numpy as np
import pandas as pd

from experiments.analyses.explore.spring_inputs import (CELLTYPES, CLASSES, FINE_TO_COARSE, INP, K, LABELS, META_SHA,
                                                         N_REF, ORTHOLOG, OUT, REP_FULL, F, TAB, VIEW, load_fate64,
                                                         read_json, sha, write_json)


def log(msg):
    print(f'[place {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def spring_and_gate(meta):
    import h5py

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
    return sp, gate


def main():
    from sklearn.neighbors import NearestNeighbors
    import sklearn
    t0 = time.time()
    checks = {'env': {'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__,
                      'threads': os.environ.get('OMP_NUM_THREADS'), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
                      'host': os.uname().nodename}}
    meta_path = REP_FULL / 'metadata.tsv'
    checks['metadata_sha256_ok'] = sha(meta_path) == META_SHA
    meta = pd.read_csv(meta_path, sep='\t')
    split = meta['split'].astype(str).to_numpy()
    t = meta['time'].astype(float).to_numpy()
    names = meta['cell_type'].astype(str).to_numpy()
    build = read_json(REP_FULL / 'build.json')
    rep_path = REP_FULL / 'representations.npz'
    checks['representations_sha256_ok'] = sha(rep_path) == build['representations_sha256']
    checks['build_metadata_sha256_ok'] = build['metadata_sha256'] == META_SHA
    with np.load(rep_path) as z:
        Z = z['scvi128'].astype(np.float32)
    sp, gate_order = spring_and_gate(meta)
    checks['GT_order'] = gate_order
    view = read_json(F / 'out' / 'view.json')
    checks['pool_masks_sha256_ok'] = sha(F / 'out' / 'pool-masks.npz') == view['pool_masks_sha256']
    with np.load(F / 'out' / 'pool-masks.npz') as z:
        in_x, partner = z['in_x'], z['partner']
    train = np.where(split == 'train')[0]
    mu = Z[train].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(Z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    with np.load(REP_FULL / 'metric_standardization.npz') as z:
        checks['standardization_vs_metric_standardization_npz_max_abs'] = {
            'mean': float(np.abs(z['mean'] - mu[0]).max()), 'std': float(np.abs(z['std'] - sd[0]).max())}
    ref = np.where((split == 'train') & ~in_x & ~partner)[0]
    kept = np.load(VIEW / 'kept_rows.npy')
    checks['reference_cells'] = {'n': int(len(ref)), 'expected': N_REF,
                                 'equal_to_view_training_rows': bool(np.array_equal(ref, kept[split[kept] == 'train'])),
                                 'per_day': {f'day{int(d)}': int(np.isclose(t[ref], d).sum()) for d in (2.0, 4.0, 6.0)}}
    ok = (checks['metadata_sha256_ok'] and checks['representations_sha256_ok'] and checks['build_metadata_sha256_ok']
          and gate_order['pass'] and checks['pool_masks_sha256_ok'] and len(ref) == N_REF
          and checks['reference_cells']['equal_to_view_training_rows'])
    checks['inputs_pass'] = bool(ok)
    log(f'inputs: {checks}')
    if not ok:
        write_json(TAB / 'A_gate.json', checks)
        raise SystemExit('input checks failed')
    zs = ((Z - mu) / sd).astype(np.float32)
    nn = {}
    for day in (4, 6):
        rows_d = ref[np.isclose(t[ref], float(day))]
        nn[day] = (rows_d, NearestNeighbors(n_neighbors=1).fit(zs[rows_d]))
    log(f'reference sets fitted ({time.time() - t0:.0f}s)')

    def place(arr, day):
        rows_d, model = nn[day]
        dist, idx = model.kneighbors(((arr - mu) / sd).astype(np.float32))
        return rows_d[idx[:, 0]], dist[:, 0]

    # the fate figure's points of the 250 day-6 scored sources
    pts = pd.read_csv(INP / 'fig3c-points-all.csv.gz')
    src_json = read_json(INP / 'fig3c-sources-all.json')
    pos250 = np.array(sorted(int(v['source_pos']) for v in src_json['sources'].values()))
    sources = pd.read_csv(INP / 'weinreb-sources.csv')
    checks['sources_250_equal_scored_day6'] = bool(np.array_equal(pos250, np.where(sources['scored_day6'])[0]))
    pred = pts[pts['layer'] == 'predicted'].copy()
    pred['pos'] = pred['example'].str.replace('source-', '', regex=False).astype(int)

    def recorded_rows(method, day):
        d = pred[(pred['method'] == method) & (pred['day'] == day)].sort_values(['pos', 'sample'])
        if len(d) != len(pos250) * K or not np.array_equal(d['pos'].to_numpy().reshape(-1, K)[:, 0], pos250):
            raise SystemExit(f'recorded points for {method} day {day} are incomplete')
        return d['row'].to_numpy().reshape(-1, K), d['nn_distance'].to_numpy().reshape(-1, K), \
            d[['x', 'y']].to_numpy().reshape(-1, K, 2)

    placed = {}
    compare = {}

    def run_method(method):
        r, a4, a6 = load_fate64(method, 0)
        if not np.array_equal(r, sources['metadata_row'].to_numpy()):
            raise SystemExit(f'{method}: test rows differ from weinreb-sources.csv')
        for day, arr in ((4, a4), (6, a6)):
            rows, dist = place(arr.reshape(-1, arr.shape[-1]), day)
            placed[f'{method}|{day}|row'] = rows.astype(np.int32)
            placed[f'{method}|{day}|dist'] = dist.astype(np.float32)
        log(f'{method} placed ({time.time() - t0:.0f}s)')
        name = {'round 2': 'D1-r2', 'PRESCIENT': 'PRESCIENT', 'PI-SDE': 'PI-SDE', 'OT-CFM': 'OT-CFM'}.get(method)
        if name is None:
            return
        res = {}
        for day in (4, 6):
            o_rows, o_dist, o_xy = recorded_rows(name, day)
            mine = placed[f'{method}|{day}|row'].reshape(-1, K)[pos250]
            md = placed[f'{method}|{day}|dist'].reshape(-1, K)[pos250]
            same = mine == o_rows
            res[f'day{day}'] = {'n': int(same.size), 'matched': int(same.sum()), 'share': float(same.mean()),
                                'nn_distance_max_abs_diff_matched': float(np.abs(np.round(md[same], 4) - o_dist[same]).max()),
                                'spring_max_abs_diff_matched': float(np.abs(np.round(sp[mine[same]], 3) - o_xy[same]).max())}
            if (~same).any():
                res[f'day{day}']['mismatch_owner_minus_mine_distance'] = (o_dist[~same] - md[~same]).tolist()[:20]
        allm = sum(v['matched'] for v in res.values())
        alln = sum(v['n'] for v in res.values())
        res['share_both_days'] = allm / alln
        compare[method] = res
        log(f'{method} vs recorded points: {res}')

    run_method('round 2')
    gate = compare['round 2']['share_both_days'] >= 0.999
    checks['gate_A_round2'] = {**compare['round 2'], 'threshold': 0.999, 'pass': bool(gate)}
    write_json(TAB / 'A_gate.json', checks)
    if not gate:
        raise SystemExit('check A failed: round 2 re-placement matches < 99.9% of the recorded rows')
    run_method('round 0')
    for m in ('PRESCIENT', 'PI-SDE', 'OT-CFM'):
        run_method(m)
    checks['provenance_baselines_vs_owner_points'] = {m: compare[m] for m in ('PRESCIENT', 'PI-SDE', 'OT-CFM')}
    write_json(TAB / 'A_gate.json', checks)

    # round-0 points of the 250 sources, in the same format
    with np.load(LABELS['round 0'].format(s=0)) as z:
        lab = {4: z['test_t4'], 6: z['test_t6']}
    path = OUT / 'A_round0_points.csv.gz'
    keys = ['example', 'layer', 'method', 'day', 'sample', 'row', 'x', 'y', 'fine', 'coarse', 'drawn', 'nn_distance']
    with gzip.open(path, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for i in pos250:
            for day in (4, 6):
                rows = placed[f'round 0|{day}|row'].reshape(-1, K)[i]
                dist = placed[f'round 0|{day}|dist'].reshape(-1, K)[i]
                for j in range(K):
                    fl = int(lab[day][i, j])
                    w.writerow({'example': f'source-{i}', 'layer': 'predicted', 'method': 'L-e', 'day': day, 'sample': j,
                                'row': int(rows[j]), 'x': f'{sp[rows[j], 0]:.3f}', 'y': f'{sp[rows[j], 1]:.3f}',
                                'fine': CELLTYPES[fl], 'coarse': CLASSES[FINE_TO_COARSE[fl]],
                                'drawn': int(j < 16 and day == 6), 'nn_distance': f'{dist[j]:.4f}'})
    log(f'wrote {path}')
    np.savez_compressed(OUT / 'C_placed.npz', **placed)
    fine = np.array([CELLTYPES.index(x) for x in names], dtype=np.int64)
    np.savez_compressed(OUT / 'cells.npz', spring=sp.astype(np.float32), time=t.astype(np.float32),
                        split=split.astype('U5'), coarse=FINE_TO_COARSE[fine].astype(np.int8), ref_rows=ref.astype(np.int32))
    checks['outputs'] = {'round0_points': str(path), 'round0_points_sha256': sha(path), 'placed': str(OUT / 'C_placed.npz'),
                         'cells': str(OUT / 'cells.npz'), 'seconds': round(time.time() - t0, 1)}
    write_json(TAB / 'A_gate.json', checks)
    log('done')


if __name__ == '__main__':
    main()
