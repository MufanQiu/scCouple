"""Where the generated day-6 samples land on SPRING when only the generator changes (outputs in fig4d/).

LARRY in vitro, seed 0, day 6, the 939 day-2 test progenitors x 64 samples. Rows computed here: round 1 of the main
chain (noise enters the drift) and the deterministic landscape trained on the same round-1 destination tables (from
the ablation workspace). The SPRING maps' rows (round 0, round 2, OT-CFM) are re-placed in the same run and must equal
their placements (pass1/out/C_placed.npz) bitwise, and their table values must equal pass1/tables/C_density.csv.

Placement: the rule and code of spring_inputs and spring_placement, imported unchanged. Each 128-d sample is z-scored
with the classifier's train-split statistics (std floored at 1e-6, float32) and placed on its single nearest reference
cell of the same day among the classifier's 84,219 reference cells; it is drawn at that cell's SPRING coordinate.
Check (check A of spring_placement): re-placing round 2 for the 250 day-6 scored sources at days 4 and 6 must reproduce
the recorded nearest rows in fig3c-points-all.csv.gz for >= 99.9 % of the 32,000 samples; else stop.

Reported per row (the columns of pass1/tables/C_density.csv, day 6): distinct reference cells reached by the 60,096
samples, and the total variation between the 60 x 60 gridded SPRING density of the placed samples and that of the
observed day-6 test-split cells (grid over the SPRING extent of all day-6 cells; each histogram normalised to 1), as
population_density_maps. Outputs (fig4d below the explore root): tables/coverage.csv, tables/gate.json,
out/placed_day6.npz, check_density_day6.png.
"""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analyses.explore import spring_inputs as c1           # constants and helpers of the SPRING maps
from experiments.analyses.explore.spring_placement import spring_and_gate  # SPRING loader and row-order check
from experiments.common import paths

HERE = Path(__file__).resolve().parent
D4 = Path(os.environ.get('CFMAIN_EXPLORE', str(paths.work('main_chain_exports', 'record', 'explore')))) / 'fig4d'
P1 = D4.parent / 'pass1'

OUT, TAB = D4 / 'out', D4 / 'tables'
K, DAY, NB = c1.K, 6, 60
L3 = c1.F / 'W' / 'lam' / 'L3'
CFL, GPUW = paths.work('self_coupling_rounds', 'W', 'L1'), paths.work('self_coupling_ablations', 'W', 'main')   # round 1; the deterministic landscape
# this run's two rows, registered beside the SPRING maps' rows (same export layout; seed-0 sha256 checked against the label record)
NEW = {'round 1': 'D1-r1', 'deterministic landscape': 'D1-r1-det'}
for _name, _run in NEW.items():
    _root = CFL if _name == 'round 1' else GPUW
    c1.FATE64[_name] = str(_root / 'exports' / f'{_run}-s{{s}}' / 'fate64.npz')
    c1.SHA_RECORD[_name] = (str(_root / 'labels' / f'{_run}-s{{s}}.json'), ('export_sha256', 'fate64'))
EXPORT = {'round 0': 'W/exports/L-e-s0', 'round 1': 'cyclefit-v1/W/L1/exports/D1-r1-s0', 'round 2': 'cyclefit-v1/W/L1/exports/D1-r2-s0',
          'deterministic landscape': 'cfmain-v1/W/main/exports/D1-r1-det-s0', 'OT-CFM': 'bl/p2/baselines/s2xe/otcfm-adj/weinreb/seed0'}
PASS1_ROWS = ('round 0', 'round 2', 'OT-CFM')
ORDER = ('round 0', 'round 1', 'round 2', 'deterministic landscape', 'OT-CFM')


def log(msg):
    print(f'[fig4d {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def main():
    from sklearn.neighbors import NearestNeighbors
    import sklearn
    t0 = time.time()
    gate = {'env': {'numpy': np.__version__, 'pandas': pd.__version__, 'sklearn': sklearn.__version__,
                    'threads': os.environ.get('OMP_NUM_THREADS'), 'slurm_job': os.environ.get('SLURM_JOB_ID'),
                    'host': os.uname().nodename, 'utc_start': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}}

    # 1. inputs and reference set, exactly as spring_placement
    meta_path = c1.REP_FULL / 'metadata.tsv'
    gate['metadata_sha256_ok'] = c1.sha(meta_path) == c1.META_SHA
    meta = pd.read_csv(meta_path, sep='\t')
    split = meta['split'].astype(str).to_numpy()
    t = meta['time'].astype(float).to_numpy()
    build = c1.read_json(c1.REP_FULL / 'build.json')
    rep_path = c1.REP_FULL / 'representations.npz'
    gate['representations_sha256_ok'] = c1.sha(rep_path) == build['representations_sha256']
    gate['build_metadata_sha256_ok'] = build['metadata_sha256'] == c1.META_SHA
    with np.load(rep_path) as z:
        Z = z['scvi128'].astype(np.float32)
    sp, order_gate = spring_and_gate(meta)
    gate['GT_order'] = order_gate
    view = c1.read_json(c1.F / 'out' / 'view.json')
    gate['pool_masks_sha256_ok'] = c1.sha(c1.F / 'out' / 'pool-masks.npz') == view['pool_masks_sha256']
    with np.load(c1.F / 'out' / 'pool-masks.npz') as z:
        in_x, partner = z['in_x'], z['partner']
    train = np.where(split == 'train')[0]
    mu = Z[train].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(Z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    with np.load(c1.REP_FULL / 'metric_standardization.npz') as z:
        gate['standardization_vs_metric_standardization_npz_max_abs'] = {
            'mean': float(np.abs(z['mean'] - mu[0]).max()), 'std': float(np.abs(z['std'] - sd[0]).max())}
    ref = np.where((split == 'train') & ~in_x & ~partner)[0]
    kept = np.load(c1.VIEW / 'kept_rows.npy')
    gate['reference_cells'] = {'n': int(len(ref)), 'expected': c1.N_REF,
                               'equal_to_view_training_rows': bool(np.array_equal(ref, kept[split[kept] == 'train'])),
                               'per_day': {f'day{int(d)}': int(np.isclose(t[ref], d).sum()) for d in (2.0, 4.0, 6.0)}}
    # pass 1's cells.npz (the coordinates population_density_maps gridded) must equal these inputs
    cells = np.load(P1 / 'out' / 'cells.npz')
    gate['pass1_cells_npz_equal'] = {
        'spring': bool(np.array_equal(cells['spring'], sp.astype(np.float32))),
        'time': bool(np.array_equal(cells['time'], t.astype(np.float32))),
        'split': bool(np.array_equal(cells['split'], split.astype('U5'))),
        'ref_rows': bool(np.array_equal(cells['ref_rows'], ref))}
    ok = (gate['metadata_sha256_ok'] and gate['representations_sha256_ok'] and gate['build_metadata_sha256_ok']
          and order_gate['pass'] and gate['pool_masks_sha256_ok'] and len(ref) == c1.N_REF
          and gate['reference_cells']['equal_to_view_training_rows'] and all(gate['pass1_cells_npz_equal'].values()))
    gate['inputs_pass'] = bool(ok)
    log(f'inputs: {gate}')
    if not ok:
        c1.write_json(TAB / 'gate.json', gate)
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

    sources = pd.read_csv(c1.INP / 'weinreb-sources.csv')
    src_rows = sources['metadata_row'].to_numpy()

    def load(method):
        r, a4, a6 = c1.load_fate64(method, 0)            # sha256 against the label record, else stop
        if not np.array_equal(r, src_rows):
            raise SystemExit(f'{method}: test rows differ from weinreb-sources.csv')
        return a4, a6

    # 2. check A of spring_placement: round 2 re-placed for the 250 day-6 scored sources, days 4 and 6, vs the recorded points
    pts = pd.read_csv(c1.INP / 'fig3c-points-all.csv.gz')
    src_json = c1.read_json(c1.INP / 'fig3c-sources-all.json')
    pos250 = np.array(sorted(int(v['source_pos']) for v in src_json['sources'].values()))
    gate['sources_250_equal_scored_day6'] = bool(np.array_equal(pos250, np.where(sources['scored_day6'])[0]))
    pred = pts[pts['layer'] == 'predicted'].copy()
    pred['pos'] = pred['example'].str.replace('source-', '', regex=False).astype(int)
    a4, a6 = load('round 2')
    res = {}
    placed = {}
    for day, arr in ((4, a4), (6, a6)):
        rows, dist = place(arr.reshape(-1, arr.shape[-1]), day)
        placed[f'round 2|{day}|row'], placed[f'round 2|{day}|dist'] = rows.astype(np.int32), dist.astype(np.float32)
        d = pred[(pred['method'] == 'D1-r2') & (pred['day'] == day)].sort_values(['pos', 'sample'])
        if len(d) != len(pos250) * K or not np.array_equal(d['pos'].to_numpy().reshape(-1, K)[:, 0], pos250):
            raise SystemExit(f'recorded points for round 2 day {day} are incomplete')
        o_rows = d['row'].to_numpy().reshape(-1, K)
        mine = rows.reshape(-1, K)[pos250]
        same = mine == o_rows
        res[f'day{day}'] = {'n': int(same.size), 'matched': int(same.sum()), 'share': float(same.mean())}
    res['share_both_days'] = sum(v['matched'] for v in res.values()) / sum(v['n'] for v in res.values())
    gate['gate_A_round2'] = {**res, 'threshold': 0.999, 'pass': bool(res['share_both_days'] >= 0.999)}
    log(f'gate A: {gate["gate_A_round2"]}')
    c1.write_json(TAB / 'gate.json', gate)
    if not gate['gate_A_round2']['pass']:
        raise SystemExit('check A failed: round 2 re-placement matches < 99.9% of the recorded rows')

    # 3. day-6 placement of all 939 x 64 samples per row; pass 1's rows must equal pass 1's placements bitwise
    for m in ORDER:
        if m != 'round 2':
            _, a6 = load(m)
            rows, dist = place(a6.reshape(-1, a6.shape[-1]), DAY)
            placed[f'{m}|{DAY}|row'], placed[f'{m}|{DAY}|dist'] = rows.astype(np.int32), dist.astype(np.float32)
        log(f'{m} placed ({time.time() - t0:.0f}s)')
    p1 = np.load(P1 / 'out' / 'C_placed.npz')
    gate['pass1_rows_bitwise'] = {m: {'row': bool(np.array_equal(placed[f'{m}|{DAY}|row'], p1[f'{m}|{DAY}|row'])),
                                      'dist': bool(np.array_equal(placed[f'{m}|{DAY}|dist'], p1[f'{m}|{DAY}|dist']))}
                                  for m in PASS1_ROWS}
    gate['sha256_seed0_fate64'] = {m: c1.recorded_sha(m, 0) for m in ORDER}

    # 4. coverage table (the grid and TV of population_density_maps, on pass 1's cells.npz coordinates)
    spf, tf, splf = cells['spring'], cells['time'], cells['split']
    allday = np.where(np.isclose(tf, DAY))[0]
    obs = np.where(np.isclose(tf, DAY) & (splf == 'test'))[0]
    ref_d = ref[np.isclose(tf[ref], DAY)]
    lo, hi = spf[allday].min(0), spf[allday].max(0)
    rng = [[lo[0], hi[0]], [lo[1], hi[1]]]

    def hist(rows):
        h, _, _ = np.histogram2d(spf[rows, 0], spf[rows, 1], bins=NB, range=rng)
        return h / h.sum()
    h_obs = hist(obs)
    hh = {'observed test cells': h_obs}
    tab = []
    for m in ORDER:
        rows = placed[f'{m}|{DAY}|row']
        hh[m] = hist(rows)
        tab.append({'day': DAY, 'method': m, 'export': EXPORT[m],
                    'computed': 'pass 1 row, re-placed here' if m in PASS1_ROWS else 'this run',
                    'n_samples': len(rows), 'tv_density_vs_observed': c1.tv(hh[m].ravel(), h_obs.ravel()),
                    'distinct_reference_cells_hit': int(len(np.unique(rows))),
                    'share_of_reference_cells_hit': len(np.unique(rows)) / len(ref_d),
                    'median_nn_distance': float(np.median(placed[f'{m}|{DAY}|dist'])),
                    'grid_bins_with_mass': int((hh[m] > 0).sum())})
    tab.append({'day': DAY, 'method': 'train reference cells (as forecast)', 'export': '', 'computed': 'pass 1 row, recomputed here',
                'n_samples': len(ref_d), 'tv_density_vs_observed': c1.tv(hist(ref_d).ravel(), h_obs.ravel()),
                'distinct_reference_cells_hit': len(ref_d), 'share_of_reference_cells_hit': 1.0,
                'median_nn_distance': np.nan, 'grid_bins_with_mass': int((hist(ref_d) > 0).sum())})
    tab.append({'day': DAY, 'method': 'observed test cells', 'export': '', 'computed': 'pass 1 row, recomputed here',
                'n_samples': len(obs), 'tv_density_vs_observed': 0.0, 'distinct_reference_cells_hit': np.nan,
                'share_of_reference_cells_hit': np.nan, 'median_nn_distance': np.nan,
                'grid_bins_with_mass': int((h_obs > 0).sum())})
    df = pd.DataFrame(tab)
    df['distinct_reference_cells_hit'] = df['distinct_reference_cells_hit'].astype('Int64')
    # pass 1's rows must equal pass 1's C_density.csv (written at 4 decimals)
    old = pd.read_csv(P1 / 'tables' / 'C_density.csv')
    old = old[old['day'] == DAY].set_index('method')
    cols = ['n_samples', 'tv_density_vs_observed', 'distinct_reference_cells_hit', 'share_of_reference_cells_hit',
            'median_nn_distance', 'grid_bins_with_mass']
    eq = {}
    for _, r in df.iterrows():
        if r['method'] in old.index:
            o = old.loc[r['method']]
            eq[r['method']] = all((pd.isna(r[c]) and pd.isna(o[c])) or abs(round(float(r[c]), 4) - float(o[c])) < 1e-9
                                  for c in cols)
    df['equal_to_pass1_table'] = [eq.get(m, '') for m in df['method']]
    gate['pass1_table_equal'] = eq
    gate['all_pass1_checks_pass'] = bool(all(eq.values()) and all(v['row'] and v['dist'] for v in gate['pass1_rows_bitwise'].values()))
    df.to_csv(TAB / 'coverage.csv', index=False, float_format='%.4f')

    # 5. placements of this run's rows (pass 1's rows stay in pass1/out/C_placed.npz)
    np.savez_compressed(OUT / 'placed_day6.npz', source_rows=src_rows.astype(np.int64),
                        **{k: v for k, v in placed.items() if k.split('|')[0] in NEW},
                        layout=np.array('source-major: entry i*64 + j is sample j of test source i (weinreb-sources.csv '
                                        'order); <row> = metadata row of the nearest day-6 reference cell (SPRING from '
                                        'pass1/out/cells.npz); <dist> = Euclidean distance in the z-scored 128-d space'))

    # 6. one check PNG
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(hh), figsize=(2.6 * len(hh), 2.9), squeeze=False)
    vmax = max(v.max() for v in hh.values())
    vmin = vmax * 1e-4
    for a, (name, h) in zip(axes[0], hh.items()):
        img = np.log10(np.where(h.T > 0, h.T, np.nan))
        im = a.imshow(img, origin='lower', extent=(lo[0], hi[0], lo[1], hi[1]), cmap='magma_r',
                      vmin=np.log10(vmin), vmax=np.log10(vmax), aspect='auto', interpolation='nearest')
        a.set_facecolor('#f4f4f4')
        a.set_xticks([])
        a.set_yticks([])
        if name == 'observed test cells':
            txt = f'n = {len(obs):,}'
        else:
            r = df[df['method'] == name].iloc[0]
            txt = f'TV {r["tv_density_vs_observed"]:.3f} | {int(r["distinct_reference_cells_hit"]):,} cells'
        a.text(0.03, 0.97, txt, transform=a.transAxes, fontsize=7, va='top')
        a.set_title(name, fontsize=8.5)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, pad=0.01)
    cb.set_label('log10 share per bin', fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.suptitle('Check (fig. 4d): day-6 samples, 939 test progenitors x 64, seed 0, placed on SPRING by the pass-1 rule; '
                 '60 x 60 grid; TV vs observed day-6 test cells; cells = distinct reference cells reached', fontsize=8)
    fig.savefig(D4 / 'check_density_day6.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    gate['seconds'] = round(time.time() - t0, 1)
    c1.write_json(TAB / 'gate.json', gate)
    print(df.round(4).to_string(), flush=True)
    log(f'done; pass-1 checks pass: {gate["all_pass1_checks_pass"]}')
    if not gate['all_pass1_checks_pass']:
        raise SystemExit('pass-1 rows not reproduced')


if __name__ == '__main__':
    main()
