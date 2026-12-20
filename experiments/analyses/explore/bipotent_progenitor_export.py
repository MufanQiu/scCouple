"""Export for the example-progenitor panel: the samples of the top-ranked bipotent progenitor (clone 4141, metadata row 15537, position 89 of
the 939 test progenitors in weinreb-sources.csv).

Its 64 day-6 samples (seed 0) for round 0 (population objective), round 1, the deterministic landscape and OT-CFM, as
placed by the SPRING maps (pass1/out/C_placed.npz: round 0, OT-CFM; fig4d/out/placed_day6.npz: round 1, deterministic
landscape; the placement rule of spring_placement), and the saved per-sample classifications where they exist
(spring_inputs.LABELS paths; round 1 and the deterministic landscape in the same layout under their chains' labels/),
plus OT-CFM's saved per-source class fractions (spring_inputs.FRACTIONS). Also every day-6 cell's metadata row, SPRING
coordinate and coarse class (pass1/out/cells.npz) for the background and the orientation map. Prints the keys of every
file it opens. Writes fig4d/out/c_v2_export.npz below the explore root. CPU only.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analyses.explore import spring_inputs as c1
from experiments.common import paths

D4 = Path(os.environ.get('CFMAIN_EXPLORE', str(paths.work('main_chain_exports', 'record', 'explore')))) / 'fig4d'
P1 = D4.parent / 'pass1'

POS, ROW, K = 89, 15537, 64
src = pd.read_csv(c1.INP / 'weinreb-sources.csv')
assert int(src.loc[POS, 'metadata_row']) == ROW and int(src.loc[POS, 'clone']) == 4141
cells = np.load(P1 / 'out' / 'cells.npz')
print('cells.npz', {k: cells[k].shape for k in cells.files})
t = cells['time']
d6 = np.nonzero(np.isclose(t, 6.0))[0]
out = {'day6_rows': d6.astype(np.int64), 'day6_spring': cells['spring'][d6].astype(np.float32), 'day6_coarse': cells['coarse'][d6],
       'source_spring': cells['spring'][ROW].astype(np.float32), 'source_time': np.float32(t[ROW])}
PLACED = {'round 0': P1 / 'out' / 'C_placed.npz', 'round 1': D4 / 'out' / 'placed_day6.npz',
          'deterministic landscape': D4 / 'out' / 'placed_day6.npz', 'OT-CFM': P1 / 'out' / 'C_placed.npz'}
for name, path in PLACED.items():
    z = np.load(path)
    rows = z[f'{name}|6|row']
    assert len(rows) == 939 * K
    out[f'rows|{name}'] = rows[POS * K:(POS + 1) * K].astype(np.int64)
    if f'{name}|6|dist' in z.files:
        out[f'dist|{name}'] = z[f'{name}|6|dist'][POS * K:(POS + 1) * K]
L3 = c1.F / 'W' / 'lam' / 'L3' / 'labels'
LAB = {'round 0': Path(c1.LABELS['round 0'].format(s=0)), 'round 1': paths.work('self_coupling_rounds', 'W', 'L1') / 'labels' / 'D1-r1-s0.npz',
       'deterministic landscape': paths.work('self_coupling_ablations', 'W', 'main') / 'labels' / 'D1-r1-det-s0.npz'}
info = {}
for name, path in LAB.items():
    if not path.exists():
        info[name] = f'missing {path}'
        continue
    with np.load(path) as z:
        info[name] = {k: list(z[k].shape) for k in z.files}
        lab = z['test_t6']
    assert lab.shape[0] == 939, lab.shape
    out[f'fine|{name}'] = lab[POS].astype(np.int64)
    info[name]['path'] = str(path)
fr = Path(c1.FRACTIONS['OT-CFM'].format(s=0))
with np.load(fr) as z:
    info['OT-CFM fractions'] = {k: list(z[k].shape) for k in z.files}
    out['fractions|OT-CFM'] = z['test_t6'][POS].astype(np.float64)
info['OT-CFM fractions']['path'] = str(fr)
np.savez_compressed(D4 / 'out' / 'c_v2_export.npz', **out,
                    celltypes=np.array(c1.CELLTYPES), classes=np.array(c1.CLASSES))
print(json.dumps({'n_day6': int(len(d6)), 'source_time': float(t[ROW]), 'labels': info,
                  'coarse_counts': {k: np.bincount(c1.FINE_TO_COARSE[v], minlength=6).tolist() for k, v in out.items() if k.startswith('fine|')},
                  'otcfm_fractions_x64': (out['fractions|OT-CFM'] * 64).round(3).tolist(),
                  'unique': {k: int(len(np.unique(v))) for k, v in out.items() if k.startswith('rows|')}}, indent=1))
