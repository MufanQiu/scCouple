"""Export of the generated-sample maps: for the four map rows (round 0 = population objective, round 1, deterministic landscape,
OT-CFM; seed 0, day 6, 939 test progenitors x 64 samples), the SPRING coordinates of all day-6 reference cells and the
number of samples placed on each. Reads only the saved placements: fig4d/out/placed_day6.npz (round 1, deterministic
landscape; generated_sample_coverage) and pass1/out/C_placed.npz (round 0, OT-CFM; spring_placement), and
pass1/out/cells.npz (SPRING, time, reference rows). Checks: every placed row is a day-6 reference cell; each row's
counts sum to 60,096; distinct cells with >= 1 sample equal fig4d/tables/coverage.csv. Writes fig4d/out/maps_day6.npz
below the explore root. CPU only.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.common import paths

D4 = Path(os.environ.get('CFMAIN_EXPLORE', str(paths.work('main_chain_exports', 'record', 'explore')))) / 'fig4d'
P1 = D4.parent / 'pass1'
ROWS = [('round 0', P1 / 'out' / 'C_placed.npz'), ('round 1', D4 / 'out' / 'placed_day6.npz'),
        ('deterministic landscape', D4 / 'out' / 'placed_day6.npz'), ('OT-CFM', P1 / 'out' / 'C_placed.npz')]
cells = np.load(P1 / 'out' / 'cells.npz')
sp, t, ref = cells['spring'], cells['time'], cells['ref_rows']
ref6 = ref[np.isclose(t[ref], 6.0)]
pos = {int(r): i for i, r in enumerate(ref6)}
cov = pd.read_csv(D4 / 'tables' / 'coverage.csv').set_index('method')
out, checks = {}, {}
for name, path in ROWS:
    rows = np.load(path)[f'{name}|6|row']
    assert len(rows) == 939 * 64, (name, len(rows))
    idx = np.array([pos.get(int(r), -1) for r in rows])
    assert (idx >= 0).all(), f'{name}: a sample placed off the day-6 reference cells'
    cnt = np.bincount(idx, minlength=len(ref6)).astype(np.int32)
    want = int(cov.loc[name, 'distinct_reference_cells_hit'])
    checks[name] = {'samples': int(cnt.sum()), 'cells_with_samples': int((cnt > 0).sum()), 'coverage_csv': want, 'max': int(cnt.max())}
    assert cnt.sum() == 60096 and (cnt > 0).sum() == want, checks[name]
    out[name] = cnt
np.savez_compressed(D4 / 'out' / 'maps_day6.npz', spring=sp[ref6].astype(np.float32), ref6_rows=ref6.astype(np.int64),
                    names=np.array([n for n, _ in ROWS]), **{f'count|{n}': c for n, c in out.items()},
                    note=np.array('counts[i] = samples (of 939 x 64, seed 0, day 6) whose nearest day-6 reference cell is ref6_rows[i]; '
                                  'spring[i] = its SPRING coordinate (pass1/out/cells.npz)'))
print(json.dumps({'n_ref6': int(len(ref6)), **checks}, indent=1))
