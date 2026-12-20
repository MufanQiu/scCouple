"""Export of the 24-hpf part of the ZESTA section look (zesta_forecast_sections), saved for drawing the
population-forecast figure's ZESTA panel.

Reads the metadata (sha256 against build.json, as zesta_forecast_sections) and the saved per-bin counts
(pass2/out/B_hits_seed0_matched.npz: seed 0, matched 234, every 24-hpf bin in metadata order). Writes
pass2/out/b_24hpf.npz: the rows, section coordinates (spatial_x, spatial_y as stored) and split of every observed
24-hpf bin, and the counts per bin for every arm. Checks: counts sum to 234 per arm; distinct bins hit equal
tables/B_sections.csv (seed 0, matched); 234 test bins at 24 hpf. CPU only.
"""
import json

import numpy as np
import pandas as pd

from experiments.analyses.explore.forecast_inputs import OUT, REPS, TAB, read_json, sha

REP = REPS / 'zestaspatial'
build = read_json(REP / 'build.json')
assert sha(REP / 'metadata.tsv') == build['metadata_sha256']
meta = pd.read_csv(REP / 'metadata.tsv', sep='\t')
t = meta['time'].astype(float).to_numpy()
allb = np.where(np.isclose(t, 24.0))[0]
split = meta['split'].astype(str).to_numpy()[allb]
xy = meta[['spatial_x', 'spatial_y']].to_numpy(float)[allb]
hits = np.load(OUT / 'B_hits_seed0_matched.npz')
sec = pd.read_csv(TAB / 'B_sections.csv')
out, checks = {}, {'n_bins_24': int(len(allb)), 'n_test_24': int((split == 'test').sum()), 'keys': list(hits.files)}
for k in hits.files:
    d, label = k.split('|', 1)
    if float(d) != 24.0:
        continue
    cnt = hits[k]
    assert len(cnt) == len(allb), (k, len(cnt))
    r = sec[(sec.time == 24.0) & (sec.row == label) & (sec.seed == 0) & (sec.kind == 'matched')].iloc[0]
    checks[label] = {'sum': int(cnt.sum()), 'distinct': int((cnt > 0).sum()), 'table_distinct': int(r.distinct_bins_hit),
                     'max': int(cnt.max()), 'table_max': int(r.max_count)}
    assert cnt.sum() == 234 and (cnt > 0).sum() == r.distinct_bins_hit and cnt.max() == r.max_count, checks[label]
    out[f'count|{label}'] = cnt.astype(np.int32)
assert int(sec[(sec.time == 24.0)].iloc[0].n_bins_section) == len(allb)
np.savez_compressed(OUT / 'b_24hpf.npz', rows=allb.astype(np.int64), xy=xy.astype(np.float64), split=split.astype('U8'),
                    cell_type=meta['cell_type'].astype(str).to_numpy()[allb].astype('U64'), **out)
print(json.dumps(checks, indent=1))
