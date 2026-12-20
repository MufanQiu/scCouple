"""Export of the published map coordinates of every cell or bin for the extended-data forecast maps, aligned to the metadata rows
that the saved placements of the population forecast maps index (pass2/out/A_placed.npz, out/C_placed.npz,
out/B_hits_seed0_matched.npz), so the maps can be drawn elsewhere from the saved placements.
- Veres: published tSNE (veres_forecast_maps.correspondence, all its checks must pass), stage-5 day, split,
  Assigned_cluster.
- LARRY: published SPRING (larry_population_forecast_maps.spring_and_order, order check must pass; metadata sha256 as
  there), day, split, cell type.
- ZESTA: section coordinates (spatial_x, spatial_y as stored), time, split, cell type (metadata sha256 against
  build.json).
Writes pass2/out/ed3_coords.npz only (never overwrites). CPU only.
"""
import json

import numpy as np
import pandas as pd

from experiments.analyses.explore import veres_forecast_maps as a_veres
from experiments.analyses.explore import larry_population_forecast_maps as c_larry
from experiments.analyses.explore.forecast_inputs import OUT, REPS, read_json, sha

dst = OUT / 'ed3_coords.npz'
assert not dst.exists(), dst
checks = {}
# Veres
mv = pd.read_csv(a_veres.REP / 'metadata.tsv', sep='\t')
corr, cluster, tsne = a_veres.correspondence(mv)
checks['veres'] = {'pass': corr['pass'], 'n_rows': int(len(mv))}
assert corr['pass'], corr
# LARRY
ml = pd.read_csv(c_larry.REP_FULL / 'metadata.tsv', sep='\t')
assert sha(c_larry.REP_FULL / 'metadata.tsv') == c_larry.META_SHA
sp, ok = c_larry.spring_and_order(ml)
checks['larry'] = {'order_ok': ok, 'n_rows': int(len(ml))}
assert ok
# ZESTA
rz = REPS / 'zestaspatial'
assert sha(rz / 'metadata.tsv') == read_json(rz / 'build.json')['metadata_sha256']
mz = pd.read_csv(rz / 'metadata.tsv', sep='\t')
checks['zesta'] = {'n_rows': int(len(mz)), 'times': sorted(set(mz['time'].astype(float).tolist()))}
np.savez_compressed(
    dst,
    veres_tsne=tsne.astype(np.float64), veres_time=mv['time'].astype(float).to_numpy(), veres_split=mv['split'].astype(str).to_numpy().astype('U8'),
    veres_cluster=np.asarray(cluster).astype(str).astype('U32'),
    larry_spring=sp.astype(np.float64), larry_time=ml['time'].astype(float).to_numpy(), larry_split=ml['split'].astype(str).to_numpy().astype('U8'),
    larry_cell_type=ml['cell_type'].astype(str).to_numpy().astype('U32'),
    zesta_xy=mz[['spatial_x', 'spatial_y']].to_numpy(float), zesta_time=mz['time'].astype(float).to_numpy(),
    zesta_split=mz['split'].astype(str).to_numpy().astype('U8'), zesta_cell_type=mz['cell_type'].astype(str).to_numpy().astype('U64'))
print(json.dumps(checks, indent=1))
