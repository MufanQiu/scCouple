"""Check that the per-cell fate scorer's test and calibration units agree with the released split files.

The scorer does not read clone or calibration files.  Each time it runs, it derives the units from the cell-level splits,
the clone annotation and the technical-duplicate rule (``experiments.fate.scoring.CalEval`` with
``experiments.fate.pipeline.pool_masks()``): the test clones and test source cells of days 6 and 4, the calibration
units and their source cells, the cells of the LARRY training view, and, for CellTag-multi, the scored and calibration
source cells of day 21.  The dataset repository holds the same units as files, written from the scorer's own objects by
``experiments.fate.export_splits``:

  splits/larry/cells.tsv                   every LARRY cell: split, clone, training-view status, and the days for which
                                           it is a test or calibration source cell (test_source_for_day,
                                           calibration_source_for_day)
  splits/larry/clones.tsv                  test clones and calibration units per day, with their source-cell counts
  splits/larry/technical_duplicates.tsv    the technical-duplicate pairs behind the training-view removal
  splits/celltag_multi/cells.tsv           every CellTag-multi cell, with test_source_day21 and calibration_source_day21
  splits/celltag_multi/clones.tsv          test clones and calibration clones of day 21
  splits/veres/cells.tsv, splits/zesta/cells.tsv   the forecasting splits (optional here)

``compare_with_released_splits`` recomputes these tables with the exporter's code, in memory (nothing is written), and
compares each with its released file: byte for byte first, then, if the bytes differ, column by column, so that a
formatting difference is told apart from a different unit.  It also returns the unit counts the scorer works with.

  python -m experiments.fate.split_check compare [--released <dataset root>] [--studies larry celltag_multi]
                                                 [--out <report.json>]

The recomputation needs the fate pipeline's workspace (the training view, the pool masks, the CellTag-multi chain's
source file), the evaluation sets of the clone-level fate metrics, the technical-duplicate pairs, the LARRY counts and
the LARRY GEO files, as the scorer itself does.  Exit status 0 when every compared table agrees.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

from experiments.common import paths

# exporter table -> (study folder, file name) in the dataset repository's splits/
RELEASED = {'weinreb-cells.tsv': ('larry', 'cells.tsv'),
            'weinreb-fate-units.tsv': ('larry', 'clones.tsv'),
            'weinreb-duplicate-pairs.tsv': ('larry', 'technical_duplicates.tsv'),
            'celltag-multi-cells.tsv': ('celltag_multi', 'cells.tsv'),
            'celltag-multi-fate-units.tsv': ('celltag_multi', 'clones.tsv'),
            'veres-cells.tsv': ('veres', 'cells.tsv'),
            'zesta-bins.tsv': ('zesta', 'cells.tsv')}
# study -> name of the exporter function that builds its tables
STUDY_FUNCTIONS = {'larry': 'weinreb', 'celltag_multi': 'celltag', 'veres': 'veres', 'zesta': 'zesta'}
DEFAULT_STUDIES = ('larry', 'celltag_multi')
N_EXAMPLES = 5


def computed_tables(studies=DEFAULT_STUDIES):
    """{exporter table name: DataFrame} as the exporter builds them from the scorer's objects, kept in memory.

    The exporter's own consistency checks run as well (a failed one stops with SystemExit, as in the exporter)."""
    from experiments.fate import export_splits as ex
    frames = {}
    original = ex.write
    ex.write = lambda df, name: frames.__setitem__(name, df)
    try:
        for study in studies:
            getattr(ex, STUDY_FUNCTIONS[study])()
    finally:
        ex.write = original
    return frames, dict(ex.checks), dict(ex.counts)


def tsv_bytes(df):
    """The bytes the exporter writes for a table (pandas to_csv, tab-separated, no index)."""
    buf = io.StringIO()
    df.to_csv(buf, sep='\t', index=False)
    return buf.getvalue().encode('utf-8')


def compare_table(df, released_path):
    """Agreement of one recomputed table with its released file."""
    released_path = Path(released_path)
    out = {'released': str(released_path)}
    if not released_path.exists():
        out.update(agree=False, problem='released file missing')
        return out
    mine, theirs = tsv_bytes(df), released_path.read_bytes()
    out['sha256_recomputed'] = hashlib.sha256(mine).hexdigest()
    out['sha256_released'] = hashlib.sha256(theirs).hexdigest()
    if mine == theirs:
        out.update(agree=True, identical_bytes=True, rows=int(len(df)))
        return out
    a = pd.read_csv(io.BytesIO(mine), sep='\t', dtype=str, keep_default_na=False)
    b = pd.read_csv(io.BytesIO(theirs), sep='\t', dtype=str, keep_default_na=False)
    out.update(identical_bytes=False, rows_recomputed=int(len(a)), rows_released=int(len(b)),
               columns_recomputed=list(a.columns), columns_released=list(b.columns))
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        out.update(agree=False, problem='different columns or row counts')
        return out
    diff = {}
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        same = x == y
        if not same.all():
            try:                                            # numbers written differently (e.g. 2 and 2.0) still agree
                same = same | (pd.to_numeric(a[c], errors='coerce').to_numpy()
                               == pd.to_numeric(b[c], errors='coerce').to_numpy())
            except (TypeError, ValueError):
                pass
        if not same.all():
            rows = [int(i) for i in (~same).nonzero()[0][:N_EXAMPLES]]
            diff[c] = {'rows_differing': int((~same).sum()),
                       'examples': [{'row': i, 'recomputed': x[i], 'released': y[i]} for i in rows]}
    out.update(agree=not diff, columns_differing=diff)
    return out


def unit_counts(frames):
    """The unit counts of the recomputed tables (test clones, test source cells, calibration units per day)."""
    out = {}
    u = frames.get('weinreb-fate-units.tsv')
    if u is not None:
        for day in (6, 4):
            d = u[u['day'] == day]
            t = d[d['role'] == 'test']
            out[f'larry_day{day}'] = {'test_clones': int(t['clone'].nunique()),
                                      'test_sources': int(t['n_source_cells'].sum()),
                                      'calibration_units': int((d['role'] == 'calibration').sum())}
    c = frames.get('celltag-multi-fate-units.tsv')
    if c is not None:
        t = c[c['role'] == 'test']
        out['celltag_multi_day21'] = {'test_clones': int(t['clone'].nunique()),
                                      'test_sources': int(t['n_source_cells'].sum()),
                                      'calibration_clones': int((c['role'] == 'calibration').sum())}
    return out


def compare_with_released_splits(released_root=None, studies=DEFAULT_STUDIES):
    """Recompute the scorer's units and compare them with the released split files under <released_root>/splits/
    (default: the local copy of the dataset repository).  Returns a report; report['agree'] is True when every compared
    table agrees."""
    root = Path(released_root) if released_root else paths.data()
    frames, checks, counts = computed_tables(studies)
    tables = {}
    for name, df in frames.items():
        study, file = RELEASED[name]
        tables[f'{study}/{file}'] = compare_table(df, root / 'splits' / study / file)
    return {'released_root': str(root), 'studies': list(studies), 'agree': all(t['agree'] for t in tables.values()),
            'tables': tables, 'units': unit_counts(frames), 'exporter_checks_passed': all(checks.values()),
            'exporter_checks': checks, 'exporter_counts': counts}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('compare', help='recompute the scorer\'s units and compare them with the released split files')
    p.add_argument('--released', default=None,
                   help='root of the dataset repository copy that holds splits/ (default: CW_DATA or downloads/data)')
    p.add_argument('--studies', nargs='+', default=list(DEFAULT_STUDIES), choices=tuple(STUDY_FUNCTIONS))
    p.add_argument('--out', default=None, help='write the full report to this JSON file')
    a = ap.parse_args(argv)
    rep = compare_with_released_splits(a.released, a.studies)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1, default=str) + '\n')
    for key, t in rep['tables'].items():
        if t.get('identical_bytes'):
            how = 'identical bytes'
        elif t['agree']:
            how = 'same values, different formatting'
        else:
            how = t.get('problem') or f"columns differ: {sorted(t.get('columns_differing', {}))}"
        print(f"{'agree' if t['agree'] else 'DIFFER'}  splits/{key}: {how}")
    print(json.dumps(rep['units'], indent=1))
    print('all tables agree' if rep['agree'] else 'some tables differ')
    return 0 if rep['agree'] else 1


if __name__ == '__main__':
    sys.exit(main())
