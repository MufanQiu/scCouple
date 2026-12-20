"""Helpers shared by the two fate-split modules (``experiments.analyses.fate_splits`` and
``experiments.analyses.checks.fate_splits_check``) and the checks that read a per-cell fate record: reading a CSV table,
parsing a number cell, and finding the files of a record.

Both modules read the same exported tables; read_csv and num were identical in both and read no module state, so they
live here once.

A per-cell fate record holds the per-source exports of a fate chain (exports/), its score files (out/) and its fate
splits (results-cpu/), in the layout that the fate pipeline (``experiments.fate.pipeline``) and the main-chain exports
(``experiments.analyses.main_chain_exports``) write. The dataset repository publishes the main chains' record in a
layout of its own, MAIN_RECORD: exports/ under figure_exports/ (with the figure subfolders merged), out/ and
results-cpu/ under scoring/, the LARRY files named larry- instead of weinreb-, and underscores in the names of the score
files. ``record_file`` finds a file of either layout by its name in the record layout. The fate pipeline's own record is
not published: ``scripts/prepare_work.py`` assembles it in the record layout at FATE_PIPELINE_RECORD from the outputs of
a fresh run (group record_fresh).
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from experiments.common import paths

MAIN_RECORD = paths.data("results", "per_cell_fate", "larry", "analysis")
FATE_PIPELINE_RECORD = paths.work("records", "fate_pipeline")
# record-layout name -> published name, for the files whose names differ (the explore/ tables keep theirs)
PUBLISHED_NAMES = {
    "exports/truth-weinreb.csv": "figure_exports/truth-larry.csv",
    "exports/weinreb-sources.csv": "figure_exports/larry-sources.csv",
    "exports/truth.json": "figure_exports/truth.json",
    "exports/weinreb-dist-day6.npz": "figure_exports/larry-dist-day6.npz",
    "exports/weinreb-dist-day4.npz": "figure_exports/larry-dist-day4.npz",
    "exports/truth-cospar252.csv": "figure_exports/truth-cospar252.csv",
    "exports/truth-celltag.csv": "figure_exports/truth-celltag.csv",
    "exports/celltag-sources.csv": "figure_exports/celltag-sources.csv",
    "exports/celltag-dist-day21.npz": "figure_exports/celltag-dist-day21.npz",
    "exports/fig-s2xe/fig3a-cells.csv": "figure_exports/fig3a-cells.csv",
    "exports/fig-s2xe/t7.json": "figure_exports/t7.json",
    "out/score.json": "scoring/score.json",
    "out/population.json": "scoring/population.json",
    "out/c-score.json": "scoring/c_score.json",
    "results-cpu/fate-splits.json": "scoring/fate_splits.json",
}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(x):
    return float(x) if x not in ("", "nan", "NaN", "None") else math.nan


def record_file(rec, name):
    """A file of the per-cell fate record ``rec`` by its name in the record layout ('exports/truth-weinreb.csv',
    'out/score.json', ...): the published name when ``rec`` is in the dataset repository's layout (it has a
    figure_exports/ folder), otherwise <rec>/<name>."""
    rec = Path(rec)
    if (rec / "figure_exports").is_dir():
        return rec / PUBLISHED_NAMES.get(name, name)
    return rec / name


def where(path):
    """A path as the checks record it in their outputs: relative to the dataset repository or to the work root."""
    path = Path(path)
    for tag, root in (("data", paths.data()), ("work", paths.work())):
        try:
            return f"{tag}:{path.relative_to(root).as_posix()}"
        except ValueError:
            continue
    return str(path)
