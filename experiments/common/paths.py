"""Where the experiment code reads its inputs and writes its outputs.

Every location is relative to one of four roots, read from the environment so that no path is written into the code:

  CW_DATA     local copy of the dataset repository on Hugging Face (``scripts/download.py`` places it in
              ``downloads/data``)
  CW_WEIGHTS  local copy of the model repository on Hugging Face (``downloads/weights``)
  CW_WORK     outputs and intermediate files of the runs (default ``work/`` in this repository); a later step reads the
              files an earlier step wrote here, under the same relative names
  CW_THIRD_PARTY  checkouts of the baselines' code at the commits pinned in ``baselines/README.md``
              (default ``third_party/``)

Paths inside the dataset and model repositories follow their layout (``processed/<study>/states.npz``,
``splits/<study>/cells.tsv``, ``encoder/model.safetensors``, ...).
"""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _root(variable: str, default: Path) -> Path:
    value = os.environ.get(variable)
    return Path(value).expanduser().resolve() if value else default


def repo(*parts: str) -> Path:
    """A path inside this repository."""
    return REPO.joinpath(*parts)


def data(*parts: str) -> Path:
    """A path inside the local copy of the dataset repository."""
    return _root('CW_DATA', REPO / 'downloads' / 'data').joinpath(*parts)


def weights(*parts: str) -> Path:
    """A path inside the local copy of the model repository."""
    return _root('CW_WEIGHTS', REPO / 'downloads' / 'weights').joinpath(*parts)


def work(*parts: str) -> Path:
    """A path for outputs and intermediate files of the runs."""
    return _root('CW_WORK', REPO / 'work').joinpath(*parts)


def third_party(*parts: str) -> Path:
    """A path inside the checkouts of the baselines' code."""
    return _root('CW_THIRD_PARTY', REPO / 'third_party').joinpath(*parts)
