"""The plan of one fine-tuning run (``plan.json`` in the run directory: the encoder space, the seeds and every job with
its command and output directories), as the scoring reads it.
"""
from __future__ import annotations

from pathlib import Path

from experiments.forecasting.finetune.recipes import read_json


def load_plan(out):
    """The plan.json of the run directory ``out``."""
    out = Path(out)
    return read_json(out / 'plan.json')
