"""Opt-in exact resume of the benchmark training loop (default off).

A long fine-tune (``script/run_intermediate_eval.py``, ``training/benchmark_loop.train_method``) can run as segments,
for example under a job time limit.  With a ``ResumeControl`` the loop

* loads the state file if it exists and continues from the update after the one it was written at;
* after each update, if the segment is due to stop (the wall-clock budget ``max_wall_seconds`` since ``clock_start``
  is used up, or ``max_segment_updates`` updates ran in this segment) and the run is not finished, writes the state
  (atomically), writes the status file ``<state>.json`` with ``finished: false``, and raises ``TrainingSuspended``, so
  no end-of-run step (best-weight restore, checkpoints, results.json) runs in that segment;
* the caller calls ``finish()`` after its end-of-run steps: status ``finished: true``, the state file removed.

The state holds everything that shapes the rest of the run: model, optimizer, LR scheduler (with its update counter),
loss balancer (parameters, history, generator), EMA weights, early-stopping and selection state (best metric, best
weights and record, patience counter, the frozen-selection flag), the history, every random generator (python,
numpy global, torch CPU and CUDA, the loop's numpy generators: transition sampler, composition, clone, per-source
permutation) and the update counter.  Loading refuses a state written by another configuration (signature).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import time

import numpy as np
import torch

RESUME_SCHEMA = "benchmark-resume-v1"


class TrainingSuspended(Exception):
    """train_method wrote the resume state of an unfinished run and stopped this segment."""

    def __init__(self, path: Path, next_update: int, epochs: int):
        super().__init__(f"training suspended after update {next_update} of {epochs}; state {path}")
        self.path, self.next_update, self.epochs = Path(path), int(next_update), int(epochs)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def status_path_of(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + ".json")


def read_status(path) -> dict | None:
    """The status file of the state ``path`` (``<state>.json``), or None before the first segment ends."""
    status = status_path_of(path)
    return json.loads(status.read_text()) if status.exists() else None


def signature_digest(signature: dict) -> str:
    return hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()


def sampler_fingerprint(sampler) -> dict | None:
    """Pairs, pair probabilities and the hashes of every split's indices (the sampler draws nothing of its own)."""
    if sampler is None:
        return None
    splits = {}
    for t in sorted(sampler.splits):
        split = sampler.splits[t]
        splits[str(t)] = {name: hashlib.sha256(np.ascontiguousarray(np.asarray(getattr(split, name), dtype=np.int64))
                                               .tobytes()).hexdigest() for name in ("train", "val", "test")}
    return {"pairs": [list(p) for p in sampler.pairs],
            "pair_probs": None if sampler.pair_probs is None else [float(p) for p in sampler.pair_probs],
            "splits": splits}


def capture_rng(device, generators: dict) -> dict:
    """Global generators and the loop's numpy generators (None entries stay None)."""
    device = torch.device(device)
    return {
        "python": random.getstate(),
        "numpy_global": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "generators": {name: (None if g is None else
                              [x.bit_generator.state for x in g] if isinstance(g, list) else g.bit_generator.state)
                       for name, g in generators.items()},
    }


def restore_rng(state: dict, device, generators: dict) -> None:
    device = torch.device(device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy_global"])
    torch.set_rng_state(state["torch"])
    if (state["cuda"] is None) != (device.type != "cuda"):
        raise ValueError("resume state and run disagree on the CUDA device")
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    saved = state["generators"]
    if set(saved) != set(generators):
        raise ValueError(f"resume state generators {sorted(saved)} differ from the run's {sorted(generators)}")
    for name, g in generators.items():
        if (saved[name] is None) != (g is None):
            raise ValueError(f"resume state generator {name} does not match the run")
        if isinstance(g, list):
            if len(g) != len(saved[name]):
                raise ValueError(f"resume state has {len(saved[name])} {name} generators, the run {len(g)}")
            for x, s in zip(g, saved[name]):
                x.bit_generator.state = s
        elif g is not None:
            g.bit_generator.state = saved[name]


def balancer_state(balancer) -> dict:
    """Parameters plus the Python-side state some balancers keep (loss history, numpy generator)."""
    rng = getattr(balancer, "rng", None)
    history = getattr(balancer, "history", None)
    return {"state_dict": balancer.state_dict(),
            "history": None if history is None else {k: list(v) for k, v in history.items()},
            "rng": None if rng is None else rng.bit_generator.state}


def restore_balancer(balancer, state: dict) -> None:
    balancer.load_state_dict(state["state_dict"])
    if state["history"] is not None:
        balancer.history = {k: list(v) for k, v in state["history"].items()}
    if state["rng"] is not None:
        balancer.rng.bit_generator.state = state["rng"]


@dataclass
class ResumeControl:
    """Where the state lives, when a segment stops, and the run's signature (checked against a loaded state).

    ``clock_start`` is ``time.monotonic()`` at the start of the process (the caller's); ``info`` is recorded with
    each segment (the host name and the batch scheduler's job id, if any, by default)."""

    path: Path
    signature: dict
    max_wall_seconds: float | None = None
    max_segment_updates: int | None = None
    clock_start: float = field(default_factory=time.monotonic)
    info: dict = field(default_factory=dict)
    loaded: dict | None = None                     # the state this segment started from (None: a fresh run)
    segment_started_utc: str = field(default_factory=_now)
    start_update: int = 0                          # set by train_method: first update of this segment
    stop_update: int | None = None                 # set by train_method when its loop ends (the run finished)
    segment_train_s: float | None = None

    def __post_init__(self):
        self.path = Path(self.path)
        if self.max_wall_seconds is not None and not float(self.max_wall_seconds) > 0:
            raise ValueError("max_wall_seconds must be positive")
        if self.max_segment_updates is not None and int(self.max_segment_updates) < 1:
            raise ValueError("max_segment_updates must be a positive integer")
        self.info = {"host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"), **self.info}

    @property
    def status_path(self) -> Path:
        return status_path_of(self.path)

    def load(self, signature: dict) -> dict | None:
        """The saved state (CPU tensors) if the file exists, after checking schema and signature; else None."""
        if not self.path.exists():
            self.loaded = None
            return None
        state = torch.load(self.path, map_location="cpu", weights_only=False)
        if state.get("schema") != RESUME_SCHEMA:
            raise ValueError(f"{self.path} is not a {RESUME_SCHEMA} state")
        if state["signature_sha256"] != signature_digest(signature):
            mine, theirs = signature, state["signature"]
            keys = sorted(k for k in set(mine) | set(theirs) if json.dumps(mine.get(k), sort_keys=True, default=str)
                          != json.dumps(theirs.get(k), sort_keys=True, default=str))
            raise ValueError(f"{self.path} was written by another run configuration (differs in {keys})")
        self.loaded = state
        return state

    def due(self, updates_in_segment: int) -> bool:
        if self.max_segment_updates is not None and int(updates_in_segment) >= int(self.max_segment_updates):
            return True
        return (self.max_wall_seconds is not None
                and time.monotonic() - self.clock_start >= float(self.max_wall_seconds))

    def segments_before(self) -> list:
        return [] if self.loaded is None else list(self.loaded["segments"])

    def train_s_before(self) -> float:
        return 0.0 if self.loaded is None else float(self.loaded["train_s"])

    def segment_record(self, start_update: int, stop_update: int, train_s: float, finished: bool) -> dict:
        return {"start_update": int(start_update), "stop_update": int(stop_update), "finished": bool(finished),
                "train_s": float(train_s), "process_s": time.monotonic() - self.clock_start,
                "started_utc": self.segment_started_utc, "ended_utc": _now(), **self.info}

    def finished_segments(self) -> list:
        """Every segment of a run whose loop has ended in this one (after train_method returned)."""
        if self.stop_update is None:
            raise RuntimeError("the training loop has not finished in this segment")
        return self.segments_before() + [self.segment_record(self.start_update, self.stop_update,
                                                             self.segment_train_s, finished=True)]

    def suspend(self, state: dict, *, epochs: int) -> None:
        """Write the state (temporary file, then rename) and the unfinished status; raise TrainingSuspended."""
        state = {"schema": RESUME_SCHEMA, "written_utc": _now(), **state}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.path)
        self._write_status({"finished": False, "next_update": int(state["next_update"]), "epochs": int(epochs),
                            "state": str(self.path), "segments": state["segments"]})
        raise TrainingSuspended(self.path, int(state["next_update"]), int(epochs))

    def finish(self, segments: list) -> None:
        """After the end-of-run steps: status finished, the state file (no longer needed) removed."""
        self._write_status({"finished": True, "segments": segments})
        if self.path.exists():
            self.path.unlink()

    def _write_status(self, payload: dict) -> None:
        tmp = self.status_path.with_name(self.status_path.name + ".tmp")
        tmp.write_text(json.dumps({"schema": RESUME_SCHEMA, "utc": _now(), **payload}, indent=1, default=str) + "\n")
        os.replace(tmp, self.status_path)
