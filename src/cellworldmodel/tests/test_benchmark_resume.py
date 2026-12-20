"""Opt-in exact resume of the benchmark training loop (training/resume.py).

* A run stopped after an update (update budget or wall clock) and continued from its state computes the
  uninterrupted run bit for bit (CPU): history, selected update and record, final weights -- with the stochastic
  landscape, the uncertainty balancer, warmup-cosine AdamW, EMA, the composition term, the energy objective, the real
  validation callback (it draws noise), post-warmup selection, early stopping and the two-pass backward; with the
  history- and generator-carrying balancers; at every split point of a run that stops early.
* No end-of-run step runs in a stopped segment; the finishing segment marks the status finished and drops the state.
* A state written by another configuration is refused.
* Without the option results.json carries no resume record.
* The command line (run_intermediate_eval): segments equal the uninterrupted run in results.json and the checkpoints;
  a finished run exits at once; the segment options need --resume-state.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cellworldmodel.benchmark.configs import dataset_config
from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.script.run_intermediate_eval import _build_validation_callback
from cellworldmodel.tests.test_budget_checkpoints import Adapter as TinyAdapter, Model as TinyModel
from cellworldmodel.tests.test_two_pass_backward import WKW, _Adapter, seeded
from cellworldmodel.training import benchmark_loop
from cellworldmodel.training.resume import ResumeControl, TrainingSuspended, read_status
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler



def same_state(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def dit_run(tmp, loop=benchmark_loop, resume=None, epochs=10, two_pass=None, ema=None, patience=4):
    """A fresh process's view of one m10 run: sampler, model and callback rebuilt, then train_method."""
    adapter = _Adapter().adapter
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    torch.manual_seed(11)                      # what the process consumed before training (model seed etc.)
    model = seeded(WaddingtonDiT1D, stochastic_landscape=True, **WKW)
    cfg = dataset_config("paper_weinreb_scvi128")
    cfg.update(batch_size=4, K=2, loss_balancer="uncertainty", multi_delta=True, lambda_comp=0.3,
               transport_objective="energy", optimizer="adamw", lr_schedule="warmup_cosine", warmup_frac=0.2)
    if two_pass is not None:
        cfg["two_pass_backward_rows"] = two_pass
    if ema is not None:
        cfg["ema_decay"] = ema
    args = argparse.Namespace(seed=0, validation_source_subsample=8, validation_max_target=10,
                              validation_max_preds=6, validation_metric="val_energy_mean")
    callback = _build_validation_callback(model, adapter, sampler, torch.device("cpu"), cfg, args)
    history = loop.train_method("m10", adapter, model, torch.device("cpu"), cfg, epochs=epochs, seed=0, log_every=1,
                                sampler=sampler, validation_callback=callback, validation_every=2,
                                validation_metric="val_energy_mean", early_stopping_patience=patience,
                                early_stopping_min_delta=0.0, selection_start_update=3,
                                **({"resume": resume} if resume is not None else {}))
    return history, model.state_dict()


def segments(run, path, k, **kwargs):
    """Run as segments of k updates until the run finishes; returns (history, state, number of stops)."""
    stops = 0
    while True:
        control = ResumeControl(path, {"test": 1}, max_segment_updates=k)
        try:
            history, state = run(resume=control, **kwargs)
        except TrainingSuspended as stop:
            stops += 1
            assert stop.next_update == control.start_update + k
            status = read_status(path)
            assert status["finished"] is False and status["next_update"] == stop.next_update and path.exists()
            continue
        control.finish(control.finished_segments())
        return history, state, stops, control


@pytest.mark.parametrize("two_pass,ema", [(None, None), (3, None), (None, 0.9)])
def test_segments_equal_the_uninterrupted_run(tmp_path, two_pass, ema):
    h0, s0 = dit_run(tmp_path, two_pass=two_pass, ema=ema)
    h1, s1, stops, control = segments(lambda **kw: dit_run(tmp_path, two_pass=two_pass, ema=ema, **kw),
                                      tmp_path / "state.pt", 3)
    assert stops == 3                                       # stopped after updates 3, 6, 9; finished at 10
    assert h0 == h1 and same_state(s0, s1)
    assert [h for h in h1 if h.get("event") == "best_validation"] and any("composition_mmd2" in h for h in h1)
    status = read_status(tmp_path / "state.pt")
    assert status["finished"] is True and not (tmp_path / "state.pt").exists()
    assert [(s["start_update"], s["stop_update"]) for s in status["segments"]] == [(0, 3), (3, 6), (6, 9), (9, 10)]


def test_a_stopped_segment_runs_no_end_of_run_step(tmp_path):
    control = ResumeControl(tmp_path / "state.pt", {"test": 1}, max_segment_updates=5)
    with pytest.raises(TrainingSuspended):
        dit_run(tmp_path, resume=control)
    state = torch.load(tmp_path / "state.pt", weights_only=False)
    assert state["next_update"] == 5
    assert not any(h.get("event") == "best_validation" for h in state["history"])
    assert state["selection"]["best_validation_info"]["epoch"] == 3        # selected so far: the validation at 4
    assert control.stop_update is None


def test_wall_clock_budget_stops_after_the_crossing_update(tmp_path):
    h0, s0 = dit_run(tmp_path, epochs=4)
    path, stops = tmp_path / "state.pt", 0
    while True:
        control = ResumeControl(path, {"test": 1}, max_wall_seconds=1e-9)
        try:
            h1, s1 = dit_run(tmp_path, epochs=4, resume=control)
            break
        except TrainingSuspended:
            stops += 1
    assert stops == 3 and h0 == h1 and same_state(s0, s1)


def tiny_run(resume=None, balancer="fixed", scores=None, patience=None, epochs=8):
    cfg = dict(lr=.01, batch_size=4, K=2, sinkhorn_eps=.1, lambda_mmd=1., lambda_w2=1., grad_clip=1.,
               loss_balancer=balancer, transport_objective="energy")
    torch.manual_seed(3)
    model = TinyModel()
    callback = (lambda ep: {"val_w2_mean": scores[ep]}) if scores is not None else (
        lambda ep: {"val_w2_mean": float(model.offset.square().sum()) + 0.1 * float(torch.rand(()))})
    history = benchmark_loop.train_method("m1", TinyAdapter(), model, torch.device("cpu"), cfg, epochs=epochs, seed=0,
                                          sampler=TimepointTransitionSampler(TinyAdapter(), split_seed=42),
                                          validation_callback=callback, validation_every=1,
                                          early_stopping_patience=patience,
                                          **({"resume": resume} if resume is not None else {}))
    return history, model.state_dict()


@pytest.mark.parametrize("balancer", ["dwa", "relobralo", "rlw", "uncertainty"])
def test_balancer_history_and_generator_carry_over(tmp_path, balancer):
    h0, s0 = tiny_run(balancer=balancer)
    h1, s1, stops, _ = segments(lambda **kw: tiny_run(balancer=balancer, **kw), tmp_path / "state.pt", 3)
    assert stops == 2 and h0 == h1 and same_state(s0, s1)


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
def test_early_stopping_across_segments_at_every_split(tmp_path, k):
    scores = [1., .5, .6, .7, .8, .9, 1., 1.1]
    h0, s0 = tiny_run(scores=scores, patience=3)
    assert [h["epoch"] for h in h0 if h.get("event") == "early_stopping"] == [4]
    h1, s1, _, control = segments(lambda **kw: tiny_run(scores=scores, patience=3, **kw), tmp_path / f"s{k}.pt", k)
    assert h0 == h1 and same_state(s0, s1)
    assert control.stop_update == 5                         # the run ended by early stopping after update 5


def test_another_configuration_is_refused(tmp_path):
    path = tmp_path / "state.pt"
    with pytest.raises(TrainingSuspended):
        tiny_run(resume=ResumeControl(path, {"test": 1}, max_segment_updates=2))
    with pytest.raises(ValueError, match="another run configuration"):
        tiny_run(resume=ResumeControl(path, {"test": 1}, max_segment_updates=2), balancer="rlw")
    with pytest.raises(ValueError, match=r"another run configuration \(differs in \['test'\]\)"):
        tiny_run(resume=ResumeControl(path, {"test": 2}, max_segment_updates=2))
    with pytest.raises(ValueError):
        ResumeControl(path, {}, max_segment_updates=0)


# ------------------------------------------------------------------------------------------------ command line


def tiny_representation(root: Path) -> Path:
    rng = np.random.default_rng(5)
    rows = []
    z = []
    for t in (0.0, 1.0, 2.5):
        for split, n in (("train", 30), ("val", 8), ("test", 8)):
            z.append(rng.normal(size=(n, 6)).astype(np.float32) + t)
            rows += [{"time": t, "split": split}] * n
    out = root / "tiny"
    out.mkdir(parents=True)
    np.savez(out / "representations.npz", scvi128=np.concatenate(z))
    pd.DataFrame(rows).to_csv(out / "metadata.tsv", sep="\t", index=False)
    (out / "split_manifest.json").write_text(json.dumps({"representation_is_native_space": True}))
    return root


def cli(root, out, *extra):
    """ZESTA fine-tuning options (standardized energy selection, composition, two-pass backward) at tiny sizes."""
    argv = [sys.executable, "-m", "cellworldmodel.script.run_intermediate_eval",
            "--experiment", "g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw",
            "--dataset", "paper_native_tiny", "--seed", "0", "--split-seed", "42", "--epochs", "9", "--lr", "1e-3",
            "--batch-size", "4", "--K", "2", "--dit-size", "tiny", "--wdit-time-delta-scale", "19",
            "--wdit-curl-time-delta-scale", "19", "--output-dir", str(out), "--save-checkpoint", "--val-every", "2",
            "--validation-metric", "val_energy_standardized_mean", "--validation-source-subsample", "8",
            "--validation-max-target", "8", "--validation-max-preds", "8", "--early-stopping-patience", "2000",
            "--early-stopping-min-delta", "9e-06", "--log-every", "1", "--transport-objective", "energy",
            "--transport-blur", "0.05", "--lambda-comp", "0.3", "--skip-intermediate-eval",
            "--selection-after-warmup", "--two-pass-backward-rows", "4", *extra]
    env = dict(os.environ, CWM_PAPER_BENCH_REPRESENTATION_ROOT=str(root), CWM_PAPER_BENCH_STANDARDIZE_METRICS="1",
               CUDA_VISIBLE_DEVICES="", WANDB_MODE="disabled", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return subprocess.run(argv, env=env, capture_output=True, text=True)


def comparable(results):
    return {k: results[k] for k in ("cfg", "epochs", "best_validation", "train_history", "selection_start_update")}


def test_command_line_segments_equal_the_uninterrupted_run(tmp_path):
    root = tiny_representation(tmp_path / "reps")
    r = cli(root, tmp_path / "straight")
    assert r.returncode == 0, r.stderr[-3000:]
    state = tmp_path / "parts" / "resume_state.pt"
    stops = 0
    for _ in range(4):
        r = cli(root, tmp_path / "parts", "--resume-state", str(state), "--max-segment-updates", "4")
        assert r.returncode == 0, r.stderr[-3000:]
        if "Segment stopped" not in r.stdout:
            break
        stops += 1
        assert not (tmp_path / "parts" / "results.json").exists()
        assert not (tmp_path / "parts" / "checkpoint_final.pt").exists()
    assert stops == 2
    straight = json.loads((tmp_path / "straight" / "results.json").read_text())
    parts = json.loads((tmp_path / "parts" / "results.json").read_text())
    assert comparable(straight) == comparable(parts)
    assert "resume" not in straight
    assert [(s["start_update"], s["stop_update"]) for s in parts["resume"]["segments"]] == [(0, 4), (4, 8), (8, 9)]
    for name in ("checkpoint_final.pt", "checkpoint_best_val.pt"):
        a = torch.load(tmp_path / "straight" / name, weights_only=False)["model_state_dict"]
        b = torch.load(tmp_path / "parts" / name, weights_only=False)["model_state_dict"]
        assert same_state(a, b), name
    assert read_status(state)["finished"] is True and not state.exists()
    # a finished run exits at once
    r = cli(root, tmp_path / "parts", "--resume-state", str(state), "--max-segment-updates", "4")
    assert r.returncode == 0 and "already finished" in r.stdout
    # the segment options need --resume-state
    r = cli(root, tmp_path / "x", "--max-wall-minutes", "5")
    assert r.returncode == 2 and "need --resume-state" in r.stderr
