"""Opt-in chunked corpus pretraining: resumable checkpoints and resume.

A run stopped with stop_at_step and continued with resume_from must compute the uninterrupted run (CPU, bit for bit:
weights, history, summary without timing), also with the stochastic landscape and with the corpus per-source term
and its permutation generator; without the options checkpoints carry no resume state and model.pt never does.
"""
from __future__ import annotations

import pandas as pd
import pytest
import torch

from cellworldmodel.foundation import dynamics_train
from cellworldmodel.tests.test_corpus_targets import write_manifest, write_table
from cellworldmodel.tests.test_pretrain_memory_option import CFG, STOCHLAND, STRUCTURED, fit, make_corpus, same_state, untimed


def chunked(root, corpus, name, steps, stop, **options):
    out = root / name
    opts = dict(objective="temporal_dynamics", max_steps=steps, batch_size=8, seed=0, k_samples=2, dit_size="tiny",
                checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy", **corpus)
    opts.update(options, resumable_checkpoints=True)
    chunk = dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
        output_dir=out, stop_at_step=stop, **opts)).fit()
    assert chunk["stopped_at_step"] == stop and not (out / "model.pt").exists()
    summary = dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
        output_dir=out, resume_from=out / f"checkpoint_step_{stop}.pt", **opts)).fit()
    ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    return {"state": ckpt["model_state_dict"], "config": ckpt["config"], "summary": summary, "ckpt": ckpt,
            "history": (out / "history.tsv").read_text()}


def without_resume(summary):
    return {k: v for k, v in untimed(summary).items() if k != "resumed"}


@pytest.mark.parametrize("experiment", [STRUCTURED, STOCHLAND])
def test_stop_and_resume_equals_the_uninterrupted_run(tmp_path, experiment):
    corpus = make_corpus(tmp_path)
    straight = fit(dynamics_train, tmp_path, corpus, "straight", experiment=experiment, max_steps=4,
                   resumable_checkpoints=True)
    parts = chunked(tmp_path, corpus, "parts", 4, 2, experiment=experiment)
    assert same_state(straight["state"], parts["state"])
    assert straight["history"] == parts["history"]
    assert straight["config"] == parts["config"]
    assert without_resume(straight["summary"]) == without_resume(parts["summary"])
    assert [r["step"] for r in parts["summary"]["resumed"]] == [2] and straight["summary"]["resumed"] == []
    assert "resume_state" not in parts["ckpt"]


def test_resume_with_the_corpus_term_and_its_permutation(tmp_path):
    corpus = make_corpus(tmp_path)
    path, _ = write_table(tmp_path / "targets", "A", corpus)
    manifest = write_manifest(tmp_path / "targets", {"A": path})
    opts = dict(experiment=STOCHLAND, lambda_psrc=1.0, psrc_corpus_targets=manifest, psrc_permute=True)
    straight = fit(dynamics_train, tmp_path, corpus, "straight", max_steps=6, resumable_checkpoints=True, **opts)
    parts = chunked(tmp_path, corpus, "parts", 6, 3, **opts)
    assert same_state(straight["state"], parts["state"]) and straight["history"] == parts["history"]


def test_default_checkpoints_carry_no_resume_state_and_bad_resumes_are_refused(tmp_path):
    corpus = make_corpus(tmp_path)
    plain = fit(dynamics_train, tmp_path, corpus, "plain", experiment=STRUCTURED, max_steps=2, checkpoint_every_steps=1)
    assert "resume_state" not in torch.load(tmp_path / "plain" / "checkpoint_step_1.pt", weights_only=False)
    assert "resumed" not in plain["summary"]
    base = dict(objective="temporal_dynamics", max_steps=4, batch_size=8, seed=0, k_samples=2, dit_size="tiny",
                checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy",
                experiment=STRUCTURED, **corpus)
    with pytest.raises(ValueError, match="not a resumable checkpoint"):
        dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
            output_dir=tmp_path / "plain", resumable_checkpoints=True,
            resume_from=tmp_path / "plain" / "checkpoint_step_1.pt", **base))
    out = tmp_path / "chunk"
    dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
        output_dir=out, resumable_checkpoints=True, stop_at_step=1, **base)).fit()
    with pytest.raises(ValueError, match="other run options|another configuration"):
        dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
            output_dir=out, resumable_checkpoints=True, resume_from=out / "checkpoint_step_1.pt",
            **{**base, "lr": 1e-3}))
    for bad in ({"stop_at_step": 2}, {"resume_from": "x"}, {"resumable_checkpoints": True, "stop_at_step": 9}):
        with pytest.raises(ValueError):
            dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
                output_dir=tmp_path / "x", **{**base, "catalog_dir": tmp_path / "missing", **bad}))
