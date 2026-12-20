"""Opt-in warm start and per-source pretraining options.

* Weights-only initialization (init_from, init_drift_stats_from): the run starts from the checkpoint's model weights and
  the loss balancer's learned weights, with new optimizer moments, schedule, RNG and history over max_steps; the drift
  statistics come from a resumable checkpoint of the same run; train_cfg is unchanged (warm_start is recorded beside
  it); mismatched checkpoints are refused.
* Hop cap (psrc_max_hops): the term is applied exactly to batches whose transition spans at most that many consecutive
  sampling times; it consumes no RNG of the trainer.
* In a continuation (init_from) the corpus per-source term combines with the horizon cap and with data parallelism (two
  gloo ranks stay in sync; each rank scores its own slice of sources; with the permutation control each rank has its own
  stream, saved and restored by a stopped and resumed run); without init_from both combinations are refused.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.multiprocessing as mp

from cellworldmodel.foundation import dynamics_train
from cellworldmodel.foundation.corpus_targets import CorpusTargets, corpus_targets_loss
from cellworldmodel.tests.test_corpus_targets import inputs, write_manifest, write_table
from cellworldmodel.tests.test_pretrain_data_parallel import _env, free_port
from cellworldmodel.tests.test_pretrain_memory_option import CFG, STOCHLAND, STRUCTURED, fit, make_corpus, same_state, untimed



def targets_manifest(tmp_path, corpus):
    path, _ = write_table(tmp_path / "targets", "A", corpus)
    return write_manifest(tmp_path / "targets", {"A": path})


# ---------------------------------------------------------------- warm start


def _trainer(tmp_path, corpus, name, **kw):
    opts = dict(objective="temporal_dynamics", max_steps=3, batch_size=8, seed=1, k_samples=2, dit_size="tiny",
                checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy", experiment=STOCHLAND,
                **corpus)
    opts.update(kw)
    return dynamics_train.FoundationDynamicsTrainer(
        CFG, dynamics_train.FoundationDynamicsTrainOptions(output_dir=tmp_path / name, **opts))


def test_warm_start_loads_model_and_balancer_and_starts_a_new_schedule(tmp_path):
    corpus = make_corpus(tmp_path)
    src = fit(dynamics_train, tmp_path, corpus, "src", experiment=STOCHLAND, max_steps=4, checkpoint_every_steps=2,
              resumable_checkpoints=True)
    src_ckpt = torch.load(tmp_path / "src" / "model.pt", weights_only=False)
    stats = torch.load(tmp_path / "src" / "checkpoint_step_2.pt", weights_only=False)["resume_state"]
    trainer = _trainer(tmp_path, corpus, "warm", init_from=tmp_path / "src" / "model.pt",
                       init_drift_stats_from=tmp_path / "src" / "checkpoint_step_2.pt")
    assert same_state(trainer.model.state_dict(), src_ckpt["model_state_dict"])
    assert same_state(trainer.loss_balancer.state_dict(), src_ckpt["loss_balancer_state_dict"])
    assert trainer.opt.state_dict()["state"] == {} and trainer.start_step == 0
    assert trainer.scheduler.last_epoch == 0
    assert all(torch.equal(trainer.feature_stats[k], stats["feature_stats"][k]) for k in ("mean", "std"))
    assert trainer.taus == stats["taus"]
    summary = trainer.fit()
    ckpt = torch.load(tmp_path / "warm" / "model.pt", weights_only=False)
    ws = ckpt["config"]["warm_start"]
    assert ws["init_from_step"] == 4 and ws["drift_stats_step"] == 2 and summary["warm_start"] == ws
    assert ckpt["config"]["train_cfg"] == src_ckpt["config"]["train_cfg"] and summary["max_steps"] == 3
    # the first update of the warm run sees the source weights: same as a cold run of seed 1 only in its sampling
    cold = fit(dynamics_train, tmp_path, corpus, "cold", experiment=STOCHLAND, max_steps=3, seed=1)
    hw = pd.read_csv(tmp_path / "warm" / "history.tsv", sep="\t")
    hc = pd.read_csv(tmp_path / "cold" / "history.tsv", sep="\t")
    assert hw["transition_id"].tolist() == hc["transition_id"].tolist()
    assert hw.iloc[0]["mmd2"] != hc.iloc[0]["mmd2"]
    # without drift statistics the run fixes them at its own first update (as a cold run does)
    plain = _trainer(tmp_path, corpus, "plain", init_from=tmp_path / "src" / "model.pt")
    assert plain.feature_stats is None and "drift_stats_from" not in plain.warm_start


def test_warm_start_with_the_per_source_term_and_refusals(tmp_path):
    corpus = make_corpus(tmp_path)
    fit(dynamics_train, tmp_path, corpus, "src", experiment=STOCHLAND, max_steps=2, resumable_checkpoints=True,
        checkpoint_every_steps=1)
    manifest = targets_manifest(tmp_path, corpus)
    on = _trainer(tmp_path, corpus, "on", init_from=tmp_path / "src" / "model.pt", lambda_psrc=1.0,
                  psrc_corpus_targets=manifest, psrc_max_hops=1)
    assert on.train_cfg["psrc_max_hops"] == 1 and on.warm_start["init_from_step"] == 2
    sig = on._resume_signature()
    assert sig["psrc_max_hops"] == 1 and sig["init_from"] == str((tmp_path / "src" / "model.pt").resolve())
    with pytest.raises(ValueError, match="train_cfg"):
        _trainer(tmp_path, corpus, "lr", init_from=tmp_path / "src" / "model.pt", lr=1e-3)
    with pytest.raises(ValueError, match="architecture"):
        _trainer(tmp_path, corpus, "arch", init_from=tmp_path / "src" / "model.pt", experiment=STRUCTURED)
    with pytest.raises(ValueError, match="resumable"):
        _trainer(tmp_path, corpus, "stats", init_from=tmp_path / "src" / "model.pt",
                 init_drift_stats_from=tmp_path / "src" / "model.pt")
    base = dict(catalog_dir=tmp_path / "missing", output_dir=tmp_path / "x", objective="temporal_dynamics",
                max_steps=1, batch_size=2, seed=0)
    for bad in ({"init_drift_stats_from": "a.pt"}, {"init_from": "a.pt", "objective": "static_dit_reconstruction"},
                {"psrc_max_hops": 2}, {"lambda_psrc": 1.0, "psrc_corpus_targets": "m.json", "psrc_max_hops": 0}):
        with pytest.raises(ValueError):
            dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(**{**base, **bad}))


def test_warm_started_run_stops_and_resumes_bit_for_bit(tmp_path):
    corpus = make_corpus(tmp_path)
    fit(dynamics_train, tmp_path, corpus, "src", experiment=STOCHLAND, max_steps=2, resumable_checkpoints=True,
        checkpoint_every_steps=1)
    init = dict(init_from=tmp_path / "src" / "model.pt", init_drift_stats_from=tmp_path / "src" / "checkpoint_step_1.pt")
    straight = fit(dynamics_train, tmp_path, corpus, "straight", experiment=STOCHLAND, max_steps=4,
                   resumable_checkpoints=True, **init)
    from cellworldmodel.tests.test_pretrain_resume import chunked
    parts = chunked(tmp_path, corpus, "parts", 4, 2, experiment=STOCHLAND, **init)
    assert same_state(straight["state"], parts["state"]) and straight["history"] == parts["history"]


# ---------------------------------------------------------------- hop cap and cap


def test_hop_cap_applies_the_term_up_to_max_hops_and_consumes_no_rng(tmp_path):
    corpus = make_corpus(tmp_path)
    manifest = targets_manifest(tmp_path, corpus)
    cells, cache, index = inputs(corpus)
    targets = CorpusTargets(manifest, cells, cache, index, "cpu")
    ids = cells[(cells["leaf_dataset"] == "A") & np.isclose(cells["timepoint"], 1.0)]["global_cell_id"].to_numpy()[:4]
    samples = torch.randn(4, 2, 6)
    std = torch.ones(6)
    none, info = corpus_targets_loss(samples, ids, "A", 1.0, 4.0, targets, std, max_hops=1)
    assert none is None and info == {"psrc_applied": 0.0, "psrc_hops": 2.0}
    full, _ = corpus_targets_loss(samples, ids, "A", 1.0, 4.0, targets, std)
    capped, _ = corpus_targets_loss(samples, ids, "A", 1.0, 4.0, targets, std, max_hops=2)
    assert torch.equal(full, capped)
    base = fit(dynamics_train, tmp_path, corpus, "base", experiment=STOCHLAND, max_steps=12)
    hop = fit(dynamics_train, tmp_path, corpus, "hop", experiment=STOCHLAND, max_steps=12, lambda_psrc=1.0,
              psrc_corpus_targets=manifest, psrc_max_hops=1)
    h0 = pd.read_csv(tmp_path / "base" / "history.tsv", sep="\t")
    h1 = pd.read_csv(tmp_path / "hop" / "history.tsv", sep="\t")
    assert h0["transition_id"].tolist() == h1["transition_id"].tolist()
    assert h0.iloc[0]["mmd2"] == h1.iloc[0]["mmd2"]
    tr = index.set_index("transition_id")
    for row in h1.itertuples():                                       # leaf A times 1, 2, 4: only 1 -> 4 has 2 hops
        r = tr.loc[row.transition_id]
        expected = r["leaf_dataset"] == "A" and (float(r["source_t"]), float(r["target_t"])) != (1.0, 4.0)
        assert (row.psrc_applied == 1.0) == expected
    assert (h1["psrc_applied"] == 1.0).any()
    assert hop["config"]["train_cfg"]["psrc_max_hops"] == 1


def source_checkpoint(tmp_path, corpus, **kw):
    """A finished run (model.pt without resume state, resumable checkpoint at step 1) to continue from."""
    fit(dynamics_train, tmp_path, corpus, "src", experiment=STOCHLAND, max_steps=2, resumable_checkpoints=True,
        checkpoint_every_steps=1, **kw)
    return tmp_path / "src" / "model.pt"


def test_horizon_cap_with_the_per_source_term_only_in_a_continuation(tmp_path):
    corpus = make_corpus(tmp_path)
    manifest = targets_manifest(tmp_path, corpus)
    with pytest.raises(ValueError, match="per-source"):            # refused without init_from
        fit(dynamics_train, tmp_path, corpus, "refused", experiment=STOCHLAND, max_steps=2, lambda_psrc=1.0,
            psrc_corpus_targets=manifest, max_transition_delta=2.0)
    init = source_checkpoint(tmp_path, corpus, max_transition_delta=2.0)
    run = fit(dynamics_train, tmp_path, corpus, "capped", experiment=STOCHLAND, max_steps=6, lambda_psrc=1.0,
              psrc_corpus_targets=manifest, max_transition_delta=2.0, init_from=init)
    h = pd.read_csv(tmp_path / "capped" / "history.tsv", sep="\t")
    assert (h["delta"] <= 2.0).all() and run["config"]["transition_cap"]["max_transition_delta"] == 2.0
    assert run["config"]["train_cfg"]["lambda_psrc"] == 1.0 and "psrc_applied" in h.columns


# ---------------------------------------------------------------- data parallel


def _dp_options(out, corpus, manifest, **kw):
    opts = dict(objective="temporal_dynamics", max_steps=8, batch_size=8, seed=0, k_samples=2, dit_size="tiny",
                checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy",
                experiment=STOCHLAND, data_parallel=True, lambda_psrc=1.0, psrc_corpus_targets=manifest,
                psrc_permute=True, init_from=Path(out).parent / "src" / "model.pt", **corpus)
    opts.update(kw)
    return dynamics_train.FoundationDynamicsTrainOptions(output_dir=out, **opts)


def _dp_worker(rank, world, port, out, corpus, manifest, mode):
    import torch.distributed as dist
    _env(rank, world, port)
    out = Path(out)
    seen = []
    if mode == "straight":
        trainer = dynamics_train.FoundationDynamicsTrainer(CFG, _dp_options(out, corpus, manifest))
        import cellworldmodel.foundation.corpus_targets as ct
        original = ct.corpus_targets_loss

        def spy(samples, source_ids, *a, **k):
            seen.append(np.asarray(source_ids).copy())
            return original(samples, source_ids, *a, **k)
        ct.corpus_targets_loss = spy
        try:
            result = trainer.fit()
        finally:
            ct.corpus_targets_loss = original
    else:
        trainer = dynamics_train.FoundationDynamicsTrainer(CFG, _dp_options(out, corpus, manifest,
                                                                            resumable_checkpoints=True, stop_at_step=4))
        trainer.fit()
        trainer = dynamics_train.FoundationDynamicsTrainer(CFG, _dp_options(
            out, corpus, manifest, resumable_checkpoints=True, resume_from=out / "checkpoint_step_4.pt"))
        result = trainer.fit()
    torch.save({"state": {k: v.detach().clone() for k, v in trainer.model.state_dict().items()},
                "history": trainer.history, "seen": seen, "result_keys": sorted(result),
                "psrc_rng": trainer.psrc_rng.bit_generator.state}, out / f"rank{rank}.pt")
    dist.destroy_process_group()


def _dp_run(tmp_path, corpus, manifest, name, mode):
    out = tmp_path / name
    mp.spawn(_dp_worker, args=(2, free_port(), str(out), corpus, str(manifest), mode), nprocs=2, join=True)
    return out


def test_data_parallel_with_the_per_source_term_in_a_continuation(tmp_path):
    corpus = make_corpus(tmp_path)
    manifest = targets_manifest(tmp_path, corpus)
    with pytest.raises(ValueError, match="per-source term"):       # refused without init_from
        dynamics_train.init_data_parallel(types.SimpleNamespace(objective="temporal_dynamics", lambda_psrc=1.0,
                                                                init_from=None))
    source_checkpoint(tmp_path, corpus)
    out = _dp_run(tmp_path, corpus, manifest, "dp", "straight")
    r0, r1 = (torch.load(out / f"rank{r}.pt", weights_only=False) for r in (0, 1))
    assert same_state(r0["state"], r1["state"]) and r0["history"] == r1["history"]
    assert any(h.get("psrc_applied") == 1.0 for h in r0["history"])
    # each rank scored its own half of the global batch of sources (4 of 8), disjoint draws of the same batch
    assert all(len(a) == 4 for a in r0["seen"]) and len(r0["seen"]) == len(r1["seen"]) > 0
    assert r0["psrc_rng"] != r1["psrc_rng"]                        # one permutation stream per rank
    ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    assert ckpt["config"]["parallelism"]["world_size"] == 2 and ckpt["config"]["train_cfg"]["psrc_permute"] is True
    assert ckpt["config"]["warm_start"]["init_from_step"] == 2
    parts = _dp_run(tmp_path, corpus, manifest, "parts", "parts")
    for rank in (0, 1):
        p = torch.load(parts / f"rank{rank}.pt", weights_only=False)
        s = torch.load(out / f"rank{rank}.pt", weights_only=False)
        assert same_state(s["state"], p["state"]) and s["history"] == p["history"] and s["psrc_rng"] == p["psrc_rng"]
    state = torch.load(parts / "checkpoint_step_4.pt", weights_only=False)["resume_state"]
    assert all("psrc_rng" in r for r in state["rank_rng"])


def test_cli_passes_the_new_options(monkeypatch, tmp_path):
    from cellworldmodel.script import run_foundation
    seen = []
    cli_cfg = types.SimpleNamespace(**vars(CFG), wandb=types.SimpleNamespace(group=None), output_path=tmp_path)
    monkeypatch.setattr(run_foundation, "load_foundation_config", lambda path: cli_cfg)
    monkeypatch.setattr(run_foundation, "maybe_init_wandb", lambda *a, **k: None)
    monkeypatch.setattr(dynamics_train, "train_foundation_dynamics",
                        lambda cfg, options, wandb_run=None: seen.append(options) or {})
    base = ["train-foundation-dynamics", "--config", "c.yaml", "--catalog-dir", str(tmp_path), "--output-dir",
            str(tmp_path / "o"), "--name", "n", "--objective", "temporal_dynamics", "--max-steps", "1"]
    for extra in ([], ["--init-from", "m.pt", "--init-drift-stats-from", "c.pt", "--psrc-max-hops", "2"]):
        args = run_foundation.build_parser().parse_args(base + extra)
        args.func(args)
    assert (seen[0].init_from, seen[0].init_drift_stats_from, seen[0].psrc_max_hops) == (None, None, None)
    assert (seen[1].init_from, seen[1].init_drift_stats_from, seen[1].psrc_max_hops) == ("m.pt", "c.pt", 2)
