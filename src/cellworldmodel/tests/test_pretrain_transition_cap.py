"""Opt-in horizon cap of the pretraining transition table (FoundationDynamicsTrainOptions.max_transition_delta).

* cap_transition_index keeps the rows with delta <= H in order (the same frame when none is dropped) and records the
  dropped rows; it refuses a cap that drops everything.
* With the cap the dropped transitions are gone before the time scale (largest delta) and tau_init (median delta) are
  computed: train_cfg's time-delta scales and the model's tau come from the kept rows, the sampler draws kept rows
  only, the held-out validation transitions are capped too, and transition_cap is recorded outside train_cfg.
* A cap at or above the largest delta equals the run without the option bit for bit (same table, scale and run).
* The cap is refused for other objectives, when not finite and positive, and with the per-source term; the resume
  signature records it only when it is set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from cellworldmodel.foundation import dynamics_train
from cellworldmodel.foundation.transition_index import build_transition_index, write_transition_index
from cellworldmodel.tests.test_pretrain_memory_option import CFG, STOCHLAND, fit, make_corpus, same_state, untimed



def long_corpus(root):
    """make_corpus (two leaves, times 1, 2, 4) plus a third leaf with times 1, 2 and 20: its 1 -> 20 and 2 -> 20 pairs
    exceed a cap of 3 (the base corpus's largest delta)."""
    corpus = make_corpus(root)
    cells = pd.read_parquet(corpus["catalog_dir"] / "cell_index.parquet")
    rng = np.random.default_rng(5)
    extra, z = [], []
    start = int(cells["global_cell_id"].max()) + 1
    for t in (1.0, 2.0, 20.0):
        for k in range(24):
            extra.append({"global_cell_id": start + len(extra), "foundation_split": "val" if k % 4 == 0 else "train",
                          "leaf_dataset": "C", "timepoint": t})
            z.append(rng.normal(t / 5.0, 1.0, 6))
    extra = pd.DataFrame(extra)
    pd.concat([cells, extra], ignore_index=True).to_parquet(corpus["catalog_dir"] / "cell_index.parquet", index=False)
    cache = corpus["latent_cache_dir"]
    index = pd.read_parquet(cache / "index.parquet")
    z = np.asarray(z, dtype=np.float32)
    rows = []
    for split in ("train", "val"):
        sel = (extra["foundation_split"] == split).to_numpy()
        np.save(cache / split / "shard_000001.npy", z[sel])
        rows += [{"global_cell_id": int(g), "foundation_split": split, "shard_path": f"{split}/shard_000001.npy",
                  "row_in_shard": r} for r, g in enumerate(extra.loc[sel, "global_cell_id"])]
    pd.concat([index, pd.DataFrame(rows)], ignore_index=True).to_parquet(cache / "index.parquet", index=False)
    write_transition_index(build_transition_index(corpus["catalog_dir"]), corpus["transition_index_dir"])
    return corpus


def test_cap_function_keeps_order_and_records_drops():
    t = pd.DataFrame({"transition_id": range(4), "leaf_dataset": ["A", "C", "A", "C"], "source_t": [1.0, 1.0, 2.0, 2.0],
                      "target_t": [2.0, 20.0, 4.0, 20.0], "delta": [1.0, 19.0, 2.0, 18.0]})
    kept, rec = dynamics_train.cap_transition_index(t, 3.0)
    assert kept["transition_id"].tolist() == [0, 2]
    assert rec["rows_before"] == 4 and rec["rows_after"] == 2 and rec["max_delta_after"] == 2.0
    assert [d["delta"] for d in rec["dropped"]] == [19.0, 18.0] and rec["max_delta_before"] == 19.0
    same, rec2 = dynamics_train.cap_transition_index(t, 19.0)
    assert same is t and rec2["dropped"] == [] and rec2["rows_after"] == 4
    with pytest.raises(ValueError, match="drops every transition"):
        dynamics_train.cap_transition_index(t, 0.5)


def test_cap_drops_long_transitions_before_the_time_scale(tmp_path, monkeypatch):
    corpus = long_corpus(tmp_path)
    full = pd.read_parquet(corpus["transition_index_dir"] / "transition_index.parquet")
    assert float(full["delta"].max()) == 19.0
    seen = {}
    build = dynamics_train.build_foundation_dynamics_cfg

    def spy(**kw):                                           # the table the time scale and tau_init are computed from
        seen["deltas"] = kw["transition_index"]["delta"].to_numpy(dtype=float)
        seen["out"] = build(**kw)
        return seen["out"]
    monkeypatch.setattr(dynamics_train, "build_foundation_dynamics_cfg", spy)
    trainer = dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
        output_dir=tmp_path / "capped", objective="temporal_dynamics", max_steps=3, batch_size=8, seed=0, k_samples=2,
        dit_size="tiny", checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy",
        experiment=STOCHLAND, max_transition_delta=3.0, **corpus))
    kept = full[full["delta"] <= 3.0]
    assert trainer.train_cfg["wdit_time_delta_scale"] == float(kept["delta"].max()) == 3.0
    assert trainer.train_cfg["wdit_curl_time_delta_scale"] == 3.0
    assert sorted(seen["deltas"]) == sorted(kept["delta"]) and seen["deltas"].max() == 3.0
    assert seen["out"][2] == max(float(np.median(kept["delta"])) / np.log(2.0), 1e-6)     # tau_init of the kept rows
    sampler_rows = trainer.transition_latents.id_sampler.transitions
    assert len(sampler_rows) == len(kept) and float(sampler_rows["delta"].max()) == 3.0
    rng = np.random.default_rng(0)
    assert all(trainer.transition_latents.id_sampler.sample(4, rng).delta <= 3.0 for _ in range(50))
    for _ in range(20):                                       # held-out validation transitions are capped as well
        assert float(trainer._sample_val_transition_latents(8)[2][0]) <= 3.0
    cap = trainer.transition_cap
    assert cap["rows_before"] == len(full) and cap["rows_after"] == len(kept)
    assert sorted((d["source_t"], d["target_t"]) for d in cap["dropped"]) == [(1.0, 20.0), (2.0, 20.0)]
    trainer.fit()
    ckpt = torch.load(tmp_path / "capped" / "model.pt", map_location="cpu", weights_only=False)
    assert ckpt["config"]["transition_cap"] == cap and "max_transition_delta" not in ckpt["config"]["train_cfg"]


def test_cap_at_or_above_the_largest_delta_equals_the_run_without_it(tmp_path):
    corpus = make_corpus(tmp_path)
    largest = float(pd.read_parquet(corpus["transition_index_dir"] / "transition_index.parquet")["delta"].max())
    off = fit(dynamics_train, tmp_path, corpus, "off", experiment=STOCHLAND, max_steps=3)
    on = fit(dynamics_train, tmp_path, corpus, "on", experiment=STOCHLAND, max_steps=3, max_transition_delta=largest)
    assert same_state(off["state"], on["state"]) and off["history"] == on["history"]
    assert off["config"]["train_cfg"] == on["config"]["train_cfg"]
    assert on["config"]["transition_cap"]["dropped"] == [] and "transition_cap" not in off["config"]


def test_refusals_and_signature(tmp_path):
    corpus = make_corpus(tmp_path)
    base = dict(output_dir=tmp_path / "x", max_steps=2, batch_size=8, seed=0, k_samples=2, dit_size="tiny",
                device="cpu", experiment=STOCHLAND, **corpus)
    with pytest.raises(ValueError, match="temporal_dynamics"):
        dynamics_train.check_transition_cap(dynamics_train.FoundationDynamicsTrainOptions(
            objective="static_dit_reconstruction", max_transition_delta=3.0, **base))
    with pytest.raises(ValueError, match="finite positive"):
        dynamics_train.check_transition_cap(dynamics_train.FoundationDynamicsTrainOptions(
            objective="temporal_dynamics", max_transition_delta=0.0, **base))
    with pytest.raises(ValueError, match="per-source"):
        dynamics_train.check_transition_cap(dynamics_train.FoundationDynamicsTrainOptions(
            objective="temporal_dynamics", max_transition_delta=3.0, lambda_psrc=1.0, **base))
    trainer = dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
        objective="temporal_dynamics", transport_objective="energy", max_transition_delta=3.0, **base))
    assert trainer._resume_signature()["max_transition_delta"] == 3.0
    plain = dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
        objective="temporal_dynamics", transport_objective="energy", **{**base, "output_dir": tmp_path / "y"}))
    assert "max_transition_delta" not in plain._resume_signature()
