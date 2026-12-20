"""Per-source term against precomputed conditionals (training/source_ot.py, --psrc-targets).

Opt-in: a zero weight with a table leaves the training history unchanged, and a positive weight adds the term without
changing the population batches and noise; a table that differs from the recorded hash is refused.
"""
from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cellworldmodel.script.run_intermediate_eval import _apply_source_ot_args, _build_validation_callback
from cellworldmodel.tests.test_clone_supervision import MetaAdapter, base_cfg, run, steps
from cellworldmodel.training.source_ot import (
    TARGETS_SCHEMA,
    check_source_ot_cfg,
    file_sha256,
    load_source_targets,
    ot_conditional,
    source_energy_score,
    source_ot_loss,
    source_targets_loss,
    transition_key,
)
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler

PAIRS = ((2.0, 4.0), (2.0, 6.0), (4.0, 6.0))


def write_targets(adapter, path, pairs=PAIRS, seed=0, **overrides):
    """A dense table over every training cell: Dirichlet rows over the training cells of the target time."""
    meta = adapter.meta
    times = meta["time"].astype(float).to_numpy()
    split = meta["split"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    archive = {"schema": np.array(TARGETS_SCHEMA), "metadata_sha256": np.array("m" * 64),
               "representations_sha256": np.array("r" * 64)}
    keys = []
    for s, t in pairs:
        key = transition_key(s, t)
        keys.append(key)
        src = np.where(np.isclose(times, s) & (split == "train"))[0]
        tgt = np.where(np.isclose(times, t) & (split == "train"))[0]
        archive[f"{key}__source_rows"] = src
        archive[f"{key}__target_rows"] = tgt
        archive[f"{key}__conditional"] = rng.dirichlet(np.full(len(tgt), 0.3), size=len(src)).astype(np.float32)
    archive["transitions"] = np.array(keys)
    archive.update(overrides)
    np.savez(path, **archive)
    return archive


def targets_cfg(path, lam=1.0, permute=False):
    return dict(base_cfg(), lambda_psrc=lam, psrc_targets={"path": str(path), "sha256": file_sha256(str(path))},
                psrc_permute=permute)


# ------------------------------------------------------------------------------------------ loader


def test_loader_maps_training_sources_to_rows(tmp_path):
    adapter = MetaAdapter()
    archive = write_targets(adapter, tmp_path / "t.npz")
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    targets = load_source_targets(str(tmp_path / "t.npz"), adapter, sampler, torch.device("cpu"))
    times = adapter.meta["time"].astype(float).to_numpy()
    for s, t in PAIRS:
        key = transition_key(s, t)
        table = targets.tables[key]
        rows_at_s = np.where(np.isclose(times, s))[0]
        src = archive[f"{key}__source_rows"]
        for i, r in enumerate(src):
            assert table.row_of_local[np.searchsorted(rows_at_s, r)] == i
        assert torch.equal(table.targets, torch.from_numpy(adapter.z[archive[f"{key}__target_rows"]]))
        assert targets.summary[key]["n_sources"] == len(src)
    assert targets.sha256 == file_sha256(str(tmp_path / "t.npz"))


@pytest.mark.parametrize("what", ["schema", "fingerprint", "pair", "coverage", "split", "rows", "sha"])
def test_loader_rejects_bad_tables(tmp_path, what):
    adapter = MetaAdapter()
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    path = tmp_path / "t.npz"
    expected = None
    if what == "schema":
        write_targets(adapter, path, schema=np.array("other"))
    elif what == "fingerprint":
        write_targets(adapter, path, metadata_sha256=np.array("x" * 64))
    elif what == "pair":
        write_targets(adapter, path, pairs=PAIRS[:2])
    elif what == "coverage":
        a = write_targets(adapter, path)
        write_targets(adapter, path, **{"2_4__source_rows": a["2_4__source_rows"][1:],
                                        "2_4__conditional": a["2_4__conditional"][1:]})
    elif what == "split":
        a = write_targets(adapter, path)
        times = adapter.meta["time"].astype(float).to_numpy()
        split = adapter.meta["split"].astype(str).to_numpy()
        val4 = np.where(np.isclose(times, 4.0) & (split == "val"))[0]
        write_targets(adapter, path, **{"2_4__target_rows": np.r_[a["2_4__target_rows"][:-1], val4[:1]]})
    elif what == "rows":
        a = write_targets(adapter, path)
        write_targets(adapter, path, **{"4_6__conditional": a["4_6__conditional"] * 1.01})
    else:
        write_targets(adapter, path)
        expected = "0" * 64
    with pytest.raises(ValueError):
        load_source_targets(str(path), adapter, sampler, torch.device("cpu"), expected_sha256=expected)


# ------------------------------------------------------------------------------------------ loss


def test_loss_scores_each_sampled_source_against_its_own_row(tmp_path):
    adapter = MetaAdapter()
    archive = write_targets(adapter, tmp_path / "t.npz")
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    targets = load_source_targets(str(tmp_path / "t.npz"), adapter, sampler, torch.device("cpu"))
    batch = sampler.sample_train_batch(6, np.random.default_rng(3))
    samples = torch.randn(6, 4, adapter.dim)
    std = torch.from_numpy(adapter.metric_std.reshape(-1).astype(np.float64))
    loss, info = source_targets_loss(samples, batch.source_index, batch.source_t, batch.target_t, targets, std)
    key = transition_key(batch.source_t, batch.target_t)
    times = adapter.meta["time"].astype(float).to_numpy()
    global_rows = np.where(np.isclose(times, batch.source_t))[0][batch.source_index]
    table_rows = [int(np.where(archive[f"{key}__source_rows"] == r)[0][0]) for r in global_rows]
    cond = torch.from_numpy(archive[f"{key}__conditional"][table_rows].astype(np.float64))
    cond = cond / cond.sum(1, keepdim=True)
    y = torch.from_numpy(adapter.z[archive[f"{key}__target_rows"]])
    expected = source_energy_score(samples, y, cond, std).mean()
    assert loss.dtype == torch.float32 and float(loss) == pytest.approx(float(expected), rel=1e-6)
    assert info["psrc_transition"] == key and np.isfinite(info["psrc_cond_eff_targets"])
    # the permutation control reassigns whole rows within the minibatch
    perm = np.random.default_rng(9).permutation(6)
    permuted, _ = source_targets_loss(samples, batch.source_index, batch.source_t, batch.target_t, targets, std,
                                      permute=True, rng=np.random.default_rng(9))
    assert float(permuted) == pytest.approx(float(source_energy_score(samples, y, cond[perm], std).mean()), rel=1e-6)
    with pytest.raises(ValueError, match="own generator"):
        source_targets_loss(samples, batch.source_index, batch.source_t, batch.target_t, targets, std, permute=True)
    val_local = sampler.split_for(batch.source_t).val[:6]
    with pytest.raises(ValueError, match="no target row"):
        source_targets_loss(samples, val_local, batch.source_t, batch.target_t, targets, std)


def test_loss_gradient_reaches_the_samples_only(tmp_path):
    adapter = MetaAdapter()
    write_targets(adapter, tmp_path / "t.npz")
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    targets = load_source_targets(str(tmp_path / "t.npz"), adapter, sampler, torch.device("cpu"))
    batch = sampler.sample_train_batch(6, np.random.default_rng(4))
    samples = torch.zeros(6, 3, adapter.dim, requires_grad=True)
    loss, _ = source_targets_loss(samples, batch.source_index, batch.source_t, batch.target_t, targets, None)
    loss.backward()
    assert torch.isfinite(samples.grad).all() and samples.grad.abs().sum() > 0
    assert not any(t.targets.requires_grad or t.conditional.requires_grad for t in targets.tables.values())


# ------------------------------------------------------------------------------------------ training loop


def test_zero_weight_with_targets_leaves_training_unchanged(tmp_path):
    adapter = MetaAdapter()
    write_targets(adapter, tmp_path / "t.npz")
    _, parent = run(MetaAdapter(), base_cfg())
    _, history = run(adapter, targets_cfg(tmp_path / "t.npz", lam=0.0))
    assert history == parent


@pytest.mark.parametrize("permute", [False, True])
def test_targets_add_the_term_and_keep_the_population_stream(tmp_path, permute):
    adapter = MetaAdapter()
    write_targets(adapter, tmp_path / "t.npz")
    _, parent = run(MetaAdapter(), base_cfg())
    model, history = run(adapter, targets_cfg(tmp_path / "t.npz", permute=permute), epochs=6)
    first, parent_first = steps(history)[0], steps(parent)[0]
    for key in ("mmd2", "w2_approx"):
        assert first[key] == parent_first[key]  # same population batch and noise at the first update
    assert first["loss"] != parent_first["loss"]
    assert all(np.isfinite(h["psrc_es"]) and h["lambda_psrc"] == 1.0 for h in steps(history))
    assert {h["psrc_transition"] for h in steps(history)} <= {transition_key(s, t) for s, t in PAIRS}
    assert all(torch.isfinite(p).all() for p in model.parameters())
    _, history3 = run(adapter, targets_cfg(tmp_path / "t.npz", lam=3.0, permute=permute), epochs=6)
    assert steps(history3)[0]["psrc_es"] == first["psrc_es"] and steps(history3)[0]["mmd2"] == first["mmd2"]


def test_permuted_targets_change_the_term_but_not_the_population_terms(tmp_path):
    adapter = MetaAdapter()
    write_targets(adapter, tmp_path / "t.npz")
    _, a = run(adapter, targets_cfg(tmp_path / "t.npz"))
    _, b = run(adapter, targets_cfg(tmp_path / "t.npz", permute=True))
    assert steps(a)[0]["mmd2"] == steps(b)[0]["mmd2"] and steps(a)[0]["w2_approx"] == steps(b)[0]["w2_approx"]
    assert steps(a)[0]["psrc_es"] != steps(b)[0]["psrc_es"]


def test_changed_table_is_refused(tmp_path):
    adapter = MetaAdapter()
    write_targets(adapter, tmp_path / "t.npz")
    cfg = targets_cfg(tmp_path / "t.npz")
    write_targets(adapter, tmp_path / "t.npz", seed=1)
    with pytest.raises(ValueError, match="differs from the recorded"):
        run(adapter, cfg)


# ------------------------------------------------------------------------------------------ CLI


def cli_args(**kw):
    base = dict(lambda_psrc=None, psrc_ot_epsilon=None, psrc_ot_reg_m=None, psrc_ot_coordinates=None,
                psrc_ot_max_iters=None, psrc_ot_tolerance=None, psrc_permute=False, psrc_targets=None)
    return argparse.Namespace(**dict(base, **kw))

