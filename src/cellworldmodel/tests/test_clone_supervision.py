"""Lineage (clone) supervision: per-source energy score against clone descendants.

Opt-in: with the clone validation attached and a zero clone weight, the training steps and the population validation
metrics equal those of the run without clone supervision; a positive weight adds the clone term on its own random
stream.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cellworldmodel.script.run_intermediate_eval import _build_validation_callback
from cellworldmodel.training.benchmark_loop import train_method
from cellworldmodel.training.clone_supervision import (
    CloneBatchSampler,
    CloneValidation,
    build_clone_supervision_arrays,
    clone_energy_score,
    load_clone_supervision,
    smooth_counts,
)
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler

CELLTYPES = ("Undifferentiated", "Baso", "Ccr7_DC", "Eos", "Erythroid", "Monocyte", "Neutrophil", "Mast", "Meg",
             "Lymphoid", "pDC")
CLASSES = ("Undifferentiated", "Neutrophil", "Monocyte", "Baso/Mast/Eos", "Meg/Erythroid", "Lymphoid/DC")
COLLAPSE = {"Undifferentiated": 0, "Neutrophil": 1, "Monocyte": 2, "Baso": 3, "Mast": 3, "Eos": 3, "Meg": 4,
            "Erythroid": 4, "Lymphoid": 5, "Ccr7_DC": 5, "pDC": 5}
FINE_TO_COARSE = np.array([COLLAPSE[c] for c in CELLTYPES])


# ------------------------------------------------------------------------------------------ the energy score


def brute_score(x, y):
    """Loop-level float64: mean over descendants of E|X - y| minus half the mean over k != k' of |X_k - X_k'|."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    k = len(x)
    cross = np.mean([np.linalg.norm(a - b) for a in x for b in y])
    within = np.sum([np.linalg.norm(x[i] - x[j]) for i in range(k) for j in range(k) if i != j]) / (k * (k - 1))
    return cross - 0.5 * within


def test_energy_score_matches_brute_force_with_padding_and_scaling():
    rng = np.random.default_rng(0)
    u, k, m, d = 4, 5, 6, 3
    x = torch.from_numpy(rng.normal(size=(u, k, d)))
    y = torch.from_numpy(rng.normal(0.4, 1.3, size=(u, m, d)))
    mask = torch.zeros(u, m, dtype=torch.bool)
    for i, n in enumerate((6, 1, 3, 4)):
        mask[i, :n] = True
    std = torch.tensor([2.0, 0.5, 1.5], dtype=torch.float64)
    got = clone_energy_score(x.float(), y.float(), mask, std)
    expected = [brute_score(x[i].numpy() / std.numpy(), y[i, :int(mask[i].sum())].numpy() / std.numpy())
                for i in range(u)]
    assert got.dtype == torch.float64
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-6)
    # padded rows do not matter
    y2 = y.clone()
    y2[~mask] = 1e6
    assert torch.equal(clone_energy_score(x.float(), y2.float(), mask, std), got)


def test_energy_score_is_proper_in_expectation():
    """Gaussian truth: the true distribution has the lowest expected score among shifted or rescaled ones."""
    rng = np.random.default_rng(1)
    y = torch.from_numpy(rng.normal(size=(4000, 1, 2)))
    mask = torch.ones(4000, 1, dtype=torch.bool)

    def expected(loc, scale):
        x = torch.from_numpy(rng.normal(loc, scale, size=(4000, 16, 2)))
        return float(clone_energy_score(x, y, mask).mean())
    truth = expected(0.0, 1.0)
    assert truth < expected(0.5, 1.0) and truth < expected(0.0, 0.5) and truth < expected(0.0, 2.0)


def test_energy_score_gradients_are_finite_with_duplicates():
    x = torch.zeros(2, 3, 2, requires_grad=True)
    y = torch.zeros(2, 2, 2)
    clone_energy_score(x, y, torch.ones(2, 2, dtype=torch.bool)).sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("args,message", [
    ((torch.zeros(2, 1, 2), torch.zeros(2, 2, 2), torch.ones(2, 2, dtype=torch.bool)), "two samples"),
    ((torch.zeros(2, 3, 2), torch.zeros(2, 2, 2), torch.zeros(2, 2, dtype=torch.bool)), "at least one descendant"),
    ((torch.zeros(2, 3, 2), torch.zeros(3, 2, 2), torch.ones(3, 2, dtype=torch.bool)), "expected"),
])
def test_energy_score_rejects_invalid_inputs(args, message):
    with pytest.raises(ValueError, match=message):
        clone_energy_score(*args)


# ------------------------------------------------------------------------------------------ synthetic data


class Fingerprint:
    def __init__(self, sha256):
        self.sha256 = sha256


def synthetic_cells(seed=0):
    """Three times, per-cell splits, clones spanning days 2-6, eleven fine cell types."""
    rng = np.random.default_rng(seed)
    rows = []
    for clone in range(60):
        for t, n in ((2.0, rng.integers(1, 3)), (4.0, rng.integers(0, 4)), (6.0, rng.integers(0, 6))):
            for _ in range(n):
                rows.append((t, clone))
    for t in (2.0, 4.0, 6.0):  # unbarcoded cells
        rows += [(t, -1)] * 30
    times = np.array([r[0] for r in rows])
    clone_of = np.array([r[1] for r in rows])
    split = rng.choice(["train", "val", "test"], size=len(rows), p=[0.6, 0.2, 0.2])
    cell_type = np.where(times == 2.0, "Undifferentiated", rng.choice(CELLTYPES, size=len(rows)))
    return times, split, cell_type, clone_of


class MetaAdapter:
    """Minimal stand-in for the paper benchmark adapter: metadata rows, coords_by_t in metadata order, scorer
    statistics."""

    def __init__(self, seed=0):
        times, split, cell_type, clone_of = synthetic_cells(seed)
        self.meta = pd.DataFrame({"time": times, "split": split, "cell_type": cell_type})
        rng = np.random.default_rng(seed + 1)
        self.dim = 3
        z = (rng.normal(size=(len(times), self.dim)) + times[:, None] * 0.3).astype(np.float32)
        self.z = z
        self.timepoints = [2.0, 4.0, 6.0]
        self.coords_by_t = {t: z[np.isclose(times, t)] for t in self.timepoints}
        from cellworldmodel.training.split_policy import SplitIndices
        self.splits_by_t = {}
        for t in self.timepoints:
            local = split[np.isclose(times, t)]
            self.splits_by_t[t] = SplitIndices(train=np.where(local == "train")[0], val=np.where(local == "val")[0],
                                               test=np.where(local == "test")[0])
        train = split == "train"
        self.metric_mean = z[train].mean(axis=0, keepdims=True).astype(np.float32)
        self.metric_std = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        self.input_fingerprints = {"metadata": Fingerprint("m" * 64), "representations": Fingerprint("r" * 64)}
        self.clone_of = clone_of


def write_supervision(adapter, path, **overrides):
    meta = adapter.meta
    archive, counts = build_clone_supervision_arrays(
        meta["time"].to_numpy(), meta["split"].to_numpy(), meta["cell_type"].to_numpy(), adapter.clone_of,
        celltypes=CELLTYPES, fine_to_coarse=FINE_TO_COARSE, classes=CLASSES)
    archive.update(metadata_sha256=np.array("m" * 64), representations_sha256=np.array("r" * 64),
                   metric_mean=adapter.metric_mean, metric_std=adapter.metric_std)
    archive.update(overrides)
    np.savez(path, **archive)
    return archive, counts


def test_builder_holds_out_test_and_validation_clones(tmp_path):
    adapter = MetaAdapter()
    archive, counts = write_supervision(adapter, tmp_path / "s.npz")
    meta = adapter.meta
    t, split, clone = meta["time"].to_numpy(), meta["split"].to_numpy(), adapter.clone_of
    test = set(np.unique(clone[(t == 2) & (split == "test") & (clone >= 0)]).tolist())
    val = set(np.unique(clone[(t == 2) & (split == "val") & (clone >= 0)]).tolist()) - test
    assert set(archive["test_clones"].tolist()) == test and set(archive["val_clones"].tolist()) == val
    assert not set(archive["train_clones"].tolist()) & (test | val)
    for key in ("train_source_rows", "train_target_rows", "val_atlas_rows"):
        assert set(split[archive[key]]) == {"train"}
    assert not set(clone[archive["val_atlas_rows"]].tolist()) & (test | val)
    assert set(split[archive["val_source_rows"]]) == {"val"}
    assert set(clone[archive["val_source_rows"]].tolist()) <= val
    for tag in ("t4", "t6"):
        size = archive[f"val_composition_{tag}"].sum(1)
        assert (size[archive[f"val_eval_clones_{tag}"]] >= 2).all()
        assert archive[f"val_global_prior_{tag}"].sum() == pytest.approx(1.0)
    assert counts["test_clones"] == len(test)


def test_loader_builds_families_and_rejects_leaks(tmp_path):
    adapter = MetaAdapter()
    archive, _ = write_supervision(adapter, tmp_path / "s.npz")
    sup = load_clone_supervision(str(tmp_path / "s.npz"), adapter, (2.0, 4.0))
    assert sup.sha256 == hashlib.sha256((tmp_path / "s.npz").read_bytes()).hexdigest()
    np.testing.assert_array_equal(sup.source_coords, adapter.z[archive["train_source_rows"]])
    np.testing.assert_array_equal(sup.target_coords, adapter.z[archive["train_target_rows"]])
    fam = sup.families[2.0]
    for c, sources, targets in zip(fam.clones, fam.sources, fam.targets):
        assert (adapter.clone_of[archive["train_source_rows"][sources]] == c).all()
        assert all(t > 2.0 for t in targets)
        for t, idx in targets.items():
            rows = archive["train_target_rows"][idx]
            assert (adapter.clone_of[rows] == c).all() and (adapter.meta["time"].to_numpy()[rows] == t).all()
    assert set(sup.families[4.0].targets[0]) == {6.0}
    # a validation-split row among the training sources is rejected
    bad = archive["train_source_rows"].copy()
    bad[0] = archive["val_source_rows"][0]
    write_supervision(adapter, tmp_path / "bad.npz", train_source_rows=bad,
                      train_source_clone=adapter.clone_of[bad])
    with pytest.raises(ValueError, match="split"):
        load_clone_supervision(str(tmp_path / "bad.npz"), adapter)
    # a training clone that is also a validation clone is rejected
    write_supervision(adapter, tmp_path / "overlap.npz",
                      train_clones=np.union1d(archive["train_clones"], archive["val_clones"][:1]))
    with pytest.raises(ValueError, match="overlap"):
        load_clone_supervision(str(tmp_path / "overlap.npz"), adapter)
    # a different metadata file is rejected
    adapter.input_fingerprints["metadata"] = Fingerprint("x" * 64)
    with pytest.raises(ValueError, match="fingerprint"):
        load_clone_supervision(str(tmp_path / "s.npz"), adapter)


def test_sampler_is_clone_uniform_and_caps_descendants(tmp_path):
    adapter = MetaAdapter()
    write_supervision(adapter, tmp_path / "s.npz")
    sup = load_clone_supervision(str(tmp_path / "s.npz"), adapter)
    sampler = CloneBatchSampler(sup, 2.0, batch_size=4000, max_targets=2, device=torch.device("cpu"))
    source, delta, targets, mask = sampler.sample(np.random.default_rng(0))
    assert source.shape == (4000, 3) and targets.shape == (4000, 2, 3) and mask.any(1).all()
    assert set(np.unique(delta.numpy()).tolist()) <= {2.0, 4.0}
    # every source row identifies its clone; clone frequencies are uniform
    lookup = {tuple(row): c for c, s in zip(sampler.family.clones, sampler.family.sources)
              for row in sup.source_coords[s].tolist()}
    drawn = np.array([lookup[tuple(row)] for row in source.numpy().tolist()])
    freq = np.bincount(np.searchsorted(sampler.family.clones, drawn), minlength=len(sampler.family.clones)) / 4000
    assert np.abs(freq - 1 / len(sampler.family.clones)).max() < 4 * np.sqrt(1 / len(sampler.family.clones) / 4000)


# ------------------------------------------------------------------------------------------ validation


class ShiftModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(3))
        self.log_scale = torch.nn.Parameter(torch.zeros(3))

    def forward(self, source, delta, noise, **_):
        return source[:, None, :] + self.offset * delta[:, None, None] + self.log_scale.exp() * 0.5 * noise


def test_validation_log_score_matches_an_independent_computation(tmp_path):
    from sklearn.neighbors import KNeighborsClassifier
    adapter = MetaAdapter()
    archive, _ = write_supervision(adapter, tmp_path / "s.npz", classifier_neighbors=np.array(3))
    sup = load_clone_supervision(str(tmp_path / "s.npz"), adapter)
    val = CloneValidation(sup, adapter, torch.device("cpu"), samples=6, seed=0, threads=1)
    model = ShiftModel().eval()
    torch.manual_seed(123)
    before = torch.rand(1)
    torch.manual_seed(123)
    out = val.evaluate(model)
    assert torch.equal(torch.rand(1), before)  # the training RNG stream is untouched
    mu, sd = adapter.metric_mean, adapter.metric_std
    clf = KNeighborsClassifier(n_neighbors=3).fit((adapter.z[archive["val_atlas_rows"]] - mu) / sd,
                                                  archive["val_atlas_names"])
    source = adapter.z[archive["val_source_rows"]]
    for t in (4.0, 6.0):
        gen = torch.Generator().manual_seed(0)
        eps = torch.randn(len(source), 6, 3, generator=gen)
        preds = model(torch.from_numpy(source), torch.full((len(source),), t - 2.0), eps).detach().numpy()
        clones = archive[f"val_eval_clones_t{int(t)}"]
        keep = np.isin(archive["val_source_clone"], clones)
        names = clf.predict(((preds[keep].reshape(-1, 3) - mu) / sd).astype(np.float32))
        coarse = FINE_TO_COARSE[[CELLTYPES.index(n) for n in names]].reshape(-1, 6)
        counts = np.stack([(coarse == c).sum(1) for c in range(6)], 1)
        q = archive[f"val_composition_t{int(t)}"][archive["val_source_clone"][keep]].astype(float)
        q /= q.sum(1, keepdims=True)
        ce = -(q * np.log((counts + 0.5) / 9.0)).sum(1)
        per_clone = pd.Series(ce).groupby(archive["val_source_clone"][keep]).mean()
        assert out[f"val_clone_logscore_t{int(t)}"] == pytest.approx(per_clone.mean(), rel=1e-12)
        prior = (6 * archive[f"val_global_prior_t{int(t)}"] + 0.5) / 9.0
        prior_score = pd.Series(-(q * np.log(prior)).sum(1)).groupby(archive["val_source_clone"][keep]).mean().mean()
        assert out[f"val_clone_ig_t{int(t)}"] == pytest.approx(prior_score - per_clone.mean(), rel=1e-10)
        assert np.isfinite(out[f"val_clone_es_t{int(t)}"])
    assert smooth_counts(np.zeros((1, 6)), 64)[0, 0] == pytest.approx(0.5 / 67)


# ------------------------------------------------------------------------------------------ training loop


def base_cfg():
    return dict(lr=.05, batch_size=6, K=3, sinkhorn_eps=.1, lambda_mmd=1., lambda_w2=1., grad_clip=1.,
                transport_objective="energy", transport_blur=.05, transport_energy_coordinates="standardized",
                loss_balancer="uncertainty")


def run(adapter, cfg, *, supervision=None, validation=None, metric="val_energy_standardized_mean", epochs=3,
        train=train_method, build=_build_validation_callback):
    torch.manual_seed(0)
    model = ShiftModel()
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    args = argparse.Namespace(seed=0, validation_source_subsample=8, validation_max_target=10, validation_max_preds=12,
                              validation_metric=metric)
    kwargs = {"clone_validation": validation} if validation is not None else {}
    callback = build(model, adapter, sampler, torch.device("cpu"), cfg, args, **kwargs)
    extra = {"clone_supervision": supervision} if supervision is not None else {}
    history = train("m1", adapter, model, torch.device("cpu"), cfg, epochs=epochs, seed=0, log_every=1,
                    sampler=sampler, validation_callback=callback, validation_every=1, validation_metric=metric,
                    early_stopping_patience=5, early_stopping_min_delta=0.0, restore_best_validation=True, **extra)
    return model, history


def steps(history):
    return [h for h in history if "event" not in h]


def test_clone_validation_and_zero_weight_leave_training_unchanged(tmp_path):
    adapter = MetaAdapter()
    write_supervision(adapter, tmp_path / "s.npz", classifier_neighbors=np.array(3))
    sup = load_clone_supervision(str(tmp_path / "s.npz"), adapter)
    _, parent = run(adapter, base_cfg())
    val = CloneValidation(sup, adapter, torch.device("cpu"), samples=4, seed=0, threads=1)
    cfg = dict(base_cfg(), lambda_clone=0.0)
    model, history = run(adapter, cfg, supervision=sup, validation=val, metric="val_clone_logscore_t6")
    assert steps(history) == steps(parent)
    checks = [h for h in history if h.get("event") == "validation"]
    assert all(np.isfinite(h["val_clone_logscore_t6"]) and np.isfinite(h["val_energy_standardized_mean"])
               for h in checks)
    parent_checks = [h for h in parent if h.get("event") == "validation"]
    for a, b in zip(checks, parent_checks):
        assert a["val_w2_mean"] == b["val_w2_mean"] and a["val_energy_standardized_mean"] == b["val_energy_standardized_mean"]


def test_positive_weight_adds_the_clone_term_with_an_isolated_stream(tmp_path):
    adapter = MetaAdapter()
    write_supervision(adapter, tmp_path / "s.npz", classifier_neighbors=np.array(3))
    sup = load_clone_supervision(str(tmp_path / "s.npz"), adapter, (2.0, 4.0))
    _, parent = run(adapter, base_cfg())
    cfg = dict(base_cfg(), lambda_clone=1.0, clone_batch_size=5, clone_extra_batch_size=3, clone_samples=4,
               clone_max_descendants=2, clone_source_times=[2.0])
    model, history = run(adapter, cfg, supervision=sup)
    first, parent_first = steps(history)[0], steps(parent)[0]
    for key in ("mmd2", "w2_approx"):
        assert first[key] == parent_first[key]  # same population batch and noise at the first update
    assert first["loss"] != parent_first["loss"] and np.isfinite(first["clone_es"])
    assert all(np.isfinite(h["clone_es"]) for h in steps(history))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    # adding the day-4 family leaves the day-2 family's first-update term unchanged
    cfg4 = dict(cfg, clone_source_times=[2.0, 4.0])
    _, history4 = run(adapter, cfg4, supervision=sup)
    assert steps(history4)[0]["clone_es_s2"] == first["clone_es_s2"]
    assert steps(history4)[0]["clone_es"] == pytest.approx(first["clone_es_s2"] + steps(history4)[0]["clone_es_s4"])
    with pytest.raises(ValueError, match="clone supervision"):
        run(adapter, cfg)
