"""Opt-in learned metric for the energy transport objective.

``--transport-energy-metric`` records ``transport_energy_metric`` (path) and its sha256 in cfg; the training loop then
applies the fixed linear map W (k, dim) of that file after the coordinate standardization of the energy transport
term, |W (x - y) / std|. Validation is unchanged. An identity metric gives the default estimator and the default
training run bit for bit; any other metric changes only the transport term.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cellworldmodel.script.run_intermediate_eval import _build_validation_callback
from cellworldmodel.tests.test_energy_transport import Model, StandardizedAdapter, brute_energy, clouds
from cellworldmodel.training.benchmark_loop import train_method
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler
from cellworldmodel.training.transport_objective import (
    ENERGY_METRIC_SCHEMA,
    energy_distance_loss,
    load_energy_metric,
    training_transport,
)



def write_metric(path, W, schema=ENERGY_METRIC_SCHEMA):
    np.savez(path, schema=np.array(schema), W=np.asarray(W, dtype=np.float64))
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


STD = torch.tensor([2.0, 0.5, 1.5, 1.0], dtype=torch.float64)


# ------------------------------------------------------------------ the estimator


def test_identity_metric_is_bitwise_the_default():
    x, y = clouds(k=3)
    base = energy_distance_loss(x, y, samples_per_source=3, coordinate_std=STD)
    assert torch.equal(energy_distance_loss(x, y, samples_per_source=3, coordinate_std=STD, metric_transform=None), base)
    assert torch.equal(energy_distance_loss(x, y, samples_per_source=3, coordinate_std=STD,
                                            metric_transform=torch.eye(4, dtype=torch.float64)), base)


@pytest.mark.parametrize("weighted", [False, True])
def test_metric_equals_brute_force_on_transformed_clouds(weighted):
    x, y = clouds(k=3)
    rng = np.random.default_rng(1)
    W = rng.normal(size=(2, 4))
    weights = torch.from_numpy(rng.uniform(0.5, 2.0, size=len(x))) if weighted else None
    got = energy_distance_loss(x, y, samples_per_source=3, coordinate_std=STD, metric_transform=W, weight_x=weights)
    xt = (x.numpy() / STD.numpy()) @ W.T
    yt = (y.numpy() / STD.numpy()) @ W.T
    assert float(got) == pytest.approx(brute_energy(xt, yt, 3, None if weights is None else weights.numpy()), rel=1e-10)


def test_orthogonal_metric_is_invariant_and_scale_is_linear():
    x, y = clouds(k=3)
    base = energy_distance_loss(x, y, samples_per_source=3, coordinate_std=STD)
    Q, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(4, 4)))
    assert float(energy_distance_loss(x, y, samples_per_source=3, coordinate_std=STD, metric_transform=Q)) \
        == pytest.approx(float(base), rel=1e-10)
    assert float(energy_distance_loss(x, y, samples_per_source=3, coordinate_std=STD,
                                      metric_transform=3.0 * np.eye(4))) == pytest.approx(3.0 * float(base), rel=1e-12)


def test_low_rank_metric_ignores_its_null_space():
    x, y = clouds(k=3)
    W = np.array([[1.0, 0.0, 0.0, 0.0]])
    moved = x.clone()
    moved[:, 1:] += torch.from_numpy(np.random.default_rng(3).normal(size=(len(x), 3)))
    a = energy_distance_loss(x, y, samples_per_source=3, coordinate_std=STD, metric_transform=W)
    b = energy_distance_loss(moved, y, samples_per_source=3, coordinate_std=STD, metric_transform=W)
    assert torch.equal(a, b)


def test_metric_gradients_are_finite_with_duplicate_points():
    x = torch.zeros(6, 4, dtype=torch.float64, requires_grad=True)
    y = torch.zeros(4, 4, dtype=torch.float64)
    energy_distance_loss(x, y, samples_per_source=2, metric_transform=np.ones((1, 4))).backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("W", [np.ones((2, 3)), np.ones(4), np.array([[np.nan, 0.0, 0.0, 0.0]])])
def test_invalid_metric_is_rejected(W):
    x, y = clouds(k=3)
    with pytest.raises(ValueError, match="metric_transform"):
        energy_distance_loss(x, y, samples_per_source=3, metric_transform=W)


def test_training_transport_passes_the_metric_for_energy_only():
    x, y = clouds(k=3)
    W = np.random.default_rng(4).normal(size=(3, 4))
    cfg = {"transport_objective": "energy"}
    assert torch.equal(training_transport(x, y, cfg, samples_per_source=3, metric_transform=W),
                       energy_distance_loss(x, y, samples_per_source=3, metric_transform=W))
    assert torch.equal(training_transport(x, y, cfg, samples_per_source=3),
                       energy_distance_loss(x, y, samples_per_source=3))
    with pytest.raises(ValueError, match="energy"):
        training_transport(x, y, {"transport_objective": "legacy", "sinkhorn_eps": .1}, metric_transform=W)


def test_load_energy_metric_checks_schema_shape_and_hash(tmp_path):
    W = np.random.default_rng(5).normal(size=(3, 4))
    digest = write_metric(tmp_path / "m.npz", W)
    got, seen = load_energy_metric(tmp_path / "m.npz", 4, digest)
    assert seen == digest and got.dtype == torch.float64 and np.array_equal(got.numpy(), W)
    with pytest.raises(ValueError, match="sha256"):
        load_energy_metric(tmp_path / "m.npz", 4, "0" * 64)
    with pytest.raises(ValueError, match="matrix"):
        load_energy_metric(tmp_path / "m.npz", 5)
    write_metric(tmp_path / "s.npz", W, schema="other")
    with pytest.raises(ValueError, match="schema"):
        load_energy_metric(tmp_path / "s.npz", 4)
    write_metric(tmp_path / "n.npz", np.full((2, 4), np.inf))
    with pytest.raises(ValueError, match="finite"):
        load_energy_metric(tmp_path / "n.npz", 4)


# ------------------------------------------------------------------ training loop


def base_cfg():
    return dict(lr=.05, batch_size=6, K=3, sinkhorn_eps=.1, lambda_mmd=1., lambda_w2=1., grad_clip=1.,
                transport_objective="energy", transport_blur=.05, transport_energy_coordinates="standardized",
                loss_balancer="uncertainty")


def run(cfg, *, train=train_method, build=_build_validation_callback, epochs=3):
    torch.manual_seed(0)
    model = Model()
    adapter = StandardizedAdapter()
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    args = argparse.Namespace(seed=0, validation_source_subsample=8, validation_max_target=10, validation_max_preds=12,
                              validation_metric="val_energy_standardized_mean")
    callback = build(model, adapter, sampler, torch.device("cpu"), cfg, args)
    history = train("m1", adapter, model, torch.device("cpu"), cfg, epochs=epochs, seed=0, log_every=1, sampler=sampler,
                    validation_callback=callback, validation_every=1, validation_metric="val_energy_standardized_mean",
                    early_stopping_patience=5, early_stopping_min_delta=0.0, restore_best_validation=True)
    return model, history


def steps(history):
    return [h for h in history if "event" not in h]


def test_identity_metric_file_trains_exactly_like_the_default(tmp_path):
    digest = write_metric(tmp_path / "i.npz", np.eye(2))
    _, default = run(base_cfg())
    model, history = run(dict(base_cfg(), transport_energy_metric=str(tmp_path / "i.npz"),
                              transport_energy_metric_sha256=digest))
    assert history == default


def test_metric_changes_only_the_transport_term(tmp_path):
    digest = write_metric(tmp_path / "w.npz", np.array([[1.0, 0.0]]))
    _, default = run(base_cfg())
    model, history = run(dict(base_cfg(), transport_energy_metric=str(tmp_path / "w.npz"),
                              transport_energy_metric_sha256=digest))
    first, parent = steps(history)[0], steps(default)[0]
    assert first["mmd2"] == parent["mmd2"] and first["w2_approx"] != parent["w2_approx"]
    assert all(np.isfinite(h["w2_approx"]) and np.isfinite(h["loss"]) for h in steps(history))
    validation = [h for h in history if h.get("event") == "validation"]
    assert all(np.isfinite(h["val_energy_standardized_mean"]) for h in validation)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_metric_in_cfg_needs_the_energy_objective_and_the_recorded_hash(tmp_path):
    digest = write_metric(tmp_path / "w.npz", np.array([[1.0, 0.0]]))
    with pytest.raises(ValueError, match="energy"):
        run(dict(base_cfg(), transport_objective="legacy", transport_energy_metric=str(tmp_path / "w.npz")), epochs=1)
    with pytest.raises(ValueError, match="sha256"):
        run(dict(base_cfg(), transport_energy_metric=str(tmp_path / "w.npz"),
                 transport_energy_metric_sha256="0" * 64), epochs=1)
    assert digest
