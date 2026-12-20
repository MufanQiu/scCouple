"""Energy-distance transport term and energy-based checkpoint selection.

* ``transport_objective="energy"``: unbiased energy distance between the predicted cloud
  (n_src * K source-major rows, optional growth weights) and the target batch, with
  same-source pairs left out of the X-X' term.
* ``--validation-metric val_energy_mean``: early stopping and best-checkpoint selection on
  the unbiased energy distance of the val_w2_mean clouds.

Both are opt-in. Asking for the energy metric leaves the default validation keys and values
unchanged and adds the energy beside them.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
from cellworldmodel.script.run_intermediate_eval import _build_validation_callback
from cellworldmodel.training import benchmark_loop, transport_objective
from cellworldmodel.training.benchmark_loop import train_method
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler
from cellworldmodel.training.transport_objective import (
    energy_coordinate_std,
    energy_distance_loss,
    training_transport,
)



def brute_energy(x, y, k, weights=None):
    """Loop-level float64 U-statistic: cross over all pairs, X-X' over different-source pairs."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    n, m = len(x), len(y)
    a = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, np.float64) / np.sum(weights)
    cross = sum(a[i] * np.linalg.norm(x[i] - y[j]) / m for i in range(n) for j in range(m))
    num = den = 0.0
    for i in range(n):
        for j in range(n):
            if i // k != j // k:
                num += a[i] * a[j] * np.linalg.norm(x[i] - x[j])
                den += a[i] * a[j]
    yy = sum(np.linalg.norm(y[i] - y[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    return 2 * cross - num / den - yy


def clouds(n_src=5, k=3, m=7, d=4, seed=0, shift=0.3):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.normal(size=(n_src * k, d)))
    y = torch.from_numpy(rng.normal(shift, 1.2, size=(m, d)))
    return x, y


# ------------------------------------------------------------------ the estimator


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("weighted", [False, True])
def test_energy_loss_matches_brute_force_u_statistic(k, weighted):
    x, y = clouds(k=k)
    w = torch.from_numpy(np.random.default_rng(4).uniform(0.2, 3.0, size=len(x))) if weighted else None
    value = energy_distance_loss(x, y, samples_per_source=k, weight_x=w)
    assert value.dtype == torch.float64
    assert value.item() == pytest.approx(brute_energy(x, y, k, None if w is None else w.numpy()), rel=1e-12, abs=1e-12)


def test_one_sample_per_source_equals_the_scorer_energy_distance():
    x, y = clouds(n_src=40, k=1, m=33, d=6)
    assert energy_distance_loss(x, y, samples_per_source=1).item() == pytest.approx(
        energy_distance_unbiased(x, y), rel=1e-12, abs=1e-12)


def test_uniform_weights_equal_no_weights_and_float32_matches():
    x, y = clouds(k=3)
    plain = energy_distance_loss(x, y, samples_per_source=3)
    ones = energy_distance_loss(x, y, samples_per_source=3, weight_x=torch.full((len(x),), 2.5, dtype=x.dtype))
    assert ones.item() == pytest.approx(plain.item(), rel=1e-13)
    single = energy_distance_loss(x.float(), y.float(), samples_per_source=3)
    assert single.dtype == torch.float32
    assert single.item() == pytest.approx(brute_energy(x.float().numpy(), y.float().numpy(), 3), rel=1e-6)


def test_coordinate_std_equals_rescaled_clouds_and_translation_is_free():
    x, y = clouds(k=2)
    std = torch.tensor([0.5, 2.0, 1.0, 3.0], dtype=torch.float64)
    scaled = energy_distance_loss(x, y, samples_per_source=2, coordinate_std=std)
    assert scaled.item() == pytest.approx(brute_energy(x / std, y / std, 2), rel=1e-12)
    shift = torch.tensor([10.0, -3.0, 0.5, 7.0], dtype=torch.float64)
    moved = energy_distance_loss(x + shift, y + shift, samples_per_source=2, coordinate_std=std)
    assert moved.item() == pytest.approx(scaled.item(), rel=1e-9, abs=1e-12)


def test_symmetry_and_permutation_invariance():
    x, y = clouds(n_src=6, k=1, m=6)
    # With one sample per source both clouds are exchangeable samples: E(x, y) = E(y, x).
    assert energy_distance_loss(x, y, samples_per_source=1).item() == pytest.approx(
        energy_distance_loss(y, x, samples_per_source=1).item(), rel=1e-12)
    x, y = clouds(n_src=5, k=3)
    base = energy_distance_loss(x, y, samples_per_source=3).item()
    blocks = x.reshape(5, 3, -1)
    reordered = blocks[torch.tensor([3, 0, 4, 1, 2])][:, torch.tensor([2, 0, 1])].reshape(15, -1)
    assert energy_distance_loss(reordered, y, samples_per_source=3).item() == pytest.approx(base, rel=1e-12)
    assert energy_distance_loss(x, y[torch.randperm(len(y))], samples_per_source=3).item() == pytest.approx(base, rel=1e-12)


def test_zero_in_expectation_for_identical_distributions_with_dependent_source_samples():
    """Each source repeats one draw K times (a deterministic model): the kept pairs are still
    independent draws, so the estimate is centred at zero; counting same-source pairs is not."""
    rng = np.random.default_rng(7)
    kept, naive = [], []
    for _ in range(400):
        base = rng.normal(size=(12, 3))
        x = torch.from_numpy(np.repeat(base, 4, axis=0))
        y = torch.from_numpy(rng.normal(size=(20, 3)))
        kept.append(energy_distance_loss(x, y, samples_per_source=4).item())
        naive.append(energy_distance_loss(x, y, samples_per_source=1).item())
    kept, naive = np.array(kept), np.array(naive)
    se = kept.std(ddof=1) / np.sqrt(len(kept))
    assert abs(kept.mean()) < 3 * se
    assert naive.mean() - kept.mean() > 10 * se


def test_shifted_and_contracted_clouds_score_higher():
    rng = np.random.default_rng(1)
    y = torch.from_numpy(rng.normal(size=(300, 4)))
    same = torch.from_numpy(rng.normal(size=(100 * 3, 4)))
    base = energy_distance_loss(same, y, samples_per_source=3).item()
    shifted = energy_distance_loss(same + torch.tensor([0.5, 0, 0, 0], dtype=same.dtype), y, samples_per_source=3).item()
    contracted = energy_distance_loss(0.6 * same, y, samples_per_source=3).item()
    assert abs(base) < 0.05
    assert shifted > base + 0.05 and contracted > base + 0.05


def test_gradients_are_finite_with_duplicate_points():
    x, y = clouds(n_src=4, k=3, m=6)
    x = x.clone()
    x[1] = x[0]          # identical samples of one source (masked pair)
    x[4] = x[0]          # identical rows of two different sources (kept pair at distance zero)
    x[7] = y[2]          # a prediction on top of a target cell
    x.requires_grad_(True)
    w = torch.linspace(0.5, 2.0, len(x), dtype=x.dtype, requires_grad=True)
    value = energy_distance_loss(x, y, samples_per_source=3, weight_x=w)
    gx, gw = torch.autograd.grad(value, (x, w))
    assert torch.isfinite(value) and torch.isfinite(gx).all() and torch.isfinite(gw).all()
    assert gx.abs().sum() > 0 and gw.abs().sum() > 0


def test_gradient_matches_finite_differences():
    x, y = clouds(n_src=3, k=2, m=5, d=3)
    x = x.clone().requires_grad_(True)
    std = torch.tensor([0.7, 1.3, 2.0], dtype=x.dtype)
    grad, = torch.autograd.grad(energy_distance_loss(x, y, samples_per_source=2, coordinate_std=std), x)
    h = 1e-6
    numeric = torch.zeros_like(x)
    with torch.no_grad():
        for idx in np.ndindex(*x.shape):
            plus, minus = x.clone(), x.clone()
            plus[idx] += h
            minus[idx] -= h
            numeric[idx] = (energy_distance_loss(plus, y, samples_per_source=2, coordinate_std=std)
                            - energy_distance_loss(minus, y, samples_per_source=2, coordinate_std=std)) / (2 * h)
    torch.testing.assert_close(grad, numeric, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("kwargs, message", [
    (dict(x=torch.zeros(7, 2), k=2), "whole number"),
    (dict(x=torch.zeros(3, 2), k=3), "two source cells"),
    (dict(x=torch.zeros(4, 2), y=torch.zeros(1, 2)), "two target cells"),
    (dict(x=torch.zeros(4, 2), y=torch.zeros(3, 3)), "expected"),
    (dict(x=torch.zeros(4, 2), std=torch.tensor([1.0, 0.0])), "positive"),
    (dict(x=torch.zeros(4, 2), std=torch.tensor([1.0])), "positive"),
    (dict(x=torch.zeros(4, 2), w=torch.ones(3)), "weight_x"),
])
def test_invalid_inputs_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        energy_distance_loss(kwargs["x"], kwargs.get("y", torch.zeros(3, 2)), samples_per_source=kwargs.get("k", 1),
                             weight_x=kwargs.get("w"), coordinate_std=kwargs.get("std"))


def test_training_transport_dispatch():
    x, y = clouds(k=3)
    cfg = {"transport_objective": "energy"}
    assert torch.equal(training_transport(x, y, cfg, samples_per_source=3),
                       energy_distance_loss(x, y, samples_per_source=3))
    with pytest.raises(ValueError, match="samples_per_source"):
        training_transport(x, y, cfg)


class Adapter:
    dim = 2
    timepoints = [0., 1., 2.]
    coords_by_t = {t: np.random.default_rng(int(t) + 3).normal(t, 1 + t, size=(40, 2)).astype("float32")
                   for t in timepoints}


class StandardizedAdapter(Adapter):
    metric_mean = np.array([[0.5, -0.5]], dtype=np.float32)
    metric_std = np.array([[2.0, 0.5]], dtype=np.float32)


def test_energy_coordinate_std_sources():
    sampler = TimepointTransitionSampler(Adapter(), split_seed=42)
    fallback = energy_coordinate_std({}, Adapter(), sampler)
    train = np.concatenate([sampler.get_population(t, "train").numpy() for t in Adapter.timepoints])
    np.testing.assert_array_equal(fallback.numpy(), np.maximum(train.std(axis=0), 1e-6).astype(np.float32))
    np.testing.assert_array_equal(energy_coordinate_std({}, StandardizedAdapter(), sampler).numpy(), [2.0, 0.5])
    assert energy_coordinate_std({"transport_energy_coordinates": "raw"}, Adapter()) is None
    with pytest.raises(ValueError, match="one of"):
        energy_coordinate_std({"transport_energy_coordinates": "pca"}, Adapter(), sampler)
    with pytest.raises(ValueError, match="metric_std"):
        energy_coordinate_std({}, Adapter())


# ------------------------------------------------------------------ training loop


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.zeros(2))
        self.log_scale = torch.nn.Parameter(torch.zeros(2))

    def forward(self, source, delta, noise, **_):
        return source[:, None, :] + self.offset * delta[:, None, None] + self.log_scale.exp() * .3 * noise


def run(train, adapter, objective, *, validation_metric="val_w2_mean", callback=None, epochs=2, restore=True):
    cfg = dict(lr=.05, batch_size=6, K=3, sinkhorn_eps=.1, lambda_mmd=1., lambda_w2=1., grad_clip=1.,
               transport_objective=objective, transport_blur=.05, loss_balancer="uncertainty")
    torch.manual_seed(0)
    model = Model()
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    args = argparse.Namespace(seed=0, validation_source_subsample=8, validation_max_target=10, validation_max_preds=12,
                              validation_metric=validation_metric)
    if callback is None:
        callback = _build_validation_callback(model, adapter, sampler, torch.device("cpu"), cfg, args)
    history = train("m1", adapter, model, torch.device("cpu"), cfg, epochs=epochs, seed=0, log_every=1,
                    sampler=sampler, validation_callback=callback, validation_every=1,
                    validation_metric=validation_metric, early_stopping_patience=5,
                    early_stopping_min_delta=0.001, restore_best_validation=restore)
    return model, history, cfg


def test_energy_objective_trains_with_finite_losses():
    model, history, _ = run(train_method, StandardizedAdapter(), "energy", validation_metric="val_energy_mean", epochs=3)
    steps = [h for h in history if "w2_approx" in h]
    assert len(steps) == 3 and all(np.isfinite(h["w2_approx"]) and np.isfinite(h["loss"]) for h in steps)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_energy_objective_uses_the_scorer_coordinates(monkeypatch):
    seen = []
    original = transport_objective.energy_distance_loss

    def spy(x, y, **kwargs):
        seen.append(kwargs)
        return original(x, y, **kwargs)

    monkeypatch.setattr(transport_objective, "energy_distance_loss", spy)
    run(train_method, StandardizedAdapter(), "energy", epochs=1)
    assert seen and seen[0]["samples_per_source"] == 3
    np.testing.assert_array_equal(seen[0]["coordinate_std"].numpy(), [2.0, 0.5])


def test_energy_validation_adds_energy_next_to_unchanged_w2():
    adapter = StandardizedAdapter()
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    cfg = dict(K=3, sinkhorn_eps=.1)
    torch.manual_seed(0)
    model = Model()
    base = dict(seed=0, validation_source_subsample=8, validation_max_target=10, validation_max_preds=10)
    default = _build_validation_callback(model, adapter, sampler, torch.device("cpu"), cfg, argparse.Namespace(**base))
    energy = _build_validation_callback(model, adapter, sampler, torch.device("cpu"), cfg,
                                        argparse.Namespace(**base, validation_metric="val_energy_mean"))
    torch.manual_seed(11)
    plain = default(3)
    torch.manual_seed(11)
    both = energy(3)
    assert set(plain) == {"val_w2_mean", "val_mmd_mean", "val_objective", "val_targets", "val_split"}
    for key in ("val_w2_mean", "val_mmd_mean", "val_objective", "val_split"):
        assert both[key] == plain[key]
    for row_plain, row_both in zip(plain["val_targets"], both["val_targets"]):
        assert {k: row_both[k] for k in row_plain} == row_plain
    # Recompute the energy for the same fixed sources and targets and the same noise draws: all K
    # samples of each source (before the W2 subsample), same-source pairs left out.
    from cellworldmodel.evaluation.prediction import predict_at_delta
    source = sampler.get_population(0., "val")
    torch.manual_seed(11)
    expected, expected_std = [], []
    std = torch.from_numpy(adapter.metric_std.astype(np.float64)).reshape(-1)
    for i, t in enumerate(adapter.timepoints[1:], start=1):
        target = sampler.get_population(t, "val").double()
        preds = predict_at_delta(model, source, t, 3, 2, torch.device("cpu")).double()
        assert len(preds) == 12 > base["validation_max_preds"]  # W2 sees a subsample, energy all rows
        expected.append(brute_energy(preds, target, 3))
        expected_std.append(brute_energy(preds / std, target / std, 3))
    assert len(source) == 4 and all(len(sampler.get_population(t, "val")) == 4 for t in adapter.timepoints)
    assert both["val_energy_mean"] == pytest.approx(float(np.mean(expected)), rel=1e-12)
    assert both["val_energy_standardized_mean"] == pytest.approx(float(np.mean(expected_std)), rel=1e-12)


@pytest.mark.parametrize("metric, best", [("val_energy_mean", 1), ("val_w2_mean", 3)])
def test_selection_switch_restores_the_best_checkpoint_of_its_metric(metric, best):
    scripted = {"val_w2_mean": [5.0, 4.0, 3.0, 2.0, 2.5], "val_energy_mean": [0.3, 0.1, 0.2, 0.25, 0.15]}
    snapshots = {}

    def callback(epoch):
        snapshots[epoch] = copy.deepcopy(model_ref["model"].state_dict())
        return {"val_w2_mean": scripted["val_w2_mean"][epoch], "val_energy_mean": scripted["val_energy_mean"][epoch]}

    model_ref = {}
    original_train = benchmark_loop.train_method

    def train(*args, **kwargs):
        model_ref["model"] = args[2]
        return original_train(*args, **kwargs)

    model, history, _ = run(train, StandardizedAdapter(), "energy", validation_metric=metric, callback=callback, epochs=5)
    record = history[-1]
    assert record["event"] == "best_validation" and record["validation_metric"] == metric
    assert record["epoch"] == best and record["best_validation_metric"] == scripted[metric][best]
    assert all(torch.equal(v, snapshots[best][k]) for k, v in model.state_dict().items())
