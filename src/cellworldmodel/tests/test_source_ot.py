"""Lineage-free per-source term: energy score of each minibatch source's samples against its entropic
OT conditional (training/source_ot.py).

Opt-in: without --lambda-psrc the command line adds no cfg keys, and a zero weight leaves the training history
unchanged; a positive weight adds the term without changing the population batches and noise.
"""
from __future__ import annotations

import argparse
import os
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cellworldmodel.script.run_intermediate_eval import _apply_source_ot_args, _build_validation_callback
from cellworldmodel.tests.test_clone_supervision import MetaAdapter, base_cfg, run, steps
from cellworldmodel.training.clone_supervision import clone_energy_score
from cellworldmodel.training.source_ot import (
    DEFAULTS,
    check_source_ot_cfg,
    conditional_self_term,
    ot_conditional,
    source_energy_score,
    source_ot_loss,
    unbalanced_log_potentials,
)



# ------------------------------------------------------------------------------------------ OT conditional


@pytest.mark.parametrize("standardized", [False, True])
def test_conditional_matches_pot_sinkhorn_unbalanced(standardized):
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 5))
    y = rng.normal(0.5, 1.4, size=(55, 5))
    std = np.array([0.5, 1.0, 2.0, 1.5, 0.8]) if standardized else None
    xs, ys = (x, y) if std is None else (x / std, y / std)
    cost = ot.dist(xs, ys)
    plan = ot.unbalanced.sinkhorn_unbalanced(np.full(40, 1 / 40), np.full(55, 1 / 55), cost / np.median(cost),
                                             reg=0.05, reg_m=(1.0, 50.0), method="sinkhorn", reg_type="entropy",
                                             numItermax=50000, stopThr=1e-14)
    expected = plan / plan.sum(1, keepdims=True)
    got, info = ot_conditional(torch.from_numpy(x).float(), torch.from_numpy(y).float(), epsilon=0.05,
                               reg_m=(1.0, 50.0), coordinate_std=None if std is None else torch.from_numpy(std),
                               max_iters=50000, tolerance=1e-13)
    assert info["converged"] and got.dtype == torch.float64
    # the float32 inputs are the only difference from POT's float64 run
    np.testing.assert_allclose(got.numpy(), expected, atol=2e-5)
    np.testing.assert_allclose(got.sum(1).numpy(), 1.0, atol=1e-12)
    assert info["cost_median"] == pytest.approx(np.median(ot.dist(np.float32(xs), np.float32(ys))), rel=1e-5)
    assert 1.0 <= info["effective_targets"] <= 55.0


def test_potentials_match_pot_in_float64():
    ot = pytest.importorskip("ot")
    rng = np.random.default_rng(1)
    cost = rng.uniform(0.0, 3.0, size=(12, 9))
    plan, log = ot.unbalanced.sinkhorn_unbalanced(np.full(12, 1 / 12), np.full(9, 1 / 9), cost, reg=0.1,
                                                  reg_m=(1.0, 50.0), method="sinkhorn", reg_type="entropy",
                                                  numItermax=100000, stopThr=1e-15, log=True)
    log_u, log_v, info = unbalanced_log_potentials(torch.from_numpy(cost), 0.1, (1.0, 50.0), max_iters=100000,
                                                   tolerance=1e-14)
    mine = torch.exp(log_u[:, None] - torch.from_numpy(cost) / 0.1 + log_v[None, :]).numpy()
    assert info["converged"]
    np.testing.assert_allclose(mine, plan, rtol=1e-8, atol=1e-14)


def test_unconverged_potentials_are_reported_not_raised():
    cost = torch.rand(6, 7, dtype=torch.float64)
    _, _, info = unbalanced_log_potentials(cost, 0.05, (1.0, 50.0), max_iters=3, tolerance=1e-12)
    assert info["iterations"] == 3 and not info["converged"]


# ------------------------------------------------------------------------------------------ energy score


def brute_score(x, y, w):
    """Loop-level float64: sum_j w_j mean_k |x_k - y_j| minus half the mean over k != k' of |x_k - x_k'|."""
    k = len(x)
    cross = sum(w[j] * np.mean([np.linalg.norm(a - y[j]) for a in x]) for j in range(len(y)))
    within = np.sum([np.linalg.norm(x[i] - x[j]) for i in range(k) for j in range(k) if i != j]) / (k * (k - 1))
    return cross - 0.5 * within


def test_energy_score_matches_brute_force_with_scaling():
    rng = np.random.default_rng(0)
    n, k, m, d = 4, 5, 6, 3
    x = rng.normal(size=(n, k, d))
    y = rng.normal(0.4, 1.3, size=(m, d))
    w = rng.dirichlet(np.ones(m), size=n)
    std = np.array([2.0, 0.5, 1.5])
    got = source_energy_score(torch.from_numpy(x).float(), torch.from_numpy(y).float(), torch.from_numpy(w),
                              torch.from_numpy(std))
    expected = [brute_score(np.float32(x[i]) / std, np.float32(y) / std, w[i]) for i in range(n)]
    assert got.dtype == torch.float64
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-6)
    self_term = conditional_self_term(torch.from_numpy(y), torch.from_numpy(w), torch.from_numpy(std))
    brute_self = [0.5 * sum(w[i, a] * w[i, b] * np.linalg.norm((y[a] - y[b]) / std) for a in range(m) for b in range(m))
                  for i in range(n)]
    np.testing.assert_allclose(self_term.numpy(), brute_self, rtol=1e-10)


def test_uniform_weights_reduce_to_the_clone_energy_score():
    rng = np.random.default_rng(2)
    x = torch.from_numpy(rng.normal(size=(3, 4, 2)))
    y = torch.from_numpy(rng.normal(size=(5, 2)))
    w = torch.full((3, 5), 0.2, dtype=torch.float64)
    clone = clone_energy_score(x, y[None].expand(3, 5, 2), torch.ones(3, 5, dtype=torch.bool))
    np.testing.assert_allclose(source_energy_score(x, y, w).numpy(), clone.numpy(), rtol=1e-12)


def test_energy_score_is_proper_in_expectation():
    """Two target clusters with weights 0.7 / 0.3: samples from that mixture score lower than collapsed samples."""
    rng = np.random.default_rng(3)
    y = torch.from_numpy(np.concatenate([rng.normal(-2, 0.3, (40, 2)), rng.normal(2, 0.3, (40, 2))]))
    w = torch.from_numpy(np.r_[np.full(40, 0.7 / 40), np.full(40, 0.3 / 40)])[None]
    k = 400
    pick = rng.random(k) < 0.7
    mixture = np.where(pick[:, None], rng.normal(-2, 0.3, (k, 2)), rng.normal(2, 0.3, (k, 2)))
    candidates = {"mixture": mixture, "majority cluster": rng.normal(-2, 0.3, (k, 2)),
                  "midpoint": rng.normal(-0.8, 0.3, (k, 2)), "too wide": rng.normal(-0.8, 3.0, (k, 2))}
    scores = {name: float(source_energy_score(torch.from_numpy(v)[None], y, w)[0]) for name, v in candidates.items()}
    assert min(scores, key=scores.get) == "mixture", scores


def test_energy_score_gradients_are_finite_with_duplicates():
    x = torch.zeros(2, 3, 2, requires_grad=True)
    y = torch.zeros(4, 2)
    source_energy_score(x, y, torch.full((2, 4), 0.25)).sum().backward()
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("args, message", [
    ((torch.zeros(2, 1, 3), torch.zeros(4, 3), torch.full((2, 4), 0.25)), "two samples"),
    ((torch.zeros(2, 3, 3), torch.zeros(4, 2), torch.full((2, 4), 0.25)), "expected"),
    ((torch.zeros(2, 3, 3), torch.zeros(4, 3), torch.full((3, 4), 0.25)), "conditional must have shape"),
])
def test_energy_score_rejects_invalid_inputs(args, message):
    with pytest.raises(ValueError, match=message):
        source_energy_score(*args)


# ------------------------------------------------------------------------------------------ loss and control


def test_permutation_control_reassigns_whole_rows():
    rng = np.random.default_rng(4)
    src = torch.from_numpy(rng.normal(size=(7, 3))).float()
    tgt = torch.from_numpy(rng.normal(1.0, 1.0, size=(9, 3))).float()
    samples = torch.from_numpy(rng.normal(size=(7, 4, 3))).float()
    plain = check_source_ot_cfg({})
    permuted = check_source_ot_cfg({"psrc_permute": True})
    conditional, _ = ot_conditional(src, tgt)
    perm = np.random.default_rng(11).permutation(7)
    expected = source_energy_score(samples, tgt, conditional[torch.from_numpy(perm)]).mean()
    loss, info = source_ot_loss(samples, src, tgt, permuted, None, np.random.default_rng(11))
    assert float(loss) == pytest.approx(float(expected), rel=1e-6)
    loss_plain, info_plain = source_ot_loss(samples, src, tgt, plain, None)
    assert float(loss_plain) != float(loss) and info["psrc_ot_iters"] == info_plain["psrc_ot_iters"]
    with pytest.raises(ValueError, match="own generator"):
        source_ot_loss(samples, src, tgt, permuted, None)


def test_settings_defaults_and_validation():
    assert check_source_ot_cfg({}) == {**DEFAULTS, "psrc_ot_reg_m": [1.0, 50.0]}
    for bad in ({"psrc_ot_coordinates": "pca"}, {"psrc_ot_reg_m": [1.0, float("inf")]}, {"psrc_ot_epsilon": 0.0},
                {"psrc_ot_tolerance": 0.0}):
        with pytest.raises(ValueError):
            check_source_ot_cfg(bad)


# ------------------------------------------------------------------------------------------ training loop


def test_zero_weight_leaves_training_unchanged():
    _, parent = run(MetaAdapter(), base_cfg())
    model, history = run(MetaAdapter(), dict(base_cfg(), lambda_psrc=0.0, **check_source_ot_cfg({})))
    assert history == parent


@pytest.mark.parametrize("permute", [False, True])
def test_positive_weight_adds_the_term_and_keeps_the_population_stream(permute):
    _, parent = run(MetaAdapter(), base_cfg())
    cfg = dict(base_cfg(), lambda_psrc=1.0, **check_source_ot_cfg({"psrc_permute": permute}))
    model, history = run(MetaAdapter(), cfg)
    first, parent_first = steps(history)[0], steps(parent)[0]
    for key in ("mmd2", "w2_approx"):
        assert first[key] == parent_first[key]  # same population batch and noise at the first update
    assert first["loss"] != parent_first["loss"] and np.isfinite(first["psrc_es"])
    assert all(np.isfinite(h["psrc_es"]) and h["psrc_ot_converged"] for h in steps(history))
    assert all(torch.isfinite(p).all() for p in model.parameters())
    # a different weight changes only the update, not the first population terms
    _, history3 = run(MetaAdapter(), dict(cfg, lambda_psrc=3.0))
    assert steps(history3)[0]["psrc_es"] == first["psrc_es"] and steps(history3)[0]["mmd2"] == first["mmd2"]


def test_permutation_changes_the_term_but_not_the_population_terms():
    plain = dict(base_cfg(), lambda_psrc=1.0, **check_source_ot_cfg({}))
    permuted = dict(base_cfg(), lambda_psrc=1.0, **check_source_ot_cfg({"psrc_permute": True}))
    _, a = run(MetaAdapter(), plain)
    _, b = run(MetaAdapter(), permuted)
    assert steps(a)[0]["mmd2"] == steps(b)[0]["mmd2"] and steps(a)[0]["w2_approx"] == steps(b)[0]["w2_approx"]
    assert steps(a)[0]["psrc_es"] != steps(b)[0]["psrc_es"]


# ------------------------------------------------------------------------------------------ CLI


def cli_args(**kw):
    base = dict(lambda_psrc=None, psrc_ot_epsilon=None, psrc_ot_reg_m=None, psrc_ot_coordinates=None,
                psrc_ot_max_iters=None, psrc_ot_tolerance=None, psrc_permute=False)
    return argparse.Namespace(**dict(base, **kw))


def test_cli_adds_keys_only_when_asked():
    cfg = {"K": 8}
    _apply_source_ot_args(cli_args(), cfg)
    assert cfg == {"K": 8}
    with pytest.raises(ValueError, match="need --lambda-psrc"):
        _apply_source_ot_args(cli_args(psrc_permute=True), {})
    with pytest.raises(ValueError, match="need --lambda-psrc"):
        _apply_source_ot_args(cli_args(psrc_ot_epsilon=0.02), {})
    cfg = {}
    _apply_source_ot_args(cli_args(lambda_psrc=3.0, psrc_ot_reg_m=(1.0, 50.0), psrc_permute=True), cfg)
    assert cfg == {"lambda_psrc": 3.0, **DEFAULTS, "psrc_permute": True}
    cfg = {}
    _apply_source_ot_args(cli_args(lambda_psrc=1.0, psrc_ot_epsilon=0.02, psrc_ot_coordinates="standardized"), cfg)
    assert cfg["psrc_ot_epsilon"] == 0.02 and cfg["psrc_ot_coordinates"] == "standardized"
    with pytest.raises(ValueError, match="finite"):
        _apply_source_ot_args(cli_args(lambda_psrc=float("nan")), {})
