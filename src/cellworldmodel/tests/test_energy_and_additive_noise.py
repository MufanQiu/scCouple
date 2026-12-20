"""Energy distance and the additive-noise inference knob."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.tests.test_activation_checkpointing import WKW, inputs, seeded, warm_start


def brute_energy(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    dxy = np.linalg.norm(x[:, None] - y[None], axis=-1)
    dxx = np.linalg.norm(x[:, None] - x[None], axis=-1)
    dyy = np.linalg.norm(y[:, None] - y[None], axis=-1)
    n, m = len(x), len(y)
    return 2 * dxy.mean() - dxx.sum() / (n * (n - 1)) - dyy.sum() / (m * (m - 1))


@pytest.mark.parametrize("n,m,block", [(7, 5, 3), (40, 33, 8), (64, 64, 1024)])
def test_energy_matches_brute_force_u_statistic(n, m, block):
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(n, 6)), rng.normal(0.3, 1.2, size=(m, 6))
    assert energy_distance_unbiased(x, y, block=block) == pytest.approx(brute_energy(x, y), rel=1e-12, abs=1e-12)
    assert energy_distance_unbiased(torch.from_numpy(x).float(), y) == pytest.approx(
        brute_energy(x.astype(np.float32), y), rel=1e-6)


def test_energy_is_symmetric_and_detects_shift_and_contraction():
    rng = np.random.default_rng(1)
    y = rng.normal(size=(400, 4))
    same = rng.normal(size=(400, 4))
    shifted = same + np.array([0.5, 0, 0, 0])
    contracted = 0.5 * same
    base = energy_distance_unbiased(same, y)
    assert abs(base) < 0.05
    assert energy_distance_unbiased(y, same) == pytest.approx(base, rel=1e-12)
    assert energy_distance_unbiased(shifted, y) > base + 0.05
    assert energy_distance_unbiased(contracted, y) > base + 0.05
    # Against itself the U-statistic is -(2/n) times the mean pair distance, i.e. slightly negative.
    assert energy_distance_unbiased(y, y) < 0


def test_energy_rejects_bad_shapes():
    with pytest.raises(ValueError):
        energy_distance_unbiased(np.zeros((1, 3)), np.zeros((4, 3)))
    with pytest.raises(ValueError):
        energy_distance_unbiased(np.zeros((4, 3)), np.zeros((4, 2)))


# ------------------------------------------------------------------------ additive-noise knob


def test_zero_knob_keeps_only_the_landscape_noise():
    model = seeded(WaddingtonDiT1D, stochastic_landscape=True, dtype=torch.float64, **WKW)
    warm_start(model)
    model.eval()
    z, delta, eps, _ = inputs(torch.float64)
    full = model(z, delta, eps)
    model.set_additive_noise_scale(0.0)
    landscape = model(z, delta, eps)
    B, K, D = eps.shape
    comp = model.decompose_deterministic_residual(z.repeat_interleave(K, 0), delta.repeat_interleave(K, 0),
                                                  noise=eps.reshape(B * K, D))
    alpha = model.alpha_gate(delta)[:, None, None]
    torch.testing.assert_close(landscape, z[:, None] + alpha * comp["det"].view(B, K, D), rtol=0, atol=1e-12)
    torch.testing.assert_close(full - landscape, alpha * model.sigma * eps, rtol=0, atol=1e-12)
    # The samples of one source still differ: the landscape reads each epsilon.
    assert (landscape[:, 0] - landscape[:, 1]).abs().max() > 1e-6


def test_zero_knob_on_the_structured_model_equals_zero_noise_scale():
    model = seeded(WaddingtonDiT1D, **WKW)
    warm_start(model)
    model.eval()
    z, delta, eps, _ = inputs(torch.float32)
    expected = ScaledNoiseGenerator(model, 0.0)(z, delta, eps)
    model.set_additive_noise_scale(0.0)
    assert torch.equal(model(z, delta, eps), expected)


@pytest.mark.parametrize("value", [-0.5, float("inf"), float("nan")])
def test_knob_rejects_bad_values(value):
    with pytest.raises(ValueError):
        seeded(WaddingtonDiT1D, **WKW).set_additive_noise_scale(value)
