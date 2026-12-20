"""Default-off inference and memory controls.

* `WaddingtonDiT1D(activation_checkpointing=True)` recomputes each DiT block of the
  feature extractor in backward (non-reentrant `torch.utils.checkpoint`).  Losses and
  every parameter gradient must equal the stored-activation path, including the
  second-order path through -grad_z U, which training differentiates.
* `ScaledNoiseGenerator` runs a generator on `c * epsilon` (inference only) and can
  evaluate a call in source chunks.

Checkpointing is off by default and is not a structure key: a model built with it has
the same tensors as one built without it.
"""
from __future__ import annotations

import copy
import os
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cellworldmodel.benchmark.configs import dataset_config
from cellworldmodel.benchmark.registry import build_model
from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator, predict_at_delta
from cellworldmodel.model.drift_dit_1d import DriftDiT1D
from cellworldmodel.model.pc_celldrift_bench import downhill_loss
from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.benchmark.common_metrics import mmd2_unbiased_multi_sigma, sinkhorn_w2


# Structured / unconstrained settings of the main recipes at test scale (as in test_stochastic_landscape.py).
WKW = dict(dim=6, hidden_dim=16, depth=2, num_heads=2, num_register_tokens=2, time_emb_dim=8,
           curl_rank=2, time_embedding_mode="time2vec", time_delta_scale=19,
           curl_time_mode="separate", curl_time_embedding_mode="bounded_lowfreq_fourier",
           curl_time_delta_scale=19)
DKW = dict(dim=6, hidden_dim=16, depth=2, num_heads=2, num_register_tokens=2, time_emb_dim=8,
           time_embedding_mode="time2vec", time_delta_scale=19, mean_prediction_mode="zero_noise")


def seeded(ctor, seed=31, dtype=torch.float32, **kwargs):
    torch.manual_seed(seed)
    return ctor(**kwargs).to(dtype)


def warm_start(model: torch.nn.Module, seed: int = 5) -> None:
    """Open the adaLN-Zero gates so every token and block reaches the output."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            for p in block.adaLN_modulation[-1].parameters():
                p.copy_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
        for p in model.final_modulation[-1].parameters():
            p.copy_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))


def twins(stochastic: bool, dtype=torch.float64):
    """Same weights; the second recomputes its feature blocks in backward."""
    plain = seeded(WaddingtonDiT1D, dtype=dtype, stochastic_landscape=stochastic, **WKW)
    ckpt = seeded(WaddingtonDiT1D, dtype=dtype, stochastic_landscape=stochastic,
                  activation_checkpointing=True, **WKW)
    assert same_state(plain, ckpt)
    warm_start(plain)
    ckpt.load_state_dict(plain.state_dict())
    return plain, ckpt


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def inputs(dtype=torch.float64, B=5, K=3, dim=6, seed=3):
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(B, dim, generator=generator, dtype=dtype)
    delta = torch.tensor([.5, 1., 2., 6., 11.][:B], dtype=dtype)
    eps = torch.randn(B, K, dim, generator=generator, dtype=dtype)
    target = torch.randn(2 * B, dim, generator=generator, dtype=dtype)
    return z, delta, eps, target


def grads(model):
    return {name: (None if p.grad is None else p.grad.detach().clone()) for name, p in model.named_parameters()}


def assert_same_grads(a, b):
    ga, gb = grads(a), grads(b)
    assert ga.keys() == gb.keys()
    for name in ga:
        if ga[name] is None or gb[name] is None:
            assert ga[name] is None and gb[name] is None, name
        else:
            assert torch.equal(ga[name], gb[name]), (name, (ga[name] - gb[name]).abs().max())


# ---------------------------------------------------------------- default path


def test_checkpointing_is_not_a_structure_key_and_fails_closed():
    base = dataset_config("paper_weinreb_scvi128")
    base.update(dit_size="tiny", waddington_dit=True)
    plain = build_model("m10", 8, dict(base), 1.)
    assert plain.activation_checkpointing is False
    ckpt = build_model("m10", 8, dict(base, wdit_activation_checkpointing=True), 1.)
    assert ckpt.activation_checkpointing is True
    assert plain.state_dict().keys() == ckpt.state_dict().keys()
    with pytest.raises(ValueError, match="Waddington-DiT residual only"):
        build_model("m10", 8, dict(base, waddington_dit=False, wdit_activation_checkpointing=True), 1.)
    with pytest.raises(ValueError, match="DiT feature extractor only"):
        WaddingtonDiT1D(feature_backbone="mlp", activation_checkpointing=True, **WKW)


# ---------------------------------------------------- checkpointed == stored activations (float64)


@pytest.mark.parametrize("stochastic", [False, True])
def test_training_loss_and_all_gradients_match(stochastic, monkeypatch):
    """Training-style loss: population terms on the K samples plus the downhill term."""
    import cellworldmodel.model.waddington_dit_1d as wmod

    calls = []
    original = wmod._checkpoint

    def counted(*args, **kwargs):
        calls.append(kwargs.get("use_reentrant"))
        return original(*args, **kwargs)

    monkeypatch.setattr(wmod, "_checkpoint", counted)
    plain, ckpt = twins(stochastic)
    z, delta, eps, target = inputs()
    losses = []
    for model in (plain, ckpt):
        calls_before = len(calls)
        model.train()
        model.zero_grad()
        z_hat = model(z, delta, eps).reshape(-1, z.shape[1])
        loss = (mmd2_unbiased_multi_sigma(z_hat, target) + sinkhorn_w2(z_hat, target, num_iters=20)
                + 0.1 * downhill_loss(model, z, model.predict_mean(z, delta), delta))
        loss.backward()
        losses.append(loss.detach())
        # Only the checkpointed twin routes its blocks through checkpoint, always non-reentrant.
        assert (len(calls) > calls_before) == (model is ckpt)
    assert set(calls) == {False}
    assert torch.equal(losses[0], losses[1])
    assert_same_grads(plain, ckpt)
    # The training loss reaches every parameter, so no gradient is trivially equal as None.
    assert all(g is not None for g in grads(ckpt).values())


@pytest.mark.parametrize("stochastic", [False, True])
def test_second_order_path_through_the_potential_gradient_matches(stochastic):
    """A loss of -grad_z U alone: its parameter gradient is the double backward."""
    plain, ckpt = twins(stochastic)
    z, delta, eps, _ = inputs()
    weight = torch.randn(z.shape[0] * (eps.shape[1] if stochastic else 1), z.shape[1],
                         generator=torch.Generator().manual_seed(11), dtype=z.dtype)
    losses = []
    for model in (plain, ckpt):
        model.train()
        model.zero_grad()
        if stochastic:
            noise = eps.reshape(-1, z.shape[1])
            zz, dd = z.repeat_interleave(eps.shape[1], 0), delta.repeat_interleave(eps.shape[1], 0)
        else:
            noise, zz, dd = None, z, delta
        comp = model.decompose_deterministic_residual(zz, dd, create_graph=True, noise=noise)
        loss = (weight * comp["neg_grad_u"]).sum() + comp["neg_grad_u"].square().sum()
        loss.backward()
        losses.append(loss.detach())
    assert torch.equal(losses[0], losses[1])
    assert_same_grads(plain, ckpt)
    g = grads(ckpt)
    # The gradient reached the feature blocks only through d/dtheta of grad_z U.
    assert any(g[n] is not None and g[n].abs().sum() > 0 for n in g if n.startswith("blocks.0."))
    assert g["U_head.weight"].abs().sum() > 0
    assert g["A_head.weight"] is None or g["A_head.weight"].abs().sum() == 0  # curl not in this loss


@pytest.mark.parametrize("stochastic", [False, True])
def test_eval_and_input_grad_paths_match(stochastic):
    plain, ckpt = twins(stochastic)
    z, delta, eps, _ = inputs()
    for model in (plain, ckpt):
        model.eval()
    assert torch.equal(plain(z, delta, eps), ckpt(z, delta, eps))
    with torch.no_grad():
        assert torch.equal(plain(z, delta, eps), ckpt(z, delta, eps))
    outs = []
    for model in (plain, ckpt):
        zi = z.clone().requires_grad_(True)
        out = model(zi, delta, eps, input_grad=True)
        (gz,) = torch.autograd.grad(out.square().sum(), zi)
        outs.append((out.detach(), gz))
    assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1])


@pytest.mark.parametrize("stochastic", [False, True])
def test_training_loop_histories_and_weights_match(stochastic):
    """Three real updates of the benchmark training loop (float32, CPU, uncertainty balancer)."""
    from cellworldmodel.benchmark.branchsbm_adapter import TimePointAdapter
    from cellworldmodel.training import benchmark_loop

    class Adapter(TimePointAdapter):
        def __init__(self):
            rng = np.random.default_rng(7)
            self.dim = 6
            self.timepoints = [0., 1., 2.]
            self.coords_by_t = {t: rng.normal(size=(40, 6)).astype(np.float32) for t in self.timepoints}
            self._init_split(.8, 42)

    runs = []
    for ckpt in (False, True):
        model = seeded(WaddingtonDiT1D, stochastic_landscape=stochastic, activation_checkpointing=ckpt, **WKW)
        cfg = dataset_config("paper_weinreb_scvi128")
        cfg.update(batch_size=4, K=2, loss_balancer="uncertainty", multi_delta=True)
        torch.manual_seed(29)
        history = benchmark_loop.train_method("m10", Adapter(), model, torch.device("cpu"), cfg,
                                               epochs=3, seed=0, log_every=1)
        runs.append((history, model))
    (h0, m0), (h1, m1) = runs
    assert h0 == h1
    assert same_state(m0, m1)


# ---------------------------------------------------------------- noise scale


def generators():
    return {
        "structured": seeded(WaddingtonDiT1D, **WKW),
        "unconstrained": seeded(DriftDiT1D, **DKW),
        "stochland": seeded(WaddingtonDiT1D, stochastic_landscape=True, **WKW),
    }


@pytest.mark.parametrize("name", ["structured", "unconstrained", "stochland"])
def test_noise_scale_one_is_the_identity_and_c_scales_epsilon(name):
    model = generators()[name]
    warm_start(model)
    model.eval()
    z, delta, eps, _ = inputs(torch.float32)
    assert torch.equal(ScaledNoiseGenerator(model, 1.0)(z, delta, eps), model(z, delta, eps))
    for c in (0.0, 0.5, 1.5, 3.0):
        assert torch.equal(ScaledNoiseGenerator(model, c)(z, delta, eps), model(z, delta, eps * c))
    zero = ScaledNoiseGenerator(model, 0.0)(z, delta, eps)
    # c = 0: one deterministic sample per source (rows can differ only by kernel rounding).
    torch.testing.assert_close(zero, zero[:, :1].expand_as(zero), rtol=0, atol=1e-6)


def test_structured_noise_scale_moves_samples_linearly_along_sigma_eps():
    model = generators()["structured"]
    warm_start(model)
    model.eval()
    z, delta, eps, _ = inputs(torch.float64)
    model = model.double()
    base = ScaledNoiseGenerator(model, 0.0)(z, delta, eps)
    one = ScaledNoiseGenerator(model, 1.0)(z, delta, eps)
    alpha = model.alpha_gate(delta)[:, None, None]
    torch.testing.assert_close(one - base, alpha * model.sigma * eps, rtol=0, atol=1e-12)
    for c in (0.5, 2.0, 3.0):
        torch.testing.assert_close(ScaledNoiseGenerator(model, c)(z, delta, eps) - base,
                                   c * (one - base), rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["structured", "unconstrained", "stochland"])
def test_source_chunks_and_predict_at_delta_rng_are_unchanged(name):
    model = generators()[name]
    warm_start(model)
    model.eval()
    z, delta, eps, _ = inputs(torch.float32, B=5)
    full = ScaledNoiseGenerator(model, 1.5)(z, delta, eps)
    torch.testing.assert_close(ScaledNoiseGenerator(model, 1.5, source_chunk=2)(z, delta, eps), full,
                               rtol=1e-6, atol=1e-6)
    # predict_at_delta draws the same noise with or without the wrapper.
    torch.manual_seed(0)
    a = predict_at_delta(model, z, 3.0, 4, 6, torch.device("cpu"))
    torch.manual_seed(0)
    b = predict_at_delta(ScaledNoiseGenerator(model, 1.0), z, 3.0, 4, 6, torch.device("cpu"))
    assert torch.equal(a, b)


@pytest.mark.parametrize("kwargs", [dict(noise_scale=-1.0), dict(noise_scale=float("nan")), dict(source_chunk=0)])
def test_noise_scale_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        ScaledNoiseGenerator(torch.nn.Identity(), **kwargs)
