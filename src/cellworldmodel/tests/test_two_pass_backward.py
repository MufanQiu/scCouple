"""Opt-in two-pass backward of the training update (training/two_pass.py).

* Precondition: every output row of the Waddington-DiT residual (structured and stochastic landscape) depends only
  on its own input, time and noise, and the model has no batch context (``context_for``).
* A training-style loss with every model call the m10 update makes (K samples, representative mean, downhill
  potentials, the composition clouds with the continuation through the first hop) has the same loss and the same
  gradient of every parameter, float64, one pass vs two passes in small chunks.
* Real updates of the training loop (float32, CPU, uncertainty balancer, composition term, both transport objectives
  the main forecasting recipes use) give matching histories and weights.
* The training loop refuses terms the two-pass backward does not support, and the command line writes the option
  into cfg only when it is given.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cellworldmodel.benchmark.common_metrics import mmd2_unbiased_multi_sigma, sinkhorn_w2
from cellworldmodel.benchmark.configs import dataset_config
from cellworldmodel.model.drift_dit_1d import DriftDiT1D
from cellworldmodel.model.pc_celldrift_bench import downhill_loss
from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.training.composition import two_hop_clouds
from cellworldmodel.training.two_pass import TwoPassModel

WKW = dict(dim=6, hidden_dim=16, depth=2, num_heads=2, num_register_tokens=2, time_emb_dim=8,
           curl_rank=2, time_embedding_mode="time2vec", time_delta_scale=19,
           curl_time_mode="separate", curl_time_embedding_mode="bounded_lowfreq_fourier",
           curl_time_delta_scale=19)
DKW = dict(dim=6, hidden_dim=16, depth=2, num_heads=2, num_register_tokens=2, time_emb_dim=8,
           time_embedding_mode="time2vec", time_delta_scale=19, mean_prediction_mode="zero_noise")


def seeded(ctor, seed=31, dtype=torch.float32, **kwargs):
    torch.manual_seed(seed)
    return ctor(**kwargs).to(dtype)


def warm_start(model, seed=5):
    """Open the adaLN-Zero gates so every token and block reaches the output."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            for p in block.adaLN_modulation[-1].parameters():
                p.copy_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
        for p in model.final_modulation[-1].parameters():
            p.copy_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))


def model_of(kind, dtype=torch.float64):
    if kind == "unconstrained":
        m = seeded(DriftDiT1D, dtype=dtype, **DKW)
    else:
        m = seeded(WaddingtonDiT1D, dtype=dtype, stochastic_landscape=(kind == "stochland"), **WKW)
    warm_start(m)
    return m


def grads(model):
    return {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in model.named_parameters()}


@pytest.mark.parametrize("kind", ["structured", "stochland"])
def test_output_rows_depend_only_on_their_own_inputs(kind):
    model = model_of(kind)
    model.train()
    assert not hasattr(model, "context_for")
    g = torch.Generator().manual_seed(3)
    z = torch.randn(6, 6, generator=g, dtype=torch.float64)
    delta = torch.tensor([.5, 1., 2., 6., 11., 3.], dtype=torch.float64)
    eps = torch.randn(6, 3, 6, generator=g, dtype=torch.float64)
    full = model(z, delta, eps).detach()
    rows = torch.cat([model(z[i:i + 1], delta[i:i + 1], eps[i:i + 1]).detach() for i in range(6)])
    torch.testing.assert_close(full, rows, rtol=1e-12, atol=1e-12)
    z2, eps2 = z.clone(), eps.clone()
    z2[2] += 0.5
    eps2[4] -= 0.7
    moved = model(z2, delta, eps2).detach()
    for i in range(6):
        same = torch.allclose(moved[i], full[i], rtol=1e-13, atol=1e-13)
        assert same == (i not in (2, 4)), i


def test_models_with_a_batch_context_are_refused():
    class WithContext(torch.nn.Module):
        def context_for(self, source):
            return source.mean(0, keepdim=True).expand_as(source)

    with pytest.raises(ValueError, match="context_for"):
        TwoPassModel(WithContext(), 4)
    with pytest.raises(ValueError, match="positive"):
        TwoPassModel(model_of("structured"), 0)


def training_style_loss(net, z, delta, eps, target, comp_source, seed=17):
    """Every model call of the m10 update: K samples, representative mean, downhill potentials, composition."""
    z_hat = net(z, delta, eps).reshape(-1, z.shape[1])
    loss = mmd2_unbiased_multi_sigma(z_hat, target) + sinkhorn_w2(z_hat, target, num_iters=20)
    loss = loss + 0.1 * downhill_loss(net, z, net.predict_mean(z, delta), delta)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        direct, composed = two_hop_clouds(net, comp_source, 1.0, 2.0, eps.shape[1])
        loss = loss + 0.3 * mmd2_unbiased_multi_sigma(composed, direct)
    return loss


@pytest.mark.parametrize("kind", ["structured", "stochland", "unconstrained"])
@pytest.mark.parametrize("rows", [1, 4, 7])
def test_loss_and_every_parameter_gradient_equal_one_pass(kind, rows):
    g = torch.Generator().manual_seed(3)
    z = torch.randn(5, 6, generator=g, dtype=torch.float64)
    delta = torch.tensor([.5, 1., 2., 6., 11.], dtype=torch.float64)
    eps = torch.randn(5, 3, 6, generator=g, dtype=torch.float64)
    target = torch.randn(10, 6, generator=g, dtype=torch.float64)
    comp_source = torch.randn(4, 6, generator=g, dtype=torch.float64)
    one, two = model_of(kind), model_of(kind)
    out = {}
    for name, model in (("one", one), ("two", two)):
        model.train()
        model.zero_grad()
        net = model if name == "one" else TwoPassModel(model, rows)
        loss = training_style_loss(net, z, delta, eps, target, comp_source)
        loss.backward()
        if net is not model:
            net.backward()
            assert not net.calls
        out[name] = (loss.detach(), grads(model))
    torch.testing.assert_close(out["one"][0], out["two"][0], rtol=1e-12, atol=1e-14)
    g1, g2 = out["one"][1], out["two"][1]
    assert g1.keys() == g2.keys()
    for n in g1:
        assert (g1[n] is None) == (g2[n] is None), n
        if g1[n] is not None:
            torch.testing.assert_close(g1[n], g2[n], rtol=1e-9, atol=1e-12, msg=n)
    assert all(v is not None for v in g2.values()) or kind == "unconstrained"
    # the time gate receives gradient also through the representative mean of the downhill term
    if kind != "unconstrained":
        assert g2["alpha_gate._log_tau"].abs() > 0


class _Adapter:
    """Three time points of Gaussian clouds with the attributes the sampler and training loop read."""

    def __init__(self):
        from cellworldmodel.benchmark.branchsbm_adapter import TimePointAdapter

        class A(TimePointAdapter):
            def __init__(self):
                rng = np.random.default_rng(7)
                self.dim = 6
                self.timepoints = [0., 1., 2.]
                self.coords_by_t = {t: (rng.normal(size=(40, 6)) + t).astype(np.float32) for t in self.timepoints}
                self._init_split(.8, 42)

        self.adapter = A()


def train_runs(kind, objective, two_pass_rows, epochs=3, loop=None):
    from cellworldmodel.training import benchmark_loop
    from cellworldmodel.training.transition_sampler import TimepointTransitionSampler

    loop = loop or benchmark_loop
    adapter = _Adapter().adapter
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    ctor = WaddingtonDiT1D
    model = seeded(ctor, stochastic_landscape=(kind == "stochland"), **WKW)
    cfg = dataset_config("paper_weinreb_scvi128")
    cfg.update(batch_size=4, K=2, loss_balancer="uncertainty", multi_delta=True, lambda_comp=0.3,
               transport_objective=objective)
    if two_pass_rows is not None:
        cfg["two_pass_backward_rows"] = two_pass_rows
    torch.manual_seed(29)
    history = loop.train_method("m10", adapter, model, torch.device("cpu"), cfg, epochs=epochs, seed=0,
                                log_every=1, sampler=sampler)
    return history, model


def close_histories(h0, h1, rtol=1e-4):
    assert len(h0) == len(h1)
    for a, b in zip(h0, h1):
        assert a.keys() == b.keys()
        for k in a:
            if isinstance(a[k], float):
                assert abs(a[k] - b[k]) <= rtol * max(1.0, abs(a[k])), (k, a[k], b[k])
            else:
                assert a[k] == b[k], k


@pytest.mark.parametrize("kind", ["structured", "stochland"])
@pytest.mark.parametrize("objective", ["sinkhorn_divergence", "energy"])
def test_training_updates_match_one_pass(kind, objective):
    h0, m0 = train_runs(kind, objective, None)
    h1, m1 = train_runs(kind, objective, 3)
    close_histories(h0, h1)
    s0, s1 = m0.state_dict(), m1.state_dict()
    assert s0.keys() == s1.keys()
    for k in s0:
        torch.testing.assert_close(s0[k], s1[k], rtol=1e-4, atol=1e-6, msg=k)
    assert any("composition_mmd2" in h for h in h1)


def test_training_loop_refuses_unsupported_terms():
    from cellworldmodel.training import benchmark_loop
    from cellworldmodel.training.transition_sampler import TimepointTransitionSampler

    adapter = _Adapter().adapter
    cfg = dataset_config("paper_weinreb_scvi128")
    cfg.update(batch_size=4, K=2, loss_balancer="gradnorm_lite", multi_delta=True, two_pass_backward_rows=4)
    model = seeded(WaddingtonDiT1D, **WKW)
    with pytest.raises(ValueError, match="two_pass_backward_rows does not support"):
        benchmark_loop.train_method("m10", adapter, model, torch.device("cpu"), cfg, epochs=1, seed=0,
                                    sampler=TimepointTransitionSampler(adapter, split_seed=42))
    cfg.update(loss_balancer="uncertainty", lambda_wdit_curl=0.1)
    with pytest.raises(ValueError, match="W-DiT regularizers"):
        benchmark_loop.train_method("m10", adapter, model, torch.device("cpu"), cfg, epochs=1, seed=0,
                                    sampler=TimepointTransitionSampler(adapter, split_seed=42))


def test_cli_writes_the_option_only_when_given():
    from argparse import Namespace

    from cellworldmodel.benchmark.config_overrides import apply_common_overrides

    base = dataset_config("paper_weinreb_scvi128")
    cfg = dict(base)
    apply_common_overrides(Namespace(two_pass_backward_rows=None), cfg)
    assert cfg == base
    cfg = dict(base)
    apply_common_overrides(Namespace(two_pass_backward_rows=512), cfg)
    assert cfg == {**base, "two_pass_backward_rows": 512}


def test_unconstrained_residual_accepts_the_composition_continuation():
    """two_hop_clouds passes preserve_source_grad=True to the residual; the DriftDiT residual accepts it as a no-op."""
    model = model_of("unconstrained")
    model.train()
    g = torch.Generator().manual_seed(4)
    z = torch.randn(4, 6, generator=g, dtype=torch.float64, requires_grad=True)
    delta = torch.ones(4, dtype=torch.float64)
    eps = torch.randn(4, 2, 6, generator=g, dtype=torch.float64)
    a = model(z, delta, eps)
    b = model(z, delta, eps, preserve_source_grad=True)
    assert torch.equal(a, b)
    (ga,) = torch.autograd.grad(a.square().sum(), z)
    (gb,) = torch.autograd.grad(b.square().sum(), z)
    assert torch.equal(ga, gb)
    with torch.random.fork_rng():
        torch.manual_seed(1)
        direct, composed = two_hop_clouds(model, z.detach(), 1.0, 2.0, 2)
    assert direct.shape == composed.shape == (8, 6)
