"""Additive-noise control of the stochastic landscape (stochastic_landscape_noise_init "frozen_zero" and the registry
recipe ADDITIVE below).

* W_eps is zero and stays zero through training (not trained); the model has the stochland recipe's tensors and
  parameter count.
* The samples of a source differ only by sigma * eps: model(z, delta, eps) - sigma * eps does not depend on eps.
* The default and the warm-start ("zero") initializations still train W_eps.
"""
from __future__ import annotations

import torch

from cellworldmodel.benchmark.experiment_registry import EXPERIMENTS
from cellworldmodel.foundation import dynamics_train
from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.tests.test_pretrain_memory_option import CFG, STOCHLAND, fit, make_corpus
from cellworldmodel.tests.test_two_pass_backward import WKW, warm_start

ADDITIVE = "g2a_m10_wdit_stochland_additive_time2vecu_lowfreqcurl_uncertainty_adamw"


def model(init):
    torch.manual_seed(3)
    m = WaddingtonDiT1D(stochastic_landscape=True, stochastic_landscape_noise_init=init, **WKW).double()
    warm_start(m)
    return m


def test_frozen_projection_is_zero_and_not_trained():
    m = model("frozen_zero")
    assert not m.noise_proj.weight.requires_grad and not m.noise_proj.bias.requires_grad
    assert torch.count_nonzero(m.noise_proj.weight) == 0 and torch.count_nonzero(m.noise_proj.bias) == 0
    ref = model("xavier")
    assert {n: p.shape for n, p in m.named_parameters()} == {n: p.shape for n, p in ref.named_parameters()}
    for init in ("xavier", "zero"):
        assert model(init).noise_proj.weight.requires_grad


def test_samples_differ_only_by_the_additive_term():
    m = model("frozen_zero").eval()
    g = torch.Generator().manual_seed(0)
    z = torch.randn(5, 6, generator=g, dtype=torch.float64)
    d = torch.full((5,), 1.5, dtype=torch.float64)
    e1 = torch.randn(5, 3, 6, generator=g, dtype=torch.float64)
    e2 = torch.randn(5, 3, 6, generator=g, dtype=torch.float64)
    scale = m.alpha_gate(d)[:, None, None] * m.sigma                # output = z + alpha * (det + sigma * eps)
    a = m(z, d, e1).reshape(5, 3, 6) - scale * e1
    b = m(z, d, e2).reshape(5, 3, 6) - scale * e2
    torch.testing.assert_close(a, b, rtol=0, atol=1e-12)
    torch.testing.assert_close(a[:, 0], a[:, 1], rtol=0, atol=1e-12)
    free = model("xavier").eval()                             # the stochastic landscape does depend on eps
    fa = free(z, d, e1).reshape(5, 3, 6) - free.alpha_gate(d)[:, None, None] * free.sigma * e1
    assert (fa[:, 0] - fa[:, 1]).abs().max() > 1e-6


def test_pretraining_keeps_the_projection_at_zero(tmp_path):
    assert EXPERIMENTS[ADDITIVE].model.wdit_stochastic_landscape_noise_init == "frozen_zero"
    corpus = make_corpus(tmp_path)
    run = fit(dynamics_train, tmp_path, corpus, "additive", experiment=ADDITIVE, max_steps=3)
    state = run["state"]
    assert torch.count_nonzero(state["noise_proj.weight"]) == 0 and torch.count_nonzero(state["noise_proj.bias"]) == 0
    assert run["config"]["train_cfg"]["wdit_stochastic_landscape_noise_init"] == "frozen_zero"
    free = fit(dynamics_train, tmp_path, corpus, "stochland", experiment=STOCHLAND, max_steps=3)
    assert torch.count_nonzero(free["state"]["noise_proj.weight"]) > 0
    assert sum(v.numel() for v in state.values()) == sum(v.numel() for v in free["state"].values())
