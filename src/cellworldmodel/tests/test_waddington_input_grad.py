"""Opt-in input gradient for the deterministic residual.

An intervention adapter shifts the source state before the frozen-code base is
applied, z_plus = z + kick(z, a).  By default the base detaches its input, so the
kick parameters receive gradient only through the identity path and the adapter's
own potential correction, never through d(residual)/d(z_plus).  `input_grad=True`
keeps that graph in train mode (jointly tuned base) and in eval mode (frozen
base).  The default path must stay bit-identical to the implementation before the
switch existed: it is compared in process with a frozen copy of that forward, and
with `tests/fixtures/waddington_input_grad_legacy.json`, which that implementation
produced.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import pytest
import torch
from torch import nn

from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D

FIXTURE = Path(__file__).with_name("fixtures") / "waddington_input_grad_legacy.json"
DIM, BATCH, K = 3, 6, 2
FD_STEP = 1e-5


class KickAdapter(nn.Module):
    """Tiny stand-in for the cytokine field-surgery adapter: state kick + potential correction."""

    def __init__(self, dim: int, hidden: int, n_conditions: int = 2, emb_dim: int = 2):
        super().__init__()
        self.cond_emb = nn.Embedding(n_conditions, emb_dim)
        self.kick = nn.Sequential(nn.Linear(dim + emb_dim, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        self.basis = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.gamma = nn.Parameter(torch.tensor(0.5))

    def kicked(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return z + self.kick(torch.cat([z, self.cond_emb(cond)], dim=-1))

    def potential_correction(self, z: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            zin = z if z.requires_grad else z.detach().requires_grad_(True)
            grad = torch.autograd.grad(self.basis(zin).sum(), zin, create_graph=self.training)[0]
        return -self.gamma * grad


def make_base(**kwargs) -> WaddingtonDiT1D:
    torch.manual_seed(0)
    return WaddingtonDiT1D(
        dim=DIM, hidden_dim=8, depth=1, num_heads=2, num_register_tokens=1, time_emb_dim=8,
        curl_rank=2, use_rope=False, curl_time_mode="separate", time_embedding_mode="time2vec",
        curl_time_embedding_mode="bounded_lowfreq_fourier", time_delta_scale=19,
        curl_time_delta_scale=19, **kwargs,
    ).double()


def build_case(tune_base: bool):
    base = make_base()
    torch.manual_seed(1)
    adapter = KickAdapter(DIM, 4).double()
    for p in base.parameters():
        p.requires_grad_(tune_base)
    base.train(tune_base)  # a frozen base stays in eval mode, as SurgeryModel.train does
    adapter.train()
    torch.manual_seed(2)
    z = torch.randn(BATCH, DIM, dtype=torch.float64)
    delta = torch.full((BATCH,), 2.0, dtype=torch.float64)
    eps = torch.randn(BATCH, K, DIM, dtype=torch.float64)
    cond = torch.arange(BATCH) % 2
    return base, adapter, (z, delta, eps, cond)


def surgery_forward(base, adapter, z, delta, eps, cond, *, input_grad=False, base_forward=None):
    z_plus = adapter.kicked(z, cond)
    if base_forward is not None:
        out = base_forward(base, z_plus, delta, eps)
    elif input_grad:
        out = base(z_plus, delta, eps, input_grad=True)
    else:
        out = base(z_plus, delta, eps)
    alpha = base.alpha_gate(delta)
    corr = adapter.potential_correction(z_plus)
    return out + alpha[:, None, None] * corr[:, None, :]


def legacy_base_forward(model, z, delta, epsilon):
    """Frozen copy of WaddingtonDiT1D.forward before the input_grad switch (additive update, input detached)."""
    assert model.curl_update == "additive" and not model.disable_potential and not model.disable_curl
    alpha = model.alpha_gate(delta)
    with torch.enable_grad():
        z_req = z.detach().requires_grad_(True)
        h = model._features(z_req, delta, action=None)
        h_curl = model._curl_features(z_req, delta, h, None)
        potential = model.U_head(h).sum()
        grad_u = torch.autograd.grad(potential, z_req, create_graph=model.training, retain_graph=True)[0]
        s_z, _, _ = model._curl_from_features(h_curl, z_req)
    neg_grad_u, curl = -grad_u, s_z
    if not model.training:
        neg_grad_u, curl = neg_grad_u.detach(), curl.detach()
    noise = model.sigma[None, None, :] * epsilon
    return z[:, None, :] + alpha[:, None, None] * ((neg_grad_u + curl)[:, None, :] + noise)


def trainable_parameters(base, adapter) -> dict[str, torch.Tensor]:
    named = {**{f"base.{n}": p for n, p in base.named_parameters()},
             **{f"adapter.{n}": p for n, p in adapter.named_parameters()}}
    return {n: p for n, p in named.items() if p.requires_grad}


def loss_and_grads(base, adapter, inputs, **kwargs):
    out = surgery_forward(base, adapter, *inputs, **kwargs)
    params = trainable_parameters(base, adapter)
    grads = torch.autograd.grad(out.square().sum(), list(params.values()), allow_unused=True)
    return out, dict(zip(params, grads))


def central_difference(fn, tensor, h: float = FD_STEP) -> torch.Tensor:
    fd = torch.zeros_like(tensor)
    flat, flat_fd = tensor.data.view(-1), fd.view(-1)
    for i in range(flat.numel()):
        original = flat[i].item()
        with torch.no_grad():
            flat[i] = original + h
        plus = fn().item()
        with torch.no_grad():
            flat[i] = original - h
        minus = fn().item()
        with torch.no_grad():
            flat[i] = original
        flat_fd[i] = (plus - minus) / (2 * h)
    return fd


def _as_tensor(entry, like: torch.Tensor) -> torch.Tensor:
    assert entry["shape"] == list(like.shape)
    return torch.tensor(entry["values"], dtype=torch.float64).view(like.shape)


@pytest.mark.parametrize("tune_base", [True, False])
def test_default_path_matches_pre_change_implementation(tune_base):
    base, adapter, inputs = build_case(tune_base)
    out, grads = loss_and_grads(base, adapter, inputs)
    legacy_out, legacy_grads = loss_and_grads(base, adapter, inputs, base_forward=legacy_base_forward)
    assert torch.equal(out, legacy_out)
    assert grads.keys() == legacy_grads.keys()
    for name, grad in grads.items():
        assert (grad is None) == (legacy_grads[name] is None), name
        if grad is not None:
            assert torch.equal(grad, legacy_grads[name]), name
    fixture = json.loads(FIXTURE.read_text())
    saved = fixture["cases"][f"tune_base_{str(tune_base).lower()}"]
    assert set(saved["grads"]) == set(grads)
    worst = (out - _as_tensor(saved["output"], out)).abs().max().item()
    for name, grad in grads.items():
        if grad is None:
            assert saved["grads"][name] is None
            continue
        worst = max(worst, (grad - _as_tensor(saved["grads"][name], grad)).abs().max().item())
    # The bitwise guarantee is the in-process comparison with the frozen legacy forward above.
    # The saved fixture is exact only in the environment that produced it; other torch builds
    # and CPUs reorder float64 reductions (for example 1.4e-7 on x86 with torch 2.11), so there
    # the fixture only guards against real behavior changes.
    same_env = (fixture["torch"] == torch.__version__.split("+")[0]
                and fixture["platform"] == platform.platform())
    tol = 1e-12 if same_env else 1e-6
    print(f"tune_base={tune_base}: max|default path - pre-change fixture| = {worst:.3e} "
          f"(tolerance {tol:g}, fixture environment {'matches' if same_env else 'differs'})")
    assert worst <= tol


@pytest.mark.parametrize("tune_base", [True, False])
def test_input_grad_keeps_forward_and_matches_finite_differences(tune_base):
    base, adapter, inputs = build_case(tune_base)
    out_off, grads_off = loss_and_grads(base, adapter, inputs)
    out_on, grads_on = loss_and_grads(base, adapter, inputs, input_grad=True)
    assert torch.equal(out_off, out_on)
    assert base.training == tune_base
    assert all(p.requires_grad == tune_base for p in base.parameters())
    name, weight = "adapter.kick.2.weight", adapter.kick[-1].weight
    fd = central_difference(lambda: surgery_forward(base, adapter, *inputs).square().sum(), weight)
    gap_on = (grads_on[name] - fd).abs().max().item()
    gap_off = (grads_off[name] - fd).abs().max().item()
    row, col = divmod(int((grads_off[name] - fd).abs().argmax()), weight.shape[1])
    print(f"tune_base={tune_base}: kick[{row},{col}] default={grads_off[name][row, col].item():.12f} "
          f"input_grad={grads_on[name][row, col].item():.12f} fd={fd[row, col].item():.12f} "
          f"max|input_grad-fd|={gap_on:.3e} max|default-fd|={gap_off:.3e}")
    assert gap_on < 1e-7
    assert gap_off > 1e-4  # the default path truncates d(residual)/d(z_plus)
    for other in grads_on:
        if other.startswith("adapter.kick") or other == "adapter.cond_emb.weight":
            continue
        if grads_on[other] is None:  # biases that never reach the output (e.g. U_head.bias)
            assert grads_off[other] is None, other
            continue
        assert torch.allclose(grads_on[other], grads_off[other], atol=1e-12, rtol=0.0), other


def test_eval_mode_input_grad_semantics():
    base = make_base().eval()
    for p in base.parameters():
        p.requires_grad_(False)
    torch.manual_seed(3)
    z = torch.randn(BATCH, DIM, dtype=torch.float64, requires_grad=True)
    delta = torch.full((BATCH,), 2.0, dtype=torch.float64)
    eps = torch.randn(BATCH, K, DIM, dtype=torch.float64)
    out_off = base(z, delta, eps)
    out_on = base(z, delta, eps, input_grad=True)
    assert torch.equal(out_off, out_on)
    g_off = torch.autograd.grad(out_off.sum(), z)[0]
    g_on = torch.autograd.grad(out_on.sum(), z)[0]
    assert torch.equal(g_off, torch.full_like(z, float(K)))  # identity path only
    fd = central_difference(lambda: base(z, delta, eps).sum(), z)
    assert (g_on - fd).abs().max().item() < 1e-7
    assert (g_off - fd).abs().max().item() > 1e-4


def test_train_mode_input_grad_equals_preserve_source_grad():
    base = make_base().train()
    torch.manual_seed(4)
    z = torch.randn(BATCH, DIM, dtype=torch.float64, requires_grad=True)
    delta = torch.full((BATCH,), 2.0, dtype=torch.float64)
    eps = torch.randn(BATCH, K, DIM, dtype=torch.float64)
    targets = [z, *base.parameters()]
    reference = torch.autograd.grad(base(z, delta, eps, preserve_source_grad=True).square().sum(),
                                    targets, allow_unused=True)
    switched = torch.autograd.grad(base(z, delta, eps, input_grad=True).square().sum(),
                                   targets, allow_unused=True)
    assert reference[0] is not None and any(g is not None for g in reference[1:])
    for a, b in zip(reference, switched):
        assert (a is None) == (b is None)
        assert a is None or torch.equal(a, b)
