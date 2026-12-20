"""Frozen-backbone probe: the output adapter on the stochastic-landscape Waddington-DiT.

`WaddingtonDiT1D(stochastic_landscape=True, output_adapter_hidden=H)` adds the zero-initialized output-displacement
adapter of the unconstrained DriftDiT1D (model/output_adapter.py) to the transition samples.  Off (H = 0, the default),
the model has no adapter, and an adapted model holds the default model's backbone tensors at the same seeded values.
On, the adapter starts at exactly the backbone's function without touching the global random stream, a
stochastic-landscape checkpoint initializes every backbone tensor (the adapter tensors are fresh), the evaluation loader
rebuilds the adapted model from its cfg, the frozen-backbone path computes the same values and the same adapter
gradients as the full graph, and adapter-only training leaves every backbone tensor bitwise unchanged with no gradient
on any of them.
"""
from __future__ import annotations

import argparse
import os
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from cellworldmodel.benchmark.registry import build_model
from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.script.run_intermediate_eval import _build_validation_callback
from cellworldmodel.tests.test_clone_supervision import MetaAdapter
from cellworldmodel.training.benchmark_loop import train_method
from cellworldmodel.training.checkpointing import load_shape_matched_checkpoint
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler

ADAPTER_KEYS = ("output_adapter.shift", "output_adapter.scale", "output_adapter.inp.weight",
                "output_adapter.inp.bias", "output_adapter.out.weight", "output_adapter.out.bias")
WKW = dict(dim=8, hidden_dim=32, depth=2, num_heads=4, num_register_tokens=2, time_emb_dim=8, tau_init=2.0,
           curl_rank=2, time_embedding_mode="time2vec", time_delta_scale=19.0, curl_time_mode="separate",
           curl_time_embedding_mode="bounded_lowfreq_fourier", curl_time_delta_scale=19.0)


def seeded(ctor, seed=31, **kwargs):
    torch.manual_seed(seed)
    return ctor(**kwargs)


def warm_start(model: torch.nn.Module, seed: int = 5) -> None:
    """Open the adaLN-Zero gates, as training does, so every token (the noise token too) reaches the output."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            for p in block.adaLN_modulation[-1].parameters():
                p.copy_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
        for p in model.final_modulation[-1].parameters():
            p.copy_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))


def perturb_adapter(model: WaddingtonDiT1D, seed: int = 9) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.output_adapter.out.weight.copy_(0.3 * torch.randn(model.output_adapter.out.weight.shape,
                                                                generator=generator))
        model.output_adapter.out.bias.copy_(0.1 * torch.randn(model.output_adapter.out.bias.shape,
                                                              generator=generator))
    model.output_adapter.set_coordinates(np.linspace(-0.5, 0.5, model.dim), np.linspace(0.5, 1.5, model.dim))


def inputs(seed=3, b=4, k=3, d=8):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, d, generator=g), torch.tensor([0.5, 1.0, 2.0, 6.0][:b]), torch.randn(b, k, d, generator=g)


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)


def backbone_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("output_adapter.")}


# --------------------------------------------------------------------------------------------- the model


def test_adapter_starts_at_the_backbone_function_without_touching_the_rng():
    plain = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True)
    state_plain = torch.random.get_rng_state()
    adapted = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True, output_adapter_hidden=6,
                     output_adapter_seed=11)
    assert torch.equal(torch.random.get_rng_state(), state_plain)
    assert backbone_state(adapted).keys() == plain.state_dict().keys()
    assert all(torch.equal(v, plain.state_dict()[k]) for k, v in backbone_state(adapted).items())
    assert tuple(k for k in adapted.state_dict() if k.startswith("output_adapter.")) == ADAPTER_KEYS
    assert adapted.fresh_parameter_names() == ("noise_proj.weight", "noise_proj.bias") + ADAPTER_KEYS
    assert int(sum(p.numel() for p in adapted.output_adapter.parameters())) == (2 * 8 + 1) * 6 + 6 + 6 * 8 + 8
    assert adapted.output_adapter.delta_scale == 19.0
    for model in (plain, adapted):
        warm_start(model)
    adapted.output_adapter.set_coordinates(np.linspace(-1, 1, 8), np.linspace(0.3, 2.0, 8))
    z, delta, eps = inputs()
    for train in (True, False):
        plain.train(train)
        adapted.train(train)
        assert torch.equal(adapted(z, delta, eps), plain(z, delta, eps))
    assert torch.equal(adapted.predict_mean(z, delta), plain.predict_mean(z, delta))
    other = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True, output_adapter_hidden=6, output_adapter_seed=12)
    assert not torch.equal(other.output_adapter.inp.weight, adapted.output_adapter.inp.weight)
    with pytest.raises(ValueError, match="stochastic landscape path only"):
        WaddingtonDiT1D(**WKW, output_adapter_hidden=6)


def test_adapter_moves_each_sample_and_leaves_representative_queries_alone():
    plain = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True)
    adapted = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True, output_adapter_hidden=6)
    for model in (plain, adapted):
        warm_start(model)
        model.eval()
    perturb_adapter(adapted)
    z, delta, eps = inputs()
    base = plain(z, delta, eps)
    expected = base + adapted.output_adapter(z, base, delta)
    assert torch.equal(adapted(z, delta, eps), expected)
    assert not torch.equal(expected, base)
    assert torch.equal(adapted.predict_mean(z, delta), plain.predict_mean(z, delta))
    assert torch.equal(adapted.compute_potential(z, delta), plain.compute_potential(z, delta))


def test_stochland_checkpoint_initializes_the_backbone_and_leaves_the_adapter_fresh(tmp_path):
    plain = seeded(WaddingtonDiT1D, seed=1, **WKW, stochastic_landscape=True)
    warm_start(plain)
    torch.save({"model_state_dict": plain.state_dict()}, tmp_path / "stochland.pt")
    adapted = seeded(WaddingtonDiT1D, seed=2, **WKW, stochastic_landscape=True, output_adapter_hidden=6,
                     output_adapter_seed=5)
    fresh_before = {k: v.clone() for k, v in adapted.state_dict().items() if k in ADAPTER_KEYS}
    info = load_shape_matched_checkpoint(adapted, tmp_path / "stochland.pt", min_match_ratio=1.0)
    assert info["match_ratio"] == 1.0 and info["loaded"] == len(plain.state_dict())
    assert sorted(info["fresh_initialized"]) == sorted(ADAPTER_KEYS)
    assert all(torch.equal(adapted.state_dict()[k], v) for k, v in fresh_before.items())
    z, delta, eps = inputs()
    plain.eval()
    adapted.eval()
    assert torch.equal(adapted(z, delta, eps), plain(z, delta, eps))


def wdit_cfg(**extra):
    return {"hidden_dim": 16, "n_layers": 2, "time_emb_dim": 8, "dit_size": "tiny", "waddington_dit": True,
            "curl_rank": 2, "wdit_curl_time_mode": "separate", "wdit_time_embedding": "time2vec",
            "wdit_curl_time_embedding": "bounded_lowfreq_fourier", "wdit_time_delta_scale": 19.0,
            "wdit_curl_time_delta_scale": 19.0, "wdit_stochastic_landscape": True, **extra}


def test_build_model_round_trip_through_the_evaluation_loader_path():
    torch.manual_seed(0)
    default = build_model("m10", 8, wdit_cfg(), 4.0)
    assert default.output_adapter is None
    adapted_cfg = wdit_cfg(output_adapter_hidden=6, output_adapter_seed=3)
    torch.manual_seed(0)
    adapted = build_model("m10", 8, adapted_cfg, 4.0)
    assert all(torch.equal(v, default.state_dict()[k]) for k, v in backbone_state(adapted).items())
    warm_start(adapted)
    perturb_adapter(adapted)
    rebuilt = build_model("m10", 8, dict(adapted_cfg), 4.0)
    rebuilt.load_state_dict(adapted.state_dict(), strict=True)  # as unified_evaluator.load_our_model does
    adapted.eval()
    rebuilt.eval()
    z, delta, eps = inputs()
    assert torch.equal(rebuilt(z, delta, eps), adapted(z, delta, eps))
    with pytest.raises(RuntimeError):
        default.load_state_dict(adapted.state_dict(), strict=True)
    with pytest.raises(ValueError, match="stochastic-landscape"):
        build_model("m10", 8, dict(adapted_cfg, wdit_stochastic_landscape=False), 4.0)


def test_frozen_backbone_path_gives_the_same_values_and_adapter_gradients():
    """The frozen-backbone path runs the backbone with the evaluation graph: its values are the evaluation-mode
    values bit for bit (the training graph's create_graph=True backward of -grad_z U rounds differently, ~1e-7, as
    between the stochastic-landscape model's train and eval modes), and the adapter gradients are those of the adapter
    on that output; a caller that asks for the source graph still gets the full graph."""
    model = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True, output_adapter_hidden=6)
    warm_start(model)
    perturb_adapter(model)
    z, delta, eps = inputs()
    model.train()
    full = model(z, delta, eps)                       # backbone trainable: the full training graph
    model.eval()
    evaluation = model(z, delta, eps)
    model.train()
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("output_adapter."))
    assert model._backbone_frozen()

    def adapter_grads(out):
        model.zero_grad(set_to_none=True)
        out.square().mean().backward()
        assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("output_adapter."))
        return [p.grad.clone() for p in model.output_adapter.parameters()]

    fast = model(z, delta, eps)                       # frozen backbone: evaluation graph
    kept = model(z, delta, eps, preserve_source_grad=True)  # a caller that needs the graph keeps it
    assert torch.equal(fast, evaluation) and torch.equal(kept, full)
    assert torch.allclose(fast, full, rtol=1e-5, atol=1e-6)
    assert fast.grad_fn is not None
    g_fast, g_kept = adapter_grads(fast), adapter_grads(kept)
    # reference: the adapter applied to the detached evaluation-mode backbone output
    adapter_off = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True)
    adapter_off.load_state_dict(backbone_state(model), strict=True)
    adapter_off.eval()
    with torch.no_grad():
        backbone_out = adapter_off(z, delta, eps)
    reference = backbone_out + model.output_adapter(z, backbone_out, delta)
    g_reference = adapter_grads(reference)
    assert all(torch.equal(a, b) for a, b in zip(g_fast, g_reference))
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-6) for a, b in zip(g_fast, g_kept))
    assert any(float(g.abs().sum()) > 0 for g in g_fast)


# ------------------------------------------------------------------------------------------ training loop


def loop_cfg(**extra):
    return dict(lr=.05, batch_size=6, K=3, sinkhorn_eps=.1, lambda_mmd=1., lambda_w2=1., lambda_drift=1.,
                lambda_down=.1, down_n_mc=4, down_antithetic=False, grad_clip=1., optimizer="adamw",
                weight_decay=0.01, transport_objective="energy", transport_blur=.05,
                transport_energy_coordinates="standardized", loss_balancer="uncertainty", **extra)


def run(adapter, cfg, model, epochs=4):
    torch.manual_seed(0)
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    args = argparse.Namespace(seed=0, validation_source_subsample=8, validation_max_target=10, validation_max_preds=12,
                              validation_metric="val_energy_standardized_mean")
    callback = _build_validation_callback(model, adapter, sampler, torch.device("cpu"), cfg, args)
    history = train_method("m10", adapter, model, torch.device("cpu"), cfg, epochs=epochs, seed=0, log_every=1,
                           sampler=sampler, validation_callback=callback, validation_every=1,
                           validation_metric="val_energy_standardized_mean", early_stopping_patience=None,
                           early_stopping_min_delta=0.0, restore_best_validation=True)
    return model, history


def small_stochland(**extra):
    kwargs = dict(WKW, dim=3, tau_init=4.0)
    return seeded(WaddingtonDiT1D, seed=0, **kwargs, stochastic_landscape=True, **extra)


def test_adapter_only_training_changes_the_adapter_and_nothing_else():
    adapter = MetaAdapter()
    model = small_stochland(output_adapter_hidden=4, output_adapter_seed=7)
    warm_start(model)
    model.output_adapter.set_coordinates(adapter.metric_mean, adapter.metric_std)
    start = {k: v.clone() for k, v in model.state_dict().items()}
    model, history = run(adapter, loop_cfg(trainable_scope="output_adapter"), model, epochs=5)
    for key, value in model.state_dict().items():
        if key.startswith("output_adapter.") and key.endswith(("weight", "bias")):
            continue
        assert torch.equal(value, start[key]), key  # every backbone tensor and the coordinate buffers
    assert not torch.equal(model.state_dict()["output_adapter.out.weight"], start["output_adapter.out.weight"])
    assert all(p.requires_grad == n.startswith("output_adapter.") for n, p in model.named_parameters())
    assert all(p.grad is None for n, p in model.named_parameters() if not n.startswith("output_adapter."))
    losses = [h for h in history if "event" not in h]
    assert losses and all(np.isfinite(h["loss"]) and np.isfinite(h["down_loss"]) for h in losses)
