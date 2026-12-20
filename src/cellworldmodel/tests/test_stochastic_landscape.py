"""Default-off noise-pathway variants.

(a) `WaddingtonDiT1D(stochastic_landscape=True)`: each noise sample enters the
    potential and curl features as a token, so sample k moves by
    -grad_z U(z, Delta, eps_k) + S(z, Delta, eps_k) z + sigma * eps_k.
(b) `DriftDiT1D(noise_pathway="additive")`: the eps token becomes a constant zero
    token and the samples differ only by a learned state-independent sigma * eps.

Both are off by default: the parent recipes carry neither switch, and each variant
keeps every tensor of the default model at the same seeded values.

Warm start: `stochastic_landscape_noise_init="zero"` starts the
noise projection at zero, and the shape-matched loader fills every other tensor
from a default-architecture checkpoint.
"""
from __future__ import annotations

import copy
import os
import types
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from cellworldmodel.benchmark.config_overrides import apply_common_overrides
from cellworldmodel.benchmark.configs import dataset_config
from cellworldmodel.benchmark.experiment_registry import get_experiment_spec
from cellworldmodel.benchmark.registry import build_model
from cellworldmodel.model.drift_dit_1d import DriftDiT1D
from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.training.checkpointing import (
    apply_model_config_from_checkpoint,
    load_shape_matched_checkpoint,
    save_model_checkpoint,
)

STRUCTURED = "g2a_m10_wdit_time2vecu_lowfreqcurl_uncertainty_adamw"
UNCONSTRAINED = "g2a_m10_unconstrained_dit_time2vec_zeronoise_uncertainty_adamw"
STOCHASTIC = "g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw"
ADDITIVE = "g2a_m10_unconstrained_dit_additivenoise_time2vec_zeronoise_uncertainty_adamw"
STOCHASTIC_ZERO = "g2a_m10_wdit_stochland_zeroproj_time2vecu_lowfreqcurl_uncertainty_adamw"
ZERO = dict(stochastic_landscape=True, stochastic_landscape_noise_init="zero")

# Structured and unconstrained settings of the main recipes at test scale.
WKW = dict(dim=8, hidden_dim=32, depth=2, num_heads=4, num_register_tokens=2, time_emb_dim=8,
           curl_rank=2, time_embedding_mode="time2vec", time_delta_scale=19,
           curl_time_mode="separate", curl_time_embedding_mode="bounded_lowfreq_fourier",
           curl_time_delta_scale=19)
DKW = dict(dim=8, hidden_dim=32, depth=2, num_heads=4, num_register_tokens=2, time_emb_dim=8,
           time_embedding_mode="time2vec", time_delta_scale=19, mean_prediction_mode="zero_noise")


def warm_start(model: torch.nn.Module, seed: int = 5) -> None:
    """Open the adaLN-Zero gates, as training does, so every token can reach the output."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for block in model.blocks:
            for p in block.adaLN_modulation[-1].parameters():
                p.copy_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
        for p in model.final_modulation[-1].parameters():
            p.copy_(0.2 * torch.randn(p.shape, generator=generator, dtype=p.dtype))


def seeded(ctor, seed=31, **kwargs):
    torch.manual_seed(seed)
    return ctor(**kwargs)


def one_adamw_step(model, z, delta, eps):
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01)
    model.train()
    model(z, delta, eps).square().mean().backward()
    opt.step()
    return model


def same_state(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


# ---------------------------------------------------------------- default paths


def test_parent_recipes_serialize_unchanged():
    for name in (STRUCTURED, UNCONSTRAINED):
        cfg = get_experiment_spec(name).cfg
        assert "wdit_stochastic_landscape" not in cfg and "dit_noise_pathway" not in cfg
    for name in (STRUCTURED, UNCONSTRAINED, STOCHASTIC, ADDITIVE):  # the stochastic and additive recipes too
        assert "wdit_stochastic_landscape_noise_init" not in get_experiment_spec(name).cfg


# ------------------------------------------------------------ (a) stochastic landscape


def test_stochastic_landscape_nests_the_default_at_initialization():
    default = seeded(WaddingtonDiT1D, **WKW)
    stochastic = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True)
    shared, new = default.state_dict(), stochastic.state_dict()
    assert set(new) - set(shared) == {"noise_proj.weight", "noise_proj.bias"} and set(shared) <= set(new)
    assert all(torch.equal(v, new[k]) for k, v in shared.items())
    torch.manual_seed(3)
    z, delta, eps = torch.randn(5, 8), torch.rand(5) + .2, torch.randn(5, 4, 8)
    for mode in ("train", "eval"):
        getattr(default, mode)()
        getattr(stochastic, mode)()
        torch.testing.assert_close(stochastic(z, delta, eps), default(z, delta, eps), rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(stochastic.predict_mean(z, delta), default.predict_mean(z, delta), rtol=1e-6, atol=1e-6)


def test_stochastic_landscape_samples_follow_their_own_gradient_and_curl():
    torch.manual_seed(7)
    model = WaddingtonDiT1D(**WKW, stochastic_landscape=True).double()
    warm_start(model)
    model.eval()
    z = torch.randn(3, 8, dtype=torch.float64)
    delta = torch.tensor([.7, 2., 5.], dtype=torch.float64)
    eps = torch.randn(3, 4, 8, dtype=torch.float64)
    out = model(z, delta, eps)
    alpha = model.alpha_gate(delta)
    dets = []
    for k in range(eps.shape[1]):
        comp = model.decompose_deterministic_residual(z, delta, noise=eps[:, k])
        # Antisymmetric part: S z is orthogonal to z for every sample.
        torch.testing.assert_close((comp["curl"] * z).sum(-1), torch.zeros(3, dtype=torch.float64),
                                   atol=1e-10, rtol=0)
        # Gradient part: -grad_z U(z, Delta, eps_k) with eps_k held fixed (central differences).
        direction = torch.randn(3, 8, dtype=torch.float64)
        h = 1e-5
        with torch.no_grad():
            u_plus = model.U_head(model._features(z + h * direction, delta, noise=eps[:, k])).squeeze(-1)
            u_minus = model.U_head(model._features(z - h * direction, delta, noise=eps[:, k])).squeeze(-1)
        torch.testing.assert_close(((u_plus - u_minus) / (2 * h)), -(comp["neg_grad_u"] * direction).sum(-1),
                                   rtol=1e-6, atol=1e-8)
        expected = z + alpha[:, None] * (comp["det"] + model.sigma * eps[:, k])
        torch.testing.assert_close(out[:, k], expected, rtol=1e-12, atol=1e-12)
        dets.append(comp["det"])
    # The landscape depends on the sample: deterministic displacements differ across k.
    assert (dets[0] - dets[1]).abs().max() > 1e-3


def test_stochastic_landscape_representative_queries_use_zero_noise_without_rng():
    torch.manual_seed(7)
    model = WaddingtonDiT1D(**WKW, stochastic_landscape=True)
    warm_start(model)
    model.eval()
    z, delta = torch.randn(4, 8), torch.rand(4) + .5
    state = torch.random.get_rng_state()
    mean = model.predict_mean(z, delta, n_mc=16)
    potential = model.compute_potential(z, delta)
    assert torch.equal(state, torch.random.get_rng_state())
    zero = torch.zeros(4, 1, 8)
    torch.testing.assert_close(mean, model(z, delta, zero)[:, 0], rtol=0, atol=1e-6)
    features = model._features(z, delta, noise=torch.zeros_like(z))
    torch.testing.assert_close(potential, model.U_head(features).squeeze(-1), rtol=0, atol=0)
    with pytest.raises(ValueError, match="noise token"):
        model._features(z, delta)


def test_stochastic_landscape_trains_the_noise_token_and_supports_input_grad():
    torch.manual_seed(7)
    model = WaddingtonDiT1D(**WKW, stochastic_landscape=True)
    warm_start(model)
    model.train()
    z, delta, eps = torch.randn(4, 8), torch.rand(4) + .5, torch.randn(4, 3, 8)
    model(z, delta, eps).square().mean().backward()
    for p in (model.noise_proj.weight, model.U_head.weight, model.A_head.weight, model._sigma_raw):
        assert p.grad is not None and p.grad.abs().sum() > 0
    model.zero_grad()
    model.eval()
    z_in = z.clone().requires_grad_(True)
    out = model(z_in, delta, eps, input_grad=True)
    (grad,) = torch.autograd.grad(out.square().sum(), z_in)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    with torch.no_grad():
        detached = model(z, delta, eps)
    torch.testing.assert_close(out.detach(), detached, rtol=0, atol=1e-6)


@pytest.mark.parametrize("kwargs", [dict(curl_update="cayley_direct"), dict(feature_backbone="mlp")])
def test_stochastic_landscape_rejects_unsupported_settings(kwargs):
    with pytest.raises(ValueError, match="stochastic_landscape"):
        WaddingtonDiT1D(**{**WKW, **kwargs}, stochastic_landscape=True)


# ------------------------------------------------------------ (a) warm start: zero noise projection


def test_zero_projection_keeps_shared_tensors_and_starts_with_a_constant_token():
    default = seeded(WaddingtonDiT1D, **WKW)
    zero = seeded(WaddingtonDiT1D, **WKW, **ZERO)
    xavier = seeded(WaddingtonDiT1D, **WKW, stochastic_landscape=True)
    assert set(zero.state_dict()) == set(xavier.state_dict())
    assert all(torch.equal(v, zero.state_dict()[k]) for k, v in default.state_dict().items())
    assert not zero.noise_proj.weight.any() and not zero.noise_proj.bias.any()
    assert xavier.noise_proj.weight.abs().sum() > 0  # the default noise initialization keeps its xavier projection
    assert zero.fresh_parameter_names() == ("noise_proj.weight", "noise_proj.bias")
    assert default.fresh_parameter_names() == ()
    warm_start(zero)  # open gates, as in a pretrained source
    zero.eval()
    torch.manual_seed(3)
    z, delta, eps = torch.randn(4, 8), torch.rand(4) + .5, torch.randn(4, 5, 8)
    alpha = zero.alpha_gate(delta)
    # Every sample of a source reads the same zero token, so samples differ only by alpha * sigma * eps.
    torch.testing.assert_close(zero(z, delta, eps), zero.predict_mean(z, delta)[:, None]
                               + alpha[:, None, None] * zero.sigma * eps, rtol=1e-5, atol=1e-6)
    zero.train()
    zero(z, delta, eps).square().mean().backward()
    assert zero.noise_proj.weight.grad is not None and zero.noise_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kwargs,match", [
    (dict(stochastic_landscape_noise_init="zero"), "only with stochastic_landscape"),
    (dict(stochastic_landscape=True, stochastic_landscape_noise_init="normal"), "Unknown"),
])
def test_noise_init_rejects_invalid_settings(kwargs, match):
    with pytest.raises(ValueError, match=match):
        WaddingtonDiT1D(**WKW, **kwargs)


def test_default_checkpoint_warm_starts_every_tensor_but_the_noise_projection(tmp_path):
    source = seeded(WaddingtonDiT1D, seed=11, **WKW)
    warm_start(source)
    path = tmp_path / "source.pt"
    save_model_checkpoint(path, source)
    model = seeded(WaddingtonDiT1D, seed=5, **WKW, **ZERO)
    info = load_shape_matched_checkpoint(model, path, min_match_ratio=1.0)
    assert info["match_ratio"] == 1.0 and info["skipped"] == 0
    assert info["loaded"] == len(source.state_dict()) == info["target"] - 2
    assert info["fresh_initialized"] == ["noise_proj.bias", "noise_proj.weight"]
    state = model.state_dict()
    assert all(torch.equal(v, state[k]) for k, v in source.state_dict().items())
    assert not state["noise_proj.weight"].any() and not state["noise_proj.bias"].any()
    # A source missing any other tensor still fails the required ratio 1.0.
    partial = source.state_dict()
    partial.pop("A_head.weight")
    torch.save({"model_state_dict": partial}, tmp_path / "partial.pt")
    with pytest.raises(RuntimeError, match="ratio"):
        load_shape_matched_checkpoint(seeded(WaddingtonDiT1D, seed=5, **WKW, **ZERO), tmp_path / "partial.pt",
                                      min_match_ratio=1.0)
    # A stochastic checkpoint restores its own trained projection (nothing is fresh).
    with torch.no_grad():
        model.noise_proj.weight.fill_(.25)
    save_model_checkpoint(tmp_path / "stochastic.pt", model)
    again = seeded(WaddingtonDiT1D, seed=5, **WKW, **ZERO)
    info = load_shape_matched_checkpoint(again, tmp_path / "stochastic.pt", min_match_ratio=1.0)
    assert "fresh_initialized" not in info and same_state(again, model)


# ------------------------------------------------------------ (b) additive noise pathway


def test_additive_pathway_keeps_initialization_and_adds_only_sigma():
    default = seeded(DriftDiT1D, **DKW)
    additive = seeded(DriftDiT1D, **DKW, noise_pathway="additive")
    shared, new = default.state_dict(), additive.state_dict()
    assert set(new) - set(shared) == {"_sigma_raw"} and set(shared) <= set(new)
    assert all(torch.equal(v, new[k]) for k, v in shared.items())
    assert torch.equal(additive._sigma_raw, torch.zeros(8))


def test_additive_pathway_residual_is_deterministic_per_source():
    torch.manual_seed(7)
    model = DriftDiT1D(**DKW, noise_pathway="additive")
    warm_start(model)
    with torch.no_grad():
        model._sigma_raw.copy_(torch.linspace(-1, 1, 8))
    model.eval()
    z, delta, eps = torch.randn(4, 8), torch.rand(4) + .5, torch.randn(4, 5, 8)
    alpha = model.alpha_gate(delta)
    mean = model.predict_mean(z, delta)  # zero_noise: the exact mean of this generator
    for draw in (eps, 3 * torch.randn(4, 5, 8)):
        out = model(z, delta, draw)
        # Every sample of a source is the same displacement plus alpha * sigma * eps.
        torch.testing.assert_close(out, mean[:, None] + alpha[:, None, None] * model.sigma * draw,
                                   rtol=1e-5, atol=1e-6)
    model.train()
    model(z, delta, eps).square().mean().backward()
    assert model._sigma_raw.grad is not None and model._sigma_raw.grad.abs().sum() > 0
    assert model.noise_proj.weight.grad is None and model.noise_proj.bias.grad is None
    assert model.final_linear.weight.grad.abs().sum() > 0


def test_unknown_noise_pathway_is_rejected():
    with pytest.raises(ValueError, match="noise_pathway"):
        DriftDiT1D(**DKW, noise_pathway="multiplicative")


# ------------------------------------------------------------ recipes, registry, checkpoints


@pytest.mark.parametrize("name,parent,key,value", [
    (STOCHASTIC, STRUCTURED, "wdit_stochastic_landscape", True),
    (ADDITIVE, UNCONSTRAINED, "dit_noise_pathway", "additive"),
    (STOCHASTIC_ZERO, STOCHASTIC, "wdit_stochastic_landscape_noise_init", "zero"),
])
def test_new_recipes_change_only_their_switch(name, parent, key, value):
    spec, parent_spec = get_experiment_spec(name), get_experiment_spec(parent)
    assert spec.method == parent_spec.method and spec.epochs == parent_spec.epochs
    assert spec.save_checkpoint == parent_spec.save_checkpoint
    assert spec.train == parent_spec.train and spec.split == parent_spec.split
    assert spec.cfg == {**parent_spec.cfg, key: value}


@pytest.mark.parametrize("name,flag", [(STOCHASTIC, "stochastic_landscape"), (ADDITIVE, "noise_pathway"),
                                       (STOCHASTIC_ZERO, "stochastic_landscape_noise_init")])
def test_recipe_models_round_trip_through_checkpoints(tmp_path, name, flag):
    cfg = dataset_config("paper_weinreb_scvi128")
    get_experiment_spec(name).apply_to_cfg(cfg)
    cfg["dit_size"] = "tiny"
    args = Namespace(method="m10")
    if name == ADDITIVE:  # the four DiT flags of the unconstrained recipe's command
        args = Namespace(method="m10", dit_time_embedding="time2vec", dit_time_delta_transform="normalized",
                         dit_time_delta_scale=19.0, dit_mean_prediction="zero_noise")
    apply_common_overrides(args, cfg)
    torch.manual_seed(0)
    model = build_model("m10", 8, cfg, 1.).eval()
    assert getattr(model, flag) == get_experiment_spec(name).cfg[
        {"stochastic_landscape": "wdit_stochastic_landscape", "noise_pathway": "dit_noise_pathway",
         "stochastic_landscape_noise_init": "wdit_stochastic_landscape_noise_init"}[flag]]
    path = tmp_path / "model.pt"
    save_model_checkpoint(path, model, cfg=cfg)
    # Fine-tuning route: architecture keys come back from the checkpoint.
    restored = dataset_config("paper_weinreb_scvi128")
    applied = apply_model_config_from_checkpoint(restored, path)
    assert ("wdit_stochastic_landscape" in applied) == (name in (STOCHASTIC, STOCHASTIC_ZERO))
    assert ("wdit_stochastic_landscape_noise_init" in applied) == (name == STOCHASTIC_ZERO)
    assert ("dit_noise_pathway" in applied) == (name == ADDITIVE)
    # Scorer route (unified_evaluator.load_our_model): the full saved cfg rebuilds the model.
    for rebuilt_cfg in (restored, cfg):
        other = build_model("m10", 8, dict(rebuilt_cfg), 1.).eval()
        other.load_state_dict(torch.load(path, weights_only=False)["model_state_dict"], strict=True)
        z, delta, eps = torch.randn(2, 8), torch.ones(2), torch.randn(2, 3, 8)
        assert torch.equal(model(z, delta, eps), other(z, delta, eps))


@pytest.mark.parametrize("cfg", [
    dict(waddington_dit=True, dit_noise_pathway="additive"),
    dict(waddington_dit=False, wdit_stochastic_landscape=True),
    dict(waddington_dit=False, wdit_stochastic_landscape_noise_init="zero"),
])
def test_switches_on_the_wrong_residual_fail_closed(cfg):
    base = dataset_config("paper_weinreb_scvi128")
    base.update(dit_size="tiny", **cfg)
    with pytest.raises(ValueError, match="applies to"):
        build_model("m10", 8, base, 1.)


# ------------------------------------------------------------ training loop


@pytest.mark.parametrize("objective", ["legacy", "sinkhorn_divergence"])
@pytest.mark.parametrize("parent,kwargs", [
    ("structured", dict(stochastic_landscape=True)),
    ("structured", ZERO),
    ("unconstrained", dict(noise_pathway="additive")),
])
def test_training_loop_draws_the_same_batches_and_noise_as_the_parent(parent, kwargs, objective):
    from cellworldmodel.benchmark.branchsbm_adapter import TimePointAdapter
    from cellworldmodel.training import benchmark_loop

    if objective == "sinkhorn_divergence":  # the objective of the main recipes; geomloss is optional
        pytest.importorskip("geomloss")

    class Adapter(TimePointAdapter):
        def __init__(self):
            rng = np.random.default_rng(7)
            self.dim = 8
            self.timepoints = [0., 1., 2.]
            self.coords_by_t = {t: rng.normal(size=(40, 8)).astype(np.float32) for t in self.timepoints}
            self._init_split(.8, 42)

    ctor, base = (WaddingtonDiT1D, WKW) if parent == "structured" else (DriftDiT1D, DKW)
    traces, histories = [], []
    for extra in ({}, kwargs):
        model = seeded(ctor, **base, **extra)
        trace = []
        model.register_forward_pre_hook(lambda module, args: trace.append(tuple(v.clone() for v in args)))
        cfg = dataset_config("paper_weinreb_scvi128")
        cfg.update(batch_size=4, K=2, loss_balancer="uncertainty", multi_delta=True,
                   transport_objective=objective, transport_blur=.05)
        torch.manual_seed(29)
        history = benchmark_loop.train_method("m10", Adapter(), model, torch.device("cpu"), cfg,
                                               epochs=3, seed=0, log_every=1)
        assert all(np.isfinite(h["loss"]) for h in history)
        traces.append(trace)
        histories.append(history)
    assert len(traces[0]) == len(traces[1]) and len(traces[0]) >= 3
    for before, after in zip(*traces):
        assert all(torch.equal(a, b) for a, b in zip(before, after))
    assert [h["delta"] for h in histories[0]] == [h["delta"] for h in histories[1]]
