"""Lineage supervision options: output adapter, adapter-only training and constrained selection.

All three are opt-in.  Off, build_model makes no adapter; on, the adapter starts at exactly the backbone's function,
a default checkpoint initializes every backbone tensor (the adapter tensors are fresh), adapter-only training leaves
every backbone tensor unchanged, and constrained selection never selects an infeasible validation (a bound above
every value gives the unconstrained run).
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
from cellworldmodel.model.drift_dit_1d import DriftDiT1D
from cellworldmodel.script.run_intermediate_eval import _build_validation_callback
from cellworldmodel.tests.test_clone_supervision import MetaAdapter, ShiftModel
from cellworldmodel.training.benchmark_loop import train_method
from cellworldmodel.training.checkpointing import load_shape_matched_checkpoint
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler

ADAPTER_KEYS = ("output_adapter.shift", "output_adapter.scale", "output_adapter.inp.weight",
                "output_adapter.inp.bias", "output_adapter.out.weight", "output_adapter.out.bias")


def small_dit(module=None, **kwargs):
    ctor = DriftDiT1D if module is None else module.DriftDiT1D
    return ctor(dim=6, hidden_dim=16, depth=2, num_heads=2, num_register_tokens=2, time_emb_dim=8, tau_init=4.0,
                time_embedding_mode="time2vec", time_delta_scale=19.0, mean_prediction_mode="zero_noise", **kwargs)


def inputs(seed=3, b=5, k=4, d=6):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, d, generator=g), torch.full((b,), 2.0), torch.randn(b, k, d, generator=g))


# --------------------------------------------------------------------------------------------- the model


def test_adapter_starts_at_the_backbone_function_without_touching_the_rng():
    torch.manual_seed(0)
    plain = small_dit()
    state_plain = torch.random.get_rng_state()
    torch.manual_seed(0)
    adapted = small_dit(output_adapter_hidden=8, output_adapter_seed=11)
    assert torch.equal(torch.random.get_rng_state(), state_plain)  # building the adapter draws nothing globally
    shared = plain.state_dict()
    for key, value in adapted.state_dict().items():
        if key in shared:
            assert torch.equal(value, shared[key])
    assert set(adapted.state_dict()) - set(shared) == set(ADAPTER_KEYS)
    assert sorted(adapted.fresh_parameter_names()) == sorted(ADAPTER_KEYS)
    adapted.output_adapter.set_coordinates(np.linspace(-1, 1, 6), np.linspace(0.3, 2.0, 6))
    z, delta, eps = inputs()
    assert torch.equal(adapted(z, delta, eps), plain(z, delta, eps))  # zero output layer: exact identity at init
    assert int(sum(p.numel() for p in adapted.output_adapter.parameters())) == (2 * 6 + 1) * 8 + 8 + 8 * 6 + 6
    # its own generator: the same seed gives the same first layer, another seed a different one
    again = small_dit(output_adapter_hidden=8, output_adapter_seed=11)
    other = small_dit(output_adapter_hidden=8, output_adapter_seed=12)
    assert torch.equal(again.output_adapter.inp.weight, adapted.output_adapter.inp.weight)
    assert not torch.equal(other.output_adapter.inp.weight, adapted.output_adapter.inp.weight)
    with pytest.raises(ValueError, match="positive"):
        adapted.output_adapter.set_coordinates(np.zeros(6), np.zeros(6))


def test_default_checkpoint_initializes_the_backbone_and_leaves_the_adapter_fresh(tmp_path):
    torch.manual_seed(1)
    plain = small_dit()
    torch.save({"model_state_dict": plain.state_dict()}, tmp_path / "default.pt")
    torch.manual_seed(2)
    adapted = small_dit(output_adapter_hidden=8, output_adapter_seed=5)
    fresh_before = {k: v.clone() for k, v in adapted.state_dict().items() if k in ADAPTER_KEYS}
    info = load_shape_matched_checkpoint(adapted, tmp_path / "default.pt", min_match_ratio=1.0)
    assert info["match_ratio"] == 1.0 and sorted(info["fresh_initialized"]) == sorted(ADAPTER_KEYS)
    assert all(torch.equal(adapted.state_dict()[k], v) for k, v in fresh_before.items())
    z, delta, eps = inputs()
    assert torch.equal(adapted(z, delta, eps), plain(z, delta, eps))


def test_build_model_round_trip_through_the_evaluation_loader_path():
    cfg = {"hidden_dim": 16, "n_layers": 2, "time_emb_dim": 8, "dit_size": "tiny", "dit_time_embedding": "time2vec",
           "dit_mean_prediction": "zero_noise", "dit_time_delta_scale": 19.0}
    torch.manual_seed(0)
    default = build_model("m10", 6, dict(cfg), 4.0)
    assert default.output_adapter is None
    adapted_cfg = dict(cfg, output_adapter_hidden=8, output_adapter_seed=3)
    torch.manual_seed(0)
    adapted = build_model("m10", 6, adapted_cfg, 4.0)
    with torch.no_grad():
        adapted.output_adapter.out.weight.normal_()
    adapted.output_adapter.set_coordinates(np.arange(6.0), np.full(6, 0.5))
    rebuilt = build_model("m10", 6, dict(adapted_cfg), 4.0)
    rebuilt.load_state_dict(adapted.state_dict(), strict=True)  # as unified_evaluator.load_our_model does
    z, delta, eps = inputs()
    assert torch.equal(rebuilt(z, delta, eps), adapted(z, delta, eps))
    assert not torch.equal(adapted(z, delta, eps), default(z, delta, eps))
    with pytest.raises(RuntimeError):
        default.load_state_dict(adapted.state_dict(), strict=True)
    with pytest.raises(ValueError, match="unconstrained"):
        build_model("m10", 6, dict(adapted_cfg, waddington_dit=True), 4.0)
    with pytest.raises(ValueError, match="unconstrained"):
        build_model("m1", 6, dict(adapted_cfg, noise_dim=4), 4.0)


# ------------------------------------------------------------------------------------------ training loop


def base_cfg():
    return dict(lr=.05, batch_size=6, K=3, sinkhorn_eps=.1, lambda_mmd=1., lambda_w2=1., grad_clip=1.,
                transport_objective="energy", transport_blur=.05, transport_energy_coordinates="standardized",
                loss_balancer="uncertainty")


def run(adapter, cfg, *, model=None, method="m1", metric="val_energy_standardized_mean", epochs=3,
        train=train_method, build=_build_validation_callback, restore=True, **extra):
    torch.manual_seed(0)
    model = ShiftModel() if model is None else model
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    args = argparse.Namespace(seed=0, validation_source_subsample=8, validation_max_target=10, validation_max_preds=12,
                              validation_metric=metric)
    callback = build(model, adapter, sampler, torch.device("cpu"), cfg, args)
    history = train(method, adapter, model, torch.device("cpu"), cfg, epochs=epochs, seed=0, log_every=1,
                    sampler=sampler, validation_callback=callback, validation_every=1, validation_metric=metric,
                    early_stopping_patience=None, early_stopping_min_delta=0.0, restore_best_validation=restore, **extra)
    return model, history


def validations(history):
    return [h for h in history if h.get("event") == "validation"]


def adapted_dit(hidden=4):
    torch.manual_seed(0)
    model = DriftDiT1D(dim=3, hidden_dim=8, depth=1, num_heads=2, num_register_tokens=1, time_emb_dim=4, tau_init=4.0,
                       output_adapter_hidden=hidden, output_adapter_seed=7)
    adapter = MetaAdapter()
    model.output_adapter.set_coordinates(adapter.metric_mean, adapter.metric_std)
    return model, adapter


def test_adapter_only_training_changes_the_adapter_and_nothing_else():
    model, adapter = adapted_dit()
    start = {k: v.clone() for k, v in model.state_dict().items()}
    cfg = dict(base_cfg(), trainable_scope="output_adapter")
    model, history = run(adapter, cfg, model=model, method="m9", epochs=4)
    for key, value in model.state_dict().items():
        if key.startswith("output_adapter.") and key.endswith(("weight", "bias")):
            continue
        assert torch.equal(value, start[key]), key  # every backbone tensor and the coordinate buffers
    assert not torch.equal(model.state_dict()["output_adapter.out.weight"], start["output_adapter.out.weight"])
    assert all(p.requires_grad == n.startswith("output_adapter.") for n, p in model.named_parameters())
    assert all(np.isfinite(h["loss"]) for h in history if "event" not in h)
    plain, _ = adapted_dit()
    with pytest.raises(ValueError, match="output adapter"):
        run(adapter, dict(base_cfg(), trainable_scope="output_adapter"), method="m1")
    with pytest.raises(ValueError, match="trainable_scope"):
        run(adapter, dict(base_cfg(), trainable_scope="backbone"), model=plain, method="m9")


def test_selection_constraint_selects_only_feasible_validations():
    adapter = MetaAdapter()
    _, free = run(adapter, base_cfg(), epochs=5)
    free_vals = validations(free)
    # a bound above every value: the same run, with the feasibility flag added to each validation
    _, loose = run(adapter, base_cfg(), epochs=5,
                   selection_constraint={"metric": "val_mmd_mean", "max": 1e9})
    assert [{k: v for k, v in h.items() if k != "selection_feasible"} for h in loose] == free
    assert all(h["selection_feasible"] for h in validations(loose))
    # a bound between the values: the best is the lowest selection metric among feasible validations
    values = sorted(h["val_mmd_mean"] for h in free_vals)
    bound = 0.5 * (values[1] + values[2])
    model, mid = run(adapter, base_cfg(), epochs=5, selection_constraint={"metric": "val_mmd_mean", "max": bound})
    feasible = [h for h in validations(mid) if h["val_mmd_mean"] <= bound]
    assert [h["selection_feasible"] for h in validations(mid)] == [h["val_mmd_mean"] <= bound for h in validations(mid)]
    best = [h for h in mid if h.get("event") == "best_validation"][-1]
    assert best["epoch"] == min(feasible, key=lambda h: h["val_energy_standardized_mean"])["epoch"]
    # no feasible validation: no best state, the final weights stay
    final_model, none = run(adapter, base_cfg(), epochs=5,
                            selection_constraint={"metric": "val_mmd_mean", "max": values[0] - 1.0})
    assert not any(h.get("event") == "best_validation" for h in none)
    assert not any(h["improved"] for h in validations(none))
    unrestored, _ = run(adapter, base_cfg(), epochs=5, restore=False)
    assert all(torch.equal(a, b) for a, b in zip(final_model.state_dict().values(), unrestored.state_dict().values()))
    with pytest.raises(ValueError, match="finite"):
        run(adapter, base_cfg(), selection_constraint={"metric": "val_mmd_mean", "max": float("inf")})
