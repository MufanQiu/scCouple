"""Opt-in generic MLP backbone of the unconstrained DriftDiT1D (a same-loss control for the DiT backbone).

Default path: a model built without the switch, or with feature_backbone="dit", has the same tensors (names,
shapes, seeded values) and the same outputs, and build_model without the cfg key makes the same call.
Opt-in path: no token sequence (no register tokens), conditioned residual MLP blocks, the same time embedding,
alpha gate, output head and potential head, and the trainer interface (forward, compute_potential,
zero-noise predict_mean) the m10 losses use.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cellworldmodel.benchmark.config_overrides import apply_common_overrides
from cellworldmodel.benchmark.registry import build_model
from cellworldmodel.model.drift_dit_1d import DRIFT_DIT_1D_MODELS, DriftDiT1D
from cellworldmodel.model.waddington_dit_1d import ConditionedMLPBlock

KW = dict(dim=8, hidden_dim=64, depth=2, num_heads=4, num_register_tokens=2, time_emb_dim=64, tau_init=1.0,
          time_embedding_mode="time2vec", time_delta_scale=19.0, mean_prediction_mode="zero_noise")


def _pair(**extra):
    torch.manual_seed(3)
    base = DriftDiT1D(**KW)
    torch.manual_seed(3)
    other = DriftDiT1D(**KW, **extra)
    return base, other


def test_default_backbone_is_bitwise_the_original_model():
    base, explicit = _pair(feature_backbone="dit")
    a, b = base.state_dict(), explicit.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)
    torch.manual_seed(5)
    z, delta, eps = torch.randn(4, 8), torch.rand(4) + 0.5, torch.randn(4, 3, 8)
    assert torch.equal(base(z, delta, eps), explicit(z, delta, eps))


def test_build_model_without_the_key_makes_the_default_call():
    cfg = {"hidden_dim": 64, "n_layers": 3, "time_emb_dim": 64, "dit_size": "tiny", "waddington_dit": False,
           "dit_time_embedding": "time2vec", "dit_time_delta_transform": "normalized", "dit_time_delta_scale": 19.0,
           "dit_mean_prediction": "zero_noise"}
    torch.manual_seed(1)
    default = build_model("m10", 8, dict(cfg), tau_init=10.0)
    torch.manual_seed(1)
    explicit = build_model("m10", 8, {**cfg, "dit_feature_backbone": "dit"}, tau_init=10.0)
    a, b = default.state_dict(), explicit.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a)


def test_mlp_backbone_structure_and_interface():
    torch.manual_seed(0)
    model = DriftDiT1D(**KW, feature_backbone="mlp")
    assert model.register_tokens is None
    assert all(isinstance(block, ConditionedMLPBlock) for block in model.blocks) and len(model.blocks) == 2
    assert not any("attn" in name for name, _ in model.named_parameters())
    z, delta, eps = torch.randn(5, 8), torch.rand(5) + 0.5, torch.randn(5, 4, 8)
    out = model(z, delta, eps)
    assert out.shape == (5, 4, 8) and torch.isfinite(out).all()
    # alpha(0) = 0 keeps the identity at zero elapsed time
    assert torch.allclose(model(z, torch.zeros(5), eps), z[:, None, :].expand(5, 4, 8), atol=1e-6)
    # the noise enters: different eps, different samples; the zero-noise representative is one forward pass
    assert not torch.allclose(out[:, 0], out[:, 1])
    mean = model.predict_mean(z, delta)
    assert mean.shape == (5, 8) and torch.equal(mean, model(z, delta, torch.zeros(5, 1, 8)).squeeze(1))
    assert model.compute_potential(z, delta).shape == (5,)
    out.sum().backward()
    assert all(p.grad is not None for n, p in model.named_parameters() if not n.startswith("U_net"))


def test_mlp_blocks_start_as_identity():
    torch.manual_seed(0)
    model = DriftDiT1D(**KW, feature_backbone="mlp")
    for block in model.blocks:
        assert torch.count_nonzero(block.adaLN_modulation[-1].weight) == 0
        h, c = torch.randn(3, 64), torch.randn(3, 64)
        assert torch.equal(block(h, c), h)


def test_mlp_backbone_rejects_unsupported_paths():
    for extra in ({"noise_pathway": "additive"}, {"action_dim": 2}, {"learned_state_tokens": 2},
                  {"state_chunk_dim": 4}, {"output_adapter_hidden": 4}):
        with pytest.raises(ValueError, match="feature_backbone='mlp'"):
            DriftDiT1D(**KW, feature_backbone="mlp", **extra)
    with pytest.raises(ValueError, match="Unknown feature_backbone"):
        DriftDiT1D(**KW, feature_backbone="rnn")


def test_registry_and_cli_override_route_the_switch():
    args = SimpleNamespace(method="m10", dit_feature_backbone="mlp")
    cfg = {"waddington_dit": False}
    apply_common_overrides(args, cfg)
    assert cfg == {"waddington_dit": False, "dit_feature_backbone": "mlp"}
    untouched = {"waddington_dit": False}
    apply_common_overrides(SimpleNamespace(method="m10", dit_feature_backbone=None), untouched)
    assert untouched == {"waddington_dit": False}
    with pytest.raises(ValueError, match="unconstrained"):
        apply_common_overrides(SimpleNamespace(method="m10", dit_feature_backbone="mlp"), {"waddington_dit": True})
    model_cfg = {"hidden_dim": 64, "n_layers": 3, "time_emb_dim": 64, "dit_size": "tiny", "waddington_dit": False,
                 "dit_feature_backbone": "mlp"}
    model = build_model("m10", 8, model_cfg, tau_init=10.0)
    assert model.feature_backbone == "mlp" and model.register_tokens is None
    with pytest.raises(ValueError, match="unconstrained"):
        build_model("m10", 8, {**model_cfg, "waddington_dit": True, "curl_rank": 2}, tau_init=10.0)


def test_small_mlp_matches_the_dit_recipe_backbone_size():
    """The MLP control keeps the DiT recipe's --dit-size small (384 x 12) at 128-d with time2vec: each
    ConditionedMLPBlock (ratio + 7/3) matches a DiT block to within 0.1%, so the MLP has the DiT recipe's parameter
    count (39,923,524) up to the register tokens and that rounding."""
    kwargs = dict(dim=128, time_emb_dim=64, tau_init=10.0, time_embedding_mode="time2vec", time_delta_scale=19.0,
                  mean_prediction_mode="zero_noise")
    dit = DRIFT_DIT_1D_MODELS["small"](**kwargs)
    mlp = DRIFT_DIT_1D_MODELS["small"](**kwargs, feature_backbone="mlp")
    n_dit = sum(p.numel() for p in dit.parameters())
    n_mlp = sum(p.numel() for p in mlp.parameters())
    assert n_dit == 39923524, n_dit
    assert abs(n_mlp - n_dit) / n_dit < 2e-3, (n_mlp, n_dit)
