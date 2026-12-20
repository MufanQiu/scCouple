"""Check the backbone swap preserves default behavior and residual semantics."""
import types
import os
from pathlib import Path
from argparse import Namespace

import torch

from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.model.drift_dit_1d import Attention
from cellworldmodel.benchmark.config_overrides import apply_common_overrides
from cellworldmodel.training.checkpointing import checkpoint_model_config


KW = dict(dim=8, hidden_dim=32, depth=2, num_heads=4, time_emb_dim=8,
          curl_rank=2, time_embedding_mode="time2vec", time_delta_scale=19,
          curl_time_mode="separate", curl_time_embedding_mode="bounded_lowfreq_fourier",
          curl_time_delta_scale=19)


def test_mlp_keeps_components_and_supports_second_derivatives():
    torch.manual_seed(31)
    model = WaddingtonDiT1D(**KW, feature_backbone="mlp")
    assert not any(isinstance(m, Attention) for m in model.modules())
    z, d, eps = torch.randn(4, 8), torch.ones(4), torch.randn(4, 3, 8)
    out = model(z, d, eps)
    assert torch.isfinite(out).all() and out.shape == eps.shape
    assert torch.equal(model(z, torch.zeros_like(d), eps), z[:, None].expand_as(eps))
    comp = model.decompose_deterministic_residual(z, d)
    assert comp['neg_grad_u'].abs().sum() > 0 and comp['curl'].abs().sum() > 0
    torch.testing.assert_close((comp['curl'] * z).sum(-1), torch.zeros(len(z)), atol=1e-7, rtol=1e-5)
    out.square().mean().backward()
    assert model.U_head.weight.grad is not None and model.A_head.weight.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    copied = WaddingtonDiT1D(**KW, feature_backbone="mlp")
    copied.load_state_dict(model.state_dict(), strict=True)
    assert torch.equal(model.eval()(z, d, eps), copied.eval()(z, d, eps))


def test_config_persists_opt_in_only(tmp_path):
    cfg = {}
    apply_common_overrides(Namespace(), cfg)
    assert "wdit_feature_backbone" not in cfg
    apply_common_overrides(Namespace(wdit_feature_backbone="mlp"), cfg)
    path = tmp_path / "model.pt"
    torch.save({"cfg": cfg}, path)
    assert checkpoint_model_config(path)["wdit_feature_backbone"] == "mlp"
