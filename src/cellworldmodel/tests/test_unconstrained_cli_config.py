from types import SimpleNamespace

import pytest
import torch

from cellworldmodel.benchmark.config_overrides import apply_common_overrides
from cellworldmodel.training.checkpointing import apply_model_config_from_checkpoint


def test_unset_controls_leave_legacy_configuration_unchanged():
    cfg = {"waddington_dit": True, "wdit_time_delta_scale": 19.0}
    apply_common_overrides(SimpleNamespace(method="m10", dit_time_delta_scale=None, dit_mean_prediction=None), cfg)
    assert cfg == {"waddington_dit": True, "wdit_time_delta_scale": 19.0}


def test_new_controls_do_not_overwrite_waddington_scale():
    cfg = {"waddington_dit": False, "wdit_time_delta_scale": 4.0}
    apply_common_overrides(SimpleNamespace(method="m10", dit_time_delta_scale=19.0, dit_mean_prediction="zero_noise"), cfg)
    assert cfg["dit_time_delta_scale"] == 19.0 and cfg["wdit_time_delta_scale"] == 4.0
    assert cfg["dit_mean_prediction"] == "zero_noise"


@pytest.mark.parametrize("scale", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_new_scales_fail_closed(scale):
    with pytest.raises(ValueError, match="finite and positive"):
        apply_common_overrides(SimpleNamespace(method="m10", dit_time_delta_scale=scale), {"waddington_dit": False})


@pytest.mark.parametrize("method,structured", [("m1", False), ("m10", True)])
def test_ignored_architecture_controls_are_rejected(method, structured):
    with pytest.raises(ValueError, match="unconstrained"):
        apply_common_overrides(SimpleNamespace(method=method, dit_time_delta_scale=19.0), {"waddington_dit": structured})


def test_checkpoint_restores_model_semantics_without_source_losses(tmp_path):
    source = {"waddington_dit": False, "dit_time_embedding": "time2vec", "dit_time_delta_transform": "normalized",
              "dit_time_delta_scale": 19.0, "dit_mean_prediction": "zero_noise", "lambda_down": 0.0, "loss_balancer": "fixed"}
    path = tmp_path / "model.pt"
    torch.save({"config": {"train_cfg": source}}, path)
    cfg = {"lambda_down": 0.1, "loss_balancer": "uncertainty"}
    applied = apply_model_config_from_checkpoint(cfg, path)
    assert set(applied) == set(source) - {"lambda_down", "loss_balancer"}
    assert cfg["dit_time_delta_scale"] == 19.0 and cfg["dit_mean_prediction"] == "zero_noise"
    assert cfg["lambda_down"] == 0.1 and cfg["loss_balancer"] == "uncertainty"
