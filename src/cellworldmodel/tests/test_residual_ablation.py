"""Component isolation and checkpoint semantics for residual ablations."""
from argparse import Namespace
import copy

import pytest
import torch

from cellworldmodel.benchmark.config_overrides import apply_common_overrides
from cellworldmodel.benchmark.configs import dataset_config
from cellworldmodel.benchmark.registry import build_model
from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
from cellworldmodel.training.checkpointing import (
    apply_model_config_from_checkpoint, save_model_checkpoint,
)


def fixture_model(**kwargs):
    torch.manual_seed(13)
    return WaddingtonDiT1D(
        dim=8, hidden_dim=32, depth=1, num_heads=4, time_emb_dim=8,
        curl_rank=2, time_embedding_mode="time2vec", time_delta_scale=19,
        curl_time_mode="separate", curl_time_embedding_mode="bounded_lowfreq_fourier",
        curl_time_delta_scale=19, **kwargs,
    )


@pytest.mark.parametrize("flag,zero_key", [
    ("disable_potential", "neg_grad_u"), ("disable_curl", "curl"),
    ("disable_noise", "sigma"),
])
def test_component_isolation_and_inactive_gradients(flag, zero_key):
    base = fixture_model()
    model = fixture_model(**{flag: True})
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in base.state_dict().items())
    z, delta, eps = torch.randn(3, 8), torch.tensor([1., 2., 4.]), torch.randn(3, 8, 8)
    a = base.decompose_deterministic_residual(z, delta)
    b = model.decompose_deterministic_residual(z, delta)
    a["sigma"], b["sigma"] = base.sigma, model.sigma
    for key in ("neg_grad_u", "curl", "sigma"):
        if key == zero_key:
            assert torch.count_nonzero(b[key]) == 0
            assert torch.count_nonzero(a[key]) > 0
        else:
            assert torch.equal(a[key], b[key])
    output = model(z, delta, eps)
    output.square().sum().backward()
    if flag == "disable_noise":
        assert torch.equal(output, output[:, :1].expand_as(output))
        assert model._sigma_raw.grad is None and not model._sigma_raw.requires_grad
    else:
        head = model.U_head if flag == "disable_potential" else model.A_head
        assert all(p.grad is None for p in head.parameters())


@pytest.mark.parametrize("mode", ["additive", "cayley_direct", "cayley_residual",
                                  "hybrid_delta", "hard_delta_cayley_residual"])
def test_disabled_curl_has_no_rotation_in_existing_modes(mode):
    model = fixture_model(disable_curl=True, curl_update=mode).eval()
    additive = copy.deepcopy(model)
    additive.curl_update = "additive"
    z, delta, eps = torch.randn(3, 8), torch.tensor([0., 4., 40.]), torch.randn(3, 8, 8)
    torch.testing.assert_close(model(z, delta, eps), additive(z, delta, eps))
    torch.testing.assert_close(model.predict_mean(z, delta), additive.predict_mean(z, delta))


@pytest.mark.parametrize("flag", ["potential", "curl", "noise"])
def test_checkpoint_roundtrip_preserves_flags(tmp_path, flag):
    cfg = dataset_config("paper_weinreb_scvi128")
    cfg.update(waddington_dit=True, dit_size="tiny", **{f"wdit_disable_{flag}": True})
    apply_common_overrides(Namespace(), cfg)
    model = build_model("m10", 8, cfg, 1.).eval()
    path = tmp_path / "model.pt"
    save_model_checkpoint(path, model, cfg=cfg)
    restored = dataset_config("paper_weinreb_scvi128")
    apply_model_config_from_checkpoint(restored, path)
    apply_common_overrides(Namespace(), restored)
    other = build_model("m10", 8, restored, 1.).eval()
    other.load_state_dict(torch.load(path, weights_only=False)["model_state_dict"], strict=True)
    assert getattr(other, f"disable_{flag}")
    z, delta, eps = torch.randn(2, 8), torch.ones(2), torch.randn(2, 8, 8)
    assert torch.equal(model(z, delta, eps), other(z, delta, eps))
    if flag == "potential":
        assert restored["lambda_down"] == 0 and restored["drop_loss_terms"] == ["downhill"]


def test_off_does_not_add_config_or_change_initialization():
    cfg = dataset_config("paper_weinreb_scvi128")
    original = copy.deepcopy(cfg)
    apply_common_overrides(Namespace(), cfg)
    assert cfg == original
    implicit = fixture_model()
    explicit = fixture_model(disable_potential=False, disable_curl=False, disable_noise=False)
    z, delta, eps = torch.randn(2, 8), torch.ones(2), torch.randn(2, 8, 8)
    assert torch.equal(implicit(z, delta, eps), explicit(z, delta, eps))


@pytest.mark.parametrize("term,key", [("drift", "lambda_drift"), ("downhill", "lambda_down")])
def test_loss_drop_config(term, key):
    cfg = dataset_config("paper_weinreb_scvi128")
    apply_common_overrides(Namespace(drop_loss_term=[term]), cfg)
    assert cfg[key] == 0 and cfg["drop_loss_terms"] == [term]


@pytest.mark.parametrize("term", ["drift", "downhill"])
def test_loss_drop_preserves_sampling_and_removes_balancer_parameter(term, monkeypatch):
    import numpy as np
    from cellworldmodel.benchmark.branchsbm_adapter import TimePointAdapter
    from cellworldmodel.training import benchmark_loop

    class Adapter(TimePointAdapter):
        def __init__(self):
            rng = np.random.default_rng(7)
            self.dim = 8
            self.timepoints = [0., 1.]
            self.coords_by_t = {t: rng.normal(size=(40, 8)).astype(np.float32) for t in self.timepoints}
            self._init_split(.8, 42)

    original = benchmark_loop.build_loss_balancer
    names = []

    def capture_balancer(cfg, components, **kwargs):
        balancer = original(cfg, components, **kwargs)
        names.append(set(balancer.log_vars))
        return balancer

    monkeypatch.setattr(benchmark_loop, "build_loss_balancer", capture_balancer)
    traces, states = [], []
    for drops in ([], [term]):
        model = fixture_model()
        trace = []
        model.register_forward_pre_hook(lambda module, args: trace.append(tuple(v.clone() for v in args)))
        cfg = dataset_config("paper_weinreb_scvi128")
        cfg.update(batch_size=4, K=2, loss_balancer="uncertainty")
        apply_common_overrides(Namespace(drop_loss_term=drops), cfg)
        torch.manual_seed(29)
        history = benchmark_loop.train_method("m10", Adapter(), model, torch.device('cpu'), cfg,
                                               epochs=2, seed=0, log_every=1)
        assert len(trace) == 2
        assert all('drift_loss' in h and 'down_loss' in h for h in history)
        traces.append(trace)
        states.append(torch.random.get_rng_state())
    removed = 'drift' if term == 'drift' else 'down'
    assert names == [{'mmd', 'w2', 'drift', 'down'}, {'mmd', 'w2', 'drift', 'down'} - {removed}]
    assert torch.equal(*states)
    for before, after in zip(*traces):
        assert all(torch.equal(a, b) for a, b in zip(before, after))
