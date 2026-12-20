"""The generator of the paper's runs is rebuilt exactly by this package.

``fixtures/generator_fingerprint.json`` was produced with the research code that trained the released weights: the
stochastic-landscape Waddington-DiT residual generator (method m10) in the configuration of the experiment
``g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw`` with ``dit_size="small"``, built for 128-dimensional
states under ``torch.manual_seed(0)``.  The test rebuilds it and checks

  - the number of parameters and the SHA-256 of the ordered state-dict key names (the released checkpoints load with
    ``strict=True`` only if these agree);
  - the SHA-256 of the initial tensors (the order in which submodules are created fixes the seeded initialization);
  - the forward output in evaluation mode after every parameter is replaced by seeded random values, on seeded inputs,
    within float32 tolerance (the bitwise digest of the output is reported; it can differ between BLAS builds).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cellworldmodel.benchmark.configs import DATASET_CONFIGS
from cellworldmodel.benchmark.experiment_registry import get_experiment_spec
from cellworldmodel.benchmark.registry import build_model

FIXTURE = Path(__file__).with_name("fixtures") / "generator_fingerprint.json"


def _generator(record):
    cfg = dict(DATASET_CONFIGS[record["dataset_config"]])
    spec = get_experiment_spec(record["experiment"])
    spec.apply_to_cfg(cfg)
    cfg["dit_size"] = record["dit_size"]
    torch.manual_seed(record["seed"])
    return build_model(spec.method, record["dim"], cfg, tau_init=record["tau_init"])


def _randomize(model, seed, scale):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, parameter in sorted(model.named_parameters()):
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype) * scale)


def test_generator_matches_the_fingerprint_of_the_paper_runs():
    record = json.loads(FIXTURE.read_text())
    model = _generator(record)
    state = model.state_dict()
    keys = list(state.keys())

    assert sum(p.numel() for p in model.parameters()) == record["n_params"]
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == record["state_dict_keys_sha256"]
    digest = hashlib.sha256()
    for key in keys:
        digest.update(key.encode())
        digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    assert digest.hexdigest() == record["init_state_sha256"]

    _randomize(model, record["randomize"]["seed"], record["randomize"]["scale"])
    model.eval()
    dim = record["dim"]
    z = torch.randn(4, dim, generator=torch.Generator().manual_seed(3))
    delta = torch.rand(4, generator=torch.Generator().manual_seed(4)) * 4.0 + 0.5
    epsilon = torch.randn(4, 2, dim, generator=torch.Generator().manual_seed(5))
    out = model(z, delta, epsilon).detach()
    expected = np.asarray(record["output_eval"], dtype=np.float32).reshape(out.shape)
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-4, atol=1e-5)
    bitwise = hashlib.sha256(out.contiguous().numpy().tobytes()).hexdigest() == record["output_eval_sha256"]
    print(f"forward output bitwise equal to the fixture: {bitwise}")
