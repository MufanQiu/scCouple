"""Inference helpers of the SDE baselines PI-SDE and PRESCIENT with a scalable diffusion.

The fate metrics of the snapshot baselines (``experiments.fate.clone_fate_metrics``) sample PI-SDE and PRESCIENT through
these helpers: ``baseline_module`` loads the baselines' inference code (``sde_baseline_common``), ``load`` restores the
validation-selected model of a run, ``test_export`` repeats the accepted test export (optionally with the diffusion
scaled by c at inference: PI-SDE's constant diffusion g = c * sigma, PRESCIENT's Euler noise c * train_sd * N(0, I);
c = 0 is the deterministic drift), and ``SDEGenerator`` wraps a baseline SDE in the generator interface of the model's
evaluation code (K samples per source; the SDE draws its own noise).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from experiments.common import paths

WORK = paths.repo()


def baseline_module(source=None, name='smoke_baseline_inference'):
    """A fresh instance of sde_baseline_common loaded from this checkout, or from an explicit file."""
    path = source or paths.repo('experiments', 'baselines', 'sde_baseline_common.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = WORK  # the checkout root (the module's own default)
    return module


def load(module, entry, device):
    """The validation-selected PI-SDE or PRESCIENT model of a run entry (keys method, config, checkpoint) and its
    configuration."""
    if entry['method'] == 'pisde':
        model, cfg = module.load_pisde_model(Path(entry['config']), device, Path(entry['checkpoint']))
    else:
        model, cfg = module.load_prescient_model(Path(entry['config']), device, Path(entry['checkpoint']))
    return model, cfg


def test_export(module, entry, device, c):
    """The accepted test export (select_sde_checkpoint.py), with diffusion_scale c (None: the function's default)."""
    import numpy as np
    import torch
    seed = entry['test_seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    predict = module._predict_pisde if entry['method'] == 'pisde' else module._predict_prescient
    kwargs = {} if c is None else {'diffusion_scale': c}
    _, predictions = predict(Path(entry['config']), Path(entry['test_data']), eval_n=entry['n_test_source'],
                             ns=entry['batch_size'], seed=seed, device=device,
                             checkpoint_path=Path(entry['checkpoint']), **kwargs)
    return predictions


class SDEGenerator:
    """The model's generator interface over a baseline SDE: K samples per source, the SDE draws its own noise."""

    def __init__(self, module, entry, model, cfg, source_time):
        self.module, self.entry, self.model, self.cfg = module, entry, model, cfg
        self.source_time = float(source_time)
        self.diffusion_scale = 1.0

    def eval(self):
        return self

    def __call__(self, z, delta, eps):
        import torch
        B, K, D = eps.shape
        src = z.repeat_interleave(K, dim=0)
        elapsed = float(delta[0])
        assert torch.all(delta == delta[0])
        if self.entry['method'] == 'pisde':
            out = self.module.predict_pisde_tensor(self.model, src, source_time=self.source_time,
                                                   target_time=self.source_time + elapsed,
                                                   diffusion_scale=self.diffusion_scale)
        else:
            out = self.module.predict_prescient_tensor(self.model, src, time_elapsed=elapsed, dt=self.cfg.train_dt,
                                                       sd=self.cfg.train_sd, diffusion_scale=self.diffusion_scale)
        return out.view(B, K, D)
