"""Prediction helpers for the two SDE baselines, PRESCIENT and PI-SDE, with the authors' models.

``load_pisde_model`` and ``load_prescient_model`` rebuild a trained model from its ``config.pt`` and a checkpoint;
``predict_pisde_tensor`` and ``predict_prescient_tensor`` run the authors' solvers from source cells to a target time;
``_predict_pisde`` and ``_predict_prescient`` predict every later snapshot of a split file (``val.pt`` or ``test.pt``
of ``experiments.baselines.split_data_export``) from a sample of its first snapshot. ``diffusion_scale`` (default 1,
which changes nothing) multiplies the diffusion at inference only.

Third-party code: PI-SDE's ``src`` package from ``paths.third_party('PI-SDE')`` and PRESCIENT's ``train`` module from
``paths.third_party('prescient-analysis', 'src')``, both added to ``sys.path`` when a model is loaded.
"""
from __future__ import annotations

from contextlib import contextmanager
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.common import paths

ROOT = Path(__file__).resolve().parents[2]                   # the checkout root


def _sample(x: torch.Tensor, n: int, rng: np.random.Generator) -> torch.Tensor:
    idx = np.arange(x.shape[0])
    if idx.size > n:
        idx = np.sort(rng.choice(idx, size=n, replace=False))
    return x[idx].clone()


def _find_train_best(config_path: Path) -> Path:
    return config_path.parent / "train.best.pt"


def load_pisde_model(config_path: Path, device: torch.device, checkpoint_path: Path | None = None):
    sys.path.insert(0, str(paths.third_party("PI-SDE")))
    from src.model import ForwardSDE
    cfg = SimpleNamespace(**torch.load(config_path, map_location="cpu", weights_only=False))
    model = ForwardSDE(cfg)
    ckpt = torch.load(checkpoint_path or _find_train_best(config_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), cfg


def load_prescient_model(config_path: Path, device: torch.device, checkpoint_path: Path | None = None):
    sys.path.insert(0, str(paths.third_party("prescient-analysis", "src")))
    import train as prescient_train
    cfg = SimpleNamespace(**torch.load(config_path, map_location="cpu", weights_only=False))
    model = prescient_train.AutoGenerator(cfg)
    ckpt = torch.load(checkpoint_path or _find_train_best(config_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), cfg


@contextmanager
def _scaled_pisde_diffusion(model, diffusion_scale: float):
    """Inference-only: the SDE diffusion g becomes diffusion_scale * g; the Brownian draws are unchanged."""
    if diffusion_scale == 1.0:
        yield
        return
    func = model._func
    original = func.g
    func.g = lambda t, x_r: original(t, x_r) * diffusion_scale  # instance attribute shadows the method
    try:
        yield
    finally:
        del func.g


def _check_diffusion_scale(diffusion_scale: float) -> float:
    diffusion_scale = float(diffusion_scale)
    if not np.isfinite(diffusion_scale) or diffusion_scale < 0:
        raise ValueError(f"diffusion_scale must be finite and non-negative, got {diffusion_scale}")
    return diffusion_scale


def predict_pisde_tensor(model, source: torch.Tensor, *, source_time: float, target_time: float,
                         diffusion_scale: float = 1.0) -> torch.Tensor:
    """The authors' full SDE solver, including its auxiliary residual state and Brownian draws.

    diffusion_scale (default 1, off) multiplies the SDE diffusion at inference only.
    """
    diffusion_scale = _check_diffusion_scale(diffusion_scale)
    r0 = torch.zeros(source.shape[0], 1, device=source.device, dtype=source.dtype)
    xr0 = torch.cat([source, r0], dim=1)
    with torch.enable_grad(), _scaled_pisde_diffusion(model, diffusion_scale):
        out = model([np.float64(source_time), np.float64(target_time)], xr0)
    return out[-1].detach()[:, :-1]


def predict_prescient_tensor(model, source: torch.Tensor, *, time_elapsed: float,
                             dt: float, sd: float, diffusion_scale: float = 1.0) -> torch.Tensor:
    """The authors' Euler prediction loop, with the noise draw of every step.

    diffusion_scale (default 1, off) multiplies each step's noise at inference only.
    """
    diffusion_scale = _check_diffusion_scale(diffusion_scale)
    num_steps = int(np.round(float(time_elapsed) / float(dt)))
    cur = source
    for _ in range(num_steps):
        noise = torch.randn(cur.shape[0], cur.shape[1], device=cur.device, dtype=cur.dtype) * float(sd)
        if diffusion_scale != 1.0:
            noise = noise * diffusion_scale
        with torch.enable_grad():
            cur = model._step(cur, dt=float(dt), z=noise).detach()
    return cur


def _predict_pisde(config_path: Path, test_pt: Path, *, eval_n: int, ns: int, seed: int, device: torch.device,
                   checkpoint_path: Path | None = None, diffusion_scale: float = 1.0):
    model, cfg = load_pisde_model(config_path, device, checkpoint_path)
    test = torch.load(test_pt, map_location="cpu", weights_only=False)
    x = test["xp"]
    y = [float(v) for v in test["y"]]
    rng = np.random.default_rng(seed)
    source = _sample(x[0], eval_n, rng)
    rows = []
    predictions = {}
    for target_idx in range(1, len(x)):
        src = source.to(device)
        preds = []
        for start in range(0, src.shape[0], ns):
            preds.append(predict_pisde_tensor(model, src[start:start + ns],
                         source_time=y[0], target_time=y[target_idx], diffusion_scale=diffusion_scale).cpu())
        pred = torch.cat(preds, dim=0)
        target = _sample(x[target_idx], eval_n, rng)
        rows.append((target_idx, y[target_idx], pred, target))
        predictions[str(y[target_idx])] = pred.numpy().astype(np.float32)
    return rows, predictions


def _predict_prescient(config_path: Path, test_pt: Path, *, eval_n: int, ns: int, seed: int, device: torch.device,
                       checkpoint_path: Path | None = None, diffusion_scale: float = 1.0):
    model, cfg = load_prescient_model(config_path, device, checkpoint_path)
    test = torch.load(test_pt, map_location="cpu", weights_only=False)
    x = test["xp"]
    y = [float(v) for v in test["y"]]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    source = _sample(x[0], eval_n, rng)
    rows = []
    predictions = {}
    for target_idx in range(1, len(x)):
        time_elapsed = float(y[target_idx] - y[0])
        preds = []
        for start in range(0, source.shape[0], ns):
            cur = source[start:start + ns].to(device)
            preds.append(predict_prescient_tensor(model, cur, time_elapsed=time_elapsed,
                                                  dt=cfg.train_dt, sd=cfg.train_sd,
                                                  diffusion_scale=diffusion_scale).cpu())
        pred = torch.cat(preds, dim=0)
        target = _sample(x[target_idx], eval_n, rng)
        rows.append((target_idx, y[target_idx], pred, target))
        predictions[str(y[target_idx])] = pred.numpy().astype(np.float32)
    return rows, predictions
