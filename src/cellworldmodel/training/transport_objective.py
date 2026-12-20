"""Optional transport objectives; the default ("legacy") entropic Sinkhorn kernel is unchanged."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from cellworldmodel.benchmark.common_metrics import _pairwise_sq_dists, sinkhorn_w2

ENERGY_COORDINATES = ("standardized", "raw")
# Floor on squared distances before the square root: exact zeros (the masked diagonals, duplicate
# points) get a zero gradient instead of 0/0. Float64 rounding of the expansion is ~1e-13 here.
_ENERGY_SQ_FLOOR = 1e-12
ENERGY_METRIC_SCHEMA = "energy-metric-v1"


def converged_proxy(x, y, *, epsilon=0.05, max_iters=20000, tolerance=1e-4,
                    weight_x=None, return_info=False):
    """Original entropic transport cost, with both marginal residuals checked.

    Checkpointed iteration blocks preserve derivatives through the plan. No
    detached-plan gradient approximation is used. Failure to converge is fatal.
    """
    if epsilon <= 0 or tolerance <= 0 or max_iters < 1:
        raise ValueError("epsilon, tolerance and max_iters must be positive")
    cost = _pairwise_sq_dists(x, y)
    # Double-precision potentials avoid cancellation at low regularization.
    kernel = -cost.double() / epsilon
    a = (torch.full((len(x),), 1 / len(x), device=x.device, dtype=torch.float64)
         if weight_x is None else weight_x.double().clamp_min(1e-12))
    a = a / a.sum()
    b = torch.full((len(y),), 1 / len(y), device=y.device, dtype=torch.float64)
    log_a, log_b = a.log(), b.log()
    u, v = torch.zeros_like(a), torch.zeros_like(b)

    def block(k, lu, lv, la, lb, count):
        for _ in range(count):
            lu = la - torch.logsumexp(k + lv[None, :], dim=1)
            lv = lb - torch.logsumexp(k + lu[:, None], dim=0)
        return lu, lv

    residual = math.inf
    for start in range(0, max_iters, 50):
        count = min(50, max_iters - start)
        u, v = checkpoint(block, kernel, u, v, log_a, log_b, count,
                          use_reentrant=False, preserve_rng_state=False)
        with torch.no_grad():
            plan = torch.exp(u[:, None] + kernel + v[None, :])
            source_error = (plan.sum(1) - a).abs().sum().item()
            target_error = (plan.sum(0) - b).abs().sum().item()
            residual = max(source_error, target_error)
        if residual <= tolerance:
            break
    if not math.isfinite(residual) or residual > tolerance:
        raise RuntimeError(f"Transport did not converge in {max_iters} iterations: "
                           f"marginal L1={residual}, tolerance={tolerance}")
    plan = torch.exp(u[:, None] + kernel + v[None, :])
    value = (plan * cost).sum().to(x.dtype)
    info = {"iterations": start + count, "source_marginal_l1": source_error,
            "target_marginal_l1": target_error, "tolerance": tolerance}
    return (value, info) if return_info else value


def _safe_distances(a, b):
    """Euclidean distances sqrt(max(|a_i - b_j|^2, floor)) from the Gram expansion."""
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return sq.clamp_min(_ENERGY_SQ_FLOOR).sqrt()


def energy_distance_loss(x, y, *, samples_per_source, weight_x=None, coordinate_std=None, metric_transform=None):
    """Differentiable unbiased energy distance between a predicted cloud and a target batch.

        E = 2 E|X - Y| - E|X - X'| - E|Y - Y'|

    ``x`` holds n_src * K predictions in source-major order (K = ``samples_per_source``
    consecutive rows per source cell), ``y`` the target batch. The X-X' mean runs over pairs
    of rows from different source cells only: the K samples of one source are not
    independent draws of the predicted population, so the K x K diagonal blocks (which
    contain i = i') are left out. The Y-Y' mean runs over j != j'. With growth weights
    ``weight_x`` (normalized to a), the cross term is sum_i a_i mean_j |x_i - y_j| and the
    X-X' term uses pair weights a_i a_i' normalized over the kept pairs.

    ``coordinate_std`` (d,) divides both clouds first, e.g. the scorer's train-split
    standard deviation; the energy distance is translation invariant, so no mean is needed.
    ``metric_transform`` (k, d), opt-in, is a fixed linear map applied after that division, so
    distances are |T (x - y) / std| (a learned metric, see ``load_energy_metric``); None leaves
    every operation unchanged.
    Computed in float64 from clamped squared distances, so every gradient is finite; the
    result has the dtype of ``x``. Near a perfect fit the estimate can be slightly negative.
    """
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError(f"expected (n, d) and (m, d) clouds, got {tuple(x.shape)} and {tuple(y.shape)}")
    k = int(samples_per_source)
    if k < 1 or x.shape[0] % k:
        raise ValueError(f"{x.shape[0]} predicted rows are not a whole number of {k}-sample source blocks")
    n, m, n_sources = x.shape[0], y.shape[0], x.shape[0] // k
    if n_sources < 2 or m < 2:
        raise ValueError("energy distance needs at least two source cells and two target cells")
    xd, yd = x.to(torch.float64), y.to(torch.float64)
    if coordinate_std is not None:
        std = torch.as_tensor(coordinate_std, device=x.device, dtype=torch.float64).reshape(-1)
        if std.shape[0] != x.shape[1] or not bool(torch.isfinite(std).all()) or bool((std <= 0).any()):
            raise ValueError("coordinate_std must hold one finite positive value per dimension")
        xd, yd = xd / std, yd / std
    if metric_transform is not None:
        transform = torch.as_tensor(metric_transform, device=x.device, dtype=torch.float64)
        if transform.ndim != 2 or transform.shape[1] != x.shape[1] or not bool(torch.isfinite(transform).all()):
            raise ValueError(f"metric_transform must be a finite (k, {x.shape[1]}) matrix, got {tuple(transform.shape)}")
        xd, yd = xd @ transform.T, yd @ transform.T
    if weight_x is None:
        a = torch.full((n,), 1.0 / n, device=x.device, dtype=torch.float64)
    else:
        if weight_x.shape != (n,):
            raise ValueError(f"weight_x must have shape ({n},), got {tuple(weight_x.shape)}")
        a = weight_x.to(torch.float64).clamp_min(1e-12)
        a = a / a.sum()
    cross = a @ _safe_distances(xd, yd).mean(dim=1)
    source = torch.arange(n, device=x.device) // k
    between = source[:, None] != source[None, :]
    within_x = a @ (_safe_distances(xd, xd).masked_fill(~between, 0.0) @ a)
    within_x = within_x / (a.sum().square() - a.reshape(n_sources, k).sum(dim=1).square().sum())
    off_diagonal = ~torch.eye(m, dtype=torch.bool, device=y.device)
    within_y = _safe_distances(yd, yd)[off_diagonal].mean()
    return (2.0 * cross - within_x - within_y).to(x.dtype)


def energy_coordinate_std(cfg, adapter, sampler=None):
    """Per-dimension divisor for the energy objective, or None for raw coordinates.

    ``standardized`` (default) uses the scorer's coordinates: the train-split standard
    deviation of the representation, ``adapter.metric_std`` when the adapter exposes it,
    otherwise recomputed the same way (float32, ddof 0, floor 1e-6) from the sampler's
    training populations.
    """
    mode = cfg.get("transport_energy_coordinates", "standardized")
    if mode not in ENERGY_COORDINATES:
        raise ValueError(f"transport_energy_coordinates must be one of {ENERGY_COORDINATES}, got {mode!r}")
    if mode == "raw":
        return None
    std = getattr(adapter, "metric_std", None)
    if std is None:
        if sampler is None:
            raise ValueError("standardized energy coordinates need adapter.metric_std or a timepoint sampler")
        train = np.concatenate([sampler.get_population(t, split="train").numpy() for t in sampler.timepoints])
        std = np.maximum(train.astype(np.float32).std(axis=0, keepdims=True), 1e-6)
    return torch.from_numpy(np.asarray(std, dtype=np.float32).reshape(-1).copy())


def load_energy_metric(path, dim, expected_sha256=None):
    """Opt-in fixed metric for the energy objective: an npz with ``schema`` = energy-metric-v1 and ``W`` (k, dim),
    applied after the coordinate standardization. Returns (float64 tensor, sha256 of the file); the file's hash must
    equal ``expected_sha256`` when given (the value recorded in cfg)."""
    import hashlib
    from pathlib import Path

    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"energy metric {path} has sha256 {digest}, cfg records {expected_sha256}")
    with np.load(path, allow_pickle=False) as archive:
        schema = str(archive["schema"]) if "schema" in archive.files else None
        if schema != ENERGY_METRIC_SCHEMA:
            raise ValueError(f"energy metric {path} has schema {schema!r}, expected {ENERGY_METRIC_SCHEMA!r}")
        W = np.asarray(archive["W"], dtype=np.float64)
    if W.ndim != 2 or W.shape[1] != int(dim) or W.shape[0] < 1 or not np.isfinite(W).all():
        raise ValueError(f"energy metric W must be a finite (k, {dim}) matrix, got {W.shape}")
    return torch.from_numpy(W.copy()), digest


def training_transport(x, y, cfg, *, weight_x=None, samples_per_source=None, coordinate_std=None,
                       metric_transform=None):
    objective = cfg.get("transport_objective", "legacy")
    if metric_transform is not None and objective != "energy":
        raise ValueError("metric_transform applies to transport_objective='energy' only")
    if objective == "legacy":
        return sinkhorn_w2(x, y, epsilon=cfg["sinkhorn_eps"], num_iters=50,
                           weight_x=weight_x)
    if objective == "converged_proxy":
        return converged_proxy(x, y, epsilon=cfg["sinkhorn_eps"],
                               max_iters=int(cfg.get("transport_max_iters", 20000)),
                               tolerance=float(cfg.get("transport_tolerance", 1e-4)),
                               weight_x=weight_x)
    if objective == "sinkhorn_divergence":
        from geomloss import SamplesLoss

        blur = float(cfg.get("transport_blur", 0.05))
        if not math.isfinite(blur) or blur <= 0:
            raise ValueError("transport_blur must be finite and positive")
        loss = SamplesLoss("sinkhorn", p=2, blur=blur, scaling=0.9, debias=True,
                           backend="tensorized")
        if weight_x is None:
            return loss(x, y)
        a = weight_x.to(x).clamp_min(1e-12)
        a = a / a.sum()
        b = torch.full((len(y),), 1 / len(y), device=y.device, dtype=y.dtype)
        return loss(a, x, b, y)
    if objective == "energy":
        if samples_per_source is None:
            raise ValueError("transport_objective='energy' needs samples_per_source (rows per source cell)")
        if metric_transform is None:
            return energy_distance_loss(x, y, samples_per_source=samples_per_source, weight_x=weight_x,
                                        coordinate_std=coordinate_std)
        return energy_distance_loss(x, y, samples_per_source=samples_per_source, weight_x=weight_x,
                                    coordinate_std=coordinate_std, metric_transform=metric_transform)
    raise ValueError(f"Unknown transport_objective={objective!r}")
