"""Opt-in lineage-free per-source term: each minibatch source's samples against its entropic OT conditional.

For a training minibatch of sources x_1..x_n at time t and targets y_1..y_m at t + Delta, an entropic unbalanced OT
plan Pi between the two clouds gives each source a conditional distribution over the minibatch targets,
pi(j | i) = Pi_ij / sum_j' Pi_ij'.  The per-source loss is the energy score of the model's K samples
xhat_i1..xhat_iK (the same samples the population term uses) against that conditional:

    L_src(i) = 1/K sum_k sum_j pi(j|i) |xhat_ik - y_j|  -  1/(2 K (K - 1)) sum_{k != k'} |xhat_ik - xhat_ik'|

The energy score is strictly proper, so in expectation L_src(i) is minimised when the model's distribution for
source i equals pi(. | i); the target self-term 1/2 E|Y - Y'| under pi(. | i) does not depend on the model and is left
out.  The training loss adds ``lambda_psrc * mean_i L_src(i)`` outside the loss balancer (as ``lambda_clone``).  It is
the energy-score counterpart of regressing onto minibatch OT couplings ([SF]^2M, Tong et al. 2023): no lineage, only
the two unpaired minibatch clouds.

OT settings follow the WOT coupling of the fate diagnostics (experiments/fate/clone_fate_diagnostics.py): squared
Euclidean cost divided by its median, entropic regularization ``epsilon`` on that normalized cost, KL marginal penalties
``reg_m = (lam1, lam2)`` (source, target), the scaling iterations of POT's ``sinkhorn_unbalanced(reg_type="entropy")``
run in the log domain (float64, without gradient).  Source and target masses are uniform here (WOT weights sources by
growth).  ``coordinates`` "raw" computes the cost in the model's own coordinates, "standardized" after dividing by
``coordinate_std``; the energy score always uses ``coordinate_std`` (the energy transport term's coordinates).

``permute`` (control) gives source i the conditional of a random source of the same minibatch (a fresh permutation per
update from its own numpy generator): the same set of target distributions and the same pressure to spread, without
source-specific information.

Precomputed targets (opt-in ``psrc_targets``): instead of the minibatch OT, each training source
carries a fixed conditional over a fixed set of target cells per transition (for example the full-data chained WOT
conditionals of the training split), stored densely in an npz table (``load_source_targets``).  The update looks up the
rows of its sampled sources (the sampler's ``source_index``) and scores the same K samples with the same estimator
(``source_energy_score``) against the table's target cells; ``permute`` permutes the looked-up rows within the
minibatch as above.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch

# Floor on squared distances before the square root, as in transport_objective (zero gradient at exact zeros).
_SQ_FLOOR = 1e-12
OT_COORDINATES = ("raw", "standardized")
DEFAULTS = {"psrc_ot_epsilon": 0.05, "psrc_ot_reg_m": [1.0, 50.0], "psrc_ot_coordinates": "raw",
            "psrc_ot_max_iters": 2000, "psrc_ot_tolerance": 1e-6, "psrc_permute": False}
PERMUTE_SEED_OFFSET = 251001   # the permutation generator is numpy default_rng(seed + offset)


def _distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(..., n, d), (..., m, d) -> (..., n, m) Euclidean distances from the Gram expansion, floored before sqrt."""
    sq = (a * a).sum(-1)[..., :, None] + (b * b).sum(-1)[..., None, :] - 2.0 * (a @ b.transpose(-1, -2))
    return sq.clamp_min(_SQ_FLOOR).sqrt()


def _scaled(x: torch.Tensor, coordinate_std) -> torch.Tensor:
    x = x.to(torch.float64)
    if coordinate_std is None:
        return x
    std = torch.as_tensor(coordinate_std, device=x.device, dtype=torch.float64).reshape(-1)
    if std.shape[0] != x.shape[-1] or not bool(torch.isfinite(std).all()) or bool((std <= 0).any()):
        raise ValueError("coordinate_std must hold one finite positive value per dimension")
    return x / std


@torch.no_grad()
def unbalanced_log_potentials(cost: torch.Tensor, epsilon: float, reg_m, *, a=None, b=None, max_iters: int = 2000,
                              tolerance: float = 1e-6, check_every: int = 10):
    """Log scalings (log u, log v) of POT ``sinkhorn_unbalanced(a, b, cost, epsilon, reg_m, reg_type="entropy")``.

    Plan = diag(u) K diag(v) with K = exp(-cost / epsilon); iterations u = (a / K v)^f1, v = (b / K^T u)^f2,
    f = lam / (lam + epsilon), started from u = v = 1 (POT's start).  Stops when the largest change of log u and log v
    over ``check_every`` iterations is at most ``tolerance``; never raises on non-convergence (``info`` reports it).
    """
    lam1, lam2 = (float(x) for x in reg_m)
    if not (epsilon > 0 and math.isfinite(epsilon)) or not all(l > 0 and math.isfinite(l) for l in (lam1, lam2)):
        raise ValueError("epsilon and reg_m must be finite and positive")
    n, m = cost.shape
    cost = cost.to(torch.float64)
    log_a = (torch.full((n,), -math.log(n), dtype=torch.float64, device=cost.device) if a is None
             else torch.as_tensor(a, dtype=torch.float64, device=cost.device).log())
    log_b = (torch.full((m,), -math.log(m), dtype=torch.float64, device=cost.device) if b is None
             else torch.as_tensor(b, dtype=torch.float64, device=cost.device).log())
    f1, f2 = lam1 / (lam1 + epsilon), lam2 / (lam2 + epsilon)
    kernel = -cost / epsilon
    log_u = torch.zeros(n, dtype=torch.float64, device=cost.device)
    log_v = torch.zeros(m, dtype=torch.float64, device=cost.device)
    change, iterations, converged = math.inf, 0, False
    while iterations < max_iters:
        prev_u, prev_v = log_u, log_v
        for _ in range(min(check_every, max_iters - iterations)):
            log_u = f1 * (log_a - torch.logsumexp(kernel + log_v[None, :], dim=1))
            log_v = f2 * (log_b - torch.logsumexp(kernel + log_u[:, None], dim=0))
            iterations += 1
        change = float(torch.maximum((log_u - prev_u).abs().max(), (log_v - prev_v).abs().max()).item())
        if not math.isfinite(change):
            break
        if change <= tolerance:
            converged = True
            break
    return log_u, log_v, {"iterations": iterations, "converged": converged, "max_log_change": change}


@torch.no_grad()
def ot_conditional(source: torch.Tensor, target: torch.Tensor, *, epsilon: float = 0.05, reg_m=(1.0, 50.0),
                   coordinate_std=None, max_iters: int = 2000, tolerance: float = 1e-6):
    """Row-normalized entropic unbalanced OT plan between two clouds, float64 (n, m), and diagnostics.

    The cost is the squared Euclidean distance (after dividing by ``coordinate_std`` when given) divided by the
    median of the cost matrix (np.median convention: mean of the two middle entries for an even count).
    pi(j | i) = softmax_j(-C_ij / epsilon + log v_j) does not depend on log u.
    """
    x, y = _scaled(source, coordinate_std), _scaled(target, coordinate_std)
    cost = ((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2.0 * (x @ y.T)).clamp_min(0.0)
    median = torch.quantile(cost.reshape(-1), 0.5)
    if not bool(median > 0):
        raise ValueError("the minibatch cost matrix has a zero median")
    cost = cost / median
    log_u, log_v, info = unbalanced_log_potentials(cost, epsilon, reg_m, max_iters=max_iters, tolerance=tolerance)
    logits = -cost / epsilon + log_v[None, :]
    conditional = torch.softmax(logits, dim=1)
    log_plan = log_u[:, None] + logits
    entropy = -(conditional * conditional.clamp_min(1e-300).log()).sum(1)
    info.update(cost_median=float(median.item()), plan_mass=float(log_plan.exp().sum().item()),
                conditional_entropy=float(entropy.mean().item()),
                effective_targets=float(entropy.exp().mean().item()))
    return conditional, info


def source_energy_score(samples: torch.Tensor, targets: torch.Tensor, conditional: torch.Tensor,
                        coordinate_std=None) -> torch.Tensor:
    """Per-source energy score against weighted targets, float64, shape (n,).

    samples (n, K, d), K >= 2; targets (m, d); conditional (n, m) rows of non-negative weights summing to 1.
    """
    if samples.ndim != 3 or targets.ndim != 2 or samples.shape[2] != targets.shape[1]:
        raise ValueError(f"expected (n, K, d) and (m, d), got {tuple(samples.shape)} and {tuple(targets.shape)}")
    n, k, _ = samples.shape
    if conditional.shape != (n, targets.shape[0]):
        raise ValueError(f"conditional must have shape {(n, targets.shape[0])}, got {tuple(conditional.shape)}")
    if k < 2:
        raise ValueError("the energy score needs at least two samples per source")
    x, y = _scaled(samples, coordinate_std), _scaled(targets, coordinate_std)
    w = conditional.to(device=x.device, dtype=torch.float64)
    cross = (_distances(x.reshape(n * k, -1), y).reshape(n, k, -1) * w[:, None, :]).sum(2).mean(1)
    off = ~torch.eye(k, dtype=torch.bool, device=x.device)
    within = _distances(x, x)[:, off].sum(1) / (k * (k - 1))
    return cross - 0.5 * within


@torch.no_grad()
def conditional_self_term(targets: torch.Tensor, conditional: torch.Tensor, coordinate_std=None) -> torch.Tensor:
    """1/2 sum_jj' pi(j|i) pi(j'|i) |y_j - y_j'| per source (n,): ES minus this is half the per-source energy distance."""
    y = _scaled(targets, coordinate_std)
    w = conditional.to(device=y.device, dtype=torch.float64)
    dist = _distances(y, y).fill_diagonal_(0.0)   # exact zeros, not the gradient floor
    return 0.5 * ((w @ dist) * w).sum(1)


def check_source_ot_cfg(cfg: dict) -> dict:
    """Resolved per-source settings from cfg (defaults for absent keys) with validation."""
    out = {key: cfg.get(key, value) for key, value in DEFAULTS.items()}
    if out["psrc_ot_coordinates"] not in OT_COORDINATES:
        raise ValueError(f"psrc_ot_coordinates must be one of {OT_COORDINATES}")
    reg_m = [float(x) for x in out["psrc_ot_reg_m"]]
    if len(reg_m) != 2 or not all(math.isfinite(x) and x > 0 for x in reg_m):
        raise ValueError("psrc_ot_reg_m must be two finite positive numbers")
    eps = float(out["psrc_ot_epsilon"])
    if not (math.isfinite(eps) and eps > 0):
        raise ValueError("psrc_ot_epsilon must be finite and positive")
    if int(out["psrc_ot_max_iters"]) < 1 or not float(out["psrc_ot_tolerance"]) > 0:
        raise ValueError("psrc_ot_max_iters and psrc_ot_tolerance must be positive")
    out.update(psrc_ot_reg_m=reg_m, psrc_ot_epsilon=eps, psrc_ot_max_iters=int(out["psrc_ot_max_iters"]),
               psrc_ot_tolerance=float(out["psrc_ot_tolerance"]), psrc_permute=bool(out["psrc_permute"]))
    return out


def source_ot_loss(samples: torch.Tensor, source: torch.Tensor, target: torch.Tensor, settings: dict,
                   coordinate_std, rng: np.random.Generator | None = None):
    """Mean per-source energy score of one minibatch (float32 scalar) and its logging info.

    ``settings`` from ``check_source_ot_cfg``; ``rng`` is required when ``settings["psrc_permute"]``.
    """
    conditional, ot_info = ot_conditional(
        source, target, epsilon=settings["psrc_ot_epsilon"], reg_m=settings["psrc_ot_reg_m"],
        coordinate_std=coordinate_std if settings["psrc_ot_coordinates"] == "standardized" else None,
        max_iters=settings["psrc_ot_max_iters"], tolerance=settings["psrc_ot_tolerance"])
    if settings["psrc_permute"]:
        if rng is None:
            raise ValueError("psrc_permute needs its own generator")
        conditional = conditional[torch.from_numpy(rng.permutation(conditional.shape[0])).to(conditional.device)]
    score = source_energy_score(samples, target, conditional, coordinate_std)
    loss = score.mean()
    info = {"psrc_es": float(loss.detach().item()), "psrc_ot_iters": int(ot_info["iterations"]),
            "psrc_ot_converged": bool(ot_info["converged"]), "psrc_ot_change": ot_info["max_log_change"],
            "psrc_cond_entropy": ot_info["conditional_entropy"], "psrc_cond_eff_targets": ot_info["effective_targets"]}
    return loss.to(torch.float32), info


# ------------------------------------------------------------------------------------------ precomputed targets

TARGETS_SCHEMA = "psrc-targets-v1"
ROW_SUM_TOLERANCE = 1e-4   # float32 storage of rows normalized in float64


def transition_key(source_t: float, target_t: float) -> str:
    return f"{float(source_t):g}_{float(target_t):g}"


@dataclass
class TargetTable:
    """One transition: conditional rows of the training sources over a fixed set of target cells."""
    source_t: float
    target_t: float
    row_of_local: np.ndarray        # position in adapter.coords_by_t[source_t] -> table row, -1 if absent
    conditional: torch.Tensor       # (n_sources, n_targets) float32, rows sum to 1
    targets: torch.Tensor           # (n_targets, dim) float32 coordinates of the target cells


@dataclass
class SourceTargets:
    path: str
    sha256: str
    tables: dict[str, TargetTable]
    summary: dict


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source_targets(path: str, adapter, sampler, device, expected_sha256: str | None = None) -> SourceTargets:
    """Read and verify a precomputed target table (schema ``psrc-targets-v1``).

    Keys: ``schema``, ``metadata_sha256``, ``representations_sha256`` (checked against the adapter inputs, as the clone
    supervision archive), ``transitions`` (strings ``"<s>_<t>"``) and per transition ``<key>__source_rows`` (global
    metadata rows, train split, time s), ``<key>__target_rows`` (train split, time t) and ``<key>__conditional``
    (n_sources x n_targets, rows summing to 1).  Every training cell at time s must have a row, and every sampler pair
    must have a table (``sampler``: the training TimepointTransitionSampler).  No lineage enters: only times, splits and
    coordinates are read.
    """
    from cellworldmodel.training.clone_supervision import adapter_rows, gather_coordinates

    digest = file_sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"{path}: sha256 {digest} differs from the recorded {expected_sha256}")
    with np.load(path, allow_pickle=False) as npz:
        archive = {key: npz[key] for key in npz.files}
    if str(np.asarray(archive.get("schema")).item()) != TARGETS_SCHEMA:
        raise ValueError(f"{path}: schema is not {TARGETS_SCHEMA}")
    fingerprints = getattr(adapter, "input_fingerprints", {})
    for key in ("metadata", "representations"):
        if key not in fingerprints or fingerprints[key].sha256 != str(np.asarray(archive[f"{key}_sha256"]).item()):
            raise ValueError(f"{path}: {key} fingerprint differs from the adapter input")
    split = adapter.meta["split"].astype(str).to_numpy()
    times, local = adapter_rows(adapter)
    keys = [str(k) for k in archive["transitions"].tolist()]
    missing = [transition_key(s, t) for s, t in sampler.pairs if transition_key(s, t) not in keys]
    if missing:
        raise ValueError(f"{path}: no target table for the sampler transitions {missing}")
    tables, summary = {}, {}
    for key in keys:
        s, t = (float(x) for x in key.split("_"))
        src = np.asarray(archive[f"{key}__source_rows"], dtype=np.int64)
        tgt = np.asarray(archive[f"{key}__target_rows"], dtype=np.int64)
        cond = np.asarray(archive[f"{key}__conditional"])
        if cond.shape != (len(src), len(tgt)):
            raise ValueError(f"{path}: {key} conditional has shape {cond.shape}, expected {(len(src), len(tgt))}")
        for rows, time, what in ((src, s, "sources"), (tgt, t, "targets")):
            if len(np.unique(rows)) != len(rows):
                raise ValueError(f"{path}: {key} {what} repeat a row")
            if not (np.isclose(times[rows], time).all() and (split[rows] == "train").all()):
                raise ValueError(f"{path}: {key} {what} must be training-split cells at t={time:g}")
        row_of_local = np.full(adapter.coords_by_t[s].shape[0], -1, dtype=np.int64)
        row_of_local[local[src]] = np.arange(len(src))
        if (row_of_local[sampler.split_for(s).train] < 0).any():
            raise ValueError(f"{path}: {key} lacks a row for some training source")
        sums = cond.astype(np.float64).sum(1)
        if not (np.isfinite(cond).all() and (cond >= 0).all() and np.abs(sums - 1.0).max() <= ROW_SUM_TOLERANCE):
            raise ValueError(f"{path}: {key} rows must be finite, non-negative and sum to 1")
        tables[key] = TargetTable(
            source_t=s, target_t=t, row_of_local=row_of_local,
            conditional=torch.from_numpy(np.ascontiguousarray(cond, dtype=np.float32)).to(device),
            targets=torch.from_numpy(gather_coordinates(adapter, tgt)).to(device))
        p = cond.astype(np.float64)
        entropy = -(p * np.log(np.where(p > 0, p, 1.0))).sum(1)
        summary[key] = {"n_sources": int(len(src)), "n_targets": int(len(tgt)),
                        "effective_targets_mean": float(np.exp(entropy).mean())}
    return SourceTargets(path=str(path), sha256=digest, tables=tables, summary=summary)


def source_targets_loss(samples: torch.Tensor, source_index, source_t: float, target_t: float,
                        targets: SourceTargets, coordinate_std, permute: bool = False,
                        rng: np.random.Generator | None = None):
    """Mean per-source energy score of one minibatch against the precomputed conditionals (float32 scalar), and info.

    ``source_index`` are the sampled sources' positions in ``adapter.coords_by_t[source_t]`` (row i of ``samples``).
    """
    key = transition_key(source_t, target_t)
    if key not in targets.tables:
        raise ValueError(f"no target table for transition {key}")
    table = targets.tables[key]
    if source_index is None:
        raise ValueError("precomputed targets need the sampled source positions")
    rows = table.row_of_local[np.asarray(source_index, dtype=np.int64)]
    if len(rows) != samples.shape[0] or (rows < 0).any():
        raise ValueError(f"a sampled source has no target row in {key}")
    conditional = table.conditional[torch.from_numpy(rows).to(table.conditional.device)].to(torch.float64)
    conditional = conditional / conditional.sum(1, keepdim=True)
    if permute:
        if rng is None:
            raise ValueError("psrc_permute needs its own generator")
        conditional = conditional[torch.from_numpy(rng.permutation(conditional.shape[0])).to(conditional.device)]
    score = source_energy_score(samples, table.targets, conditional, coordinate_std)
    loss = score.mean()
    entropy = -(conditional * conditional.clamp_min(1e-300).log()).sum(1)
    info = {"psrc_es": float(loss.detach().item()), "psrc_transition": key,
            "psrc_cond_entropy": float(entropy.mean().item()),
            "psrc_cond_eff_targets": float(entropy.exp().mean().item())}
    return loss.to(torch.float32), info
