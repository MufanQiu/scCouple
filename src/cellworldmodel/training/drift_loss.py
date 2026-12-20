"""Drifting-field loss (Deng et al., Generative Modeling via Drifting, arXiv:2602.04770).

The drifting field V(x) moves each generated sample x towards the target samples (positives) and away from the other
generated samples (negatives); it vanishes when the generated and target distributions agree.  ``compute_V`` follows
Algorithm 2 of the paper: Euclidean distances to positives and negatives, logits -distance / temperature, a softmax
over the references (rows) and a softmax over the generated samples (columns), their geometric mean as the affinity,
and cross-weighted attraction minus repulsion.  ``compute_V_multi_temperature`` sums the field over several
temperatures, each scaled to unit root-mean-square, and ``drift_stopgrad_loss`` is the paper's stop-gradient loss

    L_drift = mean ||phi(z_hat) - sg(phi(z_hat) + V)||^2,

whose value equals mean ||V||^2 while its gradient reaches the generator only through phi(z_hat), so the generator is
pulled along V instead of shrinking V itself.

Reference implementation: ``drift_loss`` of the official implementation (github.com/lambertae/drifting, commit
45ff0330, ``drift_loss.py``, JAX, MIT License, Copyright (c) 2026 Mingyang Deng, He Li, Tianhong Li, Yilun Du,
Kaiming He; see THIRD_PARTY_NOTICES.md at the repository root).  This module is a PyTorch version of its field and loss
for one unweighted population, written from Algorithm 2 and Sec. A.6 of the paper.  The released models were trained
with the choices below, which differ from the reference (the behaviour of this package is that of the trained models):
  - features: the cell states are standardized per coordinate with the statistics of the target population and
    rescaled so that the mean pairwise distance is sqrt(D) (``normalize_features``, fitted once when training
    starts); the reference rescales each batch by its mean generated-to-reference distance;
  - temperatures: multiples (0.2, 0.5, 1.5) of the median pairwise distance of the normalized target population
    (``median_heuristic_temperatures``), because fixed temperatures tuned for image features saturate on
    low-dimensional cell states, where pairwise distances concentrate; the reference uses fixed (0.02, 0.05, 0.2) on
    its normalized distances;
  - samples are unweighted; positives and negatives enter as two sets and the field is W_pos y_pos - W_neg y_neg, as
    in Algorithm 2 (the reference concatenates weighted generated, negative and positive samples and subtracts the
    row sum of the coefficients times x, which is zero up to rounding);
  - a generated sample's distance to itself is increased by 1e6 (reference: 100 on the normalized distance), the
    affinity is sqrt(A_row * A_col + 1e-12) (reference: sqrt(max(A_row * A_col, 1e-6))), and each temperature's
    field is divided by sqrt(mean(V^2) + 1e-8) (reference: sqrt(max(mean(V^2), 1e-8)));
  - ``balance_sample_counts`` (default off; off in the paper's runs) subtracts log N_pos from the positive logits and
    log N_neg from the negative logits, so that the two empirical supports count as equal-mass distributions when
    they hold different numbers of samples.

In the training loops (``training/benchmark_loop.py``, ``foundation/dynamics_train.py``) this is the ``drift`` term
of the generator's objective.  The loss balancer combines four terms, each with a learned log variance under the
uncertainty balancer (``training/loss_balancer.py``): ``mmd`` (multi-scale MMD between predicted and target
populations), ``w2`` (the transport term: Sinkhorn W2 by default, or the selected ``transport_objective``; the
paper's runs select the energy distance), ``drift`` (this loss, weight ``lambda_drift``) and ``down`` (the downhill
term on the learned potential, weight ``lambda_down``).  The optional per-source energy score (``lambda_psrc``) is
added outside the balancer with a fixed weight.
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch


def compute_V(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    temperature: float,
    mask_self: bool = True,
    balance_sample_counts: bool = False,
) -> torch.Tensor:
    """Drifting field at one temperature.

    Args:
        x: (N, D) generated samples in feature space.
        y_pos: (N_pos, D) positive (target) samples.
        y_neg: (N_neg, D) negative samples.
        temperature: softmax temperature; smaller values make the field more local.
        mask_self: when the negatives are the generated samples themselves (N == N_neg), exclude each sample's
            distance to itself.
        balance_sample_counts: subtract log N_pos and log N_neg from the positive and negative logits.  The
            correction is symmetric in the two groups, so V stays antisymmetric under swapping them.

    Returns:
        (N, D) field V.
    """
    n_gen, n_pos, n_neg = x.shape[0], y_pos.shape[0], y_neg.shape[0]
    distance_pos = torch.cdist(x, y_pos, p=2)
    distance_neg = torch.cdist(x, y_neg, p=2)
    if mask_self and n_gen == n_neg:
        distance_neg = distance_neg + torch.eye(n_gen, device=x.device) * 1e6
    logits_pos = -distance_pos / temperature
    logits_neg = -distance_neg / temperature
    if balance_sample_counts:
        log_counts = torch.log(torch.tensor([float(n_pos), float(n_neg)], device=x.device, dtype=x.dtype))
        logits_pos = logits_pos - log_counts[0]
        logits_neg = logits_neg - log_counts[1]
    logits = torch.cat([logits_pos, logits_neg], dim=1)
    over_references = torch.softmax(logits, dim=1)
    over_samples = torch.softmax(logits, dim=0)
    affinity = torch.sqrt(over_references * over_samples + 1e-12)
    affinity_pos, affinity_neg = affinity[:, :n_pos], affinity[:, n_pos:]
    # Attraction to each positive is weighted by the sample's total affinity to the negatives, and repulsion from
    # each negative by its total affinity to the positives: the field is strong only where both are present.
    weight_pos = affinity_pos * affinity_neg.sum(dim=1, keepdim=True)
    weight_neg = affinity_neg * affinity_pos.sum(dim=1, keepdim=True)
    return weight_pos @ y_pos - weight_neg @ y_neg


def compute_V_multi_temperature(
    x: torch.Tensor,
    y_pos: torch.Tensor,
    y_neg: torch.Tensor,
    temperatures: Sequence[float] = (0.02, 0.05, 0.2),
    mask_self: bool = True,
    normalize_each: bool = True,
    balance_sample_counts: bool = False,
) -> torch.Tensor:
    """Sum of the drifting fields at several temperatures (fine to coarse structure).

    With ``normalize_each`` every temperature's field is divided by its root-mean-square, sqrt(mean(V^2) + 1e-8),
    before the sum, so that each scale contributes comparably.  Other arguments as in ``compute_V``.

    Returns:
        (N, D) summed field.
    """
    total = torch.zeros_like(x)
    for temperature in temperatures:
        field = compute_V(x, y_pos, y_neg, temperature, mask_self, balance_sample_counts=balance_sample_counts)
        if normalize_each:
            field = field / torch.sqrt(torch.mean(field ** 2) + 1e-8)
        total = total + field
    return total


def median_heuristic_temperatures(
    X: torch.Tensor,
    multipliers: Sequence[float] = (0.2, 0.5, 1.5),
    max_samples: int = 512,
) -> list[float]:
    """Temperatures as multiples of the median pairwise distance of a reference population.

    Args:
        X: (N, D) reference population (typically the normalized target cells).
        multipliers: factors applied to the median distance.
        max_samples: at most this many rows, drawn with ``torch.randperm``, enter the pairwise distances.

    Returns:
        list of temperatures, one per multiplier.
    """
    n_rows = X.shape[0]
    if n_rows > max_samples:
        rows = X[torch.randperm(n_rows, device=X.device)[:max_samples]]
    else:
        rows = X
    distances = torch.cdist(rows, rows, p=2)
    off_diagonal = ~torch.eye(rows.shape[0], dtype=torch.bool, device=rows.device)
    median = distances[off_diagonal].median().clamp_min(1e-12).item()
    return [float(multiplier * median) for multiplier in multipliers]


def normalize_features(
    features: torch.Tensor,
    mean: Optional[torch.Tensor] = None,
    std: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    target_dist_sqrt_D: bool = True,
) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """Standardize each coordinate, then rescale so that the mean pairwise distance is sqrt(D) (or 1).

    The temperatures of the field are only comparable across data sets once feature distances are on a fixed scale.
    The mean pairwise distance is measured on at most 256 rows drawn with ``torch.randperm``.

    Args:
        features: (N, D).
        mean, std: per-coordinate statistics to reuse (computed from ``features`` when None; std is the unbiased
            standard deviation plus 1e-8).
        scale: rescaling factor to reuse (measured when None).
        target_dist_sqrt_D: target mean pairwise distance sqrt(D) if True, else 1.

    Returns:
        (normalized features, scale, mean, std).
    """
    n_features = features.shape[1]
    target_distance = n_features ** 0.5 if target_dist_sqrt_D else 1.0
    with torch.no_grad():
        if mean is None:
            mean = features.mean(dim=0, keepdim=True)
        if std is None:
            std = features.std(dim=0, keepdim=True) + 1e-8
    standardized = (features - mean) / std
    if scale is None:
        with torch.no_grad():
            n_rows = min(features.shape[0], 256)
            rows = standardized[torch.randperm(features.shape[0], device=features.device)[:n_rows]]
            distances = torch.cdist(rows, rows, p=2)
            off_diagonal = ~torch.eye(n_rows, dtype=torch.bool, device=features.device)
            mean_distance = distances[off_diagonal].mean()
            scale = (target_distance / (mean_distance + 1e-8)).item()
    return standardized * scale, scale, mean, std


def drift_stopgrad_loss(
    phi_gen: torch.Tensor,
    phi_pos: torch.Tensor,
    phi_neg: Optional[torch.Tensor] = None,
    temperatures: Sequence[float] = (0.02, 0.05, 0.2),
    normalize_each_tau: bool = True,
    balance_sample_counts: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Stop-gradient drifting loss mean ||phi_gen - sg(phi_gen + V)||^2 on features.

    Args:
        phi_gen: (N, D) features of the generated samples (carry the gradient).
        phi_pos: (N_pos, D) features of the target population.
        phi_neg: (N_neg, D) features of the negatives; None uses the generated samples, with their self-distances
            excluded.
        temperatures: temperatures of the multi-temperature field.
        normalize_each_tau: scale each temperature's field to unit root-mean-square.
        balance_sample_counts: see ``compute_V``.

    Returns:
        loss: scalar.
        info: ``drift_norm`` (root-mean-square of V) and ``loss_value`` (the loss as a float).
    """
    if phi_neg is None:
        phi_neg = phi_gen
    field = compute_V_multi_temperature(
        phi_gen,
        phi_pos,
        phi_neg,
        temperatures=temperatures,
        mask_self=(phi_neg is phi_gen),
        normalize_each=normalize_each_tau,
        balance_sample_counts=balance_sample_counts,
    )
    # The target is detached: the gradient flows through phi_gen only, never through the field.
    target = (phi_gen + field).detach()
    loss = torch.mean((phi_gen - target) ** 2)
    info = {
        "drift_norm": torch.sqrt(torch.mean(field ** 2) + 1e-12).detach().item(),
        "loss_value": loss.detach().item(),
    }
    return loss, info


def drift_stopgrad_loss_from_raw(
    z_gen: torch.Tensor,
    z_pos: torch.Tensor,
    z_neg: Optional[torch.Tensor] = None,
    temperatures: Sequence[float] = (0.02, 0.05, 0.2),
    normalize_features_first: bool = True,
    feature_stats: Optional[dict] = None,
    balance_sample_counts: bool = False,
) -> tuple[torch.Tensor, dict]:
    """Drifting loss on raw cell states, with the feature map phi = standardize-and-rescale.

    Args:
        z_gen, z_pos, z_neg: raw cell states of the generated samples, the targets and the negatives (None: the
            generated samples are their own negatives, with self-distances excluded).
        temperatures: temperatures of the multi-temperature field.
        normalize_features_first: map all three through phi; if False use the raw states as features.
        feature_stats: {"mean", "std", "scale"} of phi to reuse; when None they are fitted on ``z_pos`` by
            ``normalize_features`` (the target population is the reference space).
        balance_sample_counts: see ``compute_V``.

    Returns:
        loss, info; with ``normalize_features_first`` info also carries the ``feature_stats`` used, so that callers
        can reuse them.
    """
    # Whether the negatives are the generated samples is decided here, before phi creates new tensors: the identity
    # test inside drift_stopgrad_loss would otherwise fail and leave the self-distances in.
    negatives_are_generated = z_neg is None
    if not normalize_features_first:
        return drift_stopgrad_loss(
            z_gen, z_pos, None if negatives_are_generated else z_neg, temperatures,
            balance_sample_counts=balance_sample_counts,
        )
    if feature_stats is None:
        _, scale, mean, std = normalize_features(z_pos)
        feature_stats = {"mean": mean, "std": std, "scale": scale}
    mean, std, scale = feature_stats["mean"], feature_stats["std"], feature_stats["scale"]

    def phi(z: torch.Tensor) -> torch.Tensor:
        return ((z - mean) / std) * scale

    loss, info = drift_stopgrad_loss(
        phi(z_gen), phi(z_pos), None if negatives_are_generated else phi(z_neg), temperatures,
        balance_sample_counts=balance_sample_counts,
    )
    info["feature_stats"] = feature_stats
    return loss, info
