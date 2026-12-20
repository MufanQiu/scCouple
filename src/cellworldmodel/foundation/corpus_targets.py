"""Precomputed per-source targets for corpus pretraining (opt-in, off by default).

The benchmark loop's precomputed-target term (training/source_ot.py, ``--psrc-targets``) reads one dense table per
transition of one dataset.  The pretraining corpus has many datasets and every ordered pair of a dataset's sampling
times is a transition (1,828 in the pretraining corpus without GSE140802), so dense tables are replaced by the factors
they are made of (schema ``psrc-corpus-v1``, one ``table.npz`` per dataset, built by a separate preprocessing step that
solves the per-dataset WOT transport plans described below):

- every training cell of the dataset has coordinates in the dataset's own count-split Noise2Noise space (``coords``);
- each sampling time t_i has a fixed set of anchor cells A_i (``anchors_<i>``, positions into ``cell_ids``);
- each consecutive step t_i -> t_{i+1} carries (a) the target log scaling ``logv_<i>`` over A_{i+1} and the cost scale
  ``scale_<i>`` of the entropic unbalanced OT between all training sources at t_i and A_{i+1}, so a source x has the
  WOT conditional pi(j | x) = softmax_j(logv_j - |x - y_j|^2 / (scale * epsilon)) over A_{i+1} (equal to the
  row-normalized plan for the solved sources), and (b) the row-normalized anchor coupling ``T_<i>`` (A_i x A_{i+1}) with
  its relative row masses ``r_<i>`` (they carry growth, as in WOT chaining).

The soft destination of a source at t_s over A_t (t > s) is the chain of the per-source objective (rownorm(pi_24) pi_46
then normalized per source), with every intermediate row normalization exact because row scaling commutes with the
chain: D = P1; for k in s+1 .. t-1: D = rownorm((D * r_k) @ T_k).  The term scores the update's own K samples (model
space, the latent cache) with the per-source energy-score estimator ``source_energy_score`` against the anchors'
latent-cache coordinates at t, weighted by D.  Only times, splits, counts-derived coordinates and growth enter; no
lineage.  A batch from a dataset without a table gets no term.

Self-coupling tables (opt-in; schema ``psrc-corpus-selfc-v1``, built by a separate preprocessing step from a source
model's samples): the same factors, but every step is projected from a source model's own samples in the model space
(the latent cache) instead of the Brownian reference of WOT -- the self-coupling described in the paper, extended to
the corpus.  For step t_i -> t_{i+1} the kernel of source x over the anchors A_{i+1} is
K(x, j) = mean_k exp(-|yhat_k(x) - y_j|^2 / (scale_i * epsilon)) with yhat_k(x) the source model's samples at
Delta = t_{i+1} - t_i; ``logv_<i>`` are the target log scalings of the unbalanced OT of the training sources on that
kernel, so the first-step conditional of any source is
softmax_j(logsumexp_k(logv_j - |yhat_k(x) - y_j|^2 / (scale_i * epsilon))).  That needs the source model's samples of
the batch's sources (no per-cell coordinates are stored): the trainer draws them from a frozen copy of the source model
with its own generator.  The anchor couplings ``T_<i>`` / ``r_<i>`` come from the source model's samples of the
anchors, and the chain over later steps is the one above.  With samples equal to the source itself (an identity model)
the first step is WOT's on the model-space coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from cellworldmodel.training.source_ot import PERMUTE_SEED_OFFSET, file_sha256, source_energy_score

SCHEMA = "psrc-corpus-v1"
SCHEMA_SELFC = "psrc-corpus-selfc-v1"
ROW_SUM_TOLERANCE = 1e-4
__all__ = ["SCHEMA", "SCHEMA_SELFC", "PERMUTE_SEED_OFFSET", "CorpusTargets", "LeafTable", "corpus_targets_loss",
           "chain_conditional", "chain_conditional_from_samples", "first_step_delta", "transition_hops"]


@dataclass
class LeafTable:
    leaf: str
    times: np.ndarray                 # sorted sampling times of the dataset's training cells
    cell_ids: np.ndarray              # sorted global ids of every training cell
    coords: torch.Tensor              # (n, d) float32, the dataset's own N2N coordinates
    anchors: list[torch.Tensor]       # per time: positions of the anchor cells
    anchor_ids: list[np.ndarray]      # per time: their global ids
    targets: list[torch.Tensor]       # per time: (M_i, latent) float32 latent-cache coordinates of the anchors
    logv: list[torch.Tensor]          # per step i: (M_{i+1},) float64
    scale: list[float]                # per step i: cost median of the source solve
    T: list[torch.Tensor]             # per step i: (M_i, M_{i+1}) float32, rows sum to 1
    r: list[torch.Tensor]             # per step i: (M_i,) float32 relative row masses
    epsilon: float
    selfc: bool = False               # psrc-corpus-selfc-v1: the first step needs the source model's samples
    source_model_sha256: str | None = None

    def time_index(self, t: float) -> int:
        hit = np.flatnonzero(np.isclose(self.times, float(t)))
        if len(hit) != 1:
            raise ValueError(f"{self.leaf}: time {t} is not one of the table's times")
        return int(hit[0])

    def positions(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        pos = np.searchsorted(self.cell_ids, ids)
        if (pos >= len(self.cell_ids)).any() or not np.array_equal(self.cell_ids[np.minimum(pos, len(self.cell_ids) - 1)], ids):
            raise ValueError(f"{self.leaf}: a sampled cell has no row in the table")
        return pos


def transition_hops(table: LeafTable, source_t: float, target_t: float) -> int:
    return table.time_index(target_t) - table.time_index(source_t)


def first_step_delta(table: LeafTable, source_t: float) -> float:
    """t_{s+1} - t_s: the horizon of the source model's samples that enter a self-coupling table's first step."""
    s = table.time_index(source_t)
    if s + 1 >= len(table.times):
        raise ValueError(f"{table.leaf}: time {source_t} has no later time")
    return float(table.times[s + 1] - table.times[s])


def _chain(table: LeafTable, D: torch.Tensor, s: int, t: int) -> torch.Tensor:
    for k in range(s + 1, t):
        D = (D.to(torch.float32) * table.r[k][None, :]) @ table.T[k]
        D = (D / D.sum(1, keepdim=True)).to(torch.float64)
    return D


def chain_conditional_from_samples(table: LeafTable, samples: torch.Tensor, source_t: float,
                                   target_t: float) -> torch.Tensor:
    """(B, M_t) float64 soft destinations from a self-coupling table and the source model's samples (B, K, d) of the
    sources at t_{s+1} (model space): first step softmax_j(logsumexp_k(logv_j - |yhat_k - y_j|^2 / (scale eps))), then
    the anchor chain."""
    if not table.selfc:
        raise ValueError(f"{table.leaf}: not a self-coupling table")
    s, t = table.time_index(source_t), table.time_index(target_t)
    if t <= s:
        raise ValueError("the target time must come after the source time")
    x = samples.to(torch.float64)
    y = table.targets[s + 1].to(device=x.device, dtype=torch.float64)
    sq = ((x * x).sum(-1)[..., None] + (y * y).sum(1)[None, None, :] - 2.0 * (x @ y.T)).clamp_min(0.0)
    logits = table.logv[s].to(x.device)[None, None, :] - sq / (table.scale[s] * table.epsilon)
    D = torch.softmax(torch.logsumexp(logits, dim=1), dim=1)
    return _chain(table, D, s, t)


def chain_conditional(table: LeafTable, source_ids: np.ndarray, source_t: float, target_t: float) -> torch.Tensor:
    """(B, M_t) float64 soft destinations of the sources (global ids at source_t) over the anchors at target_t."""
    s, t = table.time_index(source_t), table.time_index(target_t)
    if t <= s:
        raise ValueError("the target time must come after the source time")
    pos = torch.from_numpy(table.positions(source_ids)).to(table.coords.device)
    x = table.coords[pos].to(torch.float64)
    y = table.coords[table.anchors[s + 1]].to(torch.float64)
    sq = ((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2.0 * (x @ y.T)).clamp_min(0.0)
    D = torch.softmax(table.logv[s][None, :] - sq / (table.scale[s] * table.epsilon), dim=1)
    for k in range(s + 1, t):
        D = (D.to(torch.float32) * table.r[k][None, :]) @ table.T[k]
        D = (D / D.sum(1, keepdim=True)).to(torch.float64)
    return D


class CorpusTargets:
    """Every dataset table of a ``psrc-corpus-v1`` directory, checked against the pretraining inputs."""

    def __init__(self, manifest_path: str | Path, sampler_cells, latent_cache, transition_index, device,
                 expected_sha256: str | None = None, source_model_sha256: str | None = None):
        manifest_path = Path(manifest_path)
        digest = file_sha256(str(manifest_path))
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(f"{manifest_path}: sha256 {digest} differs from the recorded {expected_sha256}")
        manifest = json.loads(manifest_path.read_text())
        self.schema = manifest.get("schema")
        if self.schema == SCHEMA_SELFC:
            recorded = (manifest.get("source_model") or {}).get("sha256")
            if source_model_sha256 is None or recorded != source_model_sha256:
                raise ValueError(f"{manifest_path}: a self-coupling manifest needs its source model (recorded "
                                 f"{recorded}, given {source_model_sha256})")
        elif self.schema != SCHEMA:
            raise ValueError(f"{manifest_path}: schema is not {SCHEMA}")
        elif source_model_sha256 is not None:
            raise ValueError(f"{manifest_path}: a source model is given for a WOT manifest")
        self.path, self.sha256, self.tables, self.summary = str(manifest_path), digest, {}, {}
        leaves = set(transition_index["leaf_dataset"].astype(str))
        for leaf, entry in sorted(manifest["leaves"].items()):
            if leaf not in leaves:
                raise ValueError(f"{manifest_path}: {leaf} is not a dataset of the transition index")
            path = manifest_path.parent / entry["path"]
            if file_sha256(str(path)) != entry["sha256"]:
                raise ValueError(f"{path}: sha256 differs from the manifest")
            self.tables[leaf] = self._load(path, leaf, sampler_cells, latent_cache, transition_index, device)
        self.summary["leaves"] = sorted(self.tables)

    def _load(self, path, leaf, sampler_cells, latent_cache, transition_index, device) -> LeafTable:
        with np.load(path, allow_pickle=False) as npz:
            a = {key: npz[key] for key in npz.files}
        if self.schema == SCHEMA_SELFC:
            return self._load_selfc(path, a, leaf, sampler_cells, latent_cache, transition_index, device)
        if str(a["schema"].item()) != SCHEMA or str(a["leaf"].item()) != leaf:
            raise ValueError(f"{path}: not the {SCHEMA} table of {leaf}")
        cells = sampler_cells[sampler_cells["leaf_dataset"].astype(str) == leaf]
        ids = np.sort(cells["global_cell_id"].to_numpy(dtype=np.int64))
        cell_ids = a["cell_ids"].astype(np.int64)
        if not np.array_equal(cell_ids, ids):
            raise ValueError(f"{path}: the table's cells are not the dataset's training cells")
        times = a["times"].astype(np.float64)
        expected_times = np.sort(cells["timepoint"].astype(float).unique())
        pairs = transition_index[transition_index["leaf_dataset"].astype(str) == leaf]
        if not (len(times) == len(expected_times) and np.allclose(times, expected_times)):
            raise ValueError(f"{path}: the table's times differ from the dataset's training times")
        if not set(pairs["source_t"].astype(float)) | set(pairs["target_t"].astype(float)) <= set(times.tolist()):
            raise ValueError(f"{path}: a transition of the index uses a time without a table")
        time_of = dict(zip(cells["global_cell_id"].to_numpy(dtype=np.int64), cells["timepoint"].astype(float)))
        coords = a["coords"].astype(np.float32)
        if coords.shape[0] != len(cell_ids) or not np.isfinite(coords).all():
            raise ValueError(f"{path}: coords must be finite, one row per cell")
        anchors, anchor_ids, targets, logv, scale, T, r = [], [], [], [], [], [], []
        for i, t in enumerate(times):
            pos = a[f"anchors_{i}"].astype(np.int64)
            ids_i = cell_ids[pos]
            if len(np.unique(pos)) != len(pos) or not all(np.isclose(time_of[g], t) for g in ids_i):
                raise ValueError(f"{path}: anchors_{i} must be distinct training cells at t={t:g}")
            anchors.append(torch.from_numpy(pos).to(device))
            anchor_ids.append(ids_i)
            targets.append(torch.from_numpy(np.asarray(latent_cache.load_ids(ids_i), dtype=np.float32)).to(device))
        for i in range(len(times) - 1):
            lv, Ti, ri = a[f"logv_{i}"].astype(np.float64), a[f"T_{i}"].astype(np.float32), a[f"r_{i}"].astype(np.float32)
            if lv.shape != (len(anchors[i + 1]),) or Ti.shape != (len(anchors[i]), len(anchors[i + 1])) or \
                    ri.shape != (len(anchors[i]),):
                raise ValueError(f"{path}: step {i} has inconsistent shapes")
            sums = Ti.astype(np.float64).sum(1)
            if not (np.isfinite(lv).all() and np.isfinite(Ti).all() and (Ti >= 0).all() and
                    np.abs(sums - 1.0).max() <= ROW_SUM_TOLERANCE and np.isfinite(ri).all() and (ri > 0).all()):
                raise ValueError(f"{path}: step {i} factors must be finite, T rows summing to 1, r positive")
            s_i = float(a[f"scale_{i}"])
            if not (np.isfinite(s_i) and s_i > 0):
                raise ValueError(f"{path}: scale_{i} must be finite and positive")
            logv.append(torch.from_numpy(lv).to(device))
            scale.append(s_i)
            T.append(torch.from_numpy(Ti).to(device))
            r.append(torch.from_numpy(ri).to(device))
        self.summary[leaf] = {"cells": int(len(cell_ids)), "times": int(len(times)),
                              "anchors": [int(len(x)) for x in anchors], "path": str(path)}
        return LeafTable(leaf=leaf, times=times, cell_ids=cell_ids, coords=torch.from_numpy(coords).to(device),
                         anchors=anchors, anchor_ids=anchor_ids, targets=targets, logv=logv, scale=scale, T=T, r=r,
                         epsilon=float(a["epsilon"]))

    def _load_selfc(self, path, a, leaf, sampler_cells, latent_cache, transition_index, device) -> LeafTable:
        """A psrc-corpus-selfc-v1 table: the psrc-corpus-v1 checks without per-cell coordinates, plus its source
        model."""
        if str(a["schema"].item()) != SCHEMA_SELFC or str(a["leaf"].item()) != leaf:
            raise ValueError(f"{path}: not the {SCHEMA_SELFC} table of {leaf}")
        model_sha = str(a["source_model_sha256"].item())
        if model_sha != json.loads(Path(self.path).read_text())["source_model"]["sha256"]:
            raise ValueError(f"{path}: built from another source model than the manifest's")
        cells = sampler_cells[sampler_cells["leaf_dataset"].astype(str) == leaf]
        cell_ids = a["cell_ids"].astype(np.int64)
        if not np.array_equal(cell_ids, np.sort(cells["global_cell_id"].to_numpy(dtype=np.int64))):
            raise ValueError(f"{path}: the table's cells are not the dataset's training cells")
        times = a["times"].astype(np.float64)
        expected_times = np.sort(cells["timepoint"].astype(float).unique())
        pairs = transition_index[transition_index["leaf_dataset"].astype(str) == leaf]
        if not (len(times) == len(expected_times) and np.allclose(times, expected_times)):
            raise ValueError(f"{path}: the table's times differ from the dataset's training times")
        if not set(pairs["source_t"].astype(float)) | set(pairs["target_t"].astype(float)) <= set(times.tolist()):
            raise ValueError(f"{path}: a transition of the index uses a time without a table")
        time_of = dict(zip(cells["global_cell_id"].to_numpy(dtype=np.int64), cells["timepoint"].astype(float)))
        anchors, anchor_ids, targets, logv, scale, T, r = [], [], [], [], [], [], []
        for i, t in enumerate(times):
            pos = a[f"anchors_{i}"].astype(np.int64)
            ids_i = cell_ids[pos]
            if len(np.unique(pos)) != len(pos) or not all(np.isclose(time_of[g], t) for g in ids_i):
                raise ValueError(f"{path}: anchors_{i} must be distinct training cells at t={t:g}")
            anchors.append(torch.from_numpy(pos).to(device))
            anchor_ids.append(ids_i)
            targets.append(torch.from_numpy(np.asarray(latent_cache.load_ids(ids_i), dtype=np.float32)).to(device))
        for i in range(len(times) - 1):
            lv, Ti, ri = a[f"logv_{i}"].astype(np.float64), a[f"T_{i}"].astype(np.float32), a[f"r_{i}"].astype(np.float32)
            if lv.shape != (len(anchors[i + 1]),) or Ti.shape != (len(anchors[i]), len(anchors[i + 1])) or \
                    ri.shape != (len(anchors[i]),):
                raise ValueError(f"{path}: step {i} has inconsistent shapes")
            sums = Ti.astype(np.float64).sum(1)
            if not (np.isfinite(lv).all() and np.isfinite(Ti).all() and (Ti >= 0).all() and
                    np.abs(sums - 1.0).max() <= ROW_SUM_TOLERANCE and np.isfinite(ri).all() and (ri > 0).all()):
                raise ValueError(f"{path}: step {i} factors must be finite, T rows summing to 1, r positive")
            s_i = float(a[f"scale_{i}"])
            if not (np.isfinite(s_i) and s_i > 0):
                raise ValueError(f"{path}: scale_{i} must be finite and positive")
            logv.append(torch.from_numpy(lv).to(device))
            scale.append(s_i)
            T.append(torch.from_numpy(Ti).to(device))
            r.append(torch.from_numpy(ri).to(device))
        self.summary[leaf] = {"cells": int(len(cell_ids)), "times": int(len(times)), "schema": SCHEMA_SELFC,
                              "anchors": [int(len(x)) for x in anchors], "path": str(path)}
        return LeafTable(leaf=leaf, times=times, cell_ids=cell_ids, coords=torch.zeros((0, 0)), anchors=anchors,
                         anchor_ids=anchor_ids, targets=targets, logv=logv, scale=scale, T=T, r=r,
                         epsilon=float(a["epsilon"]), selfc=True, source_model_sha256=model_sha)


def corpus_targets_loss(samples: torch.Tensor, source_ids, leaf: str, source_t: float, target_t: float,
                        targets: CorpusTargets, coordinate_std, permute: bool = False,
                        rng: np.random.Generator | None = None, max_hops: int | None = None,
                        source_samples: torch.Tensor | None = None):
    """Mean per-source energy score of one pretraining minibatch against its dataset's soft destinations.

    samples (B, K, d) are the update's own samples (row i belongs to source_ids[i]).  Returns (loss float32 scalar,
    info), or (None, info) when the batch's dataset has no table or (opt-in max_hops) its transition spans more than
    max_hops consecutive sampling times of the dataset.
    """
    table = targets.tables.get(str(leaf))
    if table is None:
        return None, {"psrc_applied": 0.0}
    if max_hops is not None:
        hops = table.time_index(target_t) - table.time_index(source_t)
        if hops > int(max_hops):
            return None, {"psrc_applied": 0.0, "psrc_hops": float(hops)}
    if table.selfc:
        if source_samples is None:
            raise ValueError(f"{leaf}: a self-coupling table needs the source model's samples of the batch")
        conditional = chain_conditional_from_samples(table, source_samples, source_t, target_t)
    else:
        conditional = chain_conditional(table, source_ids, source_t, target_t)
    if permute:
        if rng is None:
            raise ValueError("psrc_permute needs its own generator")
        conditional = conditional[torch.from_numpy(rng.permutation(conditional.shape[0])).to(conditional.device)]
    anchors = table.targets[table.time_index(target_t)]
    score = source_energy_score(samples, anchors, conditional, coordinate_std)
    loss = score.mean()
    entropy = -(conditional * conditional.clamp_min(1e-300).log()).sum(1)
    info = {"psrc_applied": 1.0, "psrc_es": float(loss.detach().item()),
            "psrc_hops": float(table.time_index(target_t) - table.time_index(source_t)),
            "psrc_cond_eff_targets": float(entropy.exp().mean().item())}
    return loss.to(torch.float32), info
