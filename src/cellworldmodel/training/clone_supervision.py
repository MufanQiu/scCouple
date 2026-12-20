"""Opt-in lineage (clone) supervision for one-step population transition models.

A supervision unit u = (source cell i of training clone c, target time T > t_i) pairs the model's K samples
X_1..X_K ~ P_i at Delta = T - t_i with the clone's M annotated descendants y_1..y_M observed at T (training split
only).  The per-unit loss is the descendant average of the energy score, which is strictly proper for each
observation y:

    ES(P_i, y) = E|X - y| - 1/2 E|X - X'|
    ES_u       = 1/(K M) sum_k sum_j |X_k - y_j|  -  1/(2 K (K - 1)) sum_{k != k'} |X_k - X_k'|

(the X = X' pairs are left out of the second term, so it is an unbiased estimate of E|X - X'|).  Distances are
Euclidean after dividing by ``coordinate_std``, the scorer's train-split standard deviation that the energy
transport term uses.  The training loss is the mean of ES_u over a minibatch of units in which every clone is
equally likely (a clone, then one of its available target times, then one of its source cells).

The supervision file (npz) is written by a preparation step from the GEO clone matrix and the benchmark
metadata (its arrays come from ``build_clone_supervision_arrays`` below) and holds global metadata row indices
only; coordinates always come from the adapter, and every row is checked against the adapter's split column
(training units use training-split rows only).

Validation (``CloneValidation``) scores the held-out validation clones exactly like the clone-level evaluation:
K samples per validation source from a fixed seed, the evaluation's KNeighborsClassifier(n_neighbors=20) on
train-standardized coordinates fitted on a validation atlas, predicted fine labels collapsed to six classes,
phat = (n + 0.5) / (K + 3), and the clone-weighted mean log score mean_c mean_{i in c} [-sum_k q_c(k) log
phat_i(k)].  Model sampling runs under a forked RNG, so enabling it does not change the training random stream.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

# Floor on squared distances before the square root, as in transport_objective (zero gradient at exact zeros).
_SQ_FLOOR = 1e-12
SCHEMA = "clone-supervision-v1"


# --------------------------------------------------------------------------------------------------------- loss


def _batched_distances(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(U, n, d), (U, m, d) -> (U, n, m) Euclidean distances from the Gram expansion, floored before sqrt."""
    sq = (a * a).sum(-1)[:, :, None] + (b * b).sum(-1)[:, None, :] - 2.0 * torch.bmm(a, b.transpose(1, 2))
    return sq.clamp_min(_SQ_FLOOR).sqrt()


def clone_energy_score(samples: torch.Tensor, targets: torch.Tensor, target_mask: torch.Tensor,
                       coordinate_std: torch.Tensor | None = None) -> torch.Tensor:
    """Per-unit descendant-averaged energy score, float64, shape (U,).

    samples (U, K, d): K model samples per unit (K >= 2); targets (U, M, d): descendants, padded;
    target_mask (U, M) bool: real descendants (at least one per unit).
    """
    if samples.ndim != 3 or targets.ndim != 3 or samples.shape[0] != targets.shape[0] \
            or samples.shape[2] != targets.shape[2]:
        raise ValueError(f"expected (U, K, d) and (U, M, d), got {tuple(samples.shape)} and {tuple(targets.shape)}")
    if target_mask.shape != targets.shape[:2]:
        raise ValueError(f"target_mask must have shape {tuple(targets.shape[:2])}, got {tuple(target_mask.shape)}")
    k = samples.shape[1]
    if k < 2:
        raise ValueError("the energy score needs at least two samples per unit")
    mask = target_mask.to(torch.float64)
    counts = mask.sum(1)
    if bool((counts < 1).any()):
        raise ValueError("every unit needs at least one descendant")
    x, y = samples.to(torch.float64), targets.to(torch.float64)
    if coordinate_std is not None:
        std = torch.as_tensor(coordinate_std, device=samples.device, dtype=torch.float64).reshape(-1)
        if std.shape[0] != samples.shape[2] or not bool(torch.isfinite(std).all()) or bool((std <= 0).any()):
            raise ValueError("coordinate_std must hold one finite positive value per dimension")
        x, y = x / std, y / std
    cross = (_batched_distances(x, y) * mask[:, None, :]).sum(2).mean(1) / counts
    within = _batched_distances(x, x)
    off = ~torch.eye(k, dtype=torch.bool, device=samples.device)
    within = within[:, off].sum(1) / (k * (k - 1))
    return cross - 0.5 * within


# --------------------------------------------------------------------------------------------------------- data


def build_clone_supervision_arrays(times, split, cell_type, clone_of, *, celltypes, fine_to_coarse, classes,
                                   source_time=2.0, extra_source_times=(4.0,), endpoints=(4.0, 6.0), m_eval=2,
                                   classifier_neighbors=20) -> tuple[dict, dict]:
    """Clone sets, training units, validation clones and the validation atlas from per-cell arrays.

    Held out from all training: every clone with a test-split cell at ``source_time`` (the clone-level
    evaluation's clones) and every other clone with a validation-split cell at ``source_time`` (selection).
    Training units use training-split cells only: sources at ``source_time`` (and at ``extra_source_times``,
    used only when a run asks for them) and descendants at later times of the same clone.  Validation: the
    validation-split source cells of the validation clones, their descendant composition over all splits
    (as the evaluation counts descendants), the clones with >= ``m_eval`` descendants per endpoint, an atlas of
    training-split cells outside every held-out clone, and the global prior of the evaluation computed on
    training-split source cells outside every held-out clone.
    """
    times = np.asarray(times, dtype=np.float64)
    split = np.asarray(split).astype(str)
    cell_type = np.asarray(cell_type).astype(str)
    clone_of = np.asarray(clone_of, dtype=np.int64)
    celltypes = [str(x) for x in celltypes]
    fine = np.array([celltypes.index(x) for x in cell_type], dtype=np.int64)
    coarse = np.asarray(fine_to_coarse, dtype=np.int64)[fine]
    n_classes = len(classes)
    n_clones = int(clone_of.max()) + 1
    barcoded = clone_of >= 0
    at = lambda t: np.isclose(times, float(t))  # noqa: E731
    test_clones = np.unique(clone_of[at(source_time) & (split == "test") & barcoded])
    val_clones = np.setdiff1d(np.unique(clone_of[at(source_time) & (split == "val") & barcoded]), test_clones)
    held_out = np.union1d(test_clones, val_clones)
    free = barcoded & ~np.isin(clone_of, held_out)
    train_free = free & (split == "train")
    source_rows, target_rows, unit_clones, counts = [], [], [], {}
    for s in (float(source_time), *[float(t) for t in extra_source_times]):
        src = train_free & at(s)
        later = train_free & (times > s)
        clones = np.intersect1d(np.unique(clone_of[src]), np.unique(clone_of[later]))
        rows = np.where(src & np.isin(clone_of, clones))[0]
        desc = np.where(later & np.isin(clone_of, clones))[0]
        source_rows.append(rows)
        target_rows.append(desc)
        unit_clones.append(clones)
        counts[f"source_t{s:g}"] = {"clones": int(len(clones)), "sources": int(len(rows)),
                                   "descendants": {f"t{t:g}": int(at(t)[desc].sum()) for t in np.unique(times[desc])}}
    train_source_rows = np.unique(np.concatenate(source_rows))
    train_target_rows = np.unique(np.concatenate(target_rows))
    train_clones = np.unique(np.concatenate(unit_clones))
    composition = {}
    for t in endpoints:
        c = np.zeros((n_clones, n_classes), dtype=np.int64)
        mask = at(t) & barcoded
        np.add.at(c, (clone_of[mask], coarse[mask]), 1)
        composition[float(t)] = c
    val_source_rows = np.where(at(source_time) & (split == "val") & barcoded & np.isin(clone_of, val_clones))[0]
    val_target_rows = np.where(np.isin(times, np.asarray(endpoints, dtype=np.float64)) & barcoded
                               & np.isin(clone_of, val_clones))[0]
    val_atlas_rows = np.where((split == "train") & ~(barcoded & np.isin(clone_of, held_out)))[0]
    archive = {
        "schema": np.array(SCHEMA), "celltypes": np.array(celltypes), "classes": np.array([str(c) for c in classes]),
        "fine_to_coarse": np.asarray(fine_to_coarse, dtype=np.int64), "classifier_neighbors": np.array(classifier_neighbors),
        "source_time": np.array(float(source_time)), "extra_source_times": np.asarray(extra_source_times, dtype=np.float64),
        "val_endpoints": np.asarray(endpoints, dtype=np.float64), "m_eval": np.array(int(m_eval)),
        "clone_of_rows": clone_of, "test_clones": test_clones, "val_clones": val_clones, "train_clones": train_clones,
        "train_source_rows": train_source_rows, "train_source_clone": clone_of[train_source_rows],
        "train_target_rows": train_target_rows, "train_target_clone": clone_of[train_target_rows],
        "val_source_rows": val_source_rows, "val_source_clone": clone_of[val_source_rows],
        "val_target_rows": val_target_rows, "val_target_clone": clone_of[val_target_rows],
        "val_atlas_rows": val_atlas_rows, "val_atlas_names": cell_type[val_atlas_rows],
    }
    for t in endpoints:
        tag = f"t{int(t)}"
        size = composition[float(t)].sum(1)
        archive[f"val_composition_{tag}"] = composition[float(t)]
        archive[f"val_eval_clones_{tag}"] = val_clones[size[val_clones] >= int(m_eval)]
        ref = np.where(at(source_time) & train_free & (size[np.maximum(clone_of, 0)] >= 1))[0]
        fractions = composition[float(t)][clone_of[ref]] / size[clone_of[ref], None]
        archive[f"val_global_prior_{tag}"] = fractions.mean(0)
        counts[f"val_{tag}"] = {"eval_clones": int(len(archive[f"val_eval_clones_{tag}"])),
                                "eval_sources": int(np.isin(clone_of[val_source_rows], archive[f"val_eval_clones_{tag}"]).sum()),
                                "prior_reference_cells": int(len(ref))}
    counts.update(test_clones=int(len(test_clones)), val_clones=int(len(val_clones)),
                  train_clones=int(len(train_clones)), val_sources=int(len(val_source_rows)),
                  val_atlas=int(len(val_atlas_rows)),
                  train_split_cells_in_held_out_clones=int(((split == "train") & barcoded
                                                            & np.isin(clone_of, held_out)).sum()))
    return archive, counts


def adapter_rows(adapter) -> tuple[np.ndarray, np.ndarray]:
    """Global metadata row -> (time index into adapter.coords_by_t, local row) for adapters built from metadata."""
    meta = getattr(adapter, "meta", None)
    if meta is None:
        raise ValueError("clone supervision needs an adapter with the benchmark metadata (paper-bench adapters)")
    times = meta["time"].astype(float).to_numpy()
    local = np.full(len(times), -1, dtype=np.int64)
    for t in adapter.timepoints:
        rows = np.where(np.isclose(times, float(t)))[0]
        if len(rows) != adapter.coords_by_t[float(t)].shape[0]:
            raise ValueError(f"metadata rows at t={t} do not match coords_by_t")
        local[rows] = np.arange(len(rows))
    if (local < 0).any():
        raise ValueError("metadata holds times outside adapter.timepoints")
    return times, local


def gather_coordinates(adapter, rows: np.ndarray) -> np.ndarray:
    times, local = adapter_rows(adapter)
    rows = np.asarray(rows, dtype=np.int64)
    out = np.empty((len(rows), adapter.dim), dtype=np.float32)
    for t in adapter.timepoints:
        pick = np.isclose(times[rows], float(t))
        out[pick] = adapter.coords_by_t[float(t)][local[rows[pick]]]
    return out


def _str(value) -> str:
    return str(np.asarray(value).item())


@dataclass
class CloneFamily:
    """Units with one source time: per clone, its source rows and its descendant rows per target time."""
    source_time: float
    clones: list[int]
    sources: list[np.ndarray]              # indices into CloneSupervision.source_coords
    targets: list[dict[float, np.ndarray]]  # target time -> indices into CloneSupervision.target_coords


@dataclass
class CloneSupervision:
    path: str
    sha256: str
    source_coords: np.ndarray
    source_time: np.ndarray
    target_coords: np.ndarray
    families: dict[float, CloneFamily]
    counts: dict = field(default_factory=dict)
    archive: dict = field(default_factory=dict)


def _check_rows(split: np.ndarray, rows: np.ndarray, wanted: str, what: str) -> None:
    got = set(np.unique(split[rows]).tolist())
    if got - {wanted}:
        raise ValueError(f"{what}: rows outside the {wanted} split ({sorted(got)})")


def load_clone_supervision(path: str, adapter, source_times=(2.0,)) -> CloneSupervision:
    """Read the supervision npz, verify it against the adapter and build the training families."""
    import hashlib

    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    with np.load(path, allow_pickle=False) as npz:
        archive = {key: npz[key] for key in npz.files}
    if _str(archive["schema"]) != SCHEMA:
        raise ValueError(f"{path}: schema {_str(archive['schema'])!r} != {SCHEMA!r}")
    fingerprints = getattr(adapter, "input_fingerprints", {})
    for key in ("metadata", "representations"):
        if key not in fingerprints or fingerprints[key].sha256 != _str(archive[f"{key}_sha256"]):
            raise ValueError(f"{path}: {key} fingerprint differs from the adapter input")
    for key in ("metric_mean", "metric_std"):
        if not np.array_equal(np.asarray(getattr(adapter, key), dtype=np.float32).reshape(-1),
                              archive[key].astype(np.float32).reshape(-1)):
            raise ValueError(f"{path}: {key} differs from the adapter statistics")
    split = adapter.meta["split"].astype(str).to_numpy()
    times = adapter.meta["time"].astype(float).to_numpy()
    held_out = set(archive["test_clones"].tolist()) | set(archive["val_clones"].tolist())
    train_clones = set(archive["train_clones"].tolist())
    if train_clones & held_out:
        raise ValueError(f"{path}: training clones overlap the validation or test clones")
    # Clone identifiers are GEO clone-matrix columns throughout.
    src_rows, src_clone = archive["train_source_rows"], archive["train_source_clone"]
    tgt_rows, tgt_clone = archive["train_target_rows"], archive["train_target_clone"]
    _check_rows(split, src_rows, "train", "training sources")
    _check_rows(split, tgt_rows, "train", "training descendants")
    used = set(src_clone.tolist()) | set(tgt_clone.tolist())
    if not used <= train_clones or used & held_out:
        raise ValueError(f"{path}: a training unit belongs to a clone outside the training clones")
    clone_of = archive["clone_of_rows"]
    if len(clone_of) != len(split) or not (np.array_equal(clone_of[src_rows], src_clone)
                                           and np.array_equal(clone_of[tgt_rows], tgt_clone)):
        raise ValueError(f"{path}: unit clone labels differ from the clone of their rows")
    val_clones = set(archive["val_clones"].tolist())
    if not set(clone_of[archive["val_source_rows"]].tolist()) <= val_clones:
        raise ValueError(f"{path}: a validation source lies outside the validation clones")
    if set(clone_of[archive["val_atlas_rows"]].tolist()) & held_out:
        raise ValueError(f"{path}: the validation atlas holds cells of held-out clones")
    source_coords = gather_coordinates(adapter, src_rows)
    target_coords = gather_coordinates(adapter, tgt_rows)
    src_time, tgt_time = times[src_rows], times[tgt_rows]
    families, counts = {}, {}
    for s in source_times:
        s = float(s)
        clones, sources, targets = [], [], []
        for c in np.unique(src_clone[np.isclose(src_time, s)]):
            own = np.where((src_clone == c) & np.isclose(src_time, s))[0]
            later = {}
            for t in sorted(set(tgt_time[tgt_clone == c].tolist())):
                if t > s:
                    later[float(t)] = np.where((tgt_clone == c) & np.isclose(tgt_time, t))[0]
            if later:
                clones.append(int(c))
                sources.append(own)
                targets.append(later)
        if not clones:
            raise ValueError(f"{path}: no training units with source time {s}")
        families[s] = CloneFamily(s, clones, sources, targets)
        counts[str(s)] = {"clones": len(clones), "sources": int(sum(len(v) for v in sources)),
                          "units": int(sum(len(v) for v in targets)),
                          "descendants": {str(t): int(sum(len(v.get(t, ())) for v in targets))
                                          for t in sorted({t for v in targets for t in v})}}
    return CloneSupervision(path=str(path), sha256=digest, source_coords=source_coords, source_time=src_time,
                            target_coords=target_coords, families=families, counts=counts, archive=archive)


# ------------------------------------------------------------------------------------------------------ sampler


class CloneBatchSampler:
    """Clone-uniform minibatches of supervision units for one family, padded to ``max_targets`` descendants."""

    def __init__(self, supervision: CloneSupervision, source_time: float, batch_size: int, max_targets: int,
                 device):
        if batch_size < 1 or max_targets < 1:
            raise ValueError("clone batch size and max descendants must be positive")
        self.family = supervision.families[float(source_time)]
        self.batch_size, self.max_targets = int(batch_size), int(max_targets)
        self.source_coords = torch.from_numpy(supervision.source_coords).to(device)
        self.target_coords = torch.from_numpy(supervision.target_coords).to(device)
        self.device = device

    def sample(self, rng: np.random.Generator):
        family, m = self.family, self.max_targets
        src = np.empty(self.batch_size, dtype=np.int64)
        delta = np.empty(self.batch_size, dtype=np.float32)
        tgt = np.zeros((self.batch_size, m), dtype=np.int64)
        mask = np.zeros((self.batch_size, m), dtype=bool)
        for b, position in enumerate(rng.integers(len(family.clones), size=self.batch_size)):
            options = sorted(family.targets[position])
            t = options[int(rng.integers(len(options)))]
            src[b] = family.sources[position][int(rng.integers(len(family.sources[position])))]
            pool = family.targets[position][t]
            if len(pool) > m:
                pool = rng.choice(pool, size=m, replace=False)
            tgt[b, :len(pool)] = pool
            mask[b, :len(pool)] = True
            delta[b] = t - family.source_time
        as_tensor = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        return (self.source_coords[as_tensor(src)], as_tensor(delta), self.target_coords[as_tensor(tgt)],
                as_tensor(mask))


def clone_supervision_loss(model, samplers, rng, cfg, coordinate_std, torch_seed, devices):
    """Mean energy score over one minibatch per family; the model noise comes from a forked, reseeded RNG."""
    k = int(cfg.get("clone_samples", cfg["K"]))
    values, info = [], {}
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(torch_seed))
        for name, sampler in samplers:
            source, delta, targets, mask = sampler.sample(rng)
            eps = torch.randn(source.shape[0], k, source.shape[1], device=source.device, dtype=source.dtype)
            samples = model(source, delta.to(source.dtype), eps)
            score = clone_energy_score(samples, targets, mask, coordinate_std)
            values.append(score)
            info[f"clone_es_{name}"] = float(score.mean().detach().item())
    loss = torch.cat(values).mean()
    info["clone_es"] = float(loss.detach().item())
    return loss.to(torch.float32), info


# --------------------------------------------------------------------------------------------------- validation


def smooth_counts(counts: np.ndarray, k: int, pseudo: float = 0.5) -> np.ndarray:
    return (counts + pseudo) / (k + pseudo * counts.shape[-1])


class CloneValidation:
    """Validation-clone log score and energy score (see the module docstring)."""

    def __init__(self, supervision: CloneSupervision, adapter, device, *, samples: int, seed: int,
                 threads: int = 4, batch: int = 512, source_chunk: int = 8):
        from sklearn.neighbors import KNeighborsClassifier

        a = supervision.archive
        split = adapter.meta["split"].astype(str).to_numpy()
        _check_rows(split, a["val_source_rows"], "val", "validation sources")
        _check_rows(split, a["val_atlas_rows"], "train", "validation atlas")
        self.k, self.seed, self.batch, self.device = int(samples), int(seed), int(batch), device
        self.source_chunk = int(source_chunk)
        self.mu = np.asarray(adapter.metric_mean, dtype=np.float32).reshape(1, -1)
        self.sd = np.asarray(adapter.metric_std, dtype=np.float32).reshape(1, -1)
        self.fine_names = [str(x) for x in a["celltypes"]]
        self.fine_to_coarse = a["fine_to_coarse"].astype(np.int64)
        self.n_classes = int(self.fine_to_coarse.max()) + 1
        atlas = gather_coordinates(adapter, a["val_atlas_rows"])
        self.classifier = KNeighborsClassifier(n_neighbors=int(a["classifier_neighbors"]), n_jobs=threads).fit(
            ((atlas - self.mu) / self.sd).astype(np.float32), a["val_atlas_names"].astype(str))
        self.index = {name: i for i, name in enumerate(self.fine_names)}
        self.source = torch.from_numpy(gather_coordinates(adapter, a["val_source_rows"])).to(device)
        self.source_clone = a["val_source_clone"].astype(np.int64)
        self.target_coords = gather_coordinates(adapter, a["val_target_rows"])
        self.target_clone = a["val_target_clone"].astype(np.int64)
        self.target_time = adapter.meta["time"].astype(float).to_numpy()[a["val_target_rows"]]
        self.source_time = float(np.unique(adapter.meta["time"].astype(float).to_numpy()[a["val_source_rows"]]).item())
        self.std = torch.from_numpy(self.sd.reshape(-1).astype(np.float64)).to(device)
        self.endpoints = [float(t) for t in a["val_endpoints"]]
        self.eval_clones = {t: a[f"val_eval_clones_t{int(t)}"].astype(np.int64) for t in self.endpoints}
        self.q = {t: a[f"val_composition_t{int(t)}"].astype(np.float64) for t in self.endpoints}
        self.global_prior = {t: a[f"val_global_prior_t{int(t)}"].astype(np.float64) for t in self.endpoints}
        self.devices = [device.index or 0] if torch.device(device).type == "cuda" else []

    def predict(self, model, delta: float) -> torch.Tensor:
        """K samples per validation source (source-major rows) as the clone-fate export draws them:
        the seeding and 512-source batches of ``predict`` in experiments/forecasting/unified_evaluator.py, the model
        evaluated on chunks of ``source_chunk`` sources (ScaledNoiseGenerator with noise scale 1; memory only)."""
        from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator

        chunked = ScaledNoiseGenerator(model, 1.0, source_chunk=self.source_chunk)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed)
        out = []
        for i in range(0, self.source.shape[0], self.batch):
            zb = self.source[i:i + self.batch]
            d = torch.full((zb.shape[0],), float(delta), device=zb.device, dtype=zb.dtype)
            eps = torch.randn(zb.shape[0], self.k, zb.shape[1], device=zb.device, generator=generator)
            out.append(chunked(zb, d, eps).reshape(-1, zb.shape[1]))
        return torch.cat(out)

    def labels(self, raw: np.ndarray) -> np.ndarray:
        predicted = self.classifier.predict(((raw - self.mu) / self.sd).astype(np.float32))
        return np.array([self.index[name] for name in predicted], dtype=np.int64)

    def score_endpoint(self, preds: torch.Tensor, t: float) -> dict:
        n = self.source.shape[0]
        clones = self.eval_clones[t]
        keep = np.isin(self.source_clone, clones)
        position = {int(c): i for i, c in enumerate(clones)}
        clone_pos = np.array([position[int(c)] for c in self.source_clone[keep]], dtype=np.int64)
        raw = preds.detach().float().cpu().numpy().reshape(n, self.k, -1)[keep]
        coarse = self.fine_to_coarse[self.labels(raw.reshape(-1, raw.shape[-1]))].reshape(-1, self.k)
        counts = np.stack([(coarse == c).sum(1) for c in range(self.n_classes)], 1).astype(np.float64)
        q = self.q[t][clones]
        q = q / q.sum(1, keepdims=True)
        q_src = q[clone_pos]

        def clone_mean(values):
            return float((np.bincount(clone_pos, weights=values, minlength=len(clones))
                          / np.bincount(clone_pos, minlength=len(clones))).mean())
        log_score = clone_mean(-(q_src * np.log(smooth_counts(counts, self.k))).sum(1))
        prior = smooth_counts(self.k * self.global_prior[t][None, :], self.k)
        prior_score = clone_mean(-(q_src * np.log(prior)).sum(1))
        # Energy score of each kept source's samples against all its clone's descendants at t (all splits).
        es = []
        samples = preds.reshape(n, self.k, -1)[torch.from_numpy(np.where(keep)[0]).to(preds.device)]
        for row, c in enumerate(self.source_clone[keep]):
            y = self.target_coords[(self.target_clone == c) & np.isclose(self.target_time, t)]
            y = torch.from_numpy(y).to(preds.device)[None]
            es.append(clone_energy_score(samples[row:row + 1], y, torch.ones(y.shape[:2], dtype=torch.bool,
                                                                            device=preds.device), self.std))
        es = torch.cat(es).cpu().numpy()
        return {"logscore": log_score, "ig": prior_score - log_score, "es": clone_mean(es),
                "n_clones": int(len(clones)), "n_sources": int(keep.sum())}

    @torch.no_grad()
    def evaluate(self, model) -> dict:
        out = {}
        with torch.random.fork_rng(devices=self.devices):
            for t in self.endpoints:
                result = self.score_endpoint(self.predict(model, t - self.source_time), t)
                tag = f"t{int(t)}"
                for key in ("logscore", "ig", "es"):
                    out[f"val_clone_{key}_{tag}"] = result[key]
                out[f"val_clone_n_{tag}"] = [result["n_clones"], result["n_sources"]]
        return out
