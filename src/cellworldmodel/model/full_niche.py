"""Full adaptation with the existing source-only niche potential correction."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from cellworldmodel.data.niche_context import (
    neighborhood_composition, permute_source_context, shared_composition,
)
from cellworldmodel.model.niche_conditioning import NichePotentialCorrection


class FullNicheTransition(nn.Module):
    def __init__(self, base, adapter, mode, *, neighbors=16, delta_scale=1.95,
                 context_permutation_seed=None):
        super().__init__()
        if mode not in ("shared", "neighborhood", "zero"):
            raise ValueError(f"unknown context mode: {mode}")
        if context_permutation_seed is not None and mode != "neighborhood":
            raise ValueError("context permutation requires neighborhood mode")
        self.base = base
        self.mode = mode
        self.dim = base.dim
        meta = adapter.meta
        times = meta.time.to_numpy(float)
        splits = meta.split.to_numpy(str)
        labels = meta.cell_type.to_numpy(str)
        source_times = adapter.timepoints[:-1]
        categories = sorted(set(labels[(splits == "train") & np.isin(times, source_times)]))
        self.correction = NichePotentialCorrection(self.dim, len(categories) + 1,
                                                   delta_scale=delta_scale).to(next(base.parameters()).device)
        self.context_manifest = {"mode": mode, "categories": categories, "neighbors": neighbors,
                                 "composition": "source condition held fixed through both hops",
                                 "source_groups": []}
        self._lookup = {}
        for time in source_times:
            ids = np.flatnonzero(times == time)
            local_meta = meta.iloc[ids]
            states = adapter.coords_by_t[float(time)]
            shared = shared_composition(labels[ids][splits[ids] == "train"], categories)
            for split in ("train", "val", "test"):
                local = np.flatnonzero(splits[ids] == split)
                if mode == "shared":
                    contexts = np.broadcast_to(shared, (len(local), len(shared))).copy()
                elif mode == "zero":
                    contexts = np.zeros((len(local), len(categories) + 1), np.float32)
                else:
                    contexts = np.zeros((len(local), len(categories) + 1), np.float32)
                    # A separate physical coordinate frame must never become a neighbor.
                    slices = local_meta.iloc[local].slice.to_numpy()
                    for frame in np.unique(slices):
                        frame_rows = np.flatnonzero(slices == frame)
                        group = local[frame_rows]
                        if len(group) < 2:
                            raise ValueError("source frame has fewer than two cells")
                        contexts[frame_rows] = neighborhood_composition(
                            local_meta.iloc[group][["spatial_x", "spatial_y"]].to_numpy(),
                            labels[ids[group]], categories, neighbors=neighbors)
                if context_permutation_seed is not None:
                    contexts, permutation = permute_source_context(
                        contexts, ids[local], seed=context_permutation_seed,
                        source_time=time, split=split)
                    self.context_manifest.setdefault("context_permutation", []).append(permutation)
                for row, context in zip(local, contexts):
                    key = states[row].tobytes()
                    if key in self._lookup and not np.array_equal(self._lookup[key], context):
                        raise ValueError("ambiguous source state identity has different niche contexts")
                    self._lookup[key] = context
                self.context_manifest["source_groups"].append(
                    {"time": float(time), "split": split, "row_ids": ids[local].tolist()})

    def context_for(self, source):
        # Exact byte lookup preserves the sampler's row identity without nearest-state inference.
        rows = source.detach().cpu().contiguous().numpy()
        try:
            contexts = np.stack([self._lookup[row.tobytes()] for row in rows])
        except KeyError as exc:
            raise ValueError("unobserved state requires explicit inherited source context") from exc
        return torch.as_tensor(contexts, device=source.device, dtype=source.dtype)

    def forward(self, z, delta, epsilon, *, context=None, preserve_source_grad=False):
        if context is None:
            context = self.context_for(z)
        output = self.base(z, delta, epsilon, preserve_source_grad=preserve_source_grad)
        correction = self.correction(z, delta, context)
        return output + self.base.alpha_gate(delta)[:, None, None] * correction[:, None, :]

    def predict_mean(self, z, delta, **kwargs):
        return (self.base.predict_mean(z, delta, **kwargs)
                + self.base.alpha_gate(delta)[:, None] * self.correction(z, delta, self.context_for(z)))

    def compute_potential(self, z, delta, action=None, *, context=None):
        if context is None:
            context = self.context_for(z)
        inputs = torch.cat((context, delta[:, None] / self.correction.delta_scale), dim=-1)
        coefficients = self.correction.coefficients(inputs)
        fields = torch.cat([basis(z) for basis in self.correction.basis], dim=-1)
        return self.base.compute_potential(z, delta, action) + (coefficients * fields).sum(-1)

    def waddington_regularization(self, *args, **kwargs):
        return self.base.waddington_regularization(*args, **kwargs)
