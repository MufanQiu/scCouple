"""Write a study's split data in the PRESCIENT file format, the input of PRESCIENT and PI-SDE.

``export_one`` reads ``representations.npz`` and ``metadata.tsv`` of one study and writes, per split, the cells of
every snapshot (``train.pt``, a copy named ``fate_train.pt``, ``val.pt``, ``test.pt``: dicts with ``xp``, a list of
per-time arrays, and ``y``, the times), uniform growth weights (``uniform_weights.pt``), the train-split mean and
standard deviation (``metric_standardization.npz``) and ``manifest.json`` with the sha256 of every file. With
``reuse_export_statistics`` the study's own ``metric_standardization.npz`` is checked against the train rows and
copied byte for byte. ``experiments.baselines.snapshot_baselines_pipeline`` (stage ``split``) runs it.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from cellworldmodel.provenance.writer import (
    capture_exported_inputs,
    fingerprint_file,
    write_results,
)


def export_one(
    dataset: str,
    space: str,
    out_dir: Path,
    representation_root: Path,
    *,
    reuse_export_statistics: bool = False,
) -> dict:
    dataset_root = representation_root / dataset
    out_dir.mkdir(parents=True, exist_ok=False)
    statistics = dataset_root / "metric_standardization.npz"
    provenance = capture_exported_inputs(
        representations=dataset_root / "representations.npz", metadata=dataset_root / "metadata.tsv",
        operation="export", objective="partition fixed encoded rows by existing time/split with explicit uniform growth weights",
        resolved_config={"dataset": dataset, "space": space, "out_dir": str(out_dir),
                         "representation_root": str(representation_root), "reuse_export_statistics": reuse_export_statistics},
        extra_inputs={"metric_standardization": statistics} if reuse_export_statistics else None,
        source_file=__file__)
    rep = np.load(dataset_root / "representations.npz")
    meta = pd.read_csv(dataset_root / "metadata.tsv", sep="\t")
    z = rep[space].astype(np.float32)
    times = sorted(float(t) for t in meta["time"].astype(float).unique())
    train_xp = []
    test_xp = []
    val_xp = []
    counts = {}
    split_arr = meta["split"].astype(str).to_numpy()
    time_arr = meta["time"].astype(float).to_numpy()
    for t in times:
        train = np.isclose(time_arr, t) & (split_arr == "train")
        val = np.isclose(time_arr, t) & (split_arr == "val")
        test = np.isclose(time_arr, t) & (split_arr == "test")
        train_xp.append(torch.from_numpy(z[train].copy()))
        val_xp.append(torch.from_numpy(z[val].copy()))
        test_xp.append(torch.from_numpy(z[test].copy()))
        counts[str(t)] = {"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())}

    torch.save({"xp": train_xp, "y": times}, out_dir / "train.pt")
    # PRESCIENT Veres entry points hard-code the training file name.
    torch.save({"xp": train_xp, "y": times}, out_dir / "fate_train.pt")
    torch.save({"xp": test_xp, "y": times}, out_dir / "test.pt")
    torch.save({"xp": val_xp, "y": times}, out_dir / "val.pt")
    train_ids = np.where(split_arr == "train")[0]
    metric_mean = z[train_ids].mean(axis=0, keepdims=True).astype(np.float32)
    metric_std = np.maximum(
        z[train_ids].std(axis=0, keepdims=True),
        1e-6,
    ).astype(np.float32)
    if reuse_export_statistics:
        with np.load(statistics) as recorded:
            if (not np.array_equal(recorded["mean"].reshape(1, -1), metric_mean)
                    or not np.array_equal(recorded["std"].reshape(1, -1), metric_std)):
                raise ValueError("Fixed export statistics differ from the original train rows")
        shutil.copyfile(statistics, out_dir / "metric_standardization.npz")
    else:
        np.savez_compressed(out_dir / "metric_standardization.npz", mean=metric_mean, std=metric_std)

    # Uniform growth weights for PRESCIENT. Shapes match the split-aware train data.
    weight = {
        "m": [torch.ones(x.shape[0], dtype=torch.bool) for x in train_xp],
        "w": [np.zeros(x.shape[0], dtype=np.float32) for x in train_xp],
    }
    torch.save(weight, out_dir / "uniform_weights.pt")
    manifest = {
        "dataset": dataset,
        "space": space,
        "times": times,
        "counts": counts,
        "outputs": {
            "train": str(out_dir / "train.pt"),
            "fate_train": str(out_dir / "fate_train.pt"),
            "test": str(out_dir / "test.pt"),
            "val": str(out_dir / "val.pt"),
            "uniform_weights": str(out_dir / "uniform_weights.pt"),
            "metric_standardization": str(out_dir / "metric_standardization.npz"),
        },
        "representation_root": str(representation_root),
        "representation_array_key": space,
        "uniform_growth": {"mask": "all original train rows", "log_growth": 0.0,
                           "effective_growth": "exp(delta * 0) = 1"},
        "statistics_reused_byte_for_byte": reuse_export_statistics,
    }
    manifest["produced_files"] = {name: fingerprint_file(out_dir / name).model_dump(mode="json")
        for name in ("train.pt", "fate_train.pt", "test.pt", "val.pt", "uniform_weights.pt", "metric_standardization.npz")}
    write_results(out_dir / "manifest.json", manifest, provenance)
    return manifest
