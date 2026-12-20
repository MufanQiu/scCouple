"""Energy-based selection and pretraining switches: standardized energy selection, post-warmup selection
window, and the energy transport term in foundation pretraining.

All three are opt-in. Without the selection window every validation is eligible and the validation
events keep their default keys; the pretraining options are checked before any data is read.
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from cellworldmodel.foundation.dynamics_train import (
    FoundationDynamicsTrainer,
    FoundationDynamicsTrainOptions,
    latent_cache_train_statistics,
)
from cellworldmodel.foundation.latent_cache import LatentCacheDataset
from cellworldmodel.script.run_intermediate_eval import _build_validation_callback, selection_start_from_schedule
from cellworldmodel.tests.test_energy_transport import Adapter, Model, StandardizedAdapter, brute_energy, run
from cellworldmodel.training import benchmark_loop
from cellworldmodel.training.transition_sampler import TimepointTransitionSampler


def callback_for(adapter, metric, **overrides):
    sampler = TimepointTransitionSampler(adapter, split_seed=42)
    torch.manual_seed(0)
    model = Model()
    args = argparse.Namespace(seed=0, validation_source_subsample=8, validation_max_target=10, validation_max_preds=10,
                              validation_metric=metric, **overrides)
    return model, sampler, _build_validation_callback(model, adapter, sampler, torch.device("cpu"), dict(K=3, sinkhorn_eps=.1),
                                                      args)


def test_standardized_metric_is_the_standardized_energy_of_the_validation_clouds():
    adapter = StandardizedAdapter()
    model, sampler, callback = callback_for(adapter, "val_energy_standardized_mean")
    _, _, raw_callback = callback_for(adapter, "val_energy_mean")
    torch.manual_seed(7)
    info = callback(2)
    torch.manual_seed(7)
    same = raw_callback(2)
    assert info == same  # both metrics log the same keys and values; only the selected key differs
    from cellworldmodel.evaluation.prediction import predict_at_delta
    torch.manual_seed(7)
    std = torch.from_numpy(adapter.metric_std.astype(np.float64)).reshape(-1)
    expected = []
    for t in adapter.timepoints[1:]:
        preds = predict_at_delta(model, sampler.get_population(0., "val"), t, 3, 2, torch.device("cpu")).double()
        expected.append(brute_energy(preds / std, sampler.get_population(t, "val").double() / std, 3))
    assert info["val_energy_standardized_mean"] == pytest.approx(float(np.mean(expected)), rel=1e-12)


def test_standardized_metric_needs_metric_std():
    with pytest.raises(ValueError, match="metric_std"):
        callback_for(Adapter(), "val_energy_standardized_mean")


def scripted(values, start, metric="val_energy_standardized_mean", patience=5, epochs=None):
    snapshots, model_ref = {}, {}

    def callback(epoch):
        snapshots[epoch] = copy.deepcopy(model_ref["model"].state_dict())
        return {metric: values[epoch], "val_w2_mean": 1.0}

    original = benchmark_loop.train_method

    def train(*args, **kwargs):
        model_ref["model"] = args[2]
        kwargs["early_stopping_patience"] = patience
        if start:
            kwargs["selection_start_update"] = start
        return original(*args, **kwargs)

    model, history, _ = run(train, StandardizedAdapter(), "energy", validation_metric=metric, callback=callback,
                            epochs=epochs or len(values))
    return model, history, snapshots


def test_selection_window_ignores_validations_before_the_start():
    values = [0.01, 0.02, 0.5, 0.4, 0.45, 0.3, 0.35]
    model, history, snapshots = scripted(values, start=3)
    events = [h for h in history if h.get("event") == "validation"]
    assert [h["selection_eligible"] for h in events] == [False, False, True, True, True, True, True]
    assert [h["improved"] for h in events] == [False, False, True, True, False, True, False]
    best = history[-1]
    assert best["event"] == "best_validation" and best["epoch"] == 5 and best["best_validation_metric"] == 0.3
    assert all(torch.equal(v, snapshots[5][k]) for k, v in model.state_dict().items())
    # Without the window the lucky early validation wins, and the event keys are the default ones.
    _, plain, _ = scripted(values, start=0)
    assert plain[-1]["epoch"] == 0 and all("selection_eligible" not in h for h in plain)


def test_patience_counts_only_eligible_validations():
    # Ten ineligible validations would exhaust patience 2 if they counted.
    values = [0.5] * 10 + [0.4, 0.45, 0.46, 0.47]
    _, history, _ = scripted(values, start=11, patience=2)
    stops = [h for h in history if h.get("event") == "early_stopping"]
    assert len(stops) == 1 and stops[0]["epoch"] == 12 and stops[0]["best_epoch"] == 10


def test_selection_start_is_the_end_of_the_scheduler_warmup():
    cfg = {"lr_schedule": "warmup_cosine", "warmup_frac": 0.05}
    assert selection_start_from_schedule(cfg, 20000) == 1000
    assert selection_start_from_schedule(cfg, 2) == 1
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = benchmark_loop.build_scheduler(opt, cfg, 20000)
    factors = []
    for _ in range(1001):
        factors.append(opt.param_groups[0]["lr"])
        opt.step()
        scheduler.step()
    assert factors[999] == pytest.approx(1.0) and factors[998] < 1.0  # update 1000 runs at the full rate
    with pytest.raises(ValueError, match="warmup_cosine"):
        selection_start_from_schedule({"lr_schedule": None}, 20000)


def write_cache(root, blocks):
    """A minimal latent cache: one split per shard, as the writer lays it out."""
    rows, cell = [], 0
    for shard_id, (split, values) in enumerate(blocks):
        (root / split).mkdir(parents=True, exist_ok=True)
        path = f"{split}/shard_{shard_id:06d}.npy"
        np.save(root / path, values.astype(np.float32))
        for r in range(len(values)):
            rows.append({"global_cell_id": cell, "foundation_split": split, "leaf_dataset": "x", "top_dataset": "x",
                         "timepoint": 0.0, "cell_type": "x", "shard_id": shard_id, "shard_path": path, "row_in_shard": r})
            cell += 1
    pd.DataFrame(rows).to_parquet(root / "index.parquet", index=False)
    (root / "manifest.json").write_text(json.dumps({"latent_dim": blocks[0][1].shape[1]}))
    return LatentCacheDataset(root)


def test_corpus_training_statistics_match_numpy(tmp_path):
    rng = np.random.default_rng(0)
    train_a, train_b = rng.normal(1.0, 2.0, size=(50, 4)), rng.normal(-1.0, 0.5, size=(31, 4))
    held_out = rng.normal(10.0, 9.0, size=(40, 4))
    train_b[:, 3] = 7.0
    train_a[:, 3] = 7.0  # a constant dimension exercises the floor
    cache = write_cache(tmp_path, [("train", train_a), ("val", held_out), ("train", train_b)])
    stats = latent_cache_train_statistics(cache)
    both = np.concatenate([train_a, train_b]).astype(np.float32).astype(np.float64)
    assert stats["rows"] == 81 and stats["shards"] == ["train/shard_000000.npy", "train/shard_000002.npy"]
    np.testing.assert_allclose(stats["mean"], both.mean(axis=0), rtol=1e-6)
    np.testing.assert_allclose(stats["std"][:3], both.std(axis=0)[:3], rtol=1e-6)
    assert stats["std"][3] == pytest.approx(1e-6)


def test_pretraining_options_are_checked_before_any_data_is_read(tmp_path):
    base = dict(catalog_dir=tmp_path, output_dir=tmp_path / "out", max_steps=1, batch_size=2, seed=0)
    with pytest.raises(ValueError, match="standardized or raw"):
        FoundationDynamicsTrainer(None, FoundationDynamicsTrainOptions(
            objective="temporal_dynamics", transport_objective="energy", transport_energy_coordinates="pca", **base))
    with pytest.raises(ValueError, match="require temporal_dynamics"):
        FoundationDynamicsTrainer(None, FoundationDynamicsTrainOptions(
            objective="static_dit_reconstruction", transport_objective="energy", **base))
    with pytest.raises(ValueError, match="Unknown transport objective"):
        FoundationDynamicsTrainer(None, FoundationDynamicsTrainOptions(
            objective="temporal_dynamics", transport_objective="wasserstein", **base))
