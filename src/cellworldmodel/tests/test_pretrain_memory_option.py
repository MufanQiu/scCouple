"""Opt-in activation checkpointing for corpus pretraining.

`train-foundation-dynamics --wdit-activation-checkpointing` recomputes the Waddington-DiT blocks in backward.  It is a
memory/time option: the trained function and every saved train_cfg must stay the same; other backbones refuse it
before any data is read, and the command line passes it only when given.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cellworldmodel.foundation import dynamics_train
from cellworldmodel.foundation.transition_index import build_transition_index, write_transition_index

STRUCTURED = "g2a_m10_wdit_time2vecu_lowfreqcurl_uncertainty_adamw"
STOCHLAND = "g2a_m10_wdit_stochland_time2vecu_lowfreqcurl_uncertainty_adamw"
UNCONSTRAINED = "g2a_m10_unconstrained_dit_time2vec_zeronoise_uncertainty_adamw"
CFG = types.SimpleNamespace(vae=types.SimpleNamespace(leaf_sampling_alpha=0.5),
                            dynamics=types.SimpleNamespace(transition_pairs="all_ordered"))


def make_corpus(root: Path, dim: int = 6, per_time: int = 24, seed: int = 0) -> dict:
    """Two leaves x three times, train and val cells, a latent cache in shards and the training transition index."""
    rng = np.random.default_rng(seed)
    rows, z = [], []
    for leaf_i, leaf in enumerate(["A", "B"]):
        for t in (1.0, 2.0, 4.0):
            for k in range(per_time):
                rows.append({"global_cell_id": len(rows), "foundation_split": "val" if k % 4 == 0 else "train",
                             "leaf_dataset": leaf, "timepoint": t})
                z.append(rng.normal(t + leaf_i, 1.0, dim))
    catalog = root / "catalog"
    catalog.mkdir(parents=True)
    cells = pd.DataFrame(rows)
    cells.to_parquet(catalog / "cell_index.parquet", index=False)
    cache = root / "latents"
    index = []
    for split in ("train", "val"):
        ids = cells.loc[cells["foundation_split"] == split, "global_cell_id"].to_numpy()
        (cache / split).mkdir(parents=True)
        np.save(cache / split / "shard_000000.npy", np.asarray(z, dtype=np.float32)[ids])
        index += [{"global_cell_id": int(g), "foundation_split": split, "shard_path": f"{split}/shard_000000.npy",
                   "row_in_shard": r} for r, g in enumerate(ids)]
    pd.DataFrame(index).to_parquet(cache / "index.parquet", index=False)
    (cache / "manifest.json").write_text(json.dumps({"latent_dim": dim}), encoding="utf-8")
    transitions = root / "transitions"
    write_transition_index(build_transition_index(catalog), transitions)
    return {"catalog_dir": catalog, "latent_cache_dir": cache, "transition_index_dir": transitions}


def fit(module, root: Path, corpus: dict, name: str, **options) -> dict:
    opts = dict(objective="temporal_dynamics", max_steps=2, batch_size=8, seed=0, k_samples=2, dit_size="tiny",
                checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy", **corpus)
    opts.update(options)
    out = root / name
    trainer = module.FoundationDynamicsTrainer(CFG, module.FoundationDynamicsTrainOptions(output_dir=out, **opts))
    summary = trainer.fit()
    ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    return {"state": ckpt["model_state_dict"], "config": ckpt["config"], "summary": summary,
            "history": (out / "history.tsv").read_text(), "model": trainer.model}


def same_state(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def untimed(summary: dict) -> dict:
    """The summary without timing and without the output-directory path of the statistics file (sha256 kept)."""
    out = {k: v for k, v in summary.items() if k not in {"elapsed_s", "steps_per_s"}}
    if "energy_coordinate_statistics" in out:
        out["energy_coordinate_statistics"] = {k: v for k, v in out["energy_coordinate_statistics"].items()
                                               if k != "path"}
    return out


def test_checkpointing_trains_the_same_function_and_keeps_train_cfg(tmp_path):
    corpus = make_corpus(tmp_path)
    plain = fit(dynamics_train, tmp_path, corpus, "plain", experiment=STOCHLAND)
    ckpt = fit(dynamics_train, tmp_path, corpus, "ckpt", experiment=STOCHLAND, activation_checkpointing=True)
    assert ckpt["model"].activation_checkpointing is True and plain["model"].activation_checkpointing is False
    assert same_state(ckpt["state"], plain["state"])
    assert ckpt["history"] == plain["history"]
    assert ckpt["config"]["train_cfg"] == plain["config"]["train_cfg"]
    assert "wdit_activation_checkpointing" not in ckpt["config"]["train_cfg"]
    assert ckpt["config"]["memory_options"] == {"activation_checkpointing": True}
    assert ckpt["summary"]["memory_options"] == {"activation_checkpointing": True}
    assert {k: v for k, v in ckpt["config"].items() if k != "memory_options"} == plain["config"]


def test_option_is_refused_before_any_data_for_other_backbones(tmp_path):
    options = dict(catalog_dir=tmp_path / "missing", output_dir=tmp_path / "out", objective="temporal_dynamics",
                   max_steps=1, batch_size=2, seed=0, activation_checkpointing=True)
    with pytest.raises(ValueError, match="Waddington-DiT"):
        dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
            experiment=UNCONSTRAINED, **options))
    with pytest.raises(ValueError, match="Unknown dynamics experiment"):
        dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
            experiment="no-such-experiment", **options))


def test_cli_passes_the_option_only_when_given(monkeypatch, tmp_path):
    from cellworldmodel.script import run_foundation
    seen = []
    cli_cfg = types.SimpleNamespace(**vars(CFG), wandb=types.SimpleNamespace(group=None), output_path=tmp_path)
    monkeypatch.setattr(run_foundation, "load_foundation_config", lambda path: cli_cfg)
    monkeypatch.setattr(dynamics_train, "train_foundation_dynamics", lambda cfg, options, wandb_run=None: seen.append(options) or {})
    base = ["train-foundation-dynamics", "--config", "c.yaml", "--catalog-dir", str(tmp_path), "--output-dir",
            str(tmp_path / "o"), "--name", "n", "--objective", "temporal_dynamics", "--max-steps", "1"]
    for extra in ([], ["--wdit-activation-checkpointing"]):
        args = run_foundation.build_parser().parse_args(base + extra)
        monkeypatch.setattr(run_foundation, "maybe_init_wandb", lambda *a, **k: None)
        args.func(args)
    assert seen[0].activation_checkpointing is False and seen[1].activation_checkpointing is True
