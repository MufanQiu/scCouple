"""Opt-in per-source term with precomputed corpus targets in pretraining.

Tables (schema psrc-corpus-v1) hold per dataset the N2N coordinates of every training cell, anchors per time, the
first-step target log scalings and the row-normalized anchor couplings; the soft destination of a source over a
later time's anchors is the first-step coupling followed by the chain of anchor couplings.  Checks: the chain equals an
explicit float64 computation, the loader refuses tables that do not match the pretraining inputs, the term is the
minibatch per-source energy score (training/source_ot.py) on the looked-up rows, it consumes no RNG of the trainer
(batches, noise and the population terms equal the run without it), a dataset without a table gets no term, the
permutation control reassigns whole rows, and the CLI passes the options.
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cellworldmodel.foundation import dynamics_train
from cellworldmodel.foundation.corpus_targets import SCHEMA, CorpusTargets, chain_conditional, corpus_targets_loss
from cellworldmodel.foundation.latent_cache import LatentCacheDataset
from cellworldmodel.tests.test_pretrain_memory_option import CFG, STOCHLAND, STRUCTURED, fit, make_corpus
from cellworldmodel.training.source_ot import file_sha256, source_energy_score


def write_table(root: Path, leaf: str, corpus: dict, seed: int = 0, n_anchor: int = 4, d: int = 3, **overrides):
    """A consistent random psrc-corpus-v1 table of one leaf of make_corpus (training cells only)."""
    rng = np.random.default_rng(seed)
    cells = pd.read_parquet(corpus["catalog_dir"] / "cell_index.parquet")
    cells = cells[(cells["leaf_dataset"] == leaf) & (cells["foundation_split"] == "train")].sort_values("global_cell_id")
    ids = cells["global_cell_id"].to_numpy(dtype=np.int64)
    times = np.sort(cells["timepoint"].unique()).astype(np.float64)
    arrays = {"schema": np.asarray(SCHEMA), "leaf": np.asarray(leaf), "times": times, "cell_ids": ids,
              "coords": rng.normal(size=(len(ids), d)).astype(np.float32), "epsilon": np.asarray(0.05),
              "reg_m": np.asarray([1.0, 50.0])}
    sizes = []
    for i, t in enumerate(times):
        pos = np.flatnonzero(np.isclose(cells["timepoint"].to_numpy(), t))
        pick = np.sort(rng.choice(pos, size=min(n_anchor, len(pos)), replace=False))
        arrays[f"anchors_{i}"] = pick
        sizes.append(len(pick))
    for i in range(len(times) - 1):
        T = rng.random((sizes[i], sizes[i + 1]))
        arrays[f"T_{i}"] = (T / T.sum(1, keepdims=True)).astype(np.float32)
        arrays[f"r_{i}"] = rng.uniform(0.2, 1.0, sizes[i]).astype(np.float32)
        arrays[f"logv_{i}"] = rng.normal(size=sizes[i + 1])
        arrays[f"scale_{i}"] = np.asarray(rng.uniform(1.0, 3.0))
    arrays.update(overrides)
    path = root / leaf / "table.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path, arrays


def write_manifest(root: Path, paths: dict) -> Path:
    manifest = {"schema": SCHEMA, "leaves": {leaf: {"path": str(p.relative_to(root)), "sha256": file_sha256(str(p))}
                                             for leaf, p in paths.items()}}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def inputs(corpus):
    cells = pd.read_parquet(corpus["catalog_dir"] / "cell_index.parquet")
    index = pd.read_parquet(corpus["transition_index_dir"] / "transition_index.parquet")
    return cells[cells["foundation_split"] == "train"], LatentCacheDataset(corpus["latent_cache_dir"]), index


def explicit(arrays, ids, s, t):
    """The chain in float64 numpy: rownorm(P1 diag(r) T ... ), P1 = softmax(logv - |x - y|^2 / (scale eps))."""
    pos = np.searchsorted(arrays["cell_ids"], ids)
    x = arrays["coords"][pos].astype(np.float64)
    y = arrays["coords"][arrays[f"anchors_{s + 1}"]].astype(np.float64)
    logits = arrays[f"logv_{s}"][None] - ((x[:, None] - y[None]) ** 2).sum(-1) / (float(arrays[f"scale_{s}"]) * 0.05)
    D = np.exp(logits - logits.max(1, keepdims=True))
    D /= D.sum(1, keepdims=True)
    for k in range(s + 1, t):
        D = (D * arrays[f"r_{k}"].astype(np.float64)[None]) @ arrays[f"T_{k}"].astype(np.float64)
        D /= D.sum(1, keepdims=True)
    return D


def test_chain_equals_the_explicit_computation(tmp_path):
    corpus = make_corpus(tmp_path)
    path, arrays = write_table(tmp_path / "targets", "A", corpus)
    cells, cache, index = inputs(corpus)
    targets = CorpusTargets(write_manifest(tmp_path / "targets", {"A": path}), cells, cache, index, "cpu")
    table = targets.tables["A"]
    for s, t in ((0, 1), (0, 2), (1, 2)):
        ids = arrays["cell_ids"][np.isclose(cells.set_index("global_cell_id").loc[arrays["cell_ids"], "timepoint"].to_numpy(),
                                            arrays["times"][s])][:5]
        D = chain_conditional(table, ids, arrays["times"][s], arrays["times"][t]).numpy()
        np.testing.assert_allclose(D, explicit(arrays, ids, s, t), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(D.sum(1), 1.0, atol=1e-6)
    # the anchors' targets are their latent-cache coordinates
    np.testing.assert_array_equal(table.targets[2].numpy(), cache.load_ids(arrays["cell_ids"][arrays["anchors_2"]]))


@pytest.mark.parametrize("case", ["cells", "times", "anchor_time", "rows", "sha"])
def test_loader_refuses_tables_that_do_not_match(tmp_path, case):
    corpus = make_corpus(tmp_path)
    cells, cache, index = inputs(corpus)
    root = tmp_path / "targets"
    _, good = write_table(root, "A", corpus)
    bad = {"cells": {"cell_ids": good["cell_ids"][:-1], "coords": good["coords"][:-1]},
           "times": {"times": good["times"] + 0.5},
           "anchor_time": {"anchors_0": good["anchors_1"]},
           "rows": {"T_0": good["T_0"] * 2}, "sha": {}}[case]
    path, _ = write_table(root, "A", corpus, **bad)
    manifest = write_manifest(root, {"A": path})
    if case == "sha":
        np.savez(path, **{**good, "epsilon": np.asarray(0.1)})
    with pytest.raises(ValueError):
        CorpusTargets(manifest, cells, cache, index, "cpu")


def test_loss_is_the_per_source_energy_score_on_the_chain_and_the_permutation_moves_rows(tmp_path):
    corpus = make_corpus(tmp_path)
    path, arrays = write_table(tmp_path / "targets", "A", corpus)
    cells, cache, index = inputs(corpus)
    targets = CorpusTargets(write_manifest(tmp_path / "targets", {"A": path}), cells, cache, index, "cpu")
    t0, t2 = arrays["times"][0], arrays["times"][2]
    ids = cells[(cells["leaf_dataset"] == "A") & np.isclose(cells["timepoint"], t0)]["global_cell_id"].to_numpy()[:6]
    samples = torch.randn(6, 3, 6, dtype=torch.float32, requires_grad=True)
    std = torch.full((6,), 1.5)
    loss, info = corpus_targets_loss(samples, ids, "A", t0, t2, targets, std)
    D = chain_conditional(targets.tables["A"], ids, t0, t2)
    expected = source_energy_score(samples, targets.tables["A"].targets[2], D, std).mean()
    assert torch.allclose(loss.double(), expected) and info["psrc_applied"] == 1.0 and info["psrc_hops"] == 2.0
    loss.backward()
    assert samples.grad is not None and torch.isfinite(samples.grad).all()
    perm_rng, ref_rng = np.random.default_rng(7), np.random.default_rng(7)
    lp, _ = corpus_targets_loss(samples.detach(), ids, "A", t0, t2, targets, std, True, perm_rng)
    order = torch.from_numpy(ref_rng.permutation(6))
    assert torch.allclose(lp.double(), source_energy_score(samples.detach(), targets.tables["A"].targets[2], D[order], std).mean())
    none, info = corpus_targets_loss(samples, ids, "B", t0, t2, targets, std)
    assert none is None and info == {"psrc_applied": 0.0}


def test_trainer_term_consumes_no_rng_and_leaves_population_terms_unchanged(tmp_path):
    corpus = make_corpus(tmp_path)
    path, _ = write_table(tmp_path / "targets", "A", corpus)
    manifest = write_manifest(tmp_path / "targets", {"A": path})
    base = fit(dynamics_train, tmp_path, corpus, "base", experiment=STOCHLAND, max_steps=4)
    on = fit(dynamics_train, tmp_path, corpus, "on", experiment=STOCHLAND, max_steps=4, lambda_psrc=1.0,
             psrc_corpus_targets=manifest)
    perm = fit(dynamics_train, tmp_path, corpus, "perm", experiment=STOCHLAND, max_steps=4, lambda_psrc=1.0,
               psrc_corpus_targets=manifest, psrc_permute=True)
    h0, h1, h2 = (pd.read_csv(tmp_path / n / "history.tsv", sep="\t") for n in ("base", "on", "perm"))
    for col in ("source_t", "target_t", "transition_id", "delta"):
        assert h0[col].tolist() == h1[col].tolist() == h2[col].tolist()
    first = h0.iloc[0]
    for col in ("mmd2", "w2_approx", "drift_loss", "down_loss"):         # update 1 sees the same weights and noise
        assert first[col] == h1.iloc[0][col] == h2.iloc[0][col]
    applied = h1["psrc_applied"].to_numpy() == 1.0
    leaf_a = h1["transition_id"].to_numpy() < 3                       # make_corpus: leaf A has transitions 0-2
    assert (applied == leaf_a).all()
    if applied[0]:
        assert h1.iloc[0]["loss"] != first["loss"]
    else:
        assert h1.iloc[0]["loss"] == first["loss"]
    cfg = on["config"]["train_cfg"]
    assert cfg["lambda_psrc"] == 1.0 and cfg["psrc_corpus_targets"]["sha256"] == file_sha256(str(manifest))
    assert cfg["psrc_permute"] is False and perm["config"]["train_cfg"]["psrc_permute"] is True
    assert "lambda_psrc" not in base["config"]["train_cfg"] and "psrc_applied" not in h0.columns
    assert on["summary"]["psrc_corpus_targets"]["summary"]["leaves"] == ["A"]


def test_options_are_checked_before_any_data(tmp_path):
    base = dict(catalog_dir=tmp_path / "missing", output_dir=tmp_path / "out", objective="temporal_dynamics",
                max_steps=1, batch_size=2, seed=0)
    for bad in ({"lambda_psrc": 1.0}, {"psrc_corpus_targets": "x"}, {"psrc_permute": True}, {"lambda_psrc": -1.0},
                {"lambda_psrc": 1.0, "psrc_corpus_targets": "x", "objective": "static_dit_reconstruction"}):
        with pytest.raises(ValueError):
            dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(**{**base, **bad}))


def test_cli_passes_the_corpus_options(monkeypatch, tmp_path):
    from cellworldmodel.script import run_foundation
    seen = []
    cli_cfg = types.SimpleNamespace(**vars(CFG), wandb=types.SimpleNamespace(group=None), output_path=tmp_path)
    monkeypatch.setattr(run_foundation, "load_foundation_config", lambda path: cli_cfg)
    monkeypatch.setattr(run_foundation, "maybe_init_wandb", lambda *a, **k: None)
    monkeypatch.setattr(dynamics_train, "train_foundation_dynamics", lambda cfg, options, wandb_run=None: seen.append(options) or {})
    base = ["train-foundation-dynamics", "--config", "c.yaml", "--catalog-dir", str(tmp_path), "--output-dir",
            str(tmp_path / "o"), "--name", "n", "--objective", "temporal_dynamics", "--max-steps", "1"]
    for extra in ([], ["--lambda-psrc", "3", "--psrc-corpus-targets", "m.json", "--psrc-permute"]):
        args = run_foundation.build_parser().parse_args(base + extra)
        args.func(args)
    assert (seen[0].lambda_psrc, seen[0].psrc_corpus_targets, seen[0].psrc_permute) == (0.0, None, False)
    assert (seen[1].lambda_psrc, seen[1].psrc_corpus_targets, seen[1].psrc_permute) == (3.0, "m.json", True)
