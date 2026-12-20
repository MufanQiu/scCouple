"""Opt-in self-coupling over the pretraining corpus (table schema psrc-corpus-selfc-v1).

Checks: the first step from a source model's samples equals an explicit float64 computation (logsumexp over the samples
inside the softmax over anchors) followed by the anchor chain; with samples equal to the source the first step is WOT's
form on the model-space coordinates; the loader refuses a self-coupling manifest without its source model, with another
source model, and a WOT manifest given a source model; the trainer's term consumes no trainer RNG (batches, noise and the
population terms of update 1 equal the run without it), applies exactly within the hop cap on the dataset with a table,
leaves the frozen source model unchanged, records its options, draws the source model's samples in chunks before the
training forward of each update, warm-starts a continuation (whose model may be the next round's source model), runs
data parallel (two gloo ranks in sync, one source-model noise stream per rank), and a stopped and resumed run equals
the uninterrupted one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from cellworldmodel.foundation import dynamics_train
from cellworldmodel.foundation.corpus_targets import (SCHEMA_SELFC, CorpusTargets, chain_conditional_from_samples,
                                                      corpus_targets_loss, first_step_delta)
from cellworldmodel.tests.test_corpus_targets import inputs, write_manifest, write_table
from cellworldmodel.tests.test_pretrain_memory_option import CFG, STOCHLAND, fit, make_corpus, same_state
from cellworldmodel.training.source_ot import file_sha256


def source_model(tmp_path, corpus):
    fit(dynamics_train, tmp_path, corpus, "source", experiment=STOCHLAND, max_steps=1)
    return tmp_path / "source" / "model.pt"


def write_selfc_table(root: Path, leaf: str, corpus: dict, model_sha: str, seed: int = 0, n_anchor: int = 4, **overrides):
    rng = np.random.default_rng(seed)
    cells = pd.read_parquet(corpus["catalog_dir"] / "cell_index.parquet")
    cells = cells[(cells["leaf_dataset"] == leaf) & (cells["foundation_split"] == "train")].sort_values("global_cell_id")
    ids = cells["global_cell_id"].to_numpy(dtype=np.int64)
    times = np.sort(cells["timepoint"].unique()).astype(np.float64)
    arrays = {"schema": np.asarray(SCHEMA_SELFC), "leaf": np.asarray(leaf), "times": times, "cell_ids": ids,
              "epsilon": np.asarray(0.05), "reg_m": np.asarray([1.0, 50.0]), "source_model_sha256": np.asarray(model_sha)}
    sizes = []
    for i, t in enumerate(times):
        pos = np.flatnonzero(np.isclose(cells["timepoint"].to_numpy(), t))
        arrays[f"anchors_{i}"] = np.sort(rng.choice(pos, size=min(n_anchor, len(pos)), replace=False))
        sizes.append(len(arrays[f"anchors_{i}"]))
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


def write_selfc_manifest(root: Path, paths: dict, model_sha: str) -> Path:
    manifest = {"schema": SCHEMA_SELFC, "source_model": {"sha256": model_sha},
                "leaves": {leaf: {"path": str(p.relative_to(root)), "sha256": file_sha256(str(p))} for leaf, p in paths.items()}}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def explicit(arrays, cache, samples, s, t):
    y = cache.load_ids(arrays["cell_ids"][arrays[f"anchors_{s + 1}"]]).astype(np.float64)
    x = samples.astype(np.float64)
    logits = arrays[f"logv_{s}"][None, None] - ((x[:, :, None] - y[None, None]) ** 2).sum(-1) / (
        float(arrays[f"scale_{s}"]) * 0.05)
    m = logits.max(axis=(1, 2), keepdims=True)
    D = np.exp(logits - m).sum(1)
    D /= D.sum(1, keepdims=True)
    for k in range(s + 1, t):
        D = (D * arrays[f"r_{k}"].astype(np.float64)[None]) @ arrays[f"T_{k}"].astype(np.float64)
        D /= D.sum(1, keepdims=True)
    return D


def setup(tmp_path):
    corpus = make_corpus(tmp_path)
    model = source_model(tmp_path, corpus)
    sha = file_sha256(str(model))
    path, arrays = write_selfc_table(tmp_path / "selfc", "A", corpus, sha)
    manifest = write_selfc_manifest(tmp_path / "selfc", {"A": path}, sha)
    return corpus, model, sha, manifest, arrays


def test_first_step_from_samples_equals_the_explicit_computation_and_identity_is_wot(tmp_path):
    corpus, _, sha, manifest, arrays = setup(tmp_path)
    cells, cache, index = inputs(corpus)
    targets = CorpusTargets(manifest, cells, cache, index, "cpu", source_model_sha256=sha)
    table = targets.tables["A"]
    assert table.selfc and table.source_model_sha256 == sha
    rng = np.random.default_rng(3)
    for s, t in ((0, 1), (0, 2), (1, 2)):
        samples = rng.normal(size=(5, 3, 6)).astype(np.float32)
        D = chain_conditional_from_samples(table, torch.from_numpy(samples), arrays["times"][s], arrays["times"][t]).numpy()
        np.testing.assert_allclose(D, explicit(arrays, cache, samples, s, t), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(D.sum(1), 1.0, atol=1e-6)
    # identity model: K copies of the source give WOT's first step softmax(logv - |x - y|^2 / (scale eps))
    x = rng.normal(size=(4, 6)).astype(np.float32)
    D = chain_conditional_from_samples(table, torch.from_numpy(np.repeat(x[:, None], 5, 1)), 1.0, 2.0).numpy()
    y = cache.load_ids(arrays["cell_ids"][arrays["anchors_1"]]).astype(np.float64)
    logits = arrays["logv_0"][None] - ((x[:, None].astype(np.float64) - y[None]) ** 2).sum(-1) / (float(arrays["scale_0"]) * 0.05)
    W = np.exp(logits - logits.max(1, keepdims=True))
    np.testing.assert_allclose(D, W / W.sum(1, keepdims=True), rtol=1e-6, atol=1e-9)
    loss, info = corpus_targets_loss(torch.randn(5, 2, 6), np.zeros(5, dtype=np.int64), "A", 1.0, 4.0, targets,
                                     torch.ones(6), source_samples=torch.randn(5, 3, 6))
    assert torch.isfinite(loss) and info["psrc_hops"] == 2.0
    with pytest.raises(ValueError, match="source model's samples"):
        corpus_targets_loss(torch.randn(5, 2, 6), np.zeros(5, dtype=np.int64), "A", 1.0, 4.0, targets, torch.ones(6))


def test_loader_refuses_a_missing_or_other_source_model(tmp_path):
    corpus, _, sha, manifest, _ = setup(tmp_path)
    cells, cache, index = inputs(corpus)
    with pytest.raises(ValueError, match="source model"):
        CorpusTargets(manifest, cells, cache, index, "cpu")
    with pytest.raises(ValueError, match="source model"):
        CorpusTargets(manifest, cells, cache, index, "cpu", source_model_sha256="0" * 64)
    path, _ = write_table(tmp_path / "wot", "A", corpus)
    wot = write_manifest(tmp_path / "wot", {"A": path})
    with pytest.raises(ValueError, match="WOT manifest"):
        CorpusTargets(wot, cells, cache, index, "cpu", source_model_sha256=sha)
    other, _ = write_selfc_table(tmp_path / "other", "A", corpus, "f" * 64)
    with pytest.raises(ValueError, match="another source model"):
        CorpusTargets(write_selfc_manifest(tmp_path / "other", {"A": other}, sha), cells, cache, index, "cpu",
                      source_model_sha256=sha)


def test_trainer_selfc_consumes_no_rng_applies_within_the_cap_and_freezes_the_source(tmp_path):
    corpus, model, sha, manifest, _ = setup(tmp_path)
    base = fit(dynamics_train, tmp_path, corpus, "base", experiment=STOCHLAND, max_steps=12)
    on = fit(dynamics_train, tmp_path, corpus, "on", experiment=STOCHLAND, max_steps=12, lambda_psrc=1.0,
             psrc_corpus_targets=manifest, psrc_selfc_model=model, psrc_selfc_k=3, psrc_max_hops=1)
    h0 = pd.read_csv(tmp_path / "base" / "history.tsv", sep="\t")
    h1 = pd.read_csv(tmp_path / "on" / "history.tsv", sep="\t")
    for col in ("source_t", "target_t", "transition_id", "delta"):
        assert h0[col].tolist() == h1[col].tolist()
    for col in ("mmd2", "w2_approx", "drift_loss", "down_loss"):
        assert h0.iloc[0][col] == h1.iloc[0][col]
    index = pd.read_parquet(corpus["transition_index_dir"] / "transition_index.parquet").set_index("transition_id")
    for row in h1.itertuples():
        r = index.loc[row.transition_id]
        expected = r["leaf_dataset"] == "A" and (float(r["source_t"]), float(r["target_t"])) != (1.0, 4.0)
        assert (row.psrc_applied == 1.0) == expected
    assert (h1["psrc_applied"] == 1.0).any()
    cfg = on["config"]["train_cfg"]
    assert cfg["psrc_selfc_model"]["sha256"] == sha and cfg["psrc_selfc_k"] == 3 and cfg["psrc_max_hops"] == 1
    assert "psrc_selfc_model" not in base["config"]["train_cfg"]
    src = torch.load(model, map_location="cpu", weights_only=False)["model_state_dict"]
    trainer = dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
        output_dir=tmp_path / "frozen", objective="temporal_dynamics", max_steps=3, batch_size=8, seed=0, k_samples=2,
        dit_size="tiny", checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy",
        experiment=STOCHLAND, lambda_psrc=1.0, psrc_corpus_targets=manifest, psrc_selfc_model=model, **corpus))
    trainer.fit()
    frozen = trainer.psrc_selfc["model"].state_dict()
    assert same_state({k: v.cpu() for k, v in frozen.items()}, src)


def test_selfc_samples_come_in_chunks_from_the_frozen_model_before_the_training_forward(tmp_path, monkeypatch):
    corpus, model, sha, manifest, _ = setup(tmp_path)
    monkeypatch.setattr(dynamics_train, "SELFC_CHUNK", 3)
    trainer = dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
        output_dir=tmp_path / "chunks", objective="temporal_dynamics", max_steps=12, batch_size=8, seed=0, k_samples=2,
        dit_size="tiny", checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy",
        experiment=STOCHLAND, lambda_psrc=1.0, psrc_corpus_targets=manifest, psrc_selfc_model=model, psrc_selfc_k=2,
        **corpus))
    frozen = trainer.psrc_selfc["model"]
    table = trainer.psrc_targets.tables["A"]
    s, t = float(table.times[0]), float(table.times[1])
    dim = int(frozen.dim)
    src = torch.randn(8, dim, generator=torch.Generator().manual_seed(1))
    got = trainer._selfc_samples(src, "A", s, t)
    generator = torch.Generator().manual_seed(dynamics_train.SELFC_SEED_OFFSET)
    want = [frozen(part, torch.full((part.shape[0],), first_step_delta(table, s)),
                   torch.randn(part.shape[0], 2, part.shape[1], generator=generator)) for part in torch.split(src, 3)]
    assert got.shape == (8, 2, dim) and torch.equal(got, torch.cat(want))
    order = []
    frozen.register_forward_pre_hook(lambda *_: order.append("F"))
    trainer.model.register_forward_pre_hook(lambda *_: order.append("T"))
    trainer.fit()
    calls = "".join(order)                               # T also counts the evaluation forwards after the last update
    applied = pd.read_csv(tmp_path / "chunks" / "history.tsv", sep="\t")["psrc_applied"] == 1.0
    assert set(calls.split("T")) <= {"", "FFF"} and not calls.endswith("F")
    assert calls.count("FFFT") == int(applied.sum()) > 0


def test_selfc_continuation_warm_starts_and_a_continuation_can_be_the_next_round_source(tmp_path):
    corpus, model, sha, manifest, _ = setup(tmp_path)
    opts = dict(experiment=STOCHLAND, max_steps=3, lambda_psrc=1.0, psrc_selfc_k=2, init_from=model)
    cont = fit(dynamics_train, tmp_path, corpus, "cont", psrc_corpus_targets=manifest, psrc_selfc_model=model, **opts)
    assert cont["config"]["warm_start"]["init_from_sha256"] == sha
    source2 = tmp_path / "cont" / "model.pt"                # its train_cfg carries the per-source options
    sha2 = file_sha256(str(source2))
    path2, _ = write_selfc_table(tmp_path / "selfc2", "A", corpus, sha2, seed=1)
    r2 = fit(dynamics_train, tmp_path, corpus, "r2", psrc_corpus_targets=write_selfc_manifest(tmp_path / "selfc2",
             {"A": path2}, sha2), psrc_selfc_model=source2, **opts)
    assert r2["config"]["warm_start"]["init_from_sha256"] == sha
    assert r2["config"]["train_cfg"]["psrc_selfc_model"]["sha256"] == sha2
    # the job script's path after a requeue: the same command plus --resume-from the latest checkpoint
    from cellworldmodel.tests.test_pretrain_resume import chunked
    ropts = dict(experiment=STOCHLAND, lambda_psrc=1.0, psrc_selfc_k=2, init_from=model, psrc_corpus_targets=manifest,
                 psrc_selfc_model=model)
    straight = fit(dynamics_train, tmp_path, corpus, "straight", max_steps=6, resumable_checkpoints=True, **ropts)
    parts = chunked(tmp_path, corpus, "parts", 6, 3, **ropts)
    assert same_state(straight["state"], parts["state"]) and straight["history"] == parts["history"]


def _selfc_dp_worker(rank, world, port, out, corpus, manifest, model, mode):
    import torch.distributed as dist
    from cellworldmodel.tests.test_pretrain_data_parallel import _env
    _env(rank, world, port)
    out = Path(out)

    def options(**kw):
        opts = dict(objective="temporal_dynamics", max_steps=8, batch_size=8, seed=0, k_samples=2, dit_size="tiny",
                    checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy",
                    experiment=STOCHLAND, data_parallel=True, lambda_psrc=1.0, psrc_corpus_targets=manifest,
                    psrc_selfc_model=model, psrc_selfc_k=2, init_from=model, **corpus)
        opts.update(kw)
        return dynamics_train.FoundationDynamicsTrainOptions(output_dir=out, **opts)

    if mode == "straight":
        trainer = dynamics_train.FoundationDynamicsTrainer(CFG, options())
    else:
        dynamics_train.FoundationDynamicsTrainer(CFG, options(resumable_checkpoints=True, stop_at_step=4)).fit()
        trainer = dynamics_train.FoundationDynamicsTrainer(CFG, options(resumable_checkpoints=True,
                                                                         resume_from=out / "checkpoint_step_4.pt"))
    trainer.fit()
    torch.save({"state": {k: v.detach().clone() for k, v in trainer.model.state_dict().items()},
                "history": trainer.history, "gen": trainer.psrc_selfc["generator"].get_state()}, out / f"rank{rank}.pt")
    dist.destroy_process_group()


def test_selfc_continuation_runs_data_parallel_and_resumes_bit_for_bit(tmp_path):
    import torch.multiprocessing as mp
    from cellworldmodel.tests.test_pretrain_data_parallel import free_port
    corpus, model, sha, manifest, _ = setup(tmp_path)
    runs = {}
    for mode in ("straight", "parts"):
        out = tmp_path / f"dp-{mode}"
        mp.spawn(_selfc_dp_worker, args=(2, free_port(), str(out), corpus, str(manifest), str(model), mode), nprocs=2,
                 join=True)
        runs[mode] = [torch.load(out / f"rank{r}.pt", weights_only=False) for r in (0, 1)]
    s0, s1 = runs["straight"]
    assert same_state(s0["state"], s1["state"]) and s0["history"] == s1["history"]
    assert any(h.get("psrc_applied") == 1.0 for h in s0["history"])
    assert not torch.equal(s0["gen"], s1["gen"])                       # each rank samples its own sources, own stream
    for rank in (0, 1):
        p, s = runs["parts"][rank], runs["straight"][rank]
        assert same_state(s["state"], p["state"]) and s["history"] == p["history"] and torch.equal(s["gen"], p["gen"])


def test_selfc_run_stops_and_resumes_bit_for_bit_and_options_are_checked(tmp_path):
    corpus, model, sha, manifest, _ = setup(tmp_path)
    opts = dict(experiment=STOCHLAND, lambda_psrc=1.0, psrc_corpus_targets=manifest, psrc_selfc_model=model,
                psrc_selfc_k=2)
    straight = fit(dynamics_train, tmp_path, corpus, "straight", max_steps=6, resumable_checkpoints=True, **opts)
    from cellworldmodel.tests.test_pretrain_resume import chunked
    parts = chunked(tmp_path, corpus, "parts", 6, 3, **opts)
    assert same_state(straight["state"], parts["state"]) and straight["history"] == parts["history"]
    path, _ = write_table(tmp_path / "wot", "A", corpus)
    wot = write_manifest(tmp_path / "wot", {"A": path})
    with pytest.raises(ValueError):
        fit(dynamics_train, tmp_path, corpus, "x1", experiment=STOCHLAND, max_steps=1, lambda_psrc=1.0,
            psrc_corpus_targets=wot, psrc_selfc_model=model)
    with pytest.raises(ValueError):
        fit(dynamics_train, tmp_path, corpus, "x2", experiment=STOCHLAND, max_steps=1, lambda_psrc=1.0,
            psrc_corpus_targets=manifest)
    base = dict(catalog_dir=tmp_path / "missing", output_dir=tmp_path / "x3", objective="temporal_dynamics",
                max_steps=1, batch_size=2, seed=0)
    with pytest.raises(ValueError):
        dynamics_train.FoundationDynamicsTrainer(CFG, dynamics_train.FoundationDynamicsTrainOptions(
            **base, psrc_selfc_model=str(model)))
