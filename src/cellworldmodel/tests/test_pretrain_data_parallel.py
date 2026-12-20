"""Opt-in data-parallel corpus pretraining (FoundationDynamicsTrainOptions.data_parallel).

* Gradient averaging: with two CPU processes (gloo) the averaged gradient equals the gradient of the mean of the
  per-rank losses (training-style loss of the stochastic landscape, its loss balancer included).
* The data-parallel trainer: two gloo ranks stay in sync (identical weights and history), rank 0 alone writes
  model.pt and the summary (with the parallelism record, train_cfg unchanged), and a run stopped and resumed equals
  the uninterrupted data-parallel run bit for bit (per-rank noise streams restored).
* The option is refused outside a torchrun launch, with the per-source term and for other objectives.
"""
from __future__ import annotations

import os
import socket
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

from cellworldmodel.foundation import dynamics_train
from cellworldmodel.tests.test_pretrain_memory_option import CFG, STOCHLAND, STRUCTURED, fit, make_corpus, same_state, untimed



def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world),
                      LOCAL_RANK=str(rank))
    torch.set_num_threads(1)


# ---------------------------------------------------------------- gradient averaging


def _rank_loss(model, balancer, rank):
    from cellworldmodel.benchmark.common_metrics import mmd2_unbiased_multi_sigma
    from cellworldmodel.model.pc_celldrift_bench import downhill_loss
    from cellworldmodel.training.loss_balancer import LossComponent

    g = torch.Generator().manual_seed(100 + rank)
    src = torch.randn(4, 6, generator=g, dtype=torch.float64)
    tgt = torch.randn(4, 6, generator=g, dtype=torch.float64) + 1.0
    eps = torch.randn(4, 2, 6, generator=g, dtype=torch.float64)
    delta = torch.full((4,), 1.5, dtype=torch.float64)
    z = model(src, delta, eps).reshape(-1, 6)
    comps = [LossComponent("mmd", mmd2_unbiased_multi_sigma(z, tgt), 1.0),
             LossComponent("down", downhill_loss(model, src, model.predict_mean(src, delta), delta), 1.0)]
    loss, _ = balancer.combine(comps, step=0)
    return loss


def _models():
    from cellworldmodel.model.waddington_dit_1d import WaddingtonDiT1D
    from cellworldmodel.training.loss_balancer import UncertaintyLossBalancer
    from cellworldmodel.tests.test_two_pass_backward import WKW, warm_start
    torch.manual_seed(31)
    model = WaddingtonDiT1D(stochastic_landscape=True, **WKW).to(torch.float64)
    warm_start(model)
    model.train()
    balancer = UncertaintyLossBalancer(["mmd", "down"]).to(torch.float64)
    return model, balancer


def _grads(model, balancer):
    return {n: p.grad.detach().clone() for n, p in [*model.named_parameters(),
                                                    *(("balancer." + k, v) for k, v in balancer.named_parameters())]
            if p.grad is not None}


def _averaging_worker(rank, world, port, out):
    import torch.distributed as dist
    _env(rank, world, port)
    dist.init_process_group("gloo")
    model, balancer = _models()
    _rank_loss(model, balancer, rank).backward()
    me = types.SimpleNamespace(model=model, loss_balancer=balancer, dp={"world": world}, device=torch.device("cpu"))
    dynamics_train.FoundationDynamicsTrainer._average_gradients(me)
    torch.save(_grads(model, balancer), Path(out) / f"grads{rank}.pt")
    dist.destroy_process_group()


def test_averaged_gradient_equals_the_gradient_of_the_mean_of_rank_losses(tmp_path):
    mp.spawn(_averaging_worker, args=(2, free_port(), str(tmp_path)), nprocs=2, join=True)
    model, balancer = _models()
    (0.5 * (_rank_loss(model, balancer, 0) + _rank_loss(model, balancer, 1))).backward()
    want = _grads(model, balancer)
    for rank in (0, 1):
        got = torch.load(tmp_path / f"grads{rank}.pt")
        assert got.keys() == want.keys() and len(want) > 10
        for k in want:
            torch.testing.assert_close(got[k], want[k], rtol=1e-12, atol=1e-14, msg=k)
    assert any(k.startswith("balancer.") for k in want)


# ---------------------------------------------------------------- trainer


def _options(out, corpus, **kw):
    opts = dict(objective="temporal_dynamics", max_steps=4, batch_size=8, seed=0, k_samples=2, dit_size="tiny",
                checkpoint_every_steps=0, log_every=1, device="cpu", transport_objective="energy",
                experiment=STOCHLAND, data_parallel=True, **corpus)
    opts.update(kw)
    return dynamics_train.FoundationDynamicsTrainOptions(output_dir=out, **opts)


def _trainer_worker(rank, world, port, out, corpus, mode):
    import torch.distributed as dist
    _env(rank, world, port)
    out = Path(out)
    if mode == "straight":
        trainer = dynamics_train.FoundationDynamicsTrainer(CFG, _options(out, corpus))
        result = trainer.fit()
    else:
        trainer = dynamics_train.FoundationDynamicsTrainer(CFG, _options(out, corpus, resumable_checkpoints=True,
                                                                          stop_at_step=2))
        chunk = trainer.fit()
        assert chunk["stopped_at_step"] == 2
        trainer = dynamics_train.FoundationDynamicsTrainer(CFG, _options(
            out, corpus, resumable_checkpoints=True, resume_from=out / "checkpoint_step_2.pt"))
        result = trainer.fit()
    torch.save({"state": {k: v.detach().clone() for k, v in trainer.model.state_dict().items()},
                "history": trainer.history, "result_keys": sorted(result)}, out / f"rank{rank}.pt")
    dist.destroy_process_group()


def _run(tmp_path, corpus, name, mode):
    out = tmp_path / name
    mp.spawn(_trainer_worker, args=(2, free_port(), str(out), corpus, mode), nprocs=2, join=True)
    return out


def test_data_parallel_ranks_stay_in_sync_and_rank0_writes(tmp_path):
    corpus = make_corpus(tmp_path)
    out = _run(tmp_path, corpus, "dp", "straight")
    r0, r1 = (torch.load(out / f"rank{r}.pt", weights_only=False) for r in (0, 1))
    assert same_state(r0["state"], r1["state"]) and r0["history"] == r1["history"] and len(r0["history"]) == 4
    ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=False)
    assert same_state(ckpt["model_state_dict"], r0["state"])
    par = ckpt["config"]["parallelism"]
    assert par["world_size"] == 2 and par["per_rank_batch"] == 4 and par["global_batch"] == 8
    assert "data_parallel" not in ckpt["config"]["train_cfg"] and ckpt["config"]["train_cfg"]["batch_size"] == 8
    import json
    summary = json.loads((out / "summary.json").read_text())
    assert summary["parallelism"]["world_size"] == 2 and summary["max_steps"] == 4
    # a single-GPU run of the same command is a different (not bitwise comparable) trajectory
    single = fit(dynamics_train, tmp_path, corpus, "single", experiment=STOCHLAND, max_steps=4)
    assert not same_state(single["state"], r0["state"])


def test_data_parallel_stop_and_resume_equals_the_uninterrupted_run(tmp_path):
    corpus = make_corpus(tmp_path)
    straight = torch.load(_run(tmp_path, corpus, "straight", "straight") / "rank0.pt", weights_only=False)
    out = _run(tmp_path, corpus, "parts", "parts")
    for rank in (0, 1):
        parts = torch.load(out / f"rank{rank}.pt", weights_only=False)
        assert same_state(straight["state"], parts["state"]) and straight["history"] == parts["history"]
    ckpt = torch.load(out / "checkpoint_step_2.pt", map_location="cpu", weights_only=False)
    assert len(ckpt["resume_state"]["rank_rng"]) == 2
    assert ckpt["resume_state"]["signature"]["data_parallel_world_size"] == 2


def test_data_parallel_refusals(tmp_path):
    corpus = make_corpus(tmp_path)
    for k in ("RANK", "WORLD_SIZE"):
        os.environ.pop(k, None)
    with pytest.raises(ValueError, match="torchrun"):
        dynamics_train.FoundationDynamicsTrainer(CFG, _options(tmp_path / "x", corpus))
    with pytest.raises(ValueError, match="per-source term"):
        dynamics_train.init_data_parallel(types.SimpleNamespace(objective="temporal_dynamics", lambda_psrc=1.0))
    with pytest.raises(ValueError, match="temporal_dynamics"):
        dynamics_train.init_data_parallel(types.SimpleNamespace(objective="static_dit_reconstruction", lambda_psrc=0))
