#!/usr/bin/env python
"""Train PI-SDE with the authors' code on a study's split data in the PRESCIENT file format.

The split data (``train.pt``: per-snapshot cell arrays ``xp`` and times ``y``) come from
``experiments.baselines.split_data_export``. LARRY (``--benchmark weinreb``) and Veres (``veres``) use the authors' own
configuration templates; any other study uses the Veres template with every snapshot after the first as a training
target. After training, the best checkpoint is evaluated on the training snapshots (``interpolate.log``); the
checkpoints are selected on the validation split afterwards by ``experiments.baselines.select_sde_checkpoint``.

PI-SDE's ``src`` package is imported from its checkout at ``paths.third_party('PI-SDE')``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from geomloss import SamplesLoss

from experiments.common import paths

PISDE = paths.third_party("PI-SDE")
sys.path.insert(0, str(PISDE))


def run(args: argparse.Namespace) -> None:
    if getattr(args, "save_every", None) is not None and args.save_every < 1:
        raise ValueError("save_every must be positive")
    if args.benchmark == "weinreb":
        from src.config_Weinreb import config, init_config
        if args.data_path is None:
            raise ValueError(f"--data-path is required for benchmark {args.benchmark!r}")
        data_path = str(args.data_path)
        train_t = [1, 2]
    elif args.benchmark == "veres":
        from src.config_Veres import config, init_config
        if args.data_path is None:
            raise ValueError(f"--data-path is required for benchmark {args.benchmark!r}")
        data_path = str(args.data_path)
        train_t = [1, 2, 3, 4, 5, 6, 7]
    else:
        # Any other study: the split data supply the cells, so the only
        # study-specific choices left are the configuration template and the
        # training time points. The Veres configuration is the multi-time-point
        # one; the target indices are read off the data.
        from src.config_Veres import config, init_config
        if args.data_path is None:
            raise ValueError(f"--data-path is required for benchmark {args.benchmark!r}")
        data_path = str(args.data_path)
        _probe = torch.load(data_path, map_location="cpu", weights_only=False)
        train_t = list(range(1, len(_probe["xp"])))
        print(f"[{args.benchmark}] generic setup: {len(_probe['xp'])} timepoints, train_t={train_t}")

    import src.train as train
    from src.model import ForwardSDE

    cfg = config()
    cfg.seed = args.seed
    cfg.use_cuda = not args.no_cuda
    cfg.device = args.device
    cfg.out_dir = str(args.output_dir)
    cfg.data_path = data_path
    cfg.data = args.benchmark
    cfg.train_epochs = args.train_epochs
    cfg.save = args.train_epochs if getattr(args, "save_every", None) is None else args.save_every
    cfg.evaluate_n = args.evaluate_n
    cfg.ns = args.ns
    cfg.train_batch = args.train_batch
    cfg.train_t = train_t
    cfg.start_t = 0
    cfg.train_lr = args.lr
    cfg.train_lambda = args.train_lambda
    cfg.sinkhorn_blur = args.sinkhorn_blur
    cfg.sinkhorn_scaling = args.sinkhorn_scaling
    cfg.k_dims = [args.hidden_dim, args.hidden_dim]
    cfg.layers = len(cfg.k_dims)
    cfg.task = "fate"

    result_cfg = train.run(cfg, init_config)
    _evaluate_best(result_cfg, evaluate_n=args.evaluate_n, ns=args.ns, device_index=args.device, use_cuda=not args.no_cuda)

    manifest = {
        "benchmark": args.benchmark,
        "space": args.space,
        "seed": args.seed,
        "data_path": data_path,
        "output_dir": str(args.output_dir),
        "train_epochs": args.train_epochs,
        "eval_loss": args.eval_loss,
        "eval_loss_argument_is_unused": True,
        "actual_training_loss": "GeomLoss debiased Sinkhorn p=2 plus Hamilton-Jacobi residual regularization",
        "actual_training_set_diagnostic": "GeomLoss Sinkhorn p=2, not exact EMD",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "paper_bench_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _weighted_samp(p: torch.Tensor, num_samp: int) -> torch.Tensor:
    repflag = p.shape[0] < num_samp
    idx = np.random.choice(p.shape[0], size=num_samp, replace=repflag)
    return p[idx, :].clone()


def _evaluate_best(config, *, evaluate_n: int, ns: int, device_index: int, use_cuda: bool) -> Path:
    from src.config_Veres import load_data
    from src.model import ForwardSDE

    device = torch.device(f"cuda:{device_index}" if use_cuda and torch.cuda.is_available() else "cpu")
    cfg = SimpleNamespace(**torch.load(config.config_pt, map_location="cpu"))
    x, y, cfg = load_data(cfg)
    model = ForwardSDE(cfg)
    ckpt = torch.load(cfg.train_pt.format("best"), map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    ot_solver = SamplesLoss("sinkhorn", p=2, blur=cfg.sinkhorn_blur, scaling=cfg.sinkhorn_scaling)
    rows = []
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    for t_cur in cfg.train_t:
        x0 = _weighted_samp(x[cfg.start_t], int(evaluate_n))
        r0 = torch.zeros(int(evaluate_n), 1)
        xr0 = torch.cat([x0, r0], dim=1).to(device)
        preds = []
        for start in range(0, int(evaluate_n), int(ns)):
            pred = model([np.float64(y[cfg.start_t]), np.float64(y[t_cur])], xr0[start:start + int(ns)])
            preds.append(pred[-1].detach()[:, 0:-1])
        pred = torch.cat(preds).contiguous()
        target = _weighted_samp(x[t_cur], int(evaluate_n)).contiguous().to(device)
        loss = float(ot_solver(pred, target).item())
        rows.append(("best", "train", y[t_cur], loss))
        print(f"t={y[t_cur]}: Sinkhorn={loss:.4f}")
    try:
        for t_cur in cfg.test_t:
            x0 = _weighted_samp(x[cfg.start_t], int(evaluate_n))
            r0 = torch.zeros(int(evaluate_n), 1)
            xr0 = torch.cat([x0, r0], dim=1).to(device)
            preds = []
            for start in range(0, int(evaluate_n), int(ns)):
                pred = model([np.float64(y[cfg.start_t]), np.float64(y[t_cur])], xr0[start:start + int(ns)])
                preds.append(pred[-1].detach()[:, 0:-1])
            pred = torch.cat(preds).contiguous()
            target = _weighted_samp(x[t_cur], int(evaluate_n)).contiguous().to(device)
            loss = float(ot_solver(pred, target).item())
            rows.append(("best", "test", y[t_cur], loss))
            print(f"t={y[t_cur]}: Sinkhorn={loss:.4f}")
    except AttributeError:
        pass
    out = Path(cfg.out_dir) / "interpolate.log"
    pd.DataFrame(rows, columns=["epoch", "eval", "t", "loss"]).to_csv(out, sep="\t", index=False)
    print(f"Wrote {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", required=True,
                        help="weinreb (LARRY) and veres use the authors' configurations; any other name uses the "
                             "multi-time-point Veres template")
    parser.add_argument("--space", choices=["scvi128", "pca50", "pca30"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--train-epochs", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=None,
                        help="checkpoint interval of the authors' trainer; omitted, only the final checkpoint is saved")
    parser.add_argument("--evaluate-n", type=int, default=4000)
    parser.add_argument("--ns", type=int, default=1000)
    parser.add_argument("--train-batch", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--train-lambda", type=float, default=0.5)
    parser.add_argument("--sinkhorn-blur", type=float, default=0.1)
    parser.add_argument("--sinkhorn-scaling", type=float, default=0.7)
    parser.add_argument("--hidden-dim", type=int, default=400)
    parser.add_argument("--eval-loss", choices=["emd", "ot"], default="emd",
                        help="recorded in the run manifest only; the diagnostic is always the Sinkhorn loss")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
