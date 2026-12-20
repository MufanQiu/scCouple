"""Entry point for foundation-model workflow utilities."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from cellworldmodel.foundation.catalog import build_catalog, write_catalog
from cellworldmodel.foundation.config import load_foundation_config
from cellworldmodel.foundation.gene_vocab import build_gene_vocab, write_gene_vocab
from cellworldmodel.foundation.latent_cache import LatentCacheConfig, write_latent_cache
from cellworldmodel.foundation.pretrain_protocols import pretrain_protocol_names
from cellworldmodel.foundation.transition_index import build_transition_index, write_transition_index
from cellworldmodel.foundation.vae_eval import EmbeddingEvalConfig, evaluate_vae_embedding
from cellworldmodel.foundation.vae_registry import vae_architecture_names
from cellworldmodel.foundation.vae_train import VaeTrainOptions, steps_per_epoch, train_vae_smoke
from cellworldmodel.script.wandb_utils import add_wandb_args, maybe_init_wandb


def cmd_validate_config(args: argparse.Namespace) -> None:
    cfg = load_foundation_config(args.config)
    if args.print_resolved:
        print(yaml.safe_dump(asdict(cfg), sort_keys=False, allow_unicode=False))
    else:
        print(
            "OK "
            f"{args.config}: output_root={cfg.output_root} "
            f"data_root={cfg.data_root} "
            f"vae_latent_dims={list(cfg.vae.latent_dims)} "
            f"dynamics={cfg.dynamics.experiment}"
        )


def cmd_build_gene_vocab(args: argparse.Namespace) -> None:
    cfg = load_foundation_config(args.config)
    output_dir = args.output_dir or (cfg.output_path / "catalog")
    manifest = write_gene_vocab(build_gene_vocab(cfg), output_dir)
    print(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=False))


def cmd_build_catalog(args: argparse.Namespace) -> None:
    cfg = load_foundation_config(args.config)
    output_dir = args.output_dir or (cfg.output_path / "catalog")
    catalog = build_catalog(cfg, max_files=args.max_files)
    manifest = write_catalog(catalog, output_dir)
    print(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=False))


def cmd_train_vae_smoke(args: argparse.Namespace) -> None:
    cfg = load_foundation_config(args.config)
    catalog_dir = args.catalog_dir or (cfg.output_path / "catalog")
    output_dir = args.output_dir or (
        cfg.output_path / "vae" / f"smoke_{args.batch_strategy}_latent{args.latent_dim}"
    )
    wandb_run = maybe_init_wandb(
        args,
        config={
            "foundation_config": args.config.as_posix(),
            "catalog_dir": str(catalog_dir),
            "architecture": args.architecture,
            "latent_dim": int(args.latent_dim),
            "batch_strategy": args.batch_strategy,
            "max_steps": int(args.max_steps),
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
        },
        output_dir=output_dir,
        default_name=f"foundation-vae-{args.batch_strategy}-latent{args.latent_dim}",
        default_group=cfg.wandb.group,
    )
    qc = train_vae_smoke(
        cfg,
        VaeTrainOptions(
            catalog_dir=catalog_dir,
            output_dir=output_dir,
            latent_dim=args.latent_dim,
            batch_strategy=args.batch_strategy,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            seed=args.seed,
            architecture=args.architecture,
            beta_kl=args.beta_kl,
            lr=args.lr,
            device=args.device,
            qc_sample_size=args.qc_sample_size,
            silhouette_max_samples=args.silhouette_max_samples,
        ),
        wandb_run=wandb_run,
    )
    if wandb_run is not None:
        wandb_run.finish()
    print(yaml.safe_dump(qc, sort_keys=False, allow_unicode=False))


def cmd_train_vae_full(args: argparse.Namespace) -> None:
    cfg = load_foundation_config(args.config)
    catalog_dir = args.catalog_dir or (cfg.output_path / "catalog")
    output_dir = args.output_dir or (cfg.output_path / "vae" / f"full_{args.name}")
    step_per_epoch = steps_per_epoch(catalog_dir, args.batch_size, split="train")
    max_steps = int(step_per_epoch * args.epochs)
    wandb_run = maybe_init_wandb(
        args,
        config={
            "foundation_config": args.config.as_posix(),
            "catalog_dir": str(catalog_dir),
            "name": args.name,
            "architecture": args.architecture,
            "latent_dim": int(args.latent_dim),
            "batch_strategy": args.batch_strategy,
            "epochs": int(args.epochs),
            "steps_per_epoch": int(step_per_epoch),
            "max_steps": int(max_steps),
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
        },
        output_dir=output_dir,
        default_name=f"foundation-vae-full-{args.name}",
        default_group=cfg.wandb.group,
    )
    qc = train_vae_smoke(
        cfg,
        VaeTrainOptions(
            catalog_dir=catalog_dir,
            output_dir=output_dir,
            latent_dim=args.latent_dim,
            batch_strategy=args.batch_strategy,
            max_steps=max_steps,
            batch_size=args.batch_size,
            seed=args.seed,
            architecture=args.architecture,
            beta_kl=args.beta_kl,
            lr=args.lr,
            device=args.device,
            qc_sample_size=args.qc_sample_size,
            silhouette_max_samples=args.silhouette_max_samples,
            checkpoint_every_steps=step_per_epoch,
            checkpoint_prefix="epoch",
            run_label=f"full_{args.name}",
        ),
        wandb_run=wandb_run,
    )
    qc["epochs"] = int(args.epochs)
    qc["steps_per_epoch"] = int(step_per_epoch)
    with (Path(output_dir) / "qc.json").open("w", encoding="utf-8") as handle:
        json.dump(qc, handle, indent=2, sort_keys=True)
    if wandb_run is not None:
        wandb_run.finish()
    print(yaml.safe_dump(qc, sort_keys=False, allow_unicode=False))


def cmd_eval_vae_embedding(args: argparse.Namespace) -> None:
    result = evaluate_vae_embedding(EmbeddingEvalConfig(
        checkpoint=str(args.checkpoint),
        catalog_dir=str(args.catalog_dir),
        output_dir=str(args.output_dir),
        split=args.split,
        sample_size=args.sample_size,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        save_embeddings=not args.no_save_embeddings,
        silhouette_max_samples=args.silhouette_max_samples,
        knn_k=args.knn_k,
        make_plots=not args.no_plots,
        leiden_resolution=args.leiden_resolution,
    ))
    print(yaml.safe_dump(result, sort_keys=False, allow_unicode=False))


def cmd_encode_latent_cache(args: argparse.Namespace) -> None:
    manifest = write_latent_cache(LatentCacheConfig(
        checkpoint=str(args.checkpoint),
        catalog_dir=str(args.catalog_dir),
        output_dir=str(args.output_dir),
        splits=tuple(args.splits),
        batch_size=int(args.batch_size),
        shard_size=int(args.shard_size),
        device=args.device,
        allow_unknown_batch=bool(args.allow_unknown_batch),
        **({"codec": args.codec, "codec_options": tuple(_codec_option(o) for o in args.codec_option)}
           if args.codec is not None else {}),
    ))
    print(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=False))


def _codec_option(text: str) -> tuple[str, str]:
    key, sep, value = text.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"--codec-option expects key=value, got {text!r}")
    return key.replace("-", "_"), value


def _resolve_max_steps(args: argparse.Namespace, cfg) -> int:
    if args.max_steps is not None:
        return int(args.max_steps)
    catalog_dir = args.catalog_dir or (cfg.output_path / "catalog")
    step_per_epoch = steps_per_epoch(catalog_dir, int(args.batch_size), split="train")
    return int(step_per_epoch * int(args.epoch_equivalent))


def cmd_train_foundation_dynamics(args: argparse.Namespace) -> None:
    from cellworldmodel.foundation.dynamics_train import FoundationDynamicsTrainOptions, train_foundation_dynamics

    cfg = load_foundation_config(args.config)
    catalog_dir = args.catalog_dir or (cfg.output_path / "catalog")
    max_steps = _resolve_max_steps(args, cfg)
    output_dir = args.output_dir or (cfg.output_path / "dynamics" / args.name)
    wandb_run = maybe_init_wandb(
        args,
        config={
            "foundation_config": args.config.as_posix(),
            "catalog_dir": str(catalog_dir),
            "name": args.name,
            "objective": args.objective,
            "experiment": args.experiment,
            "max_steps": int(max_steps),
            "batch_size": int(args.batch_size),
            "k_samples": int(args.k_samples),
            "seed": int(args.seed),
        },
        output_dir=output_dir,
        default_name=f"foundation-dynamics-{args.name}",
        default_group=cfg.wandb.group,
    )
    summary = train_foundation_dynamics(
        cfg,
        FoundationDynamicsTrainOptions(
            catalog_dir=catalog_dir,
            output_dir=output_dir,
            objective=args.objective,
            max_steps=max_steps,
            batch_size=args.batch_size,
            seed=args.seed,
            vae_checkpoint=args.vae_checkpoint,
            latent_cache_dir=args.latent_cache_dir,
            transition_index_dir=args.transition_index_dir,
            experiment=args.experiment,
            dit_size=args.dit_size,
            k_samples=args.k_samples,
            lr=args.lr,
            static_delta=args.static_delta,
            static_initialization=args.static_initialization,
            train_transition_policy=getattr(args, "train_transition_policy", "all_ordered"),
            checkpoint_every_steps=args.checkpoint_every_steps,
            log_every=args.log_every,
            device=args.device,
            **{name: getattr(args, name) for name in (
                "transport_objective", "transport_blur", "transport_max_iters", "transport_tolerance",
                "transport_energy_coordinates",
            ) if getattr(args, name, None) is not None},
            **({"activation_checkpointing": True} if getattr(args, "wdit_activation_checkpointing", False) else {}),
            **({"lambda_psrc": float(args.lambda_psrc)} if getattr(args, "lambda_psrc", None) is not None else {}),
            **({"psrc_corpus_targets": args.psrc_corpus_targets}
               if getattr(args, "psrc_corpus_targets", None) is not None else {}),
            **({"psrc_permute": True} if getattr(args, "psrc_permute", False) else {}),
            **({"resumable_checkpoints": True} if getattr(args, "resumable_checkpoints", False) else {}),
            **({"resume_from": args.resume_from} if getattr(args, "resume_from", None) is not None else {}),
            **({"stop_at_step": int(args.stop_at_step)} if getattr(args, "stop_at_step", None) is not None else {}),
            **({"data_parallel": True} if getattr(args, "data_parallel", False) else {}),
            **({"max_transition_delta": float(args.max_transition_delta)}
               if getattr(args, "max_transition_delta", None) is not None else {}),
            **({"init_from": args.init_from} if getattr(args, "init_from", None) is not None else {}),
            **({"init_drift_stats_from": args.init_drift_stats_from}
               if getattr(args, "init_drift_stats_from", None) is not None else {}),
            **({"psrc_max_hops": int(args.psrc_max_hops)} if getattr(args, "psrc_max_hops", None) is not None else {}),
            **({"psrc_selfc_model": args.psrc_selfc_model} if getattr(args, "psrc_selfc_model", None) is not None else {}),
            **({"psrc_selfc_k": int(args.psrc_selfc_k)} if getattr(args, "psrc_selfc_k", None) is not None else {}),
        ),
        wandb_run=wandb_run,
    )
    if wandb_run is not None:
        wandb_run.finish()
    print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=False))


def cmd_build_transition_index(args: argparse.Namespace) -> None:
    index = build_transition_index(
        args.catalog_dir,
        split=args.split,
        pair_policy=args.pair_policy,
    )
    manifest = write_transition_index(index, args.output_dir)
    print(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Foundation-model workflow utilities.")
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-config", help="Validate a foundation workflow YAML config.")
    validate.add_argument("--config", required=True, type=Path)
    validate.add_argument("--print-resolved", action="store_true")
    validate.set_defaults(func=cmd_validate_config)

    gene_vocab = sub.add_parser("build-gene-vocab", help="Build canonical ortholog gene vocabulary.")
    gene_vocab.add_argument("--config", required=True, type=Path)
    gene_vocab.add_argument("--output-dir", type=Path, default=None)
    gene_vocab.set_defaults(func=cmd_build_gene_vocab)

    catalog = sub.add_parser("build-catalog", help="Build h5ad/cell metadata catalog.")
    catalog.add_argument("--config", required=True, type=Path)
    catalog.add_argument("--output-dir", type=Path, default=None)
    catalog.add_argument("--max-files", type=int, default=None, help="Debug limit for tests/smoke runs.")
    catalog.set_defaults(func=cmd_build_catalog)

    vae_smoke = sub.add_parser("train-vae-smoke", help="Train a short local VAE smoke run.")
    vae_smoke.add_argument("--config", required=True, type=Path)
    vae_smoke.add_argument("--catalog-dir", type=Path, default=None)
    vae_smoke.add_argument("--output-dir", type=Path, default=None)
    vae_smoke.add_argument("--latent-dim", type=int, required=True)
    vae_smoke.add_argument(
        "--architecture",
        default="mlp512",
        choices=vae_architecture_names(),
    )
    vae_smoke.add_argument(
        "--batch-strategy",
        choices=["b1_leaf_dataset", "b2_encoder_nobatch_decoder_residual", "b3_none"],
        required=True,
    )
    vae_smoke.add_argument("--max-steps", type=int, default=20)
    vae_smoke.add_argument("--batch-size", type=int, default=32)
    vae_smoke.add_argument("--seed", type=int, default=0)
    vae_smoke.add_argument("--beta-kl", type=float, default=1e-3)
    vae_smoke.add_argument("--lr", type=float, default=1e-3)
    vae_smoke.add_argument("--device", default=None)
    vae_smoke.add_argument("--qc-sample-size", type=int, default=2048)
    vae_smoke.add_argument("--silhouette-max-samples", type=int, default=2000)
    add_wandb_args(vae_smoke)
    vae_smoke.set_defaults(func=cmd_train_vae_smoke)

    eval_vae = sub.add_parser("eval-vae-embedding", help="Evaluate semantic structure of VAE embeddings.")
    eval_vae.add_argument("--checkpoint", required=True, type=Path)
    eval_vae.add_argument("--catalog-dir", required=True, type=Path)
    eval_vae.add_argument("--output-dir", required=True, type=Path)
    eval_vae.add_argument("--split", default="val", choices=["train", "val", "test", "heldout"])
    eval_vae.add_argument("--sample-size", type=int, default=10000)
    eval_vae.add_argument("--batch-size", type=int, default=512)
    eval_vae.add_argument("--seed", type=int, default=0)
    eval_vae.add_argument("--device", default="cpu")
    eval_vae.add_argument("--no-save-embeddings", action="store_true")
    eval_vae.add_argument("--no-plots", action="store_true")
    eval_vae.add_argument("--silhouette-max-samples", type=int, default=2000)
    eval_vae.add_argument("--knn-k", type=int, default=15)
    eval_vae.add_argument("--leiden-resolution", type=float, default=1.0)
    eval_vae.set_defaults(func=cmd_eval_vae_embedding)

    transition = sub.add_parser("build-transition-index", help="Build foundation transition index.")
    transition.add_argument("--catalog-dir", required=True, type=Path)
    transition.add_argument("--output-dir", required=True, type=Path)
    transition.add_argument("--split", default="train", choices=["train", "val", "test", "heldout"])
    transition.add_argument("--pair-policy", default="all_ordered", choices=["all_ordered", "adjacent", "endpoint"])
    transition.set_defaults(func=cmd_build_transition_index)

    vae_full = sub.add_parser("train-vae-full", help="Train a full/epoch-based local VAE run.")
    vae_full.add_argument("--config", required=True, type=Path)
    vae_full.add_argument("--catalog-dir", type=Path, default=None)
    vae_full.add_argument("--output-dir", type=Path, default=None)
    vae_full.add_argument("--name", default="scvi1024_l128_vae2")
    vae_full.add_argument("--latent-dim", type=int, required=True)
    vae_full.add_argument("--architecture", default="scvi_fclayers1024", choices=vae_architecture_names())
    vae_full.add_argument(
        "--batch-strategy",
        choices=["b1_leaf_dataset", "b2_encoder_nobatch_decoder_residual", "b3_none"],
        required=True,
    )
    vae_full.add_argument("--epochs", type=int, default=2)
    vae_full.add_argument("--batch-size", type=int, default=2048)
    vae_full.add_argument("--seed", type=int, default=0)
    vae_full.add_argument("--beta-kl", type=float, default=1e-3)
    vae_full.add_argument("--lr", type=float, default=1e-3)
    vae_full.add_argument("--device", default=None)
    vae_full.add_argument("--qc-sample-size", type=int, default=4096)
    vae_full.add_argument("--silhouette-max-samples", type=int, default=2000)
    add_wandb_args(vae_full)
    vae_full.set_defaults(func=cmd_train_vae_full)

    latent = sub.add_parser("encode-latent-cache", help="Encode split cells into a chunked frozen-VAE latent cache.")
    latent.add_argument("--checkpoint", required=True, type=Path)
    latent.add_argument("--catalog-dir", required=True, type=Path)
    latent.add_argument("--output-dir", required=True, type=Path)
    latent.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    latent.add_argument("--batch-size", type=int, default=512)
    latent.add_argument("--shard-size", type=int, default=50_000)
    latent.add_argument("--device", default="cuda")
    latent.add_argument("--allow-unknown-batch", action="store_true")
    latent.add_argument("--codec", default=None,
                        help="Opt-in registered expression codec (foundation/codec.py) instead of the checkpoint's VAE")
    latent.add_argument("--codec-option", action="append", default=[],
                        help="key=value builder option of --codec; repeatable")
    latent.set_defaults(func=cmd_encode_latent_cache)

    protocols = sub.add_parser("list-pretrain-protocols", help="List foundation pretraining objective protocols.")
    protocols.set_defaults(func=lambda args: print(yaml.safe_dump(pretrain_protocol_names(), sort_keys=False)))

    dyn = sub.add_parser("train-foundation-dynamics", help="Pretrain the dynamics DiT (static or temporal objective).")
    dyn.add_argument("--config", required=True, type=Path)
    dyn.add_argument("--catalog-dir", type=Path, default=None)
    dyn.add_argument("--output-dir", type=Path, default=None)
    dyn.add_argument("--name", required=True)
    dyn.add_argument("--objective", required=True, choices=["static_dit_reconstruction", "temporal_dynamics"])
    dyn.add_argument("--vae-checkpoint", type=Path, default=None)
    dyn.add_argument("--latent-cache-dir", type=Path, default=None)
    dyn.add_argument("--transition-index-dir", type=Path, default=None)
    dyn.add_argument("--experiment", default="g2a_m10_wdit_time2vecu_lowfreqcurl_uncertainty_adamw")
    dyn.add_argument("--dit-size", default="small", choices=["tiny", "small", "base"])
    dyn.add_argument("--max-steps", type=int, default=None)
    dyn.add_argument("--epoch-equivalent", type=int, default=2)
    dyn.add_argument("--batch-size", type=int, default=1024)
    dyn.add_argument("--k-samples", type=int, default=8)
    dyn.add_argument("--seed", type=int, default=0)
    dyn.add_argument("--lr", type=float, default=3e-4)
    dyn.add_argument("--static-delta", type=float, default=1.0)
    dyn.add_argument("--static-initialization", choices=["legacy", "match-temporal"], default="legacy",
                     help="Align only static backbone RNG and time scales with the supplied temporal training index.")
    dyn.add_argument("--train-transition-policy", choices=["all_ordered", "leaf_endpoints"], default="all_ordered",
                     help="Restrict temporal training to each leaf's endpoints while retaining ordered-pair leaf probabilities and model time scales.")
    dyn.add_argument("--checkpoint-every-steps", type=int, default=1000)
    dyn.add_argument("--log-every", type=int, default=50)
    dyn.add_argument("--device", default=None)
    dyn.add_argument("--transport-objective", default=None,
                     choices=["legacy", "sinkhorn_divergence", "converged_proxy", "energy"],
                     help="energy: unbiased energy distance, same-source pairs excluded (opt-in).")
    dyn.add_argument("--transport-energy-coordinates", default=None, choices=["standardized", "raw"],
                     help="Energy objective coordinates; default standardized by the corpus training statistics.")
    dyn.add_argument("--transport-blur", type=float, default=None)
    dyn.add_argument("--transport-max-iters", type=int, default=None)
    dyn.add_argument("--transport-tolerance", type=float, default=None)
    dyn.add_argument("--lambda-psrc", type=float, default=None,
                     help="Weight of the opt-in per-source term against precomputed corpus targets (needs "
                          "--psrc-corpus-targets).")
    dyn.add_argument("--psrc-corpus-targets", default=None,
                     help="Manifest of the psrc-corpus-v1 tables (foundation/corpus_targets.py).")
    dyn.add_argument("--psrc-permute", action="store_true",
                     help="Control: each source is scored against the soft destination of a random source of its minibatch.")
    dyn.add_argument("--resumable-checkpoints", action="store_true",
                     help="Checkpoints also carry RNG, scheduler, drift statistics and history (chunked runs).")
    dyn.add_argument("--resume-from", default=None, help="Continue a run from one of its resumable checkpoints.")
    dyn.add_argument("--stop-at-step", type=int, default=None,
                     help="Save a resumable checkpoint at this step and stop (needs --resumable-checkpoints).")
    dyn.add_argument("--wdit-activation-checkpointing", action="store_true",
                     help="Memory/time option: recompute the Waddington-DiT blocks in backward (same function; not "
                          "written into train_cfg, recorded as memory_options).")
    dyn.add_argument("--data-parallel", action="store_true",
                     help="Opt-in data-parallel run under torchrun (one node): each rank keeps its slice of the global "
                          "batch, own noise stream, gradients averaged; recorded as parallelism.")
    dyn.add_argument("--max-transition-delta", type=float, default=None,
                     help="Opt-in horizon cap: drop training (and held-out validation) transitions with delta above "
                          "this value before the time scale and tau_init are computed; recorded as transition_cap.")
    dyn.add_argument("--init-from", default=None,
                     help="Opt-in weights-only initialization for a continuation: load the model weights and the loss "
                          "balancer's learned weights of this checkpoint (same architecture and train_cfg, per-source keys "
                          "aside; a final model.pt works); optimizer moments, schedule, RNG and history start anew.  "
                          "Allows the corpus per-source term with --data-parallel or --max-transition-delta.")
    dyn.add_argument("--init-drift-stats-from", default=None,
                     help="With --init-from: a resumable checkpoint of the same run supplying the drift feature "
                          "statistics and temperatures.")
    dyn.add_argument("--psrc-max-hops", type=int, default=None,
                     help="Opt-in hop cap of the corpus per-source term: no term for transitions spanning more than this "
                          "many consecutive sampling times of their dataset.")
    dyn.add_argument("--psrc-selfc-model", default=None,
                     help="Opt-in self-coupling over the corpus: the source model of a psrc-corpus-selfc-v1 manifest "
                          "(--psrc-corpus-targets); a frozen copy draws the samples of each batch's first step.")
    dyn.add_argument("--psrc-selfc-k", type=int, default=None,
                     help="Samples per source of the frozen source model (default 8).")
    add_wandb_args(dyn)
    dyn.set_defaults(func=cmd_train_foundation_dynamics)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
