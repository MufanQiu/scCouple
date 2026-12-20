#!/usr/bin/env python
"""The single evaluator of the forecasting table, so that every method faces the same test.

Why it exists. If each method were scored by the code that trained it, the generator would draw K samples per source
cell and be scored against a target pool of one size, while a baseline that emits one prediction per source cell would
be scored against a pool of another size. The Sinkhorn W2 between two finite samples of the same distribution is not
zero and grows as the samples shrink, so methods scored at different sample sizes are not comparable; on one study
the difference in pool size alone was worth about one W2 unit.

What it does:
  * one fixed test target pool per (study, target time), drawn from a deterministic per-target random generator
    that does not depend on the method or the seed;
  * every method's prediction cloud and the target cloud are cut to the same n, the smallest cloud any method
    produced for that target;
  * the same number of samples per source cell for every method that can vary it;
  * W2 and MMD side by side, the unbiased energy distance on request, and the ratio of predicted to observed total
    variance, because a cloud that is too tight scores well on W2 while covering less of the population.

Usage (PYTHONPATH=<checkout>/src:<checkout>):
  python experiments/forecasting/unified_evaluator.py \
    --representations <representation dir>/representations.npz \
    --metadata        <representation dir>/metadata.tsv \
    --ours pretrained=<fine-tune run root containing seed0/ seed1/ seed2/> \
    --baseline otcfm=<prediction dir pattern with {seed}> \
    --seeds 0 1 2 --energy-distance --out <scores>.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cellworldmodel.benchmark.common_metrics import compute_branchsbm_style_metrics
from cellworldmodel.benchmark.paper_bench_adapter import read_encoder_provenance
from cellworldmodel.benchmark.registry import build_model
from cellworldmodel.provenance.writer import capture_exported_inputs, fingerprint_file, write_results


def target_pool(meta: pd.DataFrame, t: float, max_cells: int) -> np.ndarray:
    """Row indices of the fixed test cells of one target time (at most max_cells), independent of method and seed."""
    times = meta["time"].astype(float).to_numpy()
    splits = meta["split"].astype(str).to_numpy()
    ids = np.where(np.isclose(times, t) & (splits == "test"))[0]
    if len(ids) > max_cells:
        rng = np.random.default_rng(zlib.crc32(f"table1-target|{t}".encode()))
        ids = np.sort(rng.choice(ids, max_cells, replace=False))
    return ids


def subsample(x: np.ndarray, n: int, tag: str) -> np.ndarray:
    """n rows of x drawn without replacement by a generator seeded with the CRC32 of the tag (x itself if it has at
    most n rows); the rows keep their order."""
    if x.shape[0] <= n:
        return x
    rng = np.random.default_rng(zlib.crc32(f"table1-cut|{tag}".encode()))
    return x[np.sort(rng.choice(x.shape[0], n, replace=False))]


@torch.no_grad()
def predict_tensor(model, source: torch.Tensor, delta: float, k: int,
                   generator: torch.Generator) -> torch.Tensor:
    """K predictions per source cell after a time step delta, with the noise drawn from ``generator``."""
    d = torch.full((source.shape[0],), float(delta), device=source.device, dtype=source.dtype)
    eps = torch.randn(source.shape[0], k, source.shape[1], device=source.device, generator=generator)
    return model(source, d, eps).reshape(-1, source.shape[1])


@torch.no_grad()
def predict(model, source: np.ndarray, delta: float, k: int, device, seed: int,
            batch: int = 512) -> np.ndarray:
    """K predictions per source cell (rows source-major), in batches of 512 sources, from one generator seeded with
    ``seed``."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    out = []
    for i in range(0, len(source), batch):
        zb = torch.from_numpy(source[i:i + batch]).to(device)
        out.append(predict_tensor(model, zb, delta, k, gen).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def selected_checkpoint(run_dir: Path) -> Path:
    """The checkpoint chosen on validation, or the final one when the run kept none."""
    best = run_dir / "checkpoint_best_val.pt"
    return best if best.exists() else run_dir / "checkpoint_final.pt"


def load_our_model(run_dir: Path, dim: int, device, *, checkpoint_path: Path | None = None):
    """Rebuild a fine-tuned generator from the configuration it was trained with."""
    results = json.loads((run_dir / "results.json").read_text())
    ckpt_path = selected_checkpoint(run_dir) if checkpoint_path is None else checkpoint_path
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(str(ckpt.get("method", results.get("method", "m10"))), dim,
                        dict(results["cfg"]), tau_init=float(results["tau_init"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--representations", type=Path, required=True)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--ours", action="append", default=[],
                    help="name=<run root containing seed<k>/>; repeatable")
    ap.add_argument("--baseline", action="append", default=[],
                    help="name=<dir pattern with {seed}> holding predictions.npz; repeatable")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--k-samples", type=int, default=8,
                    help="samples per source cell for arms that draw them")
    ap.add_argument("--max-target", type=int, default=20000,
                    help="cap on the fixed target pool; the scoring size is the "
                         "smallest cloud any method produced, so leave this large "
                         "unless exact W2 gets too slow")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--common-support-manifest", type=Path,
                    help="Reuse the exact target arrays and per-target counts of an earlier scoring manifest.")
    ap.add_argument("--checkpoint-relative-path", type=Path,
                    help="Explicit checkpoint within each run (relative path), for the fixed-budget evaluation.")
    ap.add_argument("--export-predictions", type=Path,
                    help="Export the raw model predictions under <name>/seed<k> and return without scoring.")
    ap.add_argument("--json-only", action="store_true")
    ap.add_argument("--cloud-dir", type=Path,
                    help="optional new directory for the exact prediction and target arrays and the metric statistics")
    ap.add_argument("--noise-scale", type=float,
                    help="inference only: model arms draw their noise as usual and receive noise_scale * eps "
                         "(off when omitted)")
    ap.add_argument("--source-chunk", type=int,
                    help="inference only: evaluate each 512-source batch in chunks of this many sources "
                         "(memory; the noise draws are unchanged; off when omitted)")
    ap.add_argument("--additive-noise-scale", type=float,
                    help="inference only, Waddington-DiT arms: scale only the state-independent sigma*eps term "
                         "(0 keeps the stochastic-landscape noise inside the landscape only; off when omitted)")
    ap.add_argument("--energy-distance", action="store_true",
                    help="also report the unbiased energy distance on the same cut clouds (off by default)")
    ap.add_argument("--skip-missing-seeds", action="store_true",
                    help="--baseline arms only: leave out a seed whose predictions.npz does not exist (listed under "
                         "skipped_missing_seeds); every arm still needs one seed; off by default")
    ap.add_argument("--standardized-baseline", action="append", default=[],
                    help="name=<dir pattern with {seed}> holding predictions.npz whose arrays are already in this "
                         "scorer's train-standardized coordinates (the exact archived clouds of an earlier score), "
                         "with the archive's metric_mean / metric_std, which must equal this scorer's; the arrays are "
                         "used as they are (opt-in, off when omitted)")
    args = ap.parse_args()

    labels = [spec.split("=", 1)[0] for spec in args.ours + args.baseline + args.standardized_baseline]
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Provide at least one arm and a unique name for every arm")
    if args.cloud_dir is not None:
        if args.out.resolve() in {args.cloud_dir.resolve() / name for name in ("manifest.json", "evaluation_clouds.npz")}:
            raise ValueError("Result output conflicts with a reserved cloud artifact")
        args.cloud_dir.mkdir(parents=True, exist_ok=False)
    input_files = {}
    checkpoints = {}
    for spec in args.ours:
        name, root = spec.split("=", 1)
        for seed in args.seeds:
            run_dir = Path(root) / f"seed{seed}"
            key = f"{name}|seed{seed}"
            checkpoints[key] = (run_dir / args.checkpoint_relative_path
                                if args.checkpoint_relative_path else selected_checkpoint(run_dir))
            input_files[key + "|checkpoint"] = checkpoints[key]
            input_files[key + "|results"] = run_dir / "results.json"
    optional_summaries = {}
    if args.common_support_manifest:
        input_files['common_support_manifest'] = args.common_support_manifest
    skipped = []
    for spec in args.baseline:
        name, pattern = spec.split("=", 1)
        for seed in args.seeds:
            run_dir = Path(pattern.format(seed=seed))
            if args.skip_missing_seeds and not (run_dir / "predictions.npz").is_file():
                skipped.append({"arm": name, "seed": seed, "missing": str(run_dir / "predictions.npz")})
                continue
            input_files[f"{name}|seed{seed}|predictions"] = run_dir / "predictions.npz"
            summary_path = run_dir / "summary.json"
            optional_summaries[(name, seed)] = summary_path if summary_path.is_file() else None
            if optional_summaries[(name, seed)] is not None:
                input_files[f"{name}|seed{seed}|summary"] = optional_summaries[(name, seed)]
    for spec in args.standardized_baseline:
        name, pattern = spec.split("=", 1)
        for seed in args.seeds:
            input_files[f"{name}|seed{seed}|standardized_predictions"] = Path(pattern.format(seed=seed)) / "predictions.npz"
    evaluation_provenance = capture_exported_inputs(
        representations=args.representations, metadata=args.metadata,
        operation="evaluation", objective="fixed-pool population distances; historical training claims require separate reconciliation",
        resolved_config=vars(args), source_file=__file__, extra_inputs=input_files)

    device = torch.device(args.device)
    z = np.load(args.representations)["scvi128"].astype(np.float32)
    meta = pd.read_csv(args.metadata, sep="\t")
    if len(z) != len(meta):
        raise ValueError(f"representation/meta length mismatch: {len(z)} vs {len(meta)}")
    times = sorted(float(t) for t in meta["time"].astype(float).unique())
    source_t, target_times = times[0], times[1:]

    train_ids = np.where(meta["split"].astype(str).to_numpy() == "train")[0]
    mu = z[train_ids].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train_ids].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    std = lambda a: ((a - mu) / sd).astype(np.float32)  # noqa: E731

    source_ids = np.where(np.isclose(meta["time"].astype(float).to_numpy(), source_t)
                          & (meta["split"].astype(str).to_numpy() == "test"))[0]
    source = z[source_ids]
    targets = {t: std(z[target_pool(meta, t, args.max_target)]) for t in target_times}
    fixed_counts = {}
    if args.common_support_manifest:
        support = json.loads(args.common_support_manifest.read_text())
        if sorted(float(t) for t in support['targets']) != target_times:
            raise ValueError('Accepted support target times differ from this representation')
        stats = support['metric_statistics']
        with np.load(stats['archive']) as archive:
            np.testing.assert_array_equal(mu, archive[stats['mean_key']])
            np.testing.assert_array_equal(sd, archive[stats['std_key']])
        for time, item in support['targets'].items():
            t = float(time)
            with np.load(item['archive']) as archive:
                np.testing.assert_array_equal(targets[t], archive[item['key']])
            fixed_counts[t] = int(item['n_scored'])
            cut = subsample(targets[t], fixed_counts[t], f'target|{t}')
            if hashlib.sha256(np.ascontiguousarray(cut).tobytes()).hexdigest() != item['cut_sha256']:
                raise ValueError(f'Accepted target cut hash mismatch at {t}')

    # Pass 1: collect every cloud, so the cut size can be the smallest any arm
    # produced rather than a per-arm choice.
    clouds: dict[tuple[str, int, float], np.ndarray] = {}
    provenance: dict[str, object] = {}
    for spec in args.ours:
        name, root = spec.split("=", 1)
        for seed in args.seeds:
            run_dir = Path(root) / f"seed{seed}"
            model, results = load_our_model(run_dir, z.shape[1], device,
                                             checkpoint_path=checkpoints[f"{name}|seed{seed}"])
            if args.additive_noise_scale is not None:
                if not hasattr(model, "set_additive_noise_scale"):
                    raise ValueError(f"{name}: --additive-noise-scale needs a Waddington-DiT arm")
                model.set_additive_noise_scale(args.additive_noise_scale)
            if args.noise_scale is not None or args.source_chunk is not None:
                from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
                model = ScaledNoiseGenerator(model, 1.0 if args.noise_scale is None else args.noise_scale,
                                             source_chunk=args.source_chunk).eval()
            provenance[f"{name}|seed{seed}"] = {
                "representation_dir": results.get("representation_dir"),
                "encoder_provenance": results.get("encoder_provenance"),
                "run_dir": str(run_dir),
                **({"noise_scale": args.noise_scale} if args.noise_scale is not None else {}),
                **({"source_chunk": args.source_chunk} if args.source_chunk is not None else {}),
                **({"additive_noise_scale": args.additive_noise_scale}
                   if args.additive_noise_scale is not None else {}),
            }
            raw_predictions = {}
            for t in target_times:
                raw = predict(model, source, t - source_t, args.k_samples, device, seed)
                clouds[(name, seed, t)] = std(raw)
                if args.export_predictions:
                    raw_predictions[str(t)] = raw
            if args.export_predictions:
                export_dir = args.export_predictions / name / f'seed{seed}'
                export_dir.mkdir(parents=True, exist_ok=False)
                np.savez_compressed(export_dir / 'predictions.npz', **raw_predictions)
                write_results(export_dir / 'summary.json', {
                    'run_dir': str(run_dir), 'checkpoint': str(checkpoints[f'{name}|seed{seed}']),
                    'k_samples': args.k_samples, 'representation_dir': str(args.representations.parent),
                    'encoder_provenance': results.get('encoder_provenance'),
                    **({'noise_scale': args.noise_scale} if args.noise_scale is not None else {}),
                    **({'source_chunk': args.source_chunk} if args.source_chunk is not None else {}),
                    **({'additive_noise_scale': args.additive_noise_scale}
                       if args.additive_noise_scale is not None else {}),
                }, evaluation_provenance)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if args.export_predictions:
        if not args.ours or args.baseline or args.standardized_baseline:
            raise ValueError('Prediction export requires model arms and no cached baselines')
        return 0
    left_out = {(item["arm"], item["seed"]) for item in skipped}
    for spec in args.baseline:
        name, pattern = spec.split("=", 1)
        if all((name, seed) in left_out for seed in args.seeds):
            raise ValueError(f"{name}: no seed has predictions")
        for seed in args.seeds:
            if (name, seed) in left_out:
                continue
            run_dir = Path(pattern.format(seed=seed))
            preds = np.load(run_dir / "predictions.npz")
            summary_path = optional_summaries[(name, seed)]
            if summary_path is not None:
                summary = json.loads(summary_path.read_text())
                provenance[f"{name}|seed{seed}"] = {
                    "representation_dir": summary.get("representation_dir"),
                    "encoder_provenance": summary.get("encoder_provenance"),
                    "run_dir": str(run_dir),
                }
            for t in target_times:
                key = str(t)
                if key not in preds.files:
                    raise KeyError(f"{run_dir}: no prediction for target {key}")
                clouds[(name, seed, t)] = std(preds[key].astype(np.float32))

    for spec in args.standardized_baseline:
        name, pattern = spec.split("=", 1)
        for seed in args.seeds:
            run_dir = Path(pattern.format(seed=seed))
            with np.load(run_dir / "predictions.npz") as preds:
                if "metric_mean" not in preds.files or "metric_std" not in preds.files:
                    raise KeyError(f"{run_dir}: standardized predictions need metric_mean and metric_std")
                np.testing.assert_array_equal(preds["metric_mean"], mu)
                np.testing.assert_array_equal(preds["metric_std"], sd)
                for t in target_times:
                    key = str(t)
                    if key not in preds.files:
                        raise KeyError(f"{run_dir}: no prediction for target {key}")
                    clouds[(name, seed, t)] = preds[key].astype(np.float32)
            provenance[f"{name}|seed{seed}"] = {"run_dir": str(run_dir), "standardized_input": True}

    arms = ([s.split("=", 1)[0] for s in args.ours] + [s.split("=", 1)[0] for s in args.baseline]
            + [s.split("=", 1)[0] for s in args.standardized_baseline])

    cloud_export = None
    if args.cloud_dir is not None:
        arrays = {"metric_mean": mu, "metric_std": sd, "source_row_ids": source_ids}
        prediction_entries = []
        target_entries = []
        for index, ((arm, seed, target_time), cloud) in enumerate(clouds.items()):
            if not np.isfinite(cloud).all():
                raise ValueError("Cannot archive a nonfinite prediction cloud")
            key = f"prediction_{index}"
            arrays[key] = cloud
            prediction_entries.append({"key": key, "arm": arm, "seed": seed,
                                       "target_time": target_time, "shape": list(cloud.shape)})
        for index, (target_time, target) in enumerate(targets.items()):
            if not np.isfinite(target).all():
                raise ValueError("Cannot archive a nonfinite target cloud")
            key = f"target_{index}"
            ids_key = f"target_row_ids_{index}"
            arrays[key] = target
            arrays[ids_key] = target_pool(meta, target_time, args.max_target)
            target_entries.append({"key": key, "target_time": target_time,
                                   "row_ids_key": ids_key, "shape": list(target.shape)})
        cloud_path = args.cloud_dir / "evaluation_clouds.npz"
        np.savez_compressed(cloud_path, **arrays)
        cloud_export = {
            "artifact": fingerprint_file(cloud_path).model_dump(mode="json"),
            "coordinates": "train-standardized latent; raw model inputs are not transformed before inference",
            "standardization": "(raw - metric_mean) / metric_std; std floored elementwise at 1e-6",
            "prediction_entries": prediction_entries, "target_entries": target_entries,
            "source_row_ids_key": "source_row_ids", "stage": "complete clouds before common-size subsampling",
            "cut_rule": "existing subsample CRC32 tags: target|time and arm|seed|time",
        }
        cloud_manifest = args.cloud_dir / "manifest.json"
        write_results(cloud_manifest, cloud_export, evaluation_provenance)
        cloud_export["manifest"] = fingerprint_file(cloud_manifest).model_dump(mode="json")

    # Pass 2: score everything at one size per target.
    rows = []
    for t in target_times:
        sizes = [clouds[(a, s, t)].shape[0] for a in arms for s in args.seeds
                 if (a, s, t) in clouds]
        n_cut = fixed_counts.get(t, min(sizes + [targets[t].shape[0]]))
        if any(n < n_cut for n in sizes + [targets[t].shape[0]]):
            raise ValueError(f'An input cloud is smaller than the accepted support at {t}')
        target_cut = subsample(targets[t], n_cut, f"target|{t}")
        target_var = float(target_cut.var(axis=0).sum())
        for arm in arms:
            for seed in args.seeds:
                cloud = clouds.get((arm, seed, t))
                if cloud is None:
                    continue
                cut = subsample(cloud, n_cut, f"{arm}|{seed}|{t}")
                # Only the BranchSBM-protocol W2/MMD are reported here; the
                # exact W1 solves cost as much as the W2 ones and go unused.
                metrics = compute_branchsbm_style_metrics(
                    torch.from_numpy(cut), torch.from_numpy(target_cut),
                    seed=seed, skip_w1=True)
                rows.append({
                    "arm": arm, "seed": seed, "target_time": float(t),
                    "n_scored": int(n_cut),
                    "n_pred_available": int(cloud.shape[0]),
                    "w2": float(metrics["branchsbm_w2_full_mean"]),
                    "mmd": float(metrics["branchsbm_mmd_full_mean"]),
                    "w2_top2": float(metrics["branchsbm_w2_top2_mean"]),
                    "variance_ratio": float(cut.var(axis=0).sum() / target_var),
                })
                if args.energy_distance:
                    from cellworldmodel.benchmark.common_metrics import energy_distance_unbiased
                    rows[-1]["energy"] = energy_distance_unbiased(cut, target_cut)
                print(f"{arm} seed{seed} t={t}: n={n_cut} W2={rows[-1]['w2']:.4f} "
                      f"MMD={rows[-1]['mmd']:.4f} var_ratio={rows[-1]['variance_ratio']:.2f}",
                      flush=True)

    df = pd.DataFrame(rows)
    lines = ["| arm | avg W2 | avg MMD | avg W2(top2) | avg var ratio |", "|---|---|---|---|---|"]
    summary = {}
    columns = ["w2", "mmd", "w2_top2", "variance_ratio"] + (["energy"] if args.energy_distance else [])
    for arm, g in df.groupby("arm", sort=False):
        per_seed = g.groupby("seed")[columns].mean()
        cell = {}
        for col in columns:
            m = float(per_seed[col].mean())
            s = float(per_seed[col].std(ddof=1)) if len(per_seed) > 1 else 0.0
            cell[col] = {"mean": m, "std": s, "n_seeds": int(len(per_seed))}
        summary[arm] = cell
        lines.append(
            f"| {arm} | {cell['w2']['mean']:.4f}±{cell['w2']['std']:.4f} "
            f"| {cell['mmd']['mean']:.4f}±{cell['mmd']['std']:.4f} "
            f"| {cell['w2_top2']['mean']:.4f}±{cell['w2_top2']['std']:.4f} "
            f"| {cell['variance_ratio']['mean']:.2f} |")
    md = "\n".join(lines)
    print("\n" + md)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if cloud_export is not None:
        for path, field in ((cloud_path, "artifact"), (cloud_manifest, "manifest")):
            if fingerprint_file(path).sha256 != cloud_export[field]["sha256"]:
                raise ValueError("Archived clouds or their manifest changed during scoring")
    write_results(args.out, {
        "representations": str(args.representations),
        "encoder_provenance": read_encoder_provenance(args.representations.parent)["encoder"],
        "k_samples": int(args.k_samples),
        "arm_provenance": provenance,
        "rows": rows,
        "summary": summary,
        **({"cloud_export": cloud_export} if cloud_export is not None else {}),
        **({"skipped_missing_seeds": skipped} if skipped else {}),
    }, evaluation_provenance)
    if not args.json_only:
        args.out.with_suffix(".md").write_text(md + "\n")
    print(f"\nsaved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
