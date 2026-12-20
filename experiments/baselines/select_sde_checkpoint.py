#!/usr/bin/env python
"""Select a PRESCIENT or PI-SDE checkpoint on fixed validation rows, then export the test predictions.

Every saved checkpoint of a finished training run (``--checkpoint-steps``) predicts the validation snapshots of
``val.pt`` from a fixed sample of validation source cells; the checkpoint with the lowest mean Sinkhorn squared
transport cost (epsilon 0.05, 50 iterations; the earliest step wins a tie) is selected, and it then predicts every
later snapshot from all test source cells of ``test.pt``. Before that the script checks that the split data, the
training-completion record, the configuration and every candidate checkpoint belong together (sha256 of each file).
Writes ``selection.json``, ``predictions.npz`` and ``summary.json`` to ``--output-dir``.

The predictions use the helpers of ``experiments.baselines.sde_baseline_common``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cellworldmodel.benchmark.common_metrics import sinkhorn_w2
from cellworldmodel.provenance.writer import capture_exported_inputs, fingerprint_file, write_results
from experiments.baselines.sde_baseline_common import _predict_pisde, _predict_prescient


def run(args):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    steps = args.checkpoint_steps
    if steps != sorted(set(steps)) or not steps or min(steps) < 1:
        raise ValueError("Checkpoint steps must be a fixed sorted positive unique list")
    checkpoints = [args.config.parent / f"train.epoch_{step:06d}.pt" for step in steps]
    representation = args.representation_dir
    common = {"config": args.config, "validation_data": args.validation_data,
              "conversion_manifest": args.validation_data.parent / "manifest.json",
              "metric_standardization": representation / "metric_standardization.npz",
              "training_completion": args.training_completion,
              **{f"candidate|{step}": path for step, path in zip(steps, checkpoints)}}
    provenance = capture_exported_inputs(representations=representation / "representations.npz",
        metadata=representation / "metadata.tsv", operation="evaluation",
        objective=f"{args.framework}: predeclared checkpoint selection on fixed held-out validation rows",
        resolved_config={"args": vars(args), "space": "scvi128", "selection_split": "val",
                         "metric": {"function": "sinkhorn_w2", "quantity": "squared_transport_cost",
                                    "coordinates": args.validation_space, "epsilon": 0.05, "iterations": 50}},
        extra_inputs=common, source_file=__file__)
    completion = json.loads(args.training_completion.read_text())
    conversion = json.loads((args.validation_data.parent / "manifest.json").read_text())
    if (conversion["representation_array_key"] != "scvi128"
            or Path(conversion["outputs"]["val"]).resolve() != args.validation_data.resolve()
            or Path(conversion["outputs"]["test"]).resolve() != args.test_data.resolve()):
        raise ValueError("Selection data does not have the declared validation/test roles")
    for key in ("representations", "metadata"):
        if conversion["provenance"]["input_files"][key]["sha256"] != provenance.input_files[key].sha256:
            raise ValueError("Converted splits belong to a different source representation")
    if conversion["produced_files"]["val.pt"]["sha256"] != provenance.input_files["validation_data"].sha256:
        raise ValueError("Validation bytes differ from the source-bound conversion")
    training_roles = [role for role in ("train", "fate_train")
                      if Path(conversion["outputs"][role]).resolve() == Path(completion["train_data_path"]).resolve()]
    if len(training_roles) != 1:
        raise ValueError("Training did not consume a declared training export")
    training_file = Path(conversion["outputs"][training_roles[0]]).name
    if (completion["framework"] != args.framework or not completion["training_completed"]
            or completion["source_representations_sha256"] != provenance.input_files["representations"].sha256
            or completion["source_metadata_sha256"] != provenance.input_files["metadata"].sha256
            or completion["train_data_sha256"] != conversion["produced_files"][training_file]["sha256"]):
        raise ValueError("Completed training does not belong to this method and train split")
    recorded = {item["path"]: item["sha256"] for item in completion["artifacts"]}
    if recorded.get(str(args.config)) != provenance.input_files["config"].sha256:
        raise ValueError("Model configuration differs from the completed training")
    actual_config = torch.load(args.config, map_location="cpu", weights_only=False)
    training_seed = actual_config.get("seed")
    if not isinstance(training_seed, int) or isinstance(training_seed, bool):
        raise ValueError("The bound training configuration has no integer seed")
    if args.training_seed is not None and args.training_seed != training_seed:
        raise ValueError("Requested training seed differs from the bound model configuration")
    if completion["effective_config"]["seed"] != training_seed:
        raise ValueError("Training completion and model configuration disagree about seed")
    for step, checkpoint in zip(steps, checkpoints):
        if recorded.get(str(checkpoint)) != provenance.input_files[f"candidate|{step}"].sha256:
            raise ValueError("Candidate is not bound by the completed training record")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("epoch") != step or not payload.get("model_state_dict"):
            raise ValueError("Candidate checkpoint step or state is invalid")
        if any(not torch.isfinite(value).all() for value in payload["model_state_dict"].values()):
            raise ValueError("Candidate contains nonfinite model tensors")
    with np.load(representation / "metric_standardization.npz") as stats:
        mean = torch.from_numpy(stats["mean"].astype(np.float32).reshape(1, -1))
        std = torch.from_numpy(stats["std"].astype(np.float32).reshape(1, -1))
    predict = _predict_pisde if args.framework == "pisde" else _predict_prescient
    device = torch.device(args.device)
    scores = []
    for step, checkpoint in zip(steps, checkpoints):
        torch.manual_seed(args.validation_seed)
        np.random.seed(args.validation_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.validation_seed)
        rows, _ = predict(args.config, args.validation_data, eval_n=args.validation_cells,
                          ns=args.batch_size, seed=args.validation_seed, device=device,
                          checkpoint_path=checkpoint)
        target_scores = []
        for _, target_time, prediction, target in rows:
            if not torch.isfinite(prediction).all() or not torch.isfinite(target).all():
                raise ValueError("Nonfinite validation prediction or target")
            with torch.no_grad():
                compared_prediction = (prediction - mean) / std if args.validation_space == "standardized" else prediction
                compared_target = (target - mean) / std if args.validation_space == "standardized" else target
                value = sinkhorn_w2(compared_prediction, compared_target, epsilon=0.05, num_iters=50).item()
            target_scores.append({"time": float(target_time), "squared_transport_cost": float(value)})
        score = float(np.mean([row["squared_transport_cost"] for row in target_scores]))
        if not np.isfinite(score):
            raise ValueError("Nonfinite validation criterion")
        scores.append({"step": step, "checkpoint": str(checkpoint), "mean_squared_transport_cost": score, "targets": target_scores})
        print(json.dumps(scores[-1]), flush=True)
    selected = min(scores, key=lambda row: row["mean_squared_transport_cost"])
    selection = {"framework": args.framework,
                 "selection_rule": "minimum mean validation squared transport cost; earliest step wins an exact tie",
                 "validation_coordinates": args.validation_space,
                 "training_seed": training_seed,
                 "selected": selected, "candidates": scores, "test_data_used_for_selection": False,
                 "training_completion_sha256": provenance.input_files["training_completion"].sha256}
    selection_path = args.output_dir / "selection.json"
    write_results(selection_path, selection, provenance)

    test_provenance = capture_exported_inputs(representations=representation / "representations.npz",
        metadata=representation / "metadata.tsv", operation="evaluation",
        objective=f"{args.framework}: export all original test-source predictions after validation-only model selection",
        resolved_config={"args": vars(args), "space": "scvi128", "source_cells": "all original test source rows",
                         "training_seed": training_seed,
                         "selected_checkpoint": selected["checkpoint"], "test_scores_computed_here": False},
        extra_inputs={**common, "selection": selection_path, "test_data": args.test_data}, source_file=__file__)
    if conversion["produced_files"]["test.pt"]["sha256"] != test_provenance.input_files["test_data"].sha256:
        raise ValueError("Test bytes differ from the source-bound conversion")
    source_cells = len(torch.load(args.test_data, map_location="cpu", weights_only=False)["xp"][0])
    torch.manual_seed(args.test_seed)
    np.random.seed(args.test_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.test_seed)
    _, predictions = predict(args.config, args.test_data, eval_n=source_cells, ns=args.batch_size,
                             seed=args.test_seed, device=device, checkpoint_path=Path(selected["checkpoint"]))
    if any(len(values) != source_cells or not np.isfinite(values).all() for values in predictions.values()):
        raise ValueError("Test prediction rows or finiteness differ from the fixed source population")
    prediction_path = args.output_dir / "predictions.npz"
    np.savez_compressed(prediction_path, **predictions)
    write_results(args.output_dir / "summary.json", {
        "framework": args.framework, "selected_checkpoint": selected["checkpoint"], "selected_step": selected["step"],
        "selection": str(selection_path), "n_source": source_cells, "training_seed": training_seed,
        "prediction_seed": args.test_seed, "representation_dir": str(representation),
        "produced_files": {"predictions.npz": fingerprint_file(prediction_path).model_dump(mode="json")}}, test_provenance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--framework", choices=["pisde", "prescient"], required=True)
    for key in ("config", "validation-data", "test-data", "representation-dir", "training-completion", "output-dir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--checkpoint-steps", nargs="+", type=int, required=True)
    parser.add_argument("--validation-cells", type=int, default=512)
    parser.add_argument("--validation-seed", type=int, default=20260906)
    parser.add_argument("--validation-space", choices=["raw", "standardized"], default="standardized")
    parser.add_argument("--test-seed", type=int, default=0)
    parser.add_argument("--training-seed", type=int, default=None,
                        help="optional check; the reported seed is always the one in the model configuration")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
