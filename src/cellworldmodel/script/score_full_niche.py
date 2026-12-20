"""Score full niche adaptation with the population forecasting benchmark's helpers and the niche target set."""
import numpy as np
import torch

from cellworldmodel.provenance.writer import write_results


def score_full_niche(model, adapter, args, device, output, provenance):
    from experiments.forecasting.unified_evaluator import predict, subsample, target_pool
    from cellworldmodel.benchmark.common_metrics import compute_branchsbm_style_metrics
    from cellworldmodel.data.niche_context import NicheTransitionData

    data = NicheTransitionData(adapter.representation_dir, source_time=3.3,
                               target_time=5.25, label_column="cell_type", neighbors=16)
    source_ids = data.source_ids["test"]
    target_ids = target_pool(data.meta, 5.25, 20000)
    if len(target_ids) != 113 or not np.array_equal(target_ids, data.target_ids["test"]):
        raise ValueError("expected the 113-cell target support of the niche benchmark")
    model.eval()
    raw = predict(model, data.z[source_ids], 1.95, 8, device, args.seed)
    prediction = data.standardize(raw)
    target = data.standardize(data.z[target_ids])
    # Use the same temporal tag for every niche context mode: prediction cuts are paired across modes.
    cut = subsample(prediction, 113, f"temporal|{args.seed}|5.25")
    metrics = compute_branchsbm_style_metrics(torch.from_numpy(cut), torch.from_numpy(target),
                                             seed=args.seed, skip_w1=True)
    result = {"n": 113, "target_row_ids": target_ids.tolist(), "source_row_ids": source_ids.tolist(),
              "w2": metrics["branchsbm_w2_full_mean"], "mmd2": metrics["branchsbm_mmd_full_mean"],
              "variance_ratio": float(cut.var(0).sum() / target.var(0).sum()),
              "metric_return": metrics, "prediction_cut_tag": f"temporal|{args.seed}|5.25"}
    np.savez_compressed(output / "table2_clouds.npz", prediction=cut, target=target,
                        raw_prediction=raw, target_row_ids=target_ids, source_row_ids=source_ids)
    write_results(output / "niche_scores.json", {"table2_protocol": result,
        "context_manifest": getattr(model, "context_manifest", {"mode": "base"})}, provenance)
