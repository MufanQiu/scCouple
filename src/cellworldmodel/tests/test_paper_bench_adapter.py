from pathlib import Path

import numpy as np
import pandas as pd

from cellworldmodel.benchmark.paper_bench_adapter import PaperBenchScVI128Adapter


def test_paper_bench_adapter_accepts_representation_root_override(
    tmp_path: Path,
    monkeypatch,
):
    dataset_dir = tmp_path / "weinreb"
    dataset_dir.mkdir()
    (dataset_dir / "split_manifest.json").write_text('{"representation_is_native_space": true}')
    np.savez_compressed(
        dataset_dir / "representations.npz",
        scvi128=np.arange(16, dtype=np.float32).reshape(4, 4),
    )
    pd.DataFrame(
        {
            "time": [2.0, 2.0, 6.0, 6.0],
            "split": ["train", "test", "train", "test"],
            "cell_type": ["a", "a", "b", "b"],
        }
    ).to_csv(dataset_dir / "metadata.tsv", sep="\t", index=False)
    monkeypatch.setenv("CWM_PAPER_BENCH_REPRESENTATION_ROOT", str(tmp_path))

    adapter = PaperBenchScVI128Adapter("weinreb", seed=42)

    assert adapter.dim == 4
    assert adapter.timepoints == [2.0, 6.0]
    assert adapter.train_src_idx.tolist() == [0]
    assert adapter.test_src_idx.tolist() == [1]


def test_paper_bench_adapter_opt_in_metric_standardization(
    tmp_path: Path,
    monkeypatch,
):
    dataset_dir = tmp_path / "weinreb"
    dataset_dir.mkdir()
    (dataset_dir / "split_manifest.json").write_text('{"representation_is_native_space": true}')
    np.savez_compressed(
        dataset_dir / "representations.npz",
        scvi128=np.asarray(
            [
                [1.0, 10.0],
                [3.0, 14.0],
                [5.0, 18.0],
                [7.0, 22.0],
            ],
            dtype=np.float32,
        ),
    )
    pd.DataFrame(
        {
            "time": [2.0, 2.0, 6.0, 6.0],
            "split": ["train", "train", "test", "test"],
            "cell_type": ["a", "a", "b", "b"],
        }
    ).to_csv(dataset_dir / "metadata.tsv", sep="\t", index=False)
    monkeypatch.setenv("CWM_PAPER_BENCH_REPRESENTATION_ROOT", str(tmp_path))
    monkeypatch.setenv("CWM_PAPER_BENCH_STANDARDIZE_METRICS", "1")

    adapter = PaperBenchScVI128Adapter("weinreb", seed=42)
    transformed = adapter.transform_for_metrics(
        np.asarray([[1.0, 10.0], [3.0, 14.0]], dtype=np.float32)
    )

    assert np.allclose(transformed.mean(axis=0), 0.0)
    assert np.allclose(transformed.std(axis=0), 1.0)
