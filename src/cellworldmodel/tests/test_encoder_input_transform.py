from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from cellworldmodel.foundation.encoder_input import (
    input_transform_spec,
    normalize_mapped_expression,
    transform_encoder_input,
)
from cellworldmodel.foundation.expression_dataset import FoundationExpressionDataset


def original_arithmetic(x, target_sum=1e4):
    # The log1p CP10k arithmetic that FoundationExpressionDataset.load_cells applies, written out explicitly.
    sums = x.sum(axis=1, keepdims=True)
    scale = np.divide(target_sum, sums, out=np.zeros_like(sums), where=sums > 0)
    return np.log1p(x * scale).astype(np.float32, copy=False)


class EncoderInputTransformTests(unittest.TestCase):
    def assert_same_bytes(self, left, right):
        self.assertEqual(left.dtype, right.dtype)
        self.assertEqual(left.shape, right.shape)
        self.assertEqual(left.tobytes(), right.tobytes())

    def test_count_and_normed_count_batches_match_original_bitwise(self):
        counts = np.random.default_rng(42).poisson(3., (17, 41)).astype(np.float32)
        counts[0] = 0
        scaled = counts * np.linspace(.1, 4., len(counts), dtype=np.float32)[:, None]
        for x in (counts, scaled, counts[:, ::-1], counts.astype(np.float64)):
            for target_sum in (1e4, 1234.5):
                self.assert_same_bytes(original_arithmetic(x, target_sum),
                                       normalize_mapped_expression(x, target_sum=target_sum))

    def test_zero_and_negative_inputs_preserve_original_contract(self):
        x = np.array([[0., 0.], [-3., -2.], [-2., 2.], [-1., 2.]], dtype=np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = original_arithmetic(x)
            actual = normalize_mapped_expression(x)
        self.assert_same_bytes(expected, actual)
        self.assertTrue(np.isnan(actual[-1, 0]))
        np.testing.assert_array_equal(actual[:3], np.zeros_like(actual[:3]))

    def test_legacy_returns_identical_input_and_mode_must_be_explicit(self):
        x = np.array([[0., 1., 2.]], dtype=np.float32)
        self.assertIs(transform_encoder_input(x, mode="legacy-as-is"), x)
        self.assert_same_bytes(transform_encoder_input(x, mode="match-pretraining"), original_arithmetic(x))
        with self.assertRaises(TypeError):
            transform_encoder_input(x)
        with self.assertRaises(ValueError):
            transform_encoder_input(x, mode="default")
        self.assertEqual(input_transform_spec("match-pretraining")["target_sum"], 1e4)
        for bad in (np.array([[-1., 2.]], dtype=np.float32), np.array([[np.nan, 1.]], dtype=np.float32)):
            with self.assertRaisesRegex(ValueError, "finite, nonnegative"):
                transform_encoder_input(bad, mode="match-pretraining")
            self.assertIs(transform_encoder_input(bad, mode="legacy-as-is"), bad)

    def test_foundation_mapping_order_duplicates_and_raw_mode_are_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "source.h5ad"
            values = np.array([[1., 2., 99., 1000.], [0., 0., 0., 2000.], [4., 3., 88., 3000.]], dtype=np.float32)
            with h5py.File(path, "w") as handle:
                handle.create_dataset("X", data=values)
                var = handle.create_group("var")
                var.create_dataset("gene_name", data=[b"B", b"A", b"A", b"unmapped"])
            pd.DataFrame({"canonical_gene": ["A", "B"]}).to_parquet(root / "gene_vocab.parquet")
            pd.DataFrame({"global_cell_id": [10, 11, 12], "h5ad_path": str(path),
                          "local_cell_index": [0, 1, 2], "leaf_dataset": "fixture",
                          "timepoint": [0., 0., 1.], "foundation_split": "train"}).to_parquet(root / "cell_index.parquet")
            data = FoundationExpressionDataset(root)
            raw = data.load_cells([10, 11, 12], normalize_log1p=False)
            mapped = np.array([[2., 1.], [0., 0.], [3., 4.]], dtype=np.float32)
            self.assert_same_bytes(raw.x, mapped)
            self.assert_same_bytes(data.load_cells([10, 11, 12]).x, original_arithmetic(mapped))
            self.assertEqual(data.load_cells([10, 11, 12]).cell_ids.tolist(), [10, 11, 12])


if __name__ == "__main__":
    unittest.main()
