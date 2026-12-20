"""Endpoint-sampling semantics on explicitly synthetic small catalogs."""
import numpy as np
import pandas as pd
import pytest

from cellworldmodel.foundation.transition_index import build_transition_index, FoundationTransitionIdSampler


def catalog(tmp_path):
    rows = []
    for leaf, times in (("short", [0., 2.]), ("long", [1., 2., 4., 7.])):
        for time in times:
            for _ in range(4):
                rows.append({"global_cell_id": len(rows), "foundation_split": "train",
                             "leaf_dataset": leaf, "timepoint": time})
    pd.DataFrame(rows).to_parquet(tmp_path / "cell_index.parquet", index=False)
    return build_transition_index(tmp_path).transitions


def test_endpoint_preserves_reference_and_dataset_probabilities(tmp_path):
    index = catalog(tmp_path)
    unchanged = index.copy(deep=True)
    sampler = FoundationTransitionIdSampler(tmp_path, index)
    probabilities = sampler.leaf_probs.copy()
    assert not np.array_equal(probabilities, [.5, .5])
    record = sampler.restrict_to_leaf_endpoints()
    pd.testing.assert_frame_equal(index, unchanged)
    np.testing.assert_array_equal(sampler.leaf_probs, probabilities)
    assert record["reference_transition_count"] == 7 and record["sampled_transition_count"] == 2
    assert record["leaf_probabilities"] == probabilities.tolist()
    rng = np.random.default_rng(7)
    observed = set()
    for _ in range(30):
        batch = sampler.sample(3, rng)
        observed.add(batch.leaf_dataset)
        assert (batch.source_t, batch.target_t) == ({"short": (0., 2.), "long": (1., 7.)}[batch.leaf_dataset])
        cells = sampler.cells.set_index("global_cell_id")
        assert (cells.loc[batch.source_ids, "timepoint"] == batch.source_t).all()
        assert (cells.loc[batch.target_ids, "timepoint"] == batch.target_t).all()
        assert len(set(batch.source_ids)) == len(set(batch.target_ids)) == 3
    assert observed == {"long", "short"}


@pytest.mark.parametrize("damage", ["missing", "duplicate", "wrong_horizon"])
def test_endpoint_rejects_invalid_reference(tmp_path, damage):
    index = catalog(tmp_path)
    if damage == "missing":
        index = index.iloc[1:].copy()
    elif damage == "duplicate":
        index = pd.concat([index, index.iloc[:1]], ignore_index=True)
    else:
        index.loc[index["delta"] == 6., "delta"] = 6.5
    sampler = FoundationTransitionIdSampler(tmp_path, index)
    with pytest.raises(ValueError):
        sampler.restrict_to_leaf_endpoints()


def test_endpoint_rejects_changing_policy_after_sampling(tmp_path):
    sampler = FoundationTransitionIdSampler(tmp_path, catalog(tmp_path))
    sampler.sample(3, np.random.default_rng(0))
    with pytest.raises(ValueError, match="before sampling"):
        sampler.restrict_to_leaf_endpoints()
