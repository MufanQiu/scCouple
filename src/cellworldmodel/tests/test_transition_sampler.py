import numpy as np

from cellworldmodel.training.transition_sampler import TimepointTransitionSampler


class DummyAdapter:
    def __init__(self):
        self.coords_by_t = {
            0.0: np.arange(30, dtype=np.float32).reshape(10, 3),
            1.0: np.arange(60, dtype=np.float32).reshape(20, 3),
            2.0: np.arange(90, dtype=np.float32).reshape(30, 3),
        }
        self.timepoints = [0.0, 1.0, 2.0]
        self.dim = 3


def test_sampler_batch_shapes_and_transition_metadata():
    sampler = TimepointTransitionSampler(DummyAdapter(), split_seed=123)
    rng = np.random.default_rng(5)
    batch = sampler.sample_train_batch(batch_size=4, rng=rng)
    assert batch.source.shape == (4, 3)
    assert batch.target.shape == (4, 3)
    assert batch.target_t > batch.source_t
    assert batch.delta == batch.target_t - batch.source_t


def test_sampler_reference_target_uses_train_split():
    sampler = TimepointTransitionSampler(DummyAdapter(), split_seed=123, reference_target_times=[1.0, 2.0])
    ref = sampler.reference_target(split="train")
    expected = len(sampler.splits[1.0].train) + len(sampler.splits[2.0].train)
    assert ref.shape == (expected, 3)


def test_endpoint_probability_targets_endpoint_pair():
    sampler = TimepointTransitionSampler(DummyAdapter(), split_seed=123, endpoint_prob=0.5)
    assert sampler.endpoint_pair == (0.0, 2.0)
    endpoint_idx = sampler.pairs.index((0.0, 2.0))
    assert sampler.pair_probs[endpoint_idx] == 0.5


def test_sampler_uses_full_population_mass_ratio_not_batch_size():
    sampler = TimepointTransitionSampler(
        DummyAdapter(),
        split_seed=123,
        pairs=[(0.0, 2.0)],
        population_mass_by_t={0.0: 10.0, 2.0: 30.0},
    )
    batch_small = sampler.sample_train_batch(batch_size=2, rng=np.random.default_rng(1))
    batch_large = sampler.sample_train_batch(batch_size=7, rng=np.random.default_rng(2))
    assert batch_small.target_mass_ratio == 3.0
    assert batch_large.target_mass_ratio == 3.0


def test_training_fraction_preserves_heldout_and_pairs_and_matches_arms():
    adapter = DummyAdapter()
    scratch = TimepointTransitionSampler(adapter, split_seed=42)
    temporal = TimepointTransitionSampler(adapter, split_seed=42)
    original = dict(scratch.splits)
    before_torch_rng = __import__('torch').get_rng_state().clone()
    a = scratch.subsample_training(.25, benchmark='toy', seed=1)
    b = temporal.subsample_training(.25, benchmark='toy', seed=1)
    assert a == b
    assert __import__('torch').equal(before_torch_rng, __import__('torch').get_rng_state())
    assert scratch.pairs == temporal.pairs
    for t, split in scratch.splits.items():
        assert split.val is original[t].val and split.test is original[t].test
        assert len(split.train) == max(1, int(len(original[t].train) * .25))
        assert set(split.train).issubset(original[t].train)
        for _ in range(20):
            indices = scratch.sample_indices(t, 'train', 32, np.random.default_rng(2))
            assert set(indices).issubset(split.train)
    another = TimepointTransitionSampler(adapter, split_seed=42)
    assert another.subsample_training(.25, benchmark='toy', seed=2) != a


def test_full_training_fraction_preserves_indices_and_draws():
    a = TimepointTransitionSampler(DummyAdapter(), split_seed=42)
    b = TimepointTransitionSampler(DummyAdapter(), split_seed=42)
    original = dict(a.splits)
    a.subsample_training(1., benchmark='toy', seed=2)
    for t in a.splits:
        assert a.splits[t] is original[t]
    ra, rb = np.random.default_rng(7), np.random.default_rng(7)
    for _ in range(10):
        x, y = a.sample_train_batch(8, ra), b.sample_train_batch(8, rb)
        np.testing.assert_array_equal(x.source.numpy(), y.source.numpy())
        np.testing.assert_array_equal(x.target.numpy(), y.target.numpy())
