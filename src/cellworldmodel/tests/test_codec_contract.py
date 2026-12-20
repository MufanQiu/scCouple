"""Contract tests every codec must pass (foundation/codec.py), run on the test codec.

Each case builds a codec and synthetic linear counts over (a shuffled, partly foreign superset of) its vocabulary.
The trained encoders need their released checkpoints; the contract itself is checked here on ``ToyCodec``.
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from cellworldmodel.foundation import codec as codec_mod
from cellworldmodel.foundation.codec import (
    CodecSpec,
    ToyCodec,
    build_codec,
    codec_names,
    cross_encode,
    map_to_vocabulary,
    register_codec,
)

N_CELLS = 96


def _case_toy():
    return build_codec("toy")


def _case_toy_log1p():
    return build_codec("toy", input_space="log1p_cp10k", latent_dim=6, seed=3)


def _case_toy_wide():
    return ToyCodec(n_genes=400, latent_dim=24, seed=11)


CASES = {"toy": _case_toy, "toy-log1p": _case_toy_log1p, "toy-wide": _case_toy_wide}
_BUILT: dict[str, object] = {}


@pytest.fixture(params=sorted(CASES), scope="module")
def case(request):
    if request.param not in _BUILT:
        _BUILT[request.param] = CASES[request.param]()
    c = _BUILT[request.param]
    rng = np.random.default_rng(20261001)
    n_genes = len(c.genes)
    # Counts over the vocabulary plus 5 genes it does not know, in shuffled column order.  For a vocabulary of more
    # than 2000 genes a sparse profile (about 8% detected genes) resembles single-cell data.
    if n_genes > 2000:
        lam = rng.gamma(0.3, 2.0, n_genes) * (rng.random(n_genes) < 0.3)
        counts = rng.poisson(lam[None, :] * rng.uniform(0.5, 2.0, (N_CELLS, 1))).astype(np.float32)
    else:
        counts = rng.poisson(rng.gamma(2.0, 1.5, (N_CELLS, n_genes))).astype(np.float32) + 1.0
    extra = rng.poisson(3.0, (N_CELLS, 5)).astype(np.float32)
    genes = list(c.genes) + [f"NOT_A_GENE_{i}" for i in range(5)]
    x = np.concatenate([counts, extra], axis=1)
    order = rng.permutation(len(genes))
    x, genes = x[:, order], [genes[i] for i in order]
    values, mapped_genes = c.prepare_counts(x, genes)
    return c, values, list(mapped_genes), x, genes


def test_registry_lists_every_case_and_rejects_duplicates():
    assert {"scvi128", "toy", "n2n128", "mask128", "masksplit128", "n2nx128", "n2nxe128"} <= set(codec_names())
    with pytest.raises(ValueError):
        register_codec(CodecSpec(name="toy", description="duplicate", builder=ToyCodec))
    with pytest.raises(ValueError):
        build_codec("no-such-codec")


def test_declared_interface(case):
    c, *_ = case
    assert isinstance(c.name, str) and c.name
    assert isinstance(c.latent_dim, int) and c.latent_dim > 0
    assert len(c.genes) == len(set(c.genes)) > c.latent_dim
    assert c.input_space in codec_mod.INPUT_SPACES
    ident = c.identity()
    assert ident["codec"] == c.name and ident["latent_dim"] == c.latent_dim and ident["input_space"] == c.input_space


def test_shapes_dtype_and_finiteness(case):
    c, values, genes, *_ = case
    z = c.encode(values, genes)
    assert z.shape == (N_CELLS, c.latent_dim) and z.dtype == np.float32 and np.isfinite(z).all()
    p = c.decode(z)
    assert p.shape == (N_CELLS, len(c.genes)) and p.dtype == np.float32 and np.isfinite(p).all()


def test_determinism(case):
    c, values, genes, *_ = case
    z1, z2 = c.encode(values, genes), c.encode(values, genes)
    assert z1.tobytes() == z2.tobytes()
    assert c.decode(z1).tobytes() == c.decode(z1).tobytes()


def test_row_independence(case):
    """A row encoded alone equals the same row inside a batch (float32 GEMM rounding allowed), and batch order does
    not matter."""
    c, values, genes, *_ = case
    z = c.encode(values, genes)
    rows = values.tocsr() if sp.issparse(values) else np.asarray(values)
    for i in (0, 17, N_CELLS - 1):
        alone = c.encode(rows[i:i + 1], genes)
        np.testing.assert_allclose(alone[0], z[i], rtol=1e-5, atol=1e-5)
    perm = np.random.default_rng(5).permutation(N_CELLS)
    np.testing.assert_allclose(c.encode(rows[perm], genes)[np.argsort(perm)], z, rtol=1e-5, atol=1e-5)
    p = c.decode(z)
    np.testing.assert_allclose(c.decode(z[3:4])[0], p[3], rtol=1e-5, atol=1e-7)


def test_decoded_rows_are_proportions(case):
    c, values, genes, *_ = case
    p = c.decode(c.encode(values, genes))
    assert (p >= 0).all()
    np.testing.assert_allclose(p.sum(axis=1, dtype=np.float64), 1.0, atol=1e-5)


def test_gene_columns_are_matched_by_name(case):
    """Measured expression is matched to the vocabulary by name: permuting its columns (with their names) or
    appending unknown genes leaves the latent unchanged (duplicate-slot sums may round differently)."""
    c, values, genes, x, raw_genes = case
    z = c.encode(*c.prepare_counts(x, raw_genes))
    perm = np.random.default_rng(9).permutation(len(raw_genes))
    np.testing.assert_allclose(c.encode(*c.prepare_counts(x[:, perm], [raw_genes[i] for i in perm])), z,
                               rtol=1e-5, atol=1e-5)
    padded = np.concatenate([x, np.ones((x.shape[0], 2), np.float32)], axis=1)
    np.testing.assert_allclose(c.encode(*c.prepare_counts(padded, raw_genes + ["UNKNOWN_A", "UNKNOWN_B"])), z,
                               rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(c.encode(values, genes), z, rtol=1e-5, atol=1e-5)


def test_round_trip_preserves_cell_identity(case):
    """decode -> proportions x 1e4 -> encode returns each latent near itself: the nearest original of the round-trip
    latent is its own for at least 90% of rows and the mean displacement is under half the median distance between
    rows."""
    c, values, genes, *_ = case
    z = c.encode(values, genes)
    identity, ratio = 0.9, 0.5
    back = cross_encode(c, c, z)
    d = ((back[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    assert (d.argmin(axis=1) == np.arange(N_CELLS)).mean() >= identity
    pair = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    assert np.linalg.norm(back - z, axis=1).mean() < ratio * np.median(pair[np.triu_indices(N_CELLS, 1)])


def test_prepare_counts_declares_input_space(case):
    c, values, genes, x, raw_genes = case
    assert list(genes) == list(c.genes)
    mapped = map_to_vocabulary(x, raw_genes, c.gene_to_id, len(c.genes)).toarray()
    got = values.toarray() if sp.issparse(values) else np.asarray(values)
    if c.input_space == "counts":
        np.testing.assert_array_equal(got, mapped)
    else:
        cp10k = mapped / mapped.sum(axis=1, keepdims=True) * 1e4
        np.testing.assert_allclose(got, np.log1p(cp10k), rtol=1e-5, atol=1e-5)


def test_toy_round_trip_is_exact_up_to_the_pseudocount():
    c = ToyCodec(n_genes=50, latent_dim=5, seed=1, eps=1e-12)
    z = np.random.default_rng(0).standard_normal((20, 5)).astype(np.float32)
    np.testing.assert_allclose(cross_encode(c, c, z), z, atol=1e-4)


def test_cross_encode_between_input_spaces_agrees():
    counts_codec = ToyCodec(n_genes=60, latent_dim=4, seed=2, input_space="counts")
    log_codec = ToyCodec(n_genes=60, latent_dim=4, seed=2, input_space="log1p_cp10k")
    z = np.random.default_rng(1).standard_normal((15, 4)).astype(np.float32)
    np.testing.assert_allclose(cross_encode(counts_codec, log_codec, z), cross_encode(counts_codec, counts_codec, z),
                               rtol=1e-4, atol=1e-4)


def test_duplicate_source_genes_are_summed_in_linear_space():
    c = ToyCodec(genes=["A", "B", "C", "D"], latent_dim=2, seed=0)
    x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]], np.float32)
    mapped = map_to_vocabulary(x, ["A", "b", "C", "D", "a"], c.gene_to_id, 4).toarray()
    np.testing.assert_array_equal(mapped, [[6.0, 2.0, 3.0, 4.0]])
