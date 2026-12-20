"""The opt-in codec path of the corpus latent cache reproduces the default VAE path bitwise (scvi128 on a tiny
random checkpoint of the same architecture), and the default manifest gains no keys."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from cellworldmodel.foundation.latent_cache import LatentCacheConfig, LatentCacheWriter, write_latent_cache
from cellworldmodel.foundation.vae_registry import build_foundation_vae

N_GENES, LATENT = 24, 6


def _fixture(root: Path):
    rng = np.random.default_rng(0)
    genes = [f"Gene{i}" for i in range(N_GENES)]
    pd.DataFrame({"canonical_gene": genes, "human_symbol": [g.upper() + "H" for g in genes]}).to_parquet(
        root / "gene_vocab.parquet")
    values = rng.poisson(2.0, (37, N_GENES + 3)).astype(np.float32)
    path = root / "leaf.h5ad"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("X", data=values)
        var = handle.create_group("var")
        var.create_dataset("gene_name", data=[g.encode() for g in genes[::-1]] + [b"x1", b"x2", b"x3"])
    split = np.where(np.arange(37) < 25, "train", "val")
    pd.DataFrame({"global_cell_id": np.arange(100, 137), "h5ad_path": str(path), "local_cell_index": np.arange(37),
                  "leaf_dataset": "leaf", "top_dataset": "top", "timepoint": 1.0, "cell_type": "c",
                  "foundation_split": split}).to_parquet(root / "cell_index.parquet")
    torch.manual_seed(0)
    model = build_foundation_vae("strict_scvi1024", n_genes=N_GENES, latent_dim=LATENT, n_batches=0)
    ckpt = root / "vae.pt"
    torch.save({"model_state_dict": model.state_dict(),
                "config": {"n_genes": N_GENES, "latent_dim": LATENT, "architecture": "strict_scvi1024",
                           "leaf_to_id": {}, "encoder_uses_batch": False}}, ckpt)
    return ckpt


def test_scvi128_codec_cache_equals_default_cache_bitwise(tmp_path):
    ckpt = _fixture(tmp_path)
    base = dict(checkpoint=str(ckpt), catalog_dir=str(tmp_path), splits=("train", "val"), batch_size=8,
                shard_size=10, device="cpu")
    default = write_latent_cache(LatentCacheConfig(output_dir=str(tmp_path / "default"), **base))
    coded = write_latent_cache(LatentCacheConfig(
        output_dir=str(tmp_path / "codec"), codec="scvi128",
        codec_options=(("gene_vocab", str(tmp_path / "gene_vocab.parquet")),), **base))
    assert default["n_shards"] == coded["n_shards"] == 5
    for shard in sorted((tmp_path / "default").glob("*/shard_*.npy")):
        other = tmp_path / "codec" / shard.relative_to(tmp_path / "default")
        assert np.load(shard).tobytes() == np.load(other).tobytes()
    assert pd.read_parquet(tmp_path / "default/index.parquet").equals(pd.read_parquet(tmp_path / "codec/index.parquet"))
    manifest = json.loads((tmp_path / "default/manifest.json").read_text())
    assert "codec" not in manifest["config"] and "codec_options" not in manifest["config"]
    assert "checkpoint_config" in manifest and "codec" not in manifest
    coded_manifest = json.loads((tmp_path / "codec/manifest.json").read_text())
    assert coded_manifest["codec"]["codec"] == "scvi128" and coded_manifest["latent_dim"] == LATENT


def test_toy_codec_cache_has_the_codec_dimension(tmp_path):
    ckpt = _fixture(tmp_path)
    writer = LatentCacheWriter(LatentCacheConfig(
        checkpoint=str(ckpt), catalog_dir=str(tmp_path), output_dir=str(tmp_path / "toy"), splits=("train",),
        batch_size=8, shard_size=50, device="cpu", codec="toy",
        codec_options=(("gene_vocab", str(tmp_path / "gene_vocab.parquet")), ("latent_dim", "3"))))
    manifest = writer.write()
    assert manifest["latent_dim"] == 3
    z = np.load(tmp_path / "toy/train/shard_000000.npy")
    assert z.shape == (25, 3) and np.isfinite(z).all()
