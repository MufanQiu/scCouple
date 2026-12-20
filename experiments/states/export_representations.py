#!/usr/bin/env python
"""Gene mapping and encoding of the reference representation exports.

The reference exports of the evaluation studies (representations.npz, metadata.tsv, split_manifest.json) mapped each
study's genes onto the encoder vocabulary and encoded the mapped counts with the Stage-1 encoder.  The functions here
are those steps: the vocabulary mapping (upper-case symbol on the human_symbol / canonical_gene keys, duplicate slots
summed), the encoding with a VAE checkpoint, and the encoder identity written into every export.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from cellworldmodel.foundation.encoder_input import (
    input_transform_spec,
    transform_encoder_input,
    validate_linear_count_values,
)
from cellworldmodel.foundation.gene_space import build_gene_to_id
from cellworldmodel.foundation.vae_eval import load_vae_checkpoint


def _sha256(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def encoder_provenance(vae_checkpoint: Path, gene_vocab_path: Path, n_vocab_genes: int) -> dict:
    """Identity of the Stage-1 encoder that writes a representation directory.

    Recorded into every export's ``split_manifest.json`` so a later run can tell
    which encoder produced the coordinates it is training in. Two exports of the
    same benchmark differing only in this field are not comparable.
    """
    return {
        "vae_checkpoint": str(vae_checkpoint),
        "vae_sha256": _sha256(Path(vae_checkpoint)),
        "gene_vocab": str(gene_vocab_path),
        "gene_vocab_sha256": _sha256(Path(gene_vocab_path)),
        "n_vocab_genes": int(n_vocab_genes),
    }


def _dense_rows(x, rows: np.ndarray) -> np.ndarray:
    out = x[rows]
    if sp.issparse(out):
        out = out.toarray()
    return np.asarray(out, dtype=np.float32)


def expression_matrix(adata: ad.AnnData, expression_layer: str):
    if expression_layer == "X":
        return adata.X
    if expression_layer not in adata.layers:
        raise ValueError(f"requested expression layer {expression_layer!r} is absent")
    return adata.layers[expression_layer]


def _map_to_foundation_matrix(adata: ad.AnnData, gene_vocab: pd.DataFrame, *,
                              expression_layer: str, mapping_audit: dict | None = None) -> tuple[sp.csr_matrix, int]:
    gene_to_id = build_gene_to_id(gene_vocab)
    src_idx: list[int] = []
    dst_idx: list[int] = []
    for i, gene in enumerate(adata.var_names.astype(str)):
        j = gene_to_id.get(str(gene).upper())
        if j is not None:
            src_idx.append(i)
            dst_idx.append(j)
    selected = expression_matrix(adata, expression_layer)
    x = selected.tocsr() if sp.issparse(selected) else sp.csr_matrix(np.asarray(selected, dtype=np.float32))
    if mapping_audit is not None:
        unique_slots, slot_counts = np.unique(dst_idx, return_counts=True)
        mapping_audit.update({
            "source_columns": int(adata.n_vars), "mapped_source_columns": len(src_idx),
            "unique_target_slots": len(unique_slots),
            "colliding_target_slots": int(np.count_nonzero(slot_counts > 1)),
            "excess_source_columns_summed": len(src_idx) - len(unique_slots),
            "collision_handling": "unchanged CSR duplicate-slot sum",
        })
    if not src_idx:
        if mapping_audit is not None:
            mapping_audit["zero_mapped_rows"] = int(adata.n_obs)
        return sp.csr_matrix((adata.n_obs, len(gene_vocab)), dtype=np.float32), 0
    x_sub = x[:, np.asarray(src_idx)].tocoo()
    dst = np.asarray(dst_idx, dtype=np.int64)
    out = sp.csr_matrix(
        (x_sub.data.astype(np.float32, copy=False), (x_sub.row, dst[x_sub.col])),
        shape=(adata.n_obs, len(gene_vocab)),
        dtype=np.float32,
    )
    if mapping_audit is not None:
        mapping_audit["zero_mapped_rows"] = int(np.count_nonzero(np.asarray(out.sum(axis=1)).ravel() == 0))
    return out, len(src_idx)


def _encode_scvi128(
    x_vocab: sp.csr_matrix,
    *,
    vae_checkpoint: Path,
    batch_size: int,
    device: str,
    input_transform: str,
) -> np.ndarray:
    input_transform_spec(input_transform)  # Reject missing/unknown contracts before loading the VAE.
    if input_transform == "match-pretraining":
        validate_linear_count_values(x_vocab.data if sp.issparse(x_vocab) else np.asarray(x_vocab))
    dev = torch.device(device)
    loaded = load_vae_checkpoint(vae_checkpoint, dev)
    chunks = []
    for start in range(0, x_vocab.shape[0], batch_size):
        mapped = _dense_rows(x_vocab, np.arange(start, min(start + batch_size, x_vocab.shape[0])))
        xb = torch.from_numpy(transform_encoder_input(mapped, mode=input_transform)).to(dev)
        with torch.no_grad():
            z, _ = loaded.model.encode(xb, None)
        chunks.append(z.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)
