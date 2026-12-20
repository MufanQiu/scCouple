"""Codecs: the encoder/decoder pairs between gene expression and the latent cell-state space in which the generator
and the downstream tasks work.

Encoders compared in the paper sit behind a registry with one shared contract test suite
(tests/test_codec_contract.py); a new variant is a subclass of ``Codec`` plus one ``register_codec`` call.

Contract of every codec:

    name, latent_dim, genes          genes = the decoder's output vocabulary (gene symbols, in output order)
    input_space                      "counts" (non-negative linear expression; the codec normalizes it itself)
                                     or "log1p_cp10k" (log1p of counts per 10,000 over the codec's vocabulary)
    encode(expression, genes, batch=None) -> float32 [n, latent_dim]
                                     expression: cells x len(genes) in ``input_space`` (numpy or scipy sparse);
                                     columns are matched to the codec's vocabulary by gene symbol
    decode(latent, batch=None) -> float32 [n, len(self.genes)]   per-gene proportions, every row sums to 1
    identity() -> dict               what produced a representation (checkpoint and vocabulary hashes)

Encoding is deterministic and row-independent: a row encoded alone equals the same row encoded in a batch (the
contract test allows float32 GEMM rounding between batch shapes).  Nothing in the core calls a codec unless asked:
every existing path keeps its own encoder code; ``Scvi128Codec`` reproduces it (same mapping, normalization, batch
size and network calls).

``cross_encode`` maps a latent of one codec into another: decode -> proportions x 1e4 -> mapped onto the target
vocabulary in linear space -> the target's input space -> target encode.  With ``scvi128`` as the target this is
decode -> proportions x 1e4 -> log1p (CP10k over the mapped vocabulary, which re-normalizes rows that already sum to
1e4) -> the scvi128 encoder: how a model that predicts in another latent space is compared in the scVI-128 space.
"""
from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import scipy.sparse as sp

from cellworldmodel.foundation.encoder_input import FOUNDATION_TARGET_SUM, normalize_mapped_expression

INPUT_SPACES = ("counts", "log1p_cp10k")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def gene_list_sha256(genes: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(str(g) for g in genes).encode()).hexdigest()


def map_to_vocabulary(expression, genes: Sequence[str], gene_to_id: dict[str, int], n_vocab: int,
                      audit: dict | None = None) -> sp.csr_matrix:
    """Columns of ``expression`` onto vocabulary slots by upper-case symbol; several source columns on one slot are
    summed (the CSR duplicate-slot sum of the representation export, ``experiments/states/export_representations.py``,
    reproduced operation for operation so the float32 sums are the same bits)."""
    genes = [str(g) for g in genes]
    if expression.shape[1] != len(genes):
        raise ValueError(f"expression has {expression.shape[1]} columns but {len(genes)} gene names")
    src_idx: list[int] = []
    dst_idx: list[int] = []
    for i, gene in enumerate(genes):
        j = gene_to_id.get(gene.upper())
        if j is not None:
            src_idx.append(i)
            dst_idx.append(j)
    x = expression.tocsr() if sp.issparse(expression) else sp.csr_matrix(np.asarray(expression, dtype=np.float32))
    if audit is not None:
        unique_slots, slot_counts = np.unique(dst_idx, return_counts=True)
        audit.update({"source_columns": len(genes), "mapped_source_columns": len(src_idx),
                      "unique_target_slots": int(len(unique_slots)),
                      "colliding_target_slots": int(np.count_nonzero(slot_counts > 1)),
                      "collision_handling": "CSR duplicate-slot sum"})
    if not src_idx:
        return sp.csr_matrix((expression.shape[0], n_vocab), dtype=np.float32)
    x_sub = x[:, np.asarray(src_idx)].tocoo()
    dst = np.asarray(dst_idx, dtype=np.int64)
    return sp.csr_matrix((x_sub.data.astype(np.float32, copy=False), (x_sub.row, dst[x_sub.col])),
                         shape=(expression.shape[0], n_vocab), dtype=np.float32)


def dense_rows(x, rows: np.ndarray) -> np.ndarray:
    out = x[rows]
    if sp.issparse(out):
        out = out.toarray()
    return np.asarray(out, dtype=np.float32)


def proportions_from_log1p_mean(x_hat: np.ndarray) -> np.ndarray:
    """Decoder output in log1p space -> proportions: clip(expm1(x), 0) normalized per row."""
    lin = np.clip(np.expm1(np.asarray(x_hat, dtype=np.float64)), 0.0, None)
    sums = lin.sum(axis=1, keepdims=True)
    if np.any(sums <= 0) or not np.isfinite(sums).all():
        raise ValueError("decoded rows with no positive mass cannot be turned into proportions")
    return (lin / sums).astype(np.float32)


class Codec(ABC):
    """Base class; subclasses set name, latent_dim, genes and input_space and implement encode / decode."""

    name: str
    latent_dim: int
    genes: tuple[str, ...]
    input_space: str

    @abstractmethod
    def encode(self, expression, genes: Sequence[str], batch=None) -> np.ndarray:
        ...

    @abstractmethod
    def decode(self, latent: np.ndarray, batch=None) -> np.ndarray:
        ...

    @abstractmethod
    def identity(self) -> dict:
        ...

    @property
    def gene_to_id(self) -> dict[str, int]:
        lookup = getattr(self, "_gene_to_id", None)
        if lookup is None:
            lookup = {}
            for i, gene in enumerate(self.genes):
                lookup.setdefault(str(gene).upper(), i)
            self._gene_to_id = lookup
        return lookup

    @gene_to_id.setter
    def gene_to_id(self, value: dict[str, int]) -> None:
        self._gene_to_id = dict(value)

    @property
    def exact_gene_to_id(self) -> dict[str, int]:
        lookup = getattr(self, "_exact_gene_to_id", None)
        if lookup is None:
            lookup = dict(self.gene_to_id)
            own: dict[str, int] = {}
            for i, gene in enumerate(self.genes):
                own.setdefault(str(gene).upper(), i)
            lookup.update(own)
            self._exact_gene_to_id = lookup
        return lookup

    def map_counts(self, expression, genes: Sequence[str], audit: dict | None = None,
                   exact: bool = False) -> sp.csr_matrix:
        """Columns onto the vocabulary.  Columns that already are the vocabulary, in order, are taken as they are
        (the corpus catalog and decoded profiles).  Any other gene list goes through ``map_to_vocabulary`` with the
        codec's lookup for measured data (``gene_to_id``; for scvi128 the alias policy of the representation exports,
        under which 38 vocabulary symbols resolve to another row through an earlier row's human symbol) or, with
        ``exact``, with the vocabulary's own symbols taking precedence (profiles that another codec decoded over these
        genes)."""
        if len(genes) == len(self.genes) and tuple(str(g) for g in genes) == self.genes:
            x = expression.tocsr() if sp.issparse(expression) else sp.csr_matrix(np.asarray(expression, dtype=np.float32))
            return x if x.dtype == np.float32 else x.astype(np.float32)
        lookup = self.exact_gene_to_id if exact else self.gene_to_id
        return map_to_vocabulary(expression, genes, lookup, len(self.genes), audit)

    def prepare_counts(self, counts, genes: Sequence[str], exact: bool = False):
        """Linear expression with any gene columns -> (values in this codec's input space, self.genes): columns are
        mapped (and duplicate slots summed) in linear space first, then the declared normalization is applied."""
        mapped = self.map_counts(counts, genes, exact=exact)
        if self.input_space == "counts":
            return mapped, self.genes
        return normalize_mapped_expression(mapped.toarray().astype(np.float32)), self.genes


@dataclass(frozen=True)
class CodecSpec:
    name: str
    description: str
    builder: Callable[..., Codec]
    default_kwargs: dict = field(default_factory=dict)

    def build(self, **overrides) -> Codec:
        kwargs = dict(self.default_kwargs)
        kwargs.update(overrides)
        return self.builder(**kwargs)


CODECS: dict[str, CodecSpec] = {}


def register_codec(spec: CodecSpec) -> None:
    if spec.name in CODECS:
        raise ValueError(f"Duplicate codec: {spec.name}")
    CODECS[spec.name] = spec


def get_codec_spec(name: str) -> CodecSpec:
    try:
        return CODECS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown codec={name!r}; expected one of {sorted(CODECS)}") from exc


def codec_names() -> list[str]:
    return sorted(CODECS)


def build_codec(name: str, **overrides) -> Codec:
    return get_codec_spec(name).build(**overrides)


def cross_encode(source: Codec, target: Codec, latent: np.ndarray, *, batch_size: int = 512,
                 target_sum: float = FOUNDATION_TARGET_SUM) -> np.ndarray:
    """Latent of ``source`` -> latent of ``target``: decode, proportions x target_sum, the target's input space,
    encode.  Chunked so that n x len(genes) is never held at once."""
    latent = np.asarray(latent, dtype=np.float32)
    if latent.ndim != 2 or latent.shape[1] != source.latent_dim:
        raise ValueError(f"expected [n, {source.latent_dim}] latents of {source.name}, got {latent.shape}")
    chunks = []
    for start in range(0, len(latent), int(batch_size)):
        proportions = source.decode(latent[start:start + int(batch_size)])
        linear = proportions.astype(np.float32) * np.float32(target_sum)
        values, genes = target.prepare_counts(linear, source.genes, exact=True)
        chunks.append(target.encode(values, genes))
    if not chunks:
        return np.zeros((0, target.latent_dim), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


# ------------------------------------------------------------------------------------------------ scvi128


class Scvi128Codec(Codec):
    """The scVI-style reference encoder (strict Gaussian VAE on log1p CP10k, 128-d latent).

    encode = vocabulary mapping (gene_vocab.parquet, upper-case symbol or human alias, duplicate slots summed) ->
    log1p CP10k over the mapped vocabulary (encoder_input.normalize_mapped_expression) -> posterior mean, in
    chunks of ``batch_size`` rows with no batch covariate; this is the arithmetic of the representation exports
    and of the corpus latent cache.  decode = null-covariate decoder mean in log1p space
    -> clip(expm1(.), 0) normalized per row.  The decoder is a Gaussian mean in log1p space, so these proportions
    are a deterministic summary, not the expected count proportions of a count likelihood."""

    input_space = "counts"

    def __init__(self, *, checkpoint: str, gene_vocab: str, device: str = "cpu", batch_size: int = 512,
                 name: str = "scvi128") -> None:
        import pandas as pd
        import torch

        from cellworldmodel.foundation.gene_space import build_gene_to_id
        from cellworldmodel.foundation.vae_eval import load_vae_checkpoint

        self.name = name
        self.checkpoint = str(checkpoint)
        self.gene_vocab_path = str(gene_vocab)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        vocab = pd.read_parquet(gene_vocab)
        self.gene_to_id = build_gene_to_id(vocab)
        self.genes = tuple(str(g) for g in vocab["canonical_gene"].astype(str))
        self.loaded = load_vae_checkpoint(checkpoint, self.device)
        cfg = self.loaded.config
        if int(cfg["n_genes"]) != len(self.genes):
            raise ValueError(f"checkpoint has {cfg['n_genes']} genes, vocabulary {len(self.genes)}")
        if bool(cfg.get("encoder_uses_batch", bool(self.loaded.leaf_to_id))):
            raise ValueError("Scvi128Codec expects an encoder without a batch covariate")
        self.latent_dim = int(cfg["latent_dim"])
        self._torch = torch

    def encode_mapped(self, x_vocab) -> np.ndarray:
        """Mapped linear expression over self.genes -> latent (the encoding loop of the representation exports)."""
        torch = self._torch
        chunks = []
        for start in range(0, x_vocab.shape[0], self.batch_size):
            mapped = dense_rows(x_vocab, np.arange(start, min(start + self.batch_size, x_vocab.shape[0])))
            if not np.isfinite(mapped).all() or np.any(mapped < 0):
                raise ValueError("scvi128 encode requires finite, non-negative linear expression")
            xb = torch.from_numpy(normalize_mapped_expression(mapped)).to(self.device)
            with torch.no_grad():
                z, _ = self.loaded.model.encode(xb, None)
            chunks.append(z.detach().cpu().numpy().astype(np.float32))
        if not chunks:
            return np.zeros((0, self.latent_dim), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def encode(self, expression, genes: Sequence[str], batch=None) -> np.ndarray:
        if batch is not None:
            raise ValueError("scvi128 encodes without a batch covariate (strict encoder); pass batch=None")
        return self.encode_mapped(self.map_counts(expression, genes))

    def decode(self, latent: np.ndarray, batch=None) -> np.ndarray:
        if batch is not None:
            raise ValueError("scvi128 decodes with the null covariate only; pass batch=None")
        torch = self._torch
        latent = np.asarray(latent, dtype=np.float32)
        chunks = []
        for start in range(0, len(latent), self.batch_size):
            zb = torch.from_numpy(np.ascontiguousarray(latent[start:start + self.batch_size])).to(self.device)
            with torch.no_grad():
                x_hat = self.loaded.model.decode(zb, None)
            chunks.append(proportions_from_log1p_mean(x_hat.detach().cpu().numpy()))
        if not chunks:
            return np.zeros((0, len(self.genes)), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def identity(self) -> dict:
        return {"codec": self.name, "latent_dim": self.latent_dim, "input_space": self.input_space,
                "vae_checkpoint": self.checkpoint, "vae_sha256": file_sha256(self.checkpoint),
                "gene_vocab": self.gene_vocab_path, "gene_vocab_sha256": file_sha256(self.gene_vocab_path),
                "n_vocab_genes": len(self.genes), "architecture": self.loaded.config.get("architecture"),
                "encode": "vocabulary map -> log1p CP10k over the mapped vocabulary -> posterior mean, "
                          f"chunks of {self.batch_size} rows, no batch covariate",
                "decode": "null-covariate decoder mean (log1p) -> clip(expm1, 0) / row sum",
                "device": str(self.device)}


# The checkpoint and the gene vocabulary are passed to build_codec (checkpoint=..., gene_vocab=...); the digests
# identify the files of the paper's runs.
SCVI128_SHA256 = "f98a678008a6542b57bce8daff095718e3b011ee461d39fef19bcdd6a1223d75"
SCVI128_GENE_VOCAB_SHA256 = "a7fef68d0b07030b110e839a8d6b9861e48f5e2eda9b7f3bf9432fb435819d26"

register_codec(CodecSpec(
    name="scvi128",
    description="Gaussian scVI-style VAE encoder (strict_scvi1024, latent 128) on log1p CP10k of the 16,485-gene "
                "mouse-human ortholog vocabulary; the reference space in which predictions in another latent space "
                "are decoded and re-encoded.",
    builder=Scvi128Codec,
))


# ---------------------------------------------------------------------------------------- corpus-trained encoders

CORPUS_ARM_KINDS = ("gauss", "nb", "recon", "split", "splitkl", "mask", "masksplit")
CORPUS_ARM_MASK_KINDS = ("mask", "masksplit")


class CorpusArmCodec(Codec):
    """An encoder trained on the encoder corpus with the strict_scvi1024 architecture (the scvi128 vocabulary, no batch
    input to the encoder) and one of several objectives, among them the count-splitting objective of the paper's
    encoder (``experiments/encoder/count_splitting_codec.py``; the alternatives in
    ``experiments/encoder/alternative_objectives.py``).  The checkpoint is a dict with ``state_dict``, ``kind`` (one
    of CORPUS_ARM_KINDS), ``latent``, ``n_batches`` and ``G``; ``nb`` adds a per-gene ``log_theta`` and the mask kinds
    a ``mask_proj`` (Linear G -> hidden, no bias: the mask indicator of training).

    encode = the scvi128 mapping (same vocabulary and alias policy) -> log1p CP10k over the mapped vocabulary -> the
    encoder mean (the deterministic code of the autoencoder variants), nothing masked: the mask projection only takes
    the training-time mask indicator and contributes 0 at inference, so every kind runs the plain strict_scvi1024
    encoder; chunks of ``batch_size`` rows, no batch covariate.  decode = null-covariate decoder: softmax of the
    logits (count kinds, the proportions their likelihoods score) or clip(expm1(.), 0) / row sum (``gauss``, as
    scvi128).

    The checkpoint is checked against a registered digest: ``state_dict_sha256``, the content digest of its state dict
    (``cellworldmodel.training.checkpointing.state_dict_sha256``), when one is registered, which accepts any file that
    holds the registered tensors (the checkpoint of the paper's runs or a copy prepared from the released weights);
    otherwise ``checkpoint_sha256``, the SHA-256 of the checkpoint file."""

    input_space = "counts"

    def __init__(self, *, checkpoint: str, gene_vocab: str, checkpoint_sha256: str | None = None,
                 state_dict_sha256: str | None = None, device: str = "cpu", batch_size: int = 512,
                 name: str = "corpus-arm") -> None:
        import pandas as pd
        import torch

        from cellworldmodel.foundation.gene_space import build_gene_to_id
        from cellworldmodel.foundation.vae_registry import build_foundation_vae
        from cellworldmodel.training.checkpointing import state_dict_sha256 as content_sha256

        self.name = name
        self.checkpoint = str(checkpoint)
        self.checkpoint_sha256 = file_sha256(self.checkpoint)
        if state_dict_sha256 is None and checkpoint_sha256 is not None and checkpoint_sha256 != self.checkpoint_sha256:
            raise ValueError(f"{checkpoint}: sha256 {self.checkpoint_sha256} differs from the registered "
                             f"{checkpoint_sha256}")
        self.gene_vocab_path = str(gene_vocab)
        self.batch_size = int(batch_size)
        self.device = torch.device(device)
        vocab = pd.read_parquet(gene_vocab)
        self.gene_to_id = build_gene_to_id(vocab)
        self.genes = tuple(str(g) for g in vocab["canonical_gene"].astype(str))
        ck = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.state_dict_sha256 = content_sha256(ck["state_dict"])
        if state_dict_sha256 is not None and state_dict_sha256 != self.state_dict_sha256:
            raise ValueError(f"{checkpoint}: state-dict digest {self.state_dict_sha256} differs from the registered "
                             f"{state_dict_sha256}")
        self.kind = str(ck["kind"])
        if self.kind not in CORPUS_ARM_KINDS:
            raise ValueError(f"unknown corpus-arm kind {self.kind!r}")
        if int(ck["G"]) != len(self.genes):
            raise ValueError(f"checkpoint has {ck['G']} genes, vocabulary {len(self.genes)}")
        model = build_foundation_vae("strict_scvi1024", n_genes=int(ck["G"]), latent_dim=int(ck["latent"]),
                                     n_batches=int(ck["n_batches"]))
        if self.kind == "nb":
            model.register_parameter("log_theta", torch.nn.Parameter(torch.zeros(int(ck["G"]))))
        if self.kind in CORPUS_ARM_MASK_KINDS:
            model.mask_proj = torch.nn.Linear(int(ck["G"]), model.mu.in_features, bias=False)
        model.load_state_dict(ck["state_dict"])
        self.model = model.to(self.device).eval()
        self.latent_dim = int(ck["latent"])
        self.meta = {k: ck.get(k) for k in ("arm", "kind", "seed", "beta", "adapt_target", "steps", "batch")}
        self._torch = torch

    def encode_mapped(self, x_vocab) -> np.ndarray:
        """Mapped linear expression over self.genes -> latent (Scvi128Codec.encode_mapped with this network)."""
        torch = self._torch
        chunks = []
        for start in range(0, x_vocab.shape[0], self.batch_size):
            mapped = dense_rows(x_vocab, np.arange(start, min(start + self.batch_size, x_vocab.shape[0])))
            if not np.isfinite(mapped).all() or np.any(mapped < 0):
                raise ValueError(f"{self.name} encode requires finite, non-negative linear expression")
            xb = torch.from_numpy(normalize_mapped_expression(mapped)).to(self.device)
            with torch.no_grad():
                z, _ = self.model.encode(xb, None)
            chunks.append(z.detach().cpu().numpy().astype(np.float32))
        if not chunks:
            return np.zeros((0, self.latent_dim), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def encode(self, expression, genes: Sequence[str], batch=None) -> np.ndarray:
        if batch is not None:
            raise ValueError(f"{self.name} encodes without a batch covariate (strict encoder); pass batch=None")
        return self.encode_mapped(self.map_counts(expression, genes))

    def decode(self, latent: np.ndarray, batch=None) -> np.ndarray:
        if batch is not None:
            raise ValueError(f"{self.name} decodes with the null covariate only; pass batch=None")
        torch = self._torch
        latent = np.asarray(latent, dtype=np.float32)
        chunks = []
        for start in range(0, len(latent), self.batch_size):
            zb = torch.from_numpy(np.ascontiguousarray(latent[start:start + self.batch_size])).to(self.device)
            with torch.no_grad():
                out = self.model.decode(zb, None)
            if self.kind == "gauss":
                chunks.append(proportions_from_log1p_mean(out.detach().cpu().numpy()))
            else:
                p = torch.softmax(out.double(), dim=1)
                chunks.append(p.cpu().numpy().astype(np.float32))
        if not chunks:
            return np.zeros((0, len(self.genes)), dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def identity(self) -> dict:
        return {"codec": self.name, "latent_dim": self.latent_dim, "input_space": self.input_space,
                "checkpoint": self.checkpoint, "checkpoint_sha256": self.checkpoint_sha256,
                "state_dict_sha256": self.state_dict_sha256,
                "vae_checkpoint": self.checkpoint, "vae_sha256": self.checkpoint_sha256,
                "gene_vocab": self.gene_vocab_path, "gene_vocab_sha256": file_sha256(self.gene_vocab_path),
                "n_vocab_genes": len(self.genes), "architecture": "strict_scvi1024", **self.meta,
                "encode": "vocabulary map -> log1p CP10k over the mapped vocabulary -> encoder mean, nothing masked, "
                          f"chunks of {self.batch_size} rows, no batch covariate",
                "decode": ("null-covariate decoder mean (log1p) -> clip(expm1, 0) / row sum" if self.kind == "gauss"
                           else "null-covariate decoder logits -> softmax (float64, stored float32)"),
                "device": str(self.device)}


# Registered encoders.  The checkpoint and the gene vocabulary are passed to build_codec (checkpoint=...,
# gene_vocab=...); checkpoint_sha256 is the digest of the checkpoint file the paper's runs used, and a checkpoint with
# another digest is refused.  For the released encoder (n2nxe128) state_dict_sha256, the content digest of that
# checkpoint's state dict, is registered as well and is the one checked, so that a checkpoint file written from the
# released weights (scripts/prepare_work.py) is accepted.  The names are the identifiers recorded in the representation
# manifests.

register_codec(CodecSpec(
    name="n2n128",
    description="Count-split autoencoder (input part A, multinomial NLL of part B) on the initial encoder corpus, "
                "strict_scvi1024, latent 128, ortholog vocabulary, seed 0.",
    builder=CorpusArmCodec,
    default_kwargs={"checkpoint_sha256": "652fcc54dd12289c6aeeb6417a07b75ca9ab218eab14a70ed3152636ee362f9e",
                    "name": "n2n128"},
))

register_codec(CodecSpec(
    name="mask128",
    description="Masked reconstruction after Richter et al. 2024 (random gene masking, ratio U(0.05, 0.95) per cell, "
                "mask indicator, loss on the masked genes' proportions) on the initial encoder corpus, "
                "strict_scvi1024, latent 128, ortholog vocabulary, seed 0.",
    builder=CorpusArmCodec,
    default_kwargs={"checkpoint_sha256": "7e28114f310d9231ad840d28785f23fc20c82a446aa010d00363b76e5740add9",
                    "name": "mask128"},
))

register_codec(CodecSpec(
    name="masksplit128",
    description="Count split (p ~ U(0.3, 0.95)) with the masking of mask128 applied to part A, multinomial NLL of "
                "part B over every gene, on the initial encoder corpus, strict_scvi1024, latent 128, ortholog "
                "vocabulary, seed 0.",
    builder=CorpusArmCodec,
    default_kwargs={"checkpoint_sha256": "e640e5921ae82ccb9045c5db890f907cd935b2f442fed545dec640407487971d",
                    "name": "masksplit128"},
))

register_codec(CodecSpec(
    name="n2nx128",
    description="The n2n128 count-split recipe unchanged, trained on the expanded corpus: the initial corpus plus "
                "930,311 scLTdb mouse and human cells (21 decoder residual codes), strict_scvi1024, latent 128, "
                "ortholog vocabulary (16,485 mouse genes with a 1:1 human ortholog).",
    builder=CorpusArmCodec,
    default_kwargs={"checkpoint_sha256": "8adc1b8f08b832ed6ad678ae22944f60e84c092658c0762fc36bfb832a88660a",
                    "name": "n2nx128"},
))

register_codec(CodecSpec(
    name="n2nxe128",
    description="The paper's count-splitting encoder: the n2nx128 recipe unchanged, trained on the encoder corpus "
                "plus the unlabeled non-test cells of the evaluation studies (LARRY non-test cells without technical "
                "duplicates of test-split, test-clone and excluded-clone cells, 84,219; CellTag-multi non-test cells, "
                "179,009); no labels and no test cell (23 decoder residual codes), strict_scvi1024, latent 128, "
                "ortholog vocabulary, seed 0.",
    builder=CorpusArmCodec,
    default_kwargs={"checkpoint_sha256": "48667e6b8a1729ef18711c507812a29b7d86c353ed7624276277f3eb1aa74877",
                    "state_dict_sha256": "021c339e4e0891c4beebe1f41448c7f2aeeda6234b1135acc48f5b4edcb12ffd",
                    "name": "n2nxe128"},
))


# ------------------------------------------------------------------------------------------------ test codec


class ToyCodec(Codec):
    """Small deterministic test codec (centered log-ratio projection), used by the contract tests and to exercise
    the non-scvi128 paths of the fine-tuning pipeline.  Not a research method.

    encode: proportions p over the vocabulary -> l = log(p + eps) - log(r + eps) -> z = (l - mean(l)) W
    decode: softmax(log(r + eps) + z W^T)
    W is a seeded G x d matrix with orthonormal columns orthogonal to the all-ones vector and r a reference profile
    (uniform unless given), so decode followed by encode returns z up to the pseudocount."""

    def __init__(self, *, genes: Sequence[str] | None = None, latent_dim: int = 8, seed: int = 0,
                 n_genes: int = 64, eps: float = 1e-6, input_space: str = "counts", reference: str | None = None,
                 gene_vocab: str | None = None, name: str = "toy", device: str = "cpu",
                 batch_size: int = 512) -> None:
        del device, batch_size  # numpy codec; accepted so every codec takes the same runtime options
        if input_space not in INPUT_SPACES:
            raise ValueError(f"input_space must be one of {INPUT_SPACES}")
        self.name = name
        self.input_space = input_space
        self.seed = int(seed)
        self.eps = float(eps)
        self.gene_vocab_path = gene_vocab
        self.reference_path = reference
        if gene_vocab is not None:
            import pandas as pd

            from cellworldmodel.foundation.gene_space import build_gene_to_id

            vocab = pd.read_parquet(gene_vocab)
            self.genes = tuple(str(g) for g in vocab["canonical_gene"].astype(str))
            self.gene_to_id = build_gene_to_id(vocab)
        else:
            if genes is None:
                genes = [f"TOY{i:05d}" for i in range(int(n_genes))]
            self.genes = tuple(str(g) for g in genes)
        n = len(self.genes)
        self.latent_dim = int(latent_dim)
        if not 0 < self.latent_dim < n:
            raise ValueError("latent_dim must be between 1 and len(genes) - 1")
        rng = np.random.default_rng(self.seed)
        a = rng.standard_normal((n, self.latent_dim))
        a -= a.mean(axis=0, keepdims=True)
        q, _ = np.linalg.qr(a)
        self.W = np.ascontiguousarray(q[:, :self.latent_dim])
        if reference is not None:
            with np.load(reference, allow_pickle=False) as archive:
                ref_genes = [str(g) for g in archive["genes"]]
                if tuple(ref_genes) != self.genes:
                    raise ValueError("reference profile genes differ from the codec vocabulary")
                profile = np.asarray(archive["proportions"], dtype=np.float64)
        else:
            profile = np.full(n, 1.0 / n)
        if profile.shape != (n,) or np.any(profile < 0) or not np.isclose(profile.sum(), 1.0):
            raise ValueError("reference profile must be a proportion vector over the vocabulary")
        self.log_reference = np.log(profile + self.eps)

    def encode(self, expression, genes: Sequence[str], batch=None) -> np.ndarray:
        if batch is not None:
            raise ValueError("the toy codec has no batch covariate")
        mapped = self.map_counts(expression, genes)
        out = np.empty((mapped.shape[0], self.latent_dim), dtype=np.float32)
        for start in range(0, mapped.shape[0], 2048):
            x = mapped[start:start + 2048].toarray().astype(np.float64)
            if self.input_space == "log1p_cp10k":
                x = np.expm1(x)
            if not np.isfinite(x).all() or np.any(x < 0):
                raise ValueError("toy encode requires finite, non-negative expression")
            sums = x.sum(axis=1, keepdims=True)
            if np.any(sums <= 0):
                raise ValueError("toy encode needs every row to have positive mass on the vocabulary")
            logp = np.log(x / sums + self.eps) - self.log_reference
            logp -= logp.mean(axis=1, keepdims=True)
            out[start:start + 2048] = logp @ self.W
        return out

    def decode(self, latent: np.ndarray, batch=None) -> np.ndarray:
        if batch is not None:
            raise ValueError("the toy codec has no batch covariate")
        logits = self.log_reference[None, :] + np.asarray(latent, dtype=np.float64) @ self.W.T
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)

    def identity(self) -> dict:
        out = {"codec": self.name, "latent_dim": self.latent_dim, "input_space": self.input_space, "seed": self.seed,
               "eps": self.eps, "n_vocab_genes": len(self.genes), "genes_sha256": gene_list_sha256(self.genes),
               "role": "test codec (centered log-ratio projection); not a research method"}
        if self.gene_vocab_path is not None:
            out.update(gene_vocab=self.gene_vocab_path, gene_vocab_sha256=file_sha256(self.gene_vocab_path))
        if self.reference_path is not None:
            out.update(reference=self.reference_path, reference_sha256=file_sha256(self.reference_path))
        return out


register_codec(CodecSpec(
    name="toy",
    description="Test codec: seeded centered-log-ratio projection with a softmax decoder (contract tests and the "
                "non-scvi128 pipeline paths); not a research method.",
    builder=ToyCodec,
    default_kwargs={"latent_dim": 8, "n_genes": 64, "seed": 0},
))
