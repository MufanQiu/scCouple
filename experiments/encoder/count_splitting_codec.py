#!/usr/bin/env python3
"""Count-aware encoder / decoder of single-cell counts trained on a fixed corpus pack (the count-splitting encoder).

The reference Stage-1 encoder (S0) is a VAE: encoder without batch input, decoder with a per-leaf residual, Gaussian
likelihood on log1p CP10k over a vocabulary of 16,485 mouse genes with a 1:1 human ortholog, latent 128, trained 2
epochs (1,420 steps x 2,048 cells) on the train split of the corpus catalog (1,453,534 cells, 6 leaves; LARRY GSE140802
and GSE275562 held out).

Every arm keeps S0's gene space, architecture, batch handling, corpus split and sampler, and changes only the objective
(one common training recipe, see RECIPE):
  s0r   S0's objective retrained with the common recipe (Gaussian on log1p, per-gene scale, KL 1e-3 mean-scaled)
  s1    count VAE: negative binomial on the counts reconstructing the same counts (observed library size, per-gene
        dispersion), scVI ELBO (KL weight 1 after a linear warm-up)
  s1d   count autoencoder without splitting: thinned input part, target = the input part itself
  s2    count-split autoencoder: thinned input part A, multinomial NLL of the remainder B / N_B
  s3    count-split VAE: s2 plus beta * KL(q(z | A) || N(0, I))
  s2-50 s2 with latent 50
  s2x, s2xe  s2 on larger corpus packs (see ARMS); s2xe is the encoder every result of the paper uses
  <arm>@<target>  an arm adapted on one target's non-test cells (same objective, fixed short budget, null batch)

Gene space: the S0 vocabulary.  Corpus cells are mapped exactly as the core FoundationExpressionDataset (first
occurrence of the canonical gene); target data sets exactly as the reference exporters (upper-case symbol on the
human_symbol / canonical_gene keys, duplicate-slot sum).  Encoder input = log1p(1e4 x / sum x) over the vocabulary;
decoders output 16,485 values (logits for the count arms).  An unseen data set is encoded without any batch input (the
encoder never sees batch) and decoded with the null batch (residual off).

Stages (outputs under $CODEC_ROOT, default <work>/encoder/base_codec):
  pack-corpus   CPU: train / val cells of the S0 catalog -> vocabulary counts (raw int16 indices, uint16 counts)
  pack-targets  CPU: W (LARRY), C (CellTag-multi), M (Watermelon), all cells -> vocabulary counts, fit cells, the fixed
                held-out count-split cells (E3)
  fit-digests   CPU: an identity of each target's fit-cell matrix, recorded by adaptations
  train         GPU: one arm on the corpus (or an adaptation on a target)
  encode        GPU/CPU: latent of every cell of W, C, M for an arm; E3 held-out count-split NLL
  job           GPU: a list of tasks (train, adapt, encode) run in order
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import now, read_json, sha

ROOT = Path(os.environ.get('CODEC_ROOT', str(paths.work('encoder/base_codec'))))
DATA = ROOT / 'data'
CKPT = ROOT / 'ckpt'
OUT = ROOT / 'out'

S0_RUN = paths.work('foundation_corpus')                     # the S0 run: catalog/, vae/, dynamics/
CATALOG = S0_RUN / 'catalog'
S0_CKPT = S0_RUN / 'vae/full_scvi1024_l128_nogse140802_vae2/epoch_2.pt'
S0_SHA = 'f98a678008a6542b57bce8daff095718e3b011ee461d39fef19bcdd6a1223d75'
VOCAB_SHA = 'a7fef68d0b07030b110e839a8d6b9861e48f5e2eda9b7f3bf9432fb435819d26'
S0_CONFIG = 'configs/dynamics_pretraining.yaml'
SPLITS = ('train', 'val')
U16 = np.iinfo(np.uint16).max


def digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    tmp.write_text(json.dumps(clean(value), indent=1, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def log(msg):
    print(f'[codec {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def git_head():
    import subprocess
    try:
        return subprocess.check_output(['git', '-C', str(paths.repo()), 'rev-parse', 'HEAD'], text=True).strip()
    except Exception:                                        # noqa: BLE001
        return None


def env():
    import platform
    out = {'python': sys.version.split()[0], 'host': platform.node(), 'numpy': np.__version__, 'utc': now(),
           'slurm_job': os.environ.get('SLURM_JOB_ID'), 'threads': os.environ.get('OMP_NUM_THREADS'),
           'runtime_head': git_head()}
    for mod in ('scipy', 'torch', 'pandas'):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                    # noqa: BLE001
            out[mod] = None
    try:
        import torch
        if torch.cuda.is_available():
            out['gpu'] = torch.cuda.get_device_name(0)
    except Exception:                                        # noqa: BLE001
        pass
    return out


# ----------------------------------------------------------------------------------------------- corpus packing


def source_to_vocab(genes, vocab_genes):
    """FoundationExpressionDataset._source_to_vocab: first occurrence of each canonical gene among the file's genes."""
    first = {}
    for i, g in enumerate(genes):
        first.setdefault(g, i)
    s2v = np.full(len(genes), -1, dtype=np.int32)
    for vi, g in enumerate(vocab_genes):
        pos = first.get(g)
        if pos is not None:
            s2v[pos] = vi
    return s2v


def pack_corpus(chunk_rows=20000, max_files=None):
    """train / val cells of the S0 catalog as vocabulary counts.  Raw little-endian files per split:
    <split>_indices.int16, <split>_data.uint16 (counts, saturated at 65,535; saturations counted), <split>_indptr.npy,
    <split>_meta.npz (global_cell_id, file_id, leaf code, total over all 33,075 genes, total over the vocabulary)."""
    import h5py
    import pandas as pd
    from cellworldmodel.foundation.h5ad_meta import read_var_names
    started = time.time()
    out = DATA / 'corpus'
    if (out / 'pack.json').exists():
        raise SystemExit(f'{out} is packed')
    out.mkdir(parents=True, exist_ok=True)
    inputs = {n: str(CATALOG / n) for n in ('cell_index.parquet', 'h5ad_files.parquet', 'gene_vocab.parquet',
                                             'data_manifest.json', 'split_manifest.json', 'leaf_datasets.parquet')}
    in_sha = {n: sha(p) for n, p in inputs.items()}
    if in_sha['gene_vocab.parquet'] != VOCAB_SHA:
        raise SystemExit('gene vocabulary differs from the S0 export contract')
    ci = pd.read_parquet(CATALOG / 'cell_index.parquet', columns=['global_cell_id', 'file_id', 'local_cell_index',
                                                                    'leaf_dataset', 'foundation_split'])
    hf = pd.read_parquet(CATALOG / 'h5ad_files.parquet')
    vocab = pd.read_parquet(CATALOG / 'gene_vocab.parquet')
    vocab_genes = vocab['canonical_gene'].astype(str).tolist()
    G = len(vocab_genes)
    train_leaves = sorted(ci.loc[ci['foundation_split'] == 'train', 'leaf_dataset'].astype(str).unique().tolist())
    leaf_code = {leaf: i for i, leaf in enumerate(train_leaves)}          # = vae_train.leaf_vocab(split='train')
    files = {s: {'indices': open(out / f'{s}_indices.int16', 'wb'), 'data': open(out / f'{s}_data.uint16', 'wb')}
             for s in SPLITS}
    indptr = {s: [np.zeros(1, dtype=np.int64)] for s in SPLITS}
    meta = {s: {k: [] for k in ('global_cell_id', 'file_id', 'leaf', 'total_all', 'total_vocab')} for s in SPLITS}
    nnz_total = {s: 0 for s in SPLITS}
    saturated = {s: 0 for s in SPLITS}
    per_file = []
    s2v_ref, genes_hash_ref = None, None
    sel_all = ci[ci['foundation_split'].isin(SPLITS)]
    if max_files:                                                         # smoke test only
        sel_all = sel_all[sel_all['file_id'].isin(sorted(sel_all['file_id'].unique())[:max_files])]
    for fid, rows in sel_all.groupby('file_id', sort=True):
        path = hf.loc[hf['file_id'] == fid, 'path'].iloc[0]
        rows = rows.sort_values('local_cell_index')
        t0 = time.time()
        with h5py.File(path, 'r') as h:
            genes = read_var_names(h)
            gh = hashlib.sha1('\0'.join(genes).encode()).hexdigest()
            if s2v_ref is None:
                s2v_ref, genes_hash_ref = source_to_vocab(genes, vocab_genes), gh
            elif gh != genes_hash_ref:
                raise SystemExit(f'file {fid}: gene order differs from file 0 ({gh})')
            s2v = s2v_ref
            X = h['X']
            ip_all = np.asarray(X['indptr'][:], dtype=np.int64)
            local = rows['local_cell_index'].to_numpy(np.int64)
            split_of = rows['foundation_split'].astype(str).to_numpy()
            by_local = rows.set_index('local_cell_index')
            n_rows_file = len(ip_all) - 1
            want = np.zeros(n_rows_file, dtype=np.int8)                       # 0 skip, 1 + SPLITS.index(split)
            want[local] = np.array([1 + SPLITS.index(x) for x in split_of], dtype=np.int8)
            for a in range(0, n_rows_file, chunk_rows):
                b = min(n_rows_file, a + chunk_rows)
                if not (want[a:b] > 0).any():
                    continue
                lo, hi = ip_all[a], ip_all[b]
                ind = np.asarray(X['indices'][lo:hi], dtype=np.int64)
                dat = np.asarray(X['data'][lo:hi])
                if not np.all(np.abs(dat - np.rint(dat)) < 1e-6):
                    raise SystemExit(f'file {fid}: non-integer values in X')
                dat = np.rint(dat).astype(np.int64)
                cnt = np.diff(ip_all[a:b + 1])
                rows_local = np.repeat(np.arange(a, b), cnt)
                tot_all = np.bincount(rows_local - a, weights=dat, minlength=b - a)
                mapped = s2v[ind]
                keep = mapped >= 0
                want_nz = want[rows_local]
                for si, s in enumerate(SPLITS):
                    rsel = np.flatnonzero(want[a:b] == si + 1) + a
                    if not len(rsel):
                        continue
                    m = keep & (want_nz == si + 1)
                    r_m = rows_local[m]
                    v = dat[m]
                    c = mapped[m]
                    sat = int((v > U16).sum())
                    saturated[s] += sat
                    files[s]['indices'].write(c.astype('<i2').tobytes())
                    files[s]['data'].write(np.minimum(v, U16).astype('<u2').tobytes())
                    nnz_row = np.bincount(r_m - a, minlength=b - a)[rsel - a]
                    tot_v = np.bincount(r_m - a, weights=v, minlength=b - a)[rsel - a]
                    indptr[s].append(nnz_total[s] + np.cumsum(nnz_row))
                    nnz_total[s] += int(nnz_row.sum())
                    gid = by_local.loc[rsel, 'global_cell_id'].to_numpy(np.int64)
                    leaves = by_local.loc[rsel, 'leaf_dataset'].astype(str).to_numpy()
                    meta[s]['global_cell_id'].append(gid)
                    meta[s]['file_id'].append(np.full(len(rsel), fid, dtype=np.int32))
                    meta[s]['leaf'].append(np.array([leaf_code[x] for x in leaves], dtype=np.int16))
                    meta[s]['total_all'].append(tot_all[rsel - a].astype(np.int64))
                    meta[s]['total_vocab'].append(tot_v.astype(np.int64))
        per_file.append({'file_id': int(fid), 'path': path, 'n_selected': int(len(rows)),
                         'seconds': round(time.time() - t0, 1)})
        log(f'file {fid} ({len(rows)} cells) {time.time() - t0:.1f}s; nnz {nnz_total}; total {time.time() - started:.0f}s')
    rec = {'utc': now(), 'inputs': inputs, 'input_sha256': in_sha, 'n_genes': G, 'genes_hash_sha1': genes_hash_ref,
           'max_files': max_files,
           'n_vocab_mapped_in_corpus_genes': int((s2v_ref >= 0).sum()), 'leaf_code': leaf_code, 'splits': {},
           'per_file': per_file, 'environment': env(), 'mapping': 'FoundationExpressionDataset._source_to_vocab '
           '(first occurrence of each canonical gene among the file genes; all files share one gene order)'}
    for s in SPLITS:
        for f in files[s].values():
            f.close()
        ip = np.concatenate(indptr[s])
        np.save(out / f'{s}_indptr.npy', ip)
        arrays = {k: np.concatenate(v) for k, v in meta[s].items()}
        order_ok = bool(np.all(np.diff(arrays['global_cell_id']) > 0))
        np.savez(out / f'{s}_meta.npz', **arrays)
        n = len(arrays['global_cell_id'])
        expected = int((sel_all['foundation_split'] == s).sum())
        if n != expected:
            raise SystemExit(f'{s}: packed {n} cells, catalog has {expected}')
        rec['splits'][s] = {'n_cells': n, 'nnz': int(ip[-1]), 'saturated_values': saturated[s],
                            'global_id_increasing': order_ok,
                            'cells_per_leaf': {leaf: int((arrays['leaf'] == c).sum()) for leaf, c in leaf_code.items()},
                            'total_vocab_median': float(np.median(arrays['total_vocab'])),
                            'total_vocab_q01': float(np.quantile(arrays['total_vocab'], 0.01)),
                            'vocab_share_median': float(np.median(arrays['total_vocab'] / np.maximum(arrays['total_all'], 1))),
                            'files_sha256': {p.name: sha(p) for p in sorted(out.glob(f'{s}_*'))}}
    rec['seconds'] = round(time.time() - started, 1)
    write_json(out / 'pack.json', rec)
    log(f'corpus packed in {rec["seconds"]}s: {json.dumps({s: rec["splits"][s]["n_cells"] for s in SPLITS})}')


class Corpus:
    """A packed split in memory: CSR with int16 vocabulary indices and uint16 counts."""

    def __init__(self, split, root=None):
        d = Path(root or DATA / 'corpus')
        self.split = split
        self.indptr = np.load(d / f'{split}_indptr.npy')
        nnz = int(self.indptr[-1])
        self.indices = np.fromfile(d / f'{split}_indices.int16', dtype='<i2', count=nnz)
        self.data = np.fromfile(d / f'{split}_data.uint16', dtype='<u2', count=nnz)
        with np.load(d / f'{split}_meta.npz') as z:
            self.meta = {k: z[k] for k in z.files}
        self.n = len(self.indptr) - 1
        rec = read_json(d / 'pack.json')
        self.leaf_code = rec['leaf_code']
        self.G = rec['n_genes']


# ----------------------------------------------------------------------------------------------- recipe

# kind: objective family (see the module docstring); latent: latent dimension
ARMS = {
    's0r': {'kind': 'gauss', 'latent': 128},
    's1': {'kind': 'nb', 'latent': 128},
    's1d': {'kind': 'recon', 'latent': 128},
    's2': {'kind': 'split', 'latent': 128},
    's2-50': {'kind': 'split', 'latent': 50},
    's3': {'kind': 'splitkl', 'latent': 128},
    # s2 on the corpus without the two reprogramming collections (the leaves allowed when CellTag-multi is the target)
    's2-noR': {'kind': 'split', 'latent': 128, 'exclude_leaves': ('GSE106340', 'GSE115943_C1', 'GSE115943_C2')},
    # the s2 network trained from scratch on a target's fit cells with the adaptation recipe (no corpus)
    's2t': {'kind': 'split', 'latent': 128, 'target_only': True},
    # s2 on the expanded corpus (S0 corpus + scLTdb mouse and human time courses); trained only from a pack whose
    # pack.json carries corpus_tag 's2x'
    's2x': {'kind': 'split', 'latent': 128, 'corpus_tag': 's2x'},
    # the shared encoder: s2x's recipe on the expanded corpus plus two leaves, the LARRY and CellTag-multi fit cells (no
    # test cell, no label; experiments/encoder/train_shared_encoder.py); trained only from a pack tagged 's2xe'
    's2xe': {'kind': 'split', 'latent': 128, 'corpus_tag': 's2xe'},
}
BETA_GRID = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3)
RECIPE = {'architecture': 'strict_scvi1024 (core EncoderNoBatchDecoderResidualVAE: hidden 1024, 3 layers, LayerNorm + '
                          'SiLU, dropout 0.05, decoder batch residual with dropout 0.3)',
          'batch_strategy': 'b2_encoder_nobatch_decoder_residual (6 train leaves; null decode for unseen data)',
          'steps': 6000, 'batch': 2048, 'lr': 1e-3, 'weight_decay': 1e-4, 'optimizer': 'AdamW',
          'schedule': 'OneCycleLR pct_start 0.1', 'grad_clip': 1.0, 'sampler': 'S0 leaf-balanced, alpha 0.5, train split',
          'p_range': [0.3, 0.95], 's0_beta_kl': 1e-3, 'nb_kl_warmup_fraction': 0.5, 'seed': 0,
          'loss_normalization': 'count arms: (sum of per-cell NLL [+ KL weight x KL]) / sum of target molecules in the '
                                'batch; gauss: S0 forward (mean Gaussian NLL + 1e-3 mean KL)'}
ADAPT = {'steps': 1000, 'batch': 1024, 'lr': 3e-4, 'schedule': 'OneCycleLR pct_start 0.1', 'batch_code': 'null',
         'cells': 'the target fit cells (non-test, no lineage, no time)', 'seed': 0}
NLL_P, NLL_SEED, NLL_ETA = 0.5, 20261001, 1e-4
N_VAL_NLL, N_TARGET_NLL, N_MONITOR = 50000, 20000, 10000
TARGETS = ('W', 'C', 'M')


def torch_device(name):
    import torch
    return torch.device(name if (name != 'cuda' or torch.cuda.is_available()) else 'cpu')


class GpuCsr:
    """A CSR count matrix on a device: int64 indptr, int16 indices, uint16 counts stored as int16 (wrapped)."""

    def __init__(self, indptr, indices, data, G, device, chunk=1 << 27):
        import torch
        self.device, self.G = device, int(G)
        self.indptr = torch.from_numpy(np.ascontiguousarray(indptr, dtype=np.int64)).to(device)
        nnz = int(indptr[-1])
        self.indices = torch.empty(nnz, dtype=torch.int16, device=device)
        self.data = torch.empty(nnz, dtype=torch.int16, device=device)
        for a in range(0, nnz, chunk):
            b = min(nnz, a + chunk)
            self.indices[a:b] = torch.from_numpy(np.ascontiguousarray(indices[a:b]).astype(np.int16)).to(device)
            d = np.ascontiguousarray(data[a:b])
            if d.dtype != np.uint16:
                if np.any(d < 0) or np.any(d > U16) or np.any(d != np.rint(d)):
                    raise SystemExit('counts must be integers in [0, 65535]')
                d = d.astype(np.uint16)
            self.data[a:b] = torch.from_numpy(d.view(np.int16)).to(device)
        self.n = len(indptr) - 1

    @classmethod
    def from_scipy(cls, X, device):
        import scipy.sparse as sp
        X = sp.csr_matrix(X)
        X.sort_indices()
        return cls(X.indptr, X.indices, X.data, X.shape[1], device)

    def gather(self, rows):
        """(row position in the batch, column, count) of every stored entry of the given rows."""
        import torch
        rows = torch.as_tensor(rows, device=self.device, dtype=torch.long)
        start = self.indptr[rows]
        length = self.indptr[rows + 1] - start
        total = int(length.sum())
        rid = torch.repeat_interleave(torch.arange(len(rows), device=self.device), length, output_size=total)
        first = torch.cumsum(length, 0) - length
        pos = torch.arange(total, device=self.device) - first[rid] + start[rid]
        col = self.indices[pos].long()
        val = self.data[pos].int()
        val = torch.where(val < 0, val + 65536, val).float()
        return rid, col, val

    def dense(self, rows):
        import torch
        rid, col, val = self.gather(rows)
        X = torch.zeros(len(rows), self.G, device=self.device)
        X[rid, col] = val
        return X


def scatter(n, G, rid, col, val):
    import torch
    X = torch.zeros(n, G, device=val.device)
    X[rid, col] = val
    return X


def enc_input(X):
    """S0's input transform (encoder_input.normalize_mapped_expression): log1p(1e4 x / sum x), zero rows stay zero."""
    import torch
    n = X.sum(1, keepdim=True)
    scale = torch.where(n > 0, 1e4 / n.clamp_min(1e-30), torch.zeros_like(n))
    return torch.log1p(X * scale)


class LeafSampler:
    """FoundationExpressionDataset.sample_cell_ids_balanced_by_leaf on packed row positions (leaves sorted by name,
    weights n_leaf ** alpha; within a leaf without replacement unless the leaf is smaller than its draw)."""

    def __init__(self, leaf, alpha, seed):
        self.rng = np.random.default_rng(seed)
        self.codes = np.unique(leaf)
        counts = np.array([(leaf == c).sum() for c in self.codes], dtype=float)
        w = counts ** float(alpha)
        self.p = w / w.sum()
        self.pools = {int(c): np.flatnonzero(leaf == c) for c in self.codes}

    def sample(self, n):
        leaves = self.rng.choice(self.codes, size=int(n), replace=True, p=self.p)
        out = np.empty(int(n), dtype=np.int64)
        for c in np.unique(leaves):
            pos = np.flatnonzero(leaves == c)
            pool = self.pools[int(c)]
            out[pos] = self.rng.choice(pool, size=len(pos), replace=len(pos) > len(pool))
        self.rng.shuffle(out)
        return out


def build_model(kind, latent, n_batches, G):
    import torch
    from cellworldmodel.foundation.vae_registry import build_foundation_vae
    model = build_foundation_vae('strict_scvi1024', n_genes=G, latent_dim=latent, n_batches=n_batches)
    if kind == 'nb':
        model.register_parameter('log_theta', torch.nn.Parameter(torch.zeros(G)))
    return model


def kl_per_cell(mu, logvar):
    return (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())).sum(1)


def nb_loglik(x, m, theta, eps=1e-8):
    """scVI's NB log likelihood (mean m, inverse dispersion theta), elementwise."""
    import torch
    log_tm = torch.log(theta + m + eps)
    return (theta * (torch.log(theta + eps) - log_tm) + x * (torch.log(m + eps) - log_tm)
            + torch.lgamma(x + theta) - torch.lgamma(theta) - torch.lgamma(x + 1.0))


def arm_loss(kind, model, rid, col, val, n, batch, gen, beta=0.0, kl_w=1.0, p_range=(0.3, 0.95)):
    """One minibatch loss of an arm from the gathered entries of n cells (counts on the vocabulary)."""
    import torch
    G = model.n_genes
    dev = val.device
    if kind in ('split', 'splitkl', 'recon'):
        p = p_range[0] + (p_range[1] - p_range[0]) * torch.rand(n, device=dev, generator=gen)
        a = torch.binomial(val, p[rid], generator=gen)
        XA = scatter(n, G, rid, col, a)
        XT = XA if kind == 'recon' else scatter(n, G, rid, col, val - a)
        mu, logvar = model.encode(enc_input(XA), None)
        z = mu
        if kind == 'splitkl':
            z = mu + torch.randn(mu.shape, device=dev, generator=gen) * torch.exp(0.5 * logvar)
        logp = torch.log_softmax(model.decode(z, batch), 1)
        n_mol = XT.sum().clamp_min(1.0)
        nll = -(XT * logp).sum() / n_mol
        if kind == 'splitkl':
            kl = kl_per_cell(mu, logvar).mean()
            return nll + beta * kl, {'nll': float(nll.detach()), 'kl': float(kl.detach())}
        return nll, {'nll': float(nll.detach())}
    X = scatter(n, G, rid, col, val)
    xin = enc_input(X)
    if kind == 'gauss':                                     # S0's forward and loss (vae_train.train_step)
        out = model(xin, batch)
        loss = out['recon_loss'] + RECIPE['s0_beta_kl'] * out['kl']
        return loss, {'recon': float(out['recon_loss'].detach()), 'kl': float(out['kl'].detach())}
    if kind == 'nb':
        mu, logvar = model.encode(xin, None)
        z = mu + torch.randn(mu.shape, device=dev, generator=gen) * torch.exp(0.5 * logvar)
        lib = X.sum(1, keepdim=True)
        m = lib * torch.softmax(model.decode(z, batch), 1)
        theta = torch.exp(model.log_theta).unsqueeze(0)
        nll_c = -nb_loglik(X, m, theta).sum(1)
        kl_c = kl_per_cell(mu, logvar)
        loss = (nll_c + kl_w * kl_c).sum() / lib.sum().clamp_min(1.0)
        return loss, {'nll_per_mol': float(nll_c.detach().sum() / lib.sum()), 'kl': float(kl_c.detach().mean()), 'kl_w': kl_w}
    raise ValueError(kind)


def proportions(model, kind, z):
    """Decoded gene proportions with the null batch.  Count arms: softmax of the logits; Gaussian arms (S0, s0r): the
    decoded log1p-CP10k mean mapped back, max(expm1, 0), renormalized."""
    import torch
    d = model.decode(z, None)
    if kind == 'gauss':
        r = torch.expm1(d).clamp_min(0.0)
        return r / r.sum(1, keepdim=True).clamp_min(1e-30)
    return torch.softmax(d, 1)


def load_arm(path, device):
    """(model, kind, ckpt) of a checkpoint of this module, or of S0 itself (path == S0_CKPT)."""
    import torch
    if Path(path) == S0_CKPT:
        from cellworldmodel.foundation.vae_eval import load_vae_checkpoint
        loaded = load_vae_checkpoint(path, device)
        return loaded.model.eval(), 'gauss', {'arm': 's0', 'kind': 'gauss', 'latent': 128}
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = build_model(ck['kind'], ck['latent'], ck['n_batches'], ck['G'])
    model.load_state_dict(ck['state_dict'])
    return model.to(device).eval(), ck['kind'], ck


def arm_ckpt_path(arm, beta=None, target=None, seed=0, steps=None):
    name = arm if beta is None else f'{arm}-b{beta:g}'
    if seed:                                                 # other training seeds of a corpus arm
        name = f'{name}-seed{seed}'
    if target is None:
        return CKPT / f'{name}.pt'
    return CKPT / (f'{name}-adapt-{target}' + (f'-st{steps}' if steps else '') + '.pt')   # other adaptation budgets


@__import__('functools').lru_cache(maxsize=None)
def corpus_val_rows():
    """Fixed corpus-validation subsets (row positions in the packed val split): E3 (50,000) and the monitor (10,000)."""
    with np.load(DATA / 'corpus' / 'val_meta.npz') as z:
        n = len(z['global_cell_id'])
    rng = np.random.default_rng(NLL_SEED)
    perm = rng.permutation(n)
    k = min(N_VAL_NLL, n // 2)                               # smoke packs are smaller than 60,000 cells
    return np.sort(perm[:k]), np.sort(perm[k:k + N_MONITOR])


def thin_csr(K, seed, p=NLL_P):
    """Fixed binomial thinning of an integer CSR count matrix: (A, B)."""
    import scipy.sparse as sp
    K = sp.csr_matrix(K)
    K.sort_indices()
    rng = np.random.default_rng(seed)
    a = rng.binomial(np.rint(K.data).astype(np.int64), p).astype(np.float32)
    A = sp.csr_matrix((a, K.indices.copy(), K.indptr.copy()), shape=K.shape)
    B = sp.csr_matrix((K.data.astype(np.float32) - a, K.indices.copy(), K.indptr.copy()), shape=K.shape)
    return A, B


def corpus_csr(split, rows):
    """scipy CSR (float32 counts) of the given packed rows."""
    import scipy.sparse as sp
    C = Corpus(split)
    rows = np.asarray(rows, dtype=np.int64)
    starts, ends = C.indptr[rows], C.indptr[rows + 1]
    lens = ends - starts
    idx = np.concatenate([np.arange(a, b) for a, b in zip(starts, ends)]) if len(rows) else np.zeros(0, np.int64)
    ip = np.concatenate([[0], np.cumsum(lens)])
    return sp.csr_matrix((C.data[idx].astype(np.float32), C.indices[idx].astype(np.int32), ip), shape=(len(rows), C.G)), C


def split_nll(model, kind, A, B, device, mask=None, chunk=2048):
    """E3: per-cell NLL of part B under the decoded proportions from part A (posterior mean, null batch), proportions
    mixed with the uniform at weight NLL_ETA and, on a target, restricted to its measured vocabulary slots.  Returns
    per-cell (NLL sum, molecules of B)."""
    import torch
    G = A.shape[1]
    m = None if mask is None else torch.as_tensor(mask, device=device, dtype=torch.float32)[None]
    nll, nb = np.zeros(A.shape[0]), np.zeros(A.shape[0])
    with torch.no_grad():
        for a in range(0, A.shape[0], chunk):
            XA = torch.as_tensor(A[a:a + chunk].toarray(), device=device)
            XB = torch.as_tensor(B[a:a + chunk].toarray(), device=device)
            mu, _ = model.encode(enc_input(XA), None)
            rho = (1.0 - NLL_ETA) * proportions(model, kind, mu) + NLL_ETA / G
            if m is not None:
                rho = rho * m
                rho = rho / rho.sum(1, keepdim=True)
            lr = torch.log(rho.clamp_min(1e-30))
            nll[a:a + chunk] = (-(XB * lr).sum(1)).double().cpu().numpy()
            nb[a:a + chunk] = XB.sum(1).double().cpu().numpy()
    return nll, nb


def mean_profile_nll(profile, B, mask=None):
    """NLL of part B under one population-average profile (same mixing and masking as split_nll)."""
    G = B.shape[1]
    rho = (1.0 - NLL_ETA) * profile + NLL_ETA / G
    if mask is not None:
        rho = rho * mask
        rho = rho / rho.sum()
    lr = np.log(np.maximum(rho, 1e-30))
    return -np.asarray(B @ lr).ravel(), np.asarray(B.sum(1)).ravel()


def encode_csr(model, X, device, chunk=4096):
    """Posterior mean / deterministic latent of every row of a linear-expression CSR (S0's input transform)."""
    import torch
    out = []
    with torch.no_grad():
        for a in range(0, X.shape[0], chunk):
            x = torch.as_tensor(X[a:a + chunk].toarray().astype(np.float32), device=device)
            mu, _ = model.encode(enc_input(x), None)
            out.append(mu.float().cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------------------------- training


def train(arm, device_name='cuda', beta=None, adapt=None, init=None, steps=None, seed=None):
    """Train one corpus arm (adapt=None) or adapt a corpus checkpoint `init` on a target's fit cells."""
    import torch
    started = time.time()
    device = torch_device(device_name)
    spec = dict(ARMS[arm])
    kind = spec['kind']
    if kind == 'splitkl' and beta is None and adapt is None:
        raise SystemExit('s3 needs --beta')                  # an adaptation takes beta from its init checkpoint
    seed = RECIPE['seed'] if seed is None else seed
    out = arm_ckpt_path(arm, beta, None, seed) if adapt is None else arm_ckpt_path(arm, None, adapt, steps=steps)
    if out.exists():
        raise SystemExit(f'{out} exists')
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    if adapt is None:
        tag = read_json(DATA / 'corpus' / 'pack.json').get('corpus_tag')
        if tag != spec.get('corpus_tag'):                    # an arm trains only on its own corpus pack
            raise SystemExit(f'{arm} needs corpus_tag {spec.get("corpus_tag")!r}; {DATA / "corpus"} has {tag!r}')
        C = Corpus('train')
        leaf = C.meta['leaf']
        excluded = [C.leaf_code[x] for x in spec.get('exclude_leaves', ())]
        if excluded:                                         # drop whole leaves (the decoder keeps all 6 codes)
            keep = np.flatnonzero(~np.isin(leaf, excluded))
            cut = np.flatnonzero(np.diff(keep) > 1)            # kept rows come in long contiguous runs (files)
            runs = zip(np.r_[keep[0], keep[cut + 1]], np.r_[keep[cut], keep[-1]])
            ips, inds, dats, off = [np.zeros(1, np.int64)], [], [], 0
            for r0, r1 in runs:
                a, e = C.indptr[r0], C.indptr[r1 + 1]
                ips.append(C.indptr[r0 + 1:r1 + 2] - a + off)
                inds.append(C.indices[a:e])
                dats.append(C.data[a:e])
                off += int(e - a)
            data = GpuCsr(np.concatenate(ips), np.concatenate(inds), np.concatenate(dats), C.G, device)
            leaf = leaf[keep]
            del inds, dats
        else:
            data = GpuCsr(C.indptr, C.indices, C.data, C.G, device)
        sampler = LeafSampler(leaf, 0.5, seed)
        n_batches, G = len(C.leaf_code), C.G
        n_steps, B, lr = steps or RECIPE['steps'], RECIPE['batch'], RECIPE['lr']
        leaf_t = torch.as_tensor(leaf.astype(np.int64), device=device)
        data_info = {'split': 'train', 'n_cells': int(data.n), 'nnz': int(data.indptr[-1]),
                     'excluded_leaves': list(spec.get('exclude_leaves', ())),
                     'pack_sha256': sha(DATA / 'corpus' / 'pack.json')}
        del C
    else:
        T = load_target(adapt)
        X = T['counts'][T['fit']]
        data = GpuCsr.from_scipy(X, device)
        rng_ad = np.random.default_rng(seed)
        n_batches, G = len(read_json(DATA / 'corpus' / 'pack.json')['leaf_code']), X.shape[1]
        n_steps, B, lr = steps or ADAPT['steps'], ADAPT['batch'], ADAPT['lr']
        data_info = {'target': adapt, 'n_fit_cells': int(X.shape[0]), 'fit_digest': digest(T['fit']),
                     'o2_fit_digest': read_json(DATA / 'targets' / 'fit_digests.json')[adapt],
                     'target_pack_sha256': sha(DATA / 'targets' / f'{adapt}.npz')}
    log(f'{arm} {"beta " + str(beta) if beta is not None else ""} {"adapt " + adapt if adapt else "corpus"}: '
        f'data on {device} in {time.time() - started:.0f}s ({data.n} cells)')
    model = build_model(kind, spec['latent'], n_batches, G).to(device)
    init_info = None
    if init is not None:
        ck = torch.load(init, map_location='cpu', weights_only=False)
        if ck['kind'] != kind or ck['latent'] != spec['latent']:
            raise SystemExit('init checkpoint is of another arm')
        model.load_state_dict(ck['state_dict'])
        beta = ck.get('beta') if beta is None else beta
        init_info = {'path': str(init), 'sha256': sha(init), 'arm': ck['arm'], 'beta': ck.get('beta')}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=RECIPE['weight_decay'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n_steps, pct_start=0.1)
    # monitor: E3-style split NLL on fixed cells (corpus val for corpus training, target fit cells for adaptation)
    if adapt is None:
        _, mon_rows = corpus_val_rows()
        Kmon, _ = corpus_csr('val', mon_rows)
        mon_mask = None
    else:
        e3 = load_e3(adapt)
        Kmon = None
        mon_A, mon_B, mon_mask = e3['A'][:N_MONITOR], e3['B'][:N_MONITOR], e3['mask']
    if Kmon is not None:
        mon_A, mon_B = thin_csr(Kmon, NLL_SEED + 7)
    hist = []
    t_loop = time.time()
    for step in range(n_steps):
        model.train()
        if adapt is None:
            rows = torch.as_tensor(sampler.sample(B), device=device)
            batch = leaf_t[rows]
        else:
            rows = torch.as_tensor(rng_ad.choice(data.n, size=B, replace=False), device=device)
            batch = None
        rid, col, val = data.gather(rows)
        kl_w = min(1.0, step / max(1.0, RECIPE['nb_kl_warmup_fraction'] * n_steps)) if (kind == 'nb' and adapt is None) else 1.0
        loss, parts = arm_loss(kind, model, rid, col, val, B, batch, gen, beta=beta or 0.0, kl_w=kl_w,
                               p_range=tuple(RECIPE['p_range']))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE['grad_clip'])
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            raise SystemExit(f'non-finite loss at step {step}')
        if step % 100 == 0 or step == n_steps - 1:
            rec = {'step': step, 'loss': float(loss), 'grad_norm': float(gn), 'lr': float(sched.get_last_lr()[0]), **parts,
                   'seconds': round(time.time() - t_loop, 1)}
            if step % 1000 == 0 or step == n_steps - 1:
                model.eval()
                a, b = split_nll(model, kind, mon_A, mon_B, device, mon_mask)
                rec['monitor_split_nll'] = float(a.sum() / b.sum())
            hist.append(rec)
            log(json.dumps(rec))
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ck = {'state_dict': state, 'arm': arm, 'kind': kind, 'latent': spec['latent'], 'beta': beta, 'G': G,
          'n_batches': n_batches, 'leaf_code': read_json(DATA / 'corpus' / 'pack.json')['leaf_code'],
          'recipe': RECIPE if adapt is None else {**ADAPT, 'objective_of': arm}, 'adapt_target': adapt,
          'init': init_info, 'data': data_info, 'history': hist, 'steps': n_steps, 'batch': B, 'seed': seed,
          'seconds': round(time.time() - started, 1), 'environment': env()}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    write_json(out.with_suffix('.json'), {k: v for k, v in ck.items() if k != 'state_dict'} | {'sha256': sha(out)})
    log(f'saved {out} ({ck["seconds"]}s)')
    return out


# ----------------------------------------------------------------------------------------------- targets


def exporter():
    from experiments.states import export_representations
    return export_representations


def vocab_table():
    import pandas as pd
    return pd.read_parquet(CATALOG / 'gene_vocab.parquet')


def map_to_vocab(x, genes):
    """S0's external mapping (export_representations._map_to_foundation_matrix): upper-case symbol on the
    human_symbol / canonical_gene keys, duplicate-slot sum.  Returns (CSR on the vocabulary, measured-slot mask, audit)."""
    import anndata as ad
    import pandas as pd
    import scipy.sparse as sp
    from cellworldmodel.foundation.gene_space import build_gene_to_id
    ex = exporter()
    vocab = vocab_table()
    adata = ad.AnnData(X=sp.csr_matrix(x, dtype=np.float32))
    adata.var_names = pd.Index([str(g) for g in genes])
    audit = {}
    xv, _ = ex._map_to_foundation_matrix(adata, vocab, expression_layer='X', mapping_audit=audit)
    g2i = build_gene_to_id(vocab)
    mask = np.zeros(len(vocab), dtype=bool)
    for g in genes:
        j = g2i.get(str(g).upper())
        if j is not None:
            mask[j] = True
    xv = sp.csr_matrix(xv)
    xv.sum_duplicates()
    xv.sort_indices()
    total = np.asarray(sp.csr_matrix(x).sum(1)).ravel()
    audit['count_share_mapped_median'] = float(np.median(np.asarray(xv.sum(1)).ravel() / np.maximum(total, 1e-30)))
    audit['measured_slots'] = int(mask.sum())
    return xv, mask, audit


def diag_module():
    from experiments.fate import ot_fate_baseline
    return ot_fate_baseline


def pack_targets():
    """W, C, M: every cell's vocabulary counts (integers), the measured-slot mask, the fit cells; the S0 latents saved by
    the existing exports for the encoder gate; the fixed E3 thinning of up to 20,000 fit cells.  Corpus validation E3
    cells (50,000)."""
    import scipy.sparse as sp
    started = time.time()
    D = diag_module()
    from experiments.encoder import count_recovery as o2c
    out_dir = DATA / 'targets'
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {'utc': now(), 'environment': env(), 'targets': {}}
    for name in TARGETS:
        target = out_dir / f'{name}.npz'
        if target.exists():
            log(f'{name} packed')
            continue
        S = D.System(name)
        x = S.x
        if name == 'W':                                       # the authors' total-count-normalized release -> counts
            K = o2c.to_counts(x, 'W')
            ratio = sp.csr_matrix(x).copy()
            m = o2c.row_min_nonzero(x)
            m[m == 0] = 1.0
            rows = np.repeat(np.arange(x.shape[0]), np.diff(sp.csr_matrix(x).indptr))
            frac = ratio.data / m[rows]
            integrality = float(np.abs(frac - np.rint(frac)).max())
        else:
            K = sp.csr_matrix(x, dtype=np.float32)
            integrality = float(np.abs(K.data - np.rint(K.data)).max())
        Kv, mask, audit = map_to_vocab(K, S.genes)
        if np.abs(Kv.data - np.rint(Kv.data)).max() > 1e-3:
            raise SystemExit(f'{name}: mapped counts are not integers')
        Kv.data = np.rint(Kv.data).astype(np.float32)
        if Kv.data.max() > U16:
            raise SystemExit(f'{name}: a count exceeds 65,535')
        if name == 'W':
            cf = D.mods()['cf']
            z_raw = cf.representations()
        else:
            z_raw = S.task.z
        rng = np.random.default_rng(NLL_SEED)
        sub = np.sort(rng.choice(S.fit, size=min(N_TARGET_NLL, len(S.fit)), replace=False))
        A, B = thin_csr(Kv[sub], NLL_SEED + 1)
        gate_rows = np.sort(np.random.default_rng(NLL_SEED + 2).choice(S.n, size=512, replace=False))
        np.savez(target, indptr=Kv.indptr, indices=Kv.indices.astype(np.int32), data=Kv.data, shape=np.array(Kv.shape),
                 mask=mask, fit=S.fit.astype(np.int64), e3_rows=sub, A_indptr=A.indptr, A_indices=A.indices,
                 A_data=A.data, B_indptr=B.indptr, B_indices=B.indices, B_data=B.data, gate_rows=gate_rows,
                 gate_z=np.asarray(z_raw[gate_rows], dtype=np.float32))
        summary['targets'][name] = {'n_cells': int(S.n), 'n_fit': int(len(S.fit)), 'mapping': audit,
                                    'integrality_max_abs_before_rounding': integrality,
                                    'e3_cells': int(len(sub)), 'npz_sha256': sha(target), 'genes': len(S.genes),
                                    'fit_digest': digest(S.fit)}
        log(f'{name}: {summary["targets"][name]}')
    # corpus validation E3 cells
    e3c = DATA / 'targets' / 'corpus_val_e3.npz'
    if not e3c.exists():
        rows, _ = corpus_val_rows()
        K, C = corpus_csr('val', rows)
        A, B = thin_csr(K, NLL_SEED + 3)
        tr = Corpus('train')
        prof = np.bincount(tr.indices.astype(np.int64), weights=tr.data.astype(np.float64), minlength=tr.G)
        np.savez(e3c, rows=rows, A_indptr=A.indptr, A_indices=A.indices, A_data=A.data, B_indptr=B.indptr,
                 B_indices=B.indices, B_data=B.data, leaf=C.meta['leaf'][rows], train_profile=prof / prof.sum())
        summary['corpus_val_e3'] = {'n_cells': int(len(rows)), 'npz_sha256': sha(e3c)}
    summary['seconds'] = round(time.time() - started, 1)
    prev = read_json(out_dir / 'pack.json') if (out_dir / 'pack.json').exists() else {}
    write_json(out_dir / 'pack.json', {**prev, **summary, 'targets': {**prev.get('targets', {}), **summary['targets']}})
    log(f'targets packed in {summary["seconds"]}s')


def fit_digests():
    """count_recovery.fit_digest of each target's fit cells (original expression), the identity the earlier count-split
    checkpoints of the OT fate baseline record; checked against those W / C checkpoints."""
    import torch
    from experiments.encoder import count_recovery as o2c
    D = diag_module()
    out = {'utc': now()}
    for name in TARGETS:
        S = D.System(name)
        out[name] = o2c.fit_digest(S.x[S.fit])
        if name in ('W', 'C'):
            ck = torch.load(D.n2n_path(name), map_location='cpu', weights_only=False)
            out[f'{name}_matches_o2_checkpoint'] = bool(ck['fit_digest'] == out[name])
    write_json(DATA / 'targets' / 'fit_digests.json', out)
    log(f'fit digests {out}')


def load_target(name):
    import scipy.sparse as sp
    with np.load(DATA / 'targets' / f'{name}.npz') as z:
        K = sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape']))
        return {'counts': K, 'mask': z['mask'], 'fit': z['fit'], 'gate_rows': z['gate_rows'], 'gate_z': z['gate_z']}


def load_e3(name):
    import scipy.sparse as sp
    path = DATA / 'targets' / ('corpus_val_e3.npz' if name == 'corpus' else f'{name}.npz')
    with np.load(path) as z:
        G = len(z['mask']) if 'mask' in z.files else len(z['train_profile'])
        n = len(z['A_indptr']) - 1
        A = sp.csr_matrix((z['A_data'], z['A_indices'], z['A_indptr']), shape=(n, G))
        B = sp.csr_matrix((z['B_data'], z['B_indices'], z['B_indptr']), shape=(n, G))
        out = {'A': A, 'B': B, 'mask': z['mask'] if 'mask' in z.files else None}
        if name == 'corpus':
            out['profile'] = z['train_profile']
        return out


# ----------------------------------------------------------------------------------------------- encode + E3


def encode_stage(ckpt, device_name='cuda', targets=TARGETS, e3_only=False):
    """Latent (posterior mean) of every cell of each target and the E3 NLL (corpus validation and each target's fit
    cells) for one checkpoint (or S0).  Adapted checkpoints: only their own target."""
    import torch
    device = torch_device(device_name)
    model, kind, ck = load_arm(ckpt, device)
    tag = 's0' if Path(ckpt) == S0_CKPT else Path(ckpt).stem
    out_dir = OUT / 'latent' / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {'utc': now(), 'checkpoint': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'arm': ck['arm'], 'kind': kind,
           'beta': ck.get('beta'), 'adapt_target': ck.get('adapt_target'), 'environment': env(), 'e3': {}, 'latent': {}}
    if ck.get('adapt_target'):
        targets = (ck['adapt_target'],)
    sets = (() if ck.get('adapt_target') else ('corpus',)) + (() if e3_only else tuple(targets))
    for name in sets:
        e3 = load_e3(name)
        nll, nb = split_nll(model, kind, e3['A'], e3['B'], device, e3['mask'])
        np.savez(out_dir / f'e3-{name}.npz', nll=nll, n=nb)
        rec['e3'][name] = {'nll_per_molecule': float(nll.sum() / nb.sum()), 'cells': int(len(nll))}
        log(f'{tag} E3 {name}: {rec["e3"][name]}')
    if not e3_only:
        for name in targets:
            T = load_target(name)
            Z = encode_csr(model, T['counts'], device)
            g = T['gate_rows']
            rec['latent'][name] = {'n': int(Z.shape[0]), 'd': int(Z.shape[1]), 'finite': bool(np.isfinite(Z).all())}
            if tag == 's0':
                rec['latent'][name]['gate_max_abs_vs_saved_export'] = float(np.abs(Z[g] - T['gate_z']).max())
            np.savez(out_dir / f'{name}.npz', z=Z)
            rec['latent'][name]['npz_sha256'] = sha(out_dir / f'{name}.npz')
            log(f'{tag} latent {name}: {rec["latent"][name]}')
    write_json(out_dir / 'encode.json', rec)


# ----------------------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['pack-corpus', 'pack-targets', 'fit-digests', 'train', 'encode', 'job'])
    ap.add_argument('--max-files', type=int, default=None, help='smoke test only')
    ap.add_argument('--arm', choices=list(ARMS))
    ap.add_argument('--beta', type=float, default=None)
    ap.add_argument('--adapt', choices=list(TARGETS), default=None)
    ap.add_argument('--init', default=None)
    ap.add_argument('--steps', type=int, default=None, help='smoke test only')
    ap.add_argument('--ckpt', nargs='*', default=[])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--e3-only', action='store_true')
    ap.add_argument('--tasks', nargs='*', default=[], help='job: arm[:beta][@target] items, trained then encoded')
    args = ap.parse_args()
    if args.stage == 'pack-corpus':
        pack_corpus(max_files=args.max_files)
    elif args.stage == 'pack-targets':
        pack_targets()
    elif args.stage == 'fit-digests':
        fit_digests()
    elif args.stage == 'train':
        train(args.arm, args.device, beta=args.beta, adapt=args.adapt, init=args.init, steps=args.steps)
    elif args.stage == 'encode':
        for ck in args.ckpt:
            encode_stage(Path(ck), args.device, e3_only=args.e3_only)
    elif args.stage == 'job':
        for task in args.tasks:                               # arm[:beta][@target]; @target adapts arm's corpus checkpoint
            if task == 's0':                                  # S0 itself: latents, encoder gate, E3
                encode_stage(S0_CKPT, args.device)
                continue
            if task.startswith('encode=s3:'):                 # encode the s3 checkpoint of that beta on every target
                encode_stage(arm_ckpt_path('s3', float(task.split(':', 1)[1])), args.device)
                continue
            if task.startswith('encode='):                    # encode an existing checkpoint on every target
                encode_stage(CKPT / task.split('=', 1)[1], args.device)
                continue
            arm_beta, _, target = task.partition('@')
            target, _, st = target.partition('~')               # T~N: adaptation budget of N steps
            arm_beta, _, sd = arm_beta.partition('#')          # arm[:beta][#seed]: training seed
            arm, _, b = arm_beta.partition(':')
            beta = float(b) if b else None
            if target:
                init = None if ARMS[arm].get('target_only') else arm_ckpt_path(arm, beta)   # s2t: from scratch
                path = train(arm, args.device, adapt=target, init=init, steps=int(st) if st else args.steps)
            else:
                path = train(arm, args.device, beta=beta, steps=args.steps, seed=int(sd) if sd else None)
            encode_stage(path, args.device, e3_only=(arm == 's3' and not target and args.e3_only))


if __name__ == '__main__':
    main()
