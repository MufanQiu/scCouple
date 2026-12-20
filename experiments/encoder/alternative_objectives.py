#!/usr/bin/env python3
"""Encoders with other training objectives in the architecture of the count-splitting encoder: masked reconstruction
and mask-plus-split, with the encoding (latents and held-out count-split NLL, E3) and the sequencing-depth protocol that
every encoder of the encoder-objective comparison goes through.

Every arm keeps the reference Stage-1 encoder's architecture class (core strict_scvi1024:
EncoderNoBatchDecoderResidualVAE, hidden 1024 x 3, LayerNorm + SiLU, dropout 0.05, decoder leaf residual with dropout
0.3), its vocabulary (16,485 genes), latent 128, and the common recipe of count_splitting_codec.RECIPE (6,000 steps x
2,048 cells, AdamW lr 1e-3, weight decay 1e-4, OneCycle pct_start 0.1, gradient clip 1, leaf-balanced sampler alpha
0.5).  The encoder never sees batch; unseen cells and every adaptation use the null batch.  Only the objective differs:

  s0   the reference Stage-1 VAE (S0), no training
  s2   the count-split autoencoder of count_splitting_codec (seeds 0, 1, 2), read only
  mk   masked reconstruction, after Richter et al. (Nat Mach Intell 2024, doi 10.1038/s42256-024-00934-3:
       non-variational fully connected autoencoder, random gene masking, loss on the masked genes only; masked genes are
       set to 0, with a new draw every step).  (i) Zero ambiguity: a binary mask indicator enters through a bias-free
       projection (zero-initialised, 16,485 -> 1,024) added to the first encoder layer, which equals concatenating
       [x, m] at the input; at inference nothing is masked, m = 0 and the encoder is exactly the S0 architecture;
       (ii) library size: the encoder input is log1p CP10k over the visible genes and the target is the masked genes'
       counts as proportions among the masked genes (multinomial NLL / their molecules), so no size factor and no masked
       total enters anywhere; (iii) train / inference mismatch: the mask ratio is drawn per cell, r ~ U(0.05, 0.95)
       (mean 0.5 = Richter's rate), so nearly unmasked inputs are in the training range.  Deviation from Richter:
       proportions (multinomial) instead of negative-binomial outputs, the likelihood family of s2, so that mk and s2
       differ only in the partition (genes vs molecules)
  ms   mask-plus-split (masking inside a thinned context, as in scFoundation): binomial thinning p ~ U(0.3, 0.95),
       the same masking applied to part A, target = part B of every gene (s2's multinomial NLL / N_B): the visible
       genes' B is denoising, the masked genes' B cross-gene inference.  The draws of p and A come first from the same
       generator as in s2, so with the same seed ms sees exactly s2's minibatches and splits
  s0a, mka, msa, s2a  adapted on a target's fit cells with the arm's own objective (count_splitting_codec.ADAPT:
       1,000 steps x 1,024 cells, OneCycle lr 3e-4, null batch; S0's objective is its Gaussian log1p likelihood + 1e-3
       mean KL), from the seed-0 corpus checkpoint, adaptation seeds 0, 1, 2 on W and C and 0 on M

Data (read only): the base codec packs (corpus, targets W, C, M, E3 sets) and the held-out E3 sets.
Stages (outputs under $ENCV2_ROOT, default <work>/encoder/objectives):
  job           GPU: tasks in order (see job()): train / adapt / encode / depth measurements
  depth-design  CPU: high-UMI held-out cells, labels, per-replicate samples and thinning seeds of the depth protocol
"""
from __future__ import annotations

import argparse
import functools
import json
import os
from pathlib import Path
import time

import numpy as np

from experiments.common import paths

ROOT = Path(os.environ.get('ENCV2_ROOT', str(paths.work('encoder/objectives'))))
CKPT = ROOT / 'ckpt'
OUT = ROOT / 'out'
LAT = OUT / 'latent'
DEPTH = ROOT / 'data' / 'depth'
CODEC = paths.work('encoder/base_codec')                      # read only
CODEC_LAT = CODEC / 'out' / 'latent'
ANCH = paths.work('encoder/heldout_sets')                     # read only
HELD = ANCH / 'data' / 'heldout'
S2_CKPT = CODEC / 'ckpt' / 's2.pt'
S2_SHA = '652fcc54dd12289c6aeeb6417a07b75ca9ab218eab14a70ed3152636ee362f9e'
# s2 retrained on the expanded corpus (count_splitting_codec arm s2x, trained under that corpus's CODEC_ROOT)
S2X_CKPT = Path(os.environ.get('S2X_CKPT', str(paths.work('encoder/expanded_corpus/codec/ckpt/s2x.pt'))))
# the shared encoder (count_splitting_codec arm s2xe, seed 0; core codec n2nxe128), used only when named
S2XE_CKPT = Path(os.environ.get('S2XE_CKPT', str(paths.work('encoder/shared/codec/ckpt/s2xe.pt'))))
os.environ['CODEC_ROOT'] = str(CODEC)                         # the codec module reads its packed data from here


from experiments.encoder import count_splitting_codec as C1  # noqa: E402  (after CODEC_ROOT is set)
C1.CKPT, C1.OUT = CKPT, OUT                                    # never write into the base codec workspace
now, sha, digest, write_json, read_json, env = C1.now, C1.sha, C1.digest, C1.write_json, C1.read_json, C1.env
TARGETS = C1.TARGETS

NEW = {'mk': {'kind': 'mask'}, 'ms': {'kind': 'masksplit'}}
MASK_KINDS = ('mask', 'masksplit')
KIND_OF = {'s0': 'gauss', 's2': 'split', 'mk': 'mask', 'ms': 'masksplit', 's2x': 'split'}
R_RANGE = (0.05, 0.95)
MASK_SEED_OFFSET = 1_000_003                                   # the mask generator's seed = this + the run's seed
SEEDS = (0, 1, 2)
ADAPT_SEEDS = {'W': (0, 1, 2), 'C': (0, 1, 2), 'M': (0,)}
ADAPTED = {'s0a': 's0', 's2a': 's2', 'mka': 'mk', 'msa': 'ms', 's2xa': 's2x'}
MASK = {'ratio': 'per cell r ~ U(0.05, 0.95), each gene masked independently with probability r (new draw every step)',
        'indicator': 'binary mask m through a zero-initialised bias-free Linear(16,485 -> 1,024) added to the first encoder '
                     'layer pre-activation (= [x, m] concatenated at the input); m = 0 at inference',
        'input': 'log1p(1e4 x_visible / sum x_visible) (S0 transform over the visible genes; masked genes are 0)',
        'mk_target': 'counts of the masked genes as proportions among the masked genes: multinomial NLL of the masked '
                     'counts under softmax(decoder logits restricted to the masked genes) / masked molecules in the batch',
        'ms_target': 'part B of every gene (s2: multinomial NLL / N_B), input = part A with the masked genes set to 0'}


def log(msg):
    print(f'[objectives {time.strftime("%H:%M:%S")}] {msg}', flush=True)


def corpus_tag(arm, seed=0):
    return arm if seed == 0 else f'{arm}-seed{seed}'


def adapt_tag(arm, target, seed):
    return f'{arm}-adapt-{target}-seed{seed}'


def ckpt_path(tag):
    return CKPT / f'{tag}.pt'


def path_of(tag):
    """Checkpoint of a latent tag: s0 = S0; s2, s2-seed1, s2-seed2 = the base codec corpus checkpoints (read only);
    s2x = S2X_CKPT; everything else (new corpus arms, every adapted arm including s2a) = this module's."""
    if tag == 's0':
        return C1.S0_CKPT
    if tag in ('s2', 's2-seed1', 's2-seed2'):
        return CODEC / 'ckpt' / f'{tag}.pt'
    if tag == 's2x':
        return S2X_CKPT
    return ckpt_path(tag)


# ----------------------------------------------------------------------------------------------- models


def build(kind, n_batches, G, hidden=1024):
    """The S0 architecture (codec build_model) plus, for the mask kinds, the mask-indicator projection.  The projection is
    created with the global RNG state saved and restored, so the base initialisation and every later draw match s2's
    for the same seed."""
    import torch
    model = C1.build_model('gauss' if kind == 'gauss' else 'split', 128, n_batches, G)
    if kind in MASK_KINDS:
        state = torch.get_rng_state()
        model.mask_proj = torch.nn.Linear(G, hidden, bias=False)
        torch.set_rng_state(state)
        torch.nn.init.zeros_(model.mask_proj.weight)
    return model


def masked_encode(model, x, m):
    """encoder(x) with the mask indicator added to the first layer's pre-activation (Linear -> + W_m m -> LayerNorm ->
    SiLU -> Dropout, then the other layers); m = 0 gives model.encode(x)."""
    first = model.encoder.layers[0]
    h = first[0](x) + model.mask_proj(m)
    for layer in list(first)[1:]:
        h = layer(h)
    for layer in model.encoder.layers[1:]:
        h = layer(h)
    return model.mu(h), model.logvar(h).clamp(-8.0, 8.0)


def arm_loss(kind, model, rid, col, val, n, batch, gen, gen_mask=None, p_range=(0.3, 0.95), r_range=R_RANGE):
    """One minibatch loss.  split / gauss: count_splitting_codec.arm_loss unchanged.  mask / masksplit: see the module
    docstring; the thinning draws use `gen` exactly as s2 does and the mask draws a separate generator `gen_mask`, so
    with the same seed and rows ms gets s2's splits at every step."""
    import torch
    if kind in ('split', 'gauss'):
        return C1.arm_loss(kind, model, rid, col, val, n, batch, gen, p_range=p_range)
    G = model.n_genes
    dev = val.device
    if kind == 'masksplit':
        p = p_range[0] + (p_range[1] - p_range[0]) * torch.rand(n, device=dev, generator=gen)
        a = torch.binomial(val, p[rid], generator=gen)
        Xin = C1.scatter(n, G, rid, col, a)
        XB = C1.scatter(n, G, rid, col, val - a)
    else:
        Xin = C1.scatter(n, G, rid, col, val)
    r = r_range[0] + (r_range[1] - r_range[0]) * torch.rand(n, 1, device=dev, generator=gen_mask)
    M = (torch.rand(n, G, device=dev, generator=gen_mask) < r).float()
    mu, _ = masked_encode(model, C1.enc_input(Xin * (1.0 - M)), M)
    logits = model.decode(mu, batch)
    if kind == 'masksplit':
        logp = torch.log_softmax(logits, 1)
        n_mol = XB.sum().clamp_min(1.0)
        nll = -(XB * logp).sum() / n_mol
        return nll, {'nll': float(nll.detach()), 'masked_fraction': float(M.mean())}
    XT = Xin * M
    logp = torch.log_softmax(logits.masked_fill(M == 0, float('-inf')), 1)
    logp = torch.where(M > 0, logp, torch.zeros_like(logp))
    n_mol = XT.sum().clamp_min(1.0)
    nll = -(XT * logp).sum() / n_mol
    return nll, {'nll': float(nll.detach()), 'masked_fraction': float(M.mean()),
                 'masked_molecule_fraction': float(XT.sum() / Xin.sum().clamp_min(1.0))}


def load_s0_as_arm(device):
    """S0's network in this module's format (build('gauss') with S0's state dict, strict)."""
    import torch
    from cellworldmodel.foundation.vae_eval import load_vae_checkpoint
    if sha(C1.S0_CKPT) != C1.S0_SHA:
        raise SystemExit('the S0 checkpoint changed')
    loaded = load_vae_checkpoint(C1.S0_CKPT, torch.device('cpu'))
    state = loaded.model.state_dict()
    n_batches = len(read_json(C1.DATA / 'corpus' / 'pack.json')['leaf_code'])
    model = build('gauss', n_batches, int(loaded.config['n_genes']))
    model.load_state_dict(state)
    return model.to(device), {k: v.detach().clone() for k, v in state.items()}


def load_arm(path, device):
    """(model, kind, ckpt) of a checkpoint of this module or of the base codec, or S0 itself."""
    import torch
    if Path(path) == C1.S0_CKPT:
        model, _ = load_s0_as_arm(device)
        return model.eval(), 'gauss', {'arm': 's0', 'kind': 'gauss', 'latent': 128}
    ck = torch.load(path, map_location='cpu', weights_only=False)
    model = build(ck['kind'], ck['n_batches'], ck['G'])
    model.load_state_dict(ck['state_dict'])
    return model.to(device).eval(), ck['kind'], ck


# ----------------------------------------------------------------------------------------------- data (read only)


@functools.lru_cache(maxsize=None)
def target_data(name):
    return C1.load_target(name)


@functools.lru_cache(maxsize=None)
def e3_data(name):
    return C1.load_e3(name)


@functools.lru_cache(maxsize=None)
def heldout_data(name):
    import scipy.sparse as sp
    with np.load(HELD / f'{name}.npz') as z:
        G = len(z['mask'])
        n = len(z['A_indptr']) - 1
        return {'A': sp.csr_matrix((z['A_data'], z['A_indices'], z['A_indptr']), shape=(n, G)),
                'B': sp.csr_matrix((z['B_data'], z['B_indices'], z['B_indptr']), shape=(n, G)),
                'mask': z['mask'], 'rows': z['rows']}


class CorpusHead:
    """The first rows of a packed split (smoke tests only)."""

    def __init__(self, split, n_rows):
        d = C1.DATA / 'corpus'
        ip = np.load(d / f'{split}_indptr.npy')[:n_rows + 1]
        nnz = int(ip[-1])
        self.indptr = ip
        self.indices = np.fromfile(d / f'{split}_indices.int16', dtype='<i2', count=nnz)
        self.data = np.fromfile(d / f'{split}_data.uint16', dtype='<u2', count=nnz)
        with np.load(d / f'{split}_meta.npz') as z:
            self.meta = {k: z[k][:n_rows] for k in z.files}
        self.n = n_rows
        rec = read_json(d / 'pack.json')
        self.leaf_code, self.G = rec['leaf_code'], rec['n_genes']


# ----------------------------------------------------------------------------------------------- training


def recipe_record(kind):
    out = {**C1.RECIPE}
    if kind in MASK_KINDS:
        out['masking'] = MASK
    return out


def train_loop(model, kind, data, n_steps, B, lr, sample, gen, gen_mask, monitor, device, batch_of=None):
    """count_splitting_codec.train's loop with this module's loss (the optimizer, schedule, clipping and logging are the
    codec's)."""
    import torch
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=C1.RECIPE['weight_decay'])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=n_steps, pct_start=0.1)
    mon_A, mon_B, mon_mask = monitor
    hist = []
    t_loop = time.time()
    for step in range(n_steps):
        model.train()
        rows = sample()
        batch = None if batch_of is None else batch_of[rows]
        rid, col, val = data.gather(rows)
        loss, parts = arm_loss(kind, model, rid, col, val, B, batch, gen, gen_mask, p_range=tuple(C1.RECIPE['p_range']))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), C1.RECIPE['grad_clip'])
        opt.step()
        sched.step()
        if not torch.isfinite(loss):
            raise SystemExit(f'non-finite loss at step {step}')
        if step % 100 == 0 or step == n_steps - 1:
            rec = {'step': step, 'loss': float(loss), 'grad_norm': float(gn), 'lr': float(sched.get_last_lr()[0]), **parts,
                   'seconds': round(time.time() - t_loop, 1)}
            if step % 1000 == 0 or step == n_steps - 1:
                model.eval()
                a, b = C1.split_nll(model, kind, mon_A, mon_B, device, mon_mask)
                rec['monitor_split_nll'] = float(a.sum() / b.sum())
            hist.append(rec)
            log(json.dumps(rec))
    return hist


def train_corpus(arm, seed=0, device_name='cuda', steps=None, smoke_rows=None):
    """A new arm on the corpus train split (count_splitting_codec.train, corpus branch, with this module's loss)."""
    import torch
    started = time.time()
    device = C1.torch_device(device_name)
    kind = NEW[arm]['kind']
    out = ckpt_path(corpus_tag(arm, seed))
    if out.exists():
        raise SystemExit(f'{out} exists')
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    gen_mask = torch.Generator(device=device).manual_seed(MASK_SEED_OFFSET + seed)
    Cp = C1.Corpus('train') if smoke_rows is None else CorpusHead('train', smoke_rows)
    leaf = Cp.meta['leaf']
    data = C1.GpuCsr(Cp.indptr, Cp.indices, Cp.data, Cp.G, device)
    sampler = C1.LeafSampler(leaf, 0.5, seed)
    n_batches, G = len(Cp.leaf_code), Cp.G
    n_steps, B, lr = steps or C1.RECIPE['steps'], C1.RECIPE['batch'], C1.RECIPE['lr']
    leaf_t = torch.as_tensor(leaf.astype(np.int64), device=device)
    data_info = {'split': 'train', 'n_cells': int(data.n), 'nnz': int(data.indptr[-1]), 'smoke_rows': smoke_rows,
                 'pack_sha256': sha(C1.DATA / 'corpus' / 'pack.json')}
    del Cp
    log(f'{arm} seed {seed} corpus: data on {device} in {time.time() - started:.0f}s ({data.n} cells)')
    model = build(kind, n_batches, G).to(device)
    if smoke_rows is None:
        _, mon_rows = C1.corpus_val_rows()
    else:
        mon_rows = np.arange(min(500, smoke_rows))
    Kmon, _ = C1.corpus_csr('val', mon_rows)
    mon_A, mon_B = C1.thin_csr(Kmon, C1.NLL_SEED + 7)
    hist = train_loop(model, kind, data, n_steps, B, lr,
                      lambda: torch.as_tensor(sampler.sample(B), device=device), gen, gen_mask, (mon_A, mon_B, None),
                      device, batch_of=leaf_t)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ck = {'state_dict': state, 'arm': arm, 'kind': kind, 'latent': 128, 'beta': None, 'G': G, 'n_batches': n_batches,
          'leaf_code': read_json(C1.DATA / 'corpus' / 'pack.json')['leaf_code'], 'recipe': recipe_record(kind),
          'adapt_target': None, 'init': None, 'data': data_info, 'history': hist, 'steps': n_steps, 'batch': B,
          'seed': seed, 'seconds': round(time.time() - started, 1), 'environment': env()}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    write_json(out.with_suffix('.json'), {k: v for k, v in ck.items() if k != 'state_dict'} | {'sha256': sha(out)})
    log(f'saved {out} ({ck["seconds"]}s)')
    return out


def init_of(arm):
    """(state dict, kind, init record) of an adaptation's starting point: S0, the codec s2, or this module's seed-0
    corpus checkpoint."""
    import torch
    if arm == 's0':
        _, state = load_s0_as_arm('cpu')
        return state, 'gauss', {'path': str(C1.S0_CKPT), 'sha256': C1.S0_SHA, 'arm': 's0'}
    path = S2_CKPT if arm == 's2' else (S2X_CKPT if arm == 's2x' else ckpt_path(corpus_tag(arm, 0)))
    if arm == 's2' and sha(S2_CKPT) != S2_SHA:
        raise SystemExit('the s2 checkpoint changed')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if ck['arm'] != arm or ck['latent'] != 128 or ck.get('seed', 0) != 0:
        raise SystemExit(f'{path} is not the seed-0 corpus checkpoint of {arm}')
    info = {'path': str(path), 'sha256': sha(path), 'arm': arm, 'beta': ck.get('beta')}
    if arm == 's2x':                                          # its decoder has one residual code per leaf of its corpus
        info.update(n_batches=ck['n_batches'], leaf_code=ck['leaf_code'])
    return ck['state_dict'], ck['kind'], info


def adapt(arm, target, seed, device_name='cuda', steps=None, limit_fit=None):
    """Adapt a corpus arm (or S0) on a target's fit cells with its own objective: the codec ADAPT recipe, seed = torch,
    numpy, minibatch rows and the arm's random draws."""
    import torch
    started = time.time()
    device = C1.torch_device(device_name)
    tag = adapt_tag(ADAPTED_OF[arm], target, seed)
    out = ckpt_path(tag)
    if out.exists():
        raise SystemExit(f'{out} exists')
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    gen_mask = torch.Generator(device=device).manual_seed(MASK_SEED_OFFSET + seed)
    T = target_data(target)
    fit = T['fit'] if limit_fit is None else T['fit'][:limit_fit]
    X = T['counts'][fit]
    data = C1.GpuCsr.from_scipy(X, device)
    rng_ad = np.random.default_rng(seed)
    leaf_code = read_json(C1.DATA / 'corpus' / 'pack.json')['leaf_code']
    n_batches, G = len(leaf_code), X.shape[1]
    n_steps, B, lr = steps or C1.ADAPT['steps'], min(C1.ADAPT['batch'], X.shape[0]), C1.ADAPT['lr']
    data_info = {'target': target, 'n_fit_cells': int(X.shape[0]), 'fit_digest': digest(fit),
                 'o2_fit_digest': read_json(C1.DATA / 'targets' / 'fit_digests.json')[target],
                 'limit_fit': limit_fit}
    state0, kind, init_info = init_of(arm)
    if 'n_batches' in init_info:                              # s2x: the decoder codes of its own corpus
        n_batches, leaf_code = init_info.pop('n_batches'), init_info.pop('leaf_code')
    model = build(kind, n_batches, G)
    model.load_state_dict(state0)
    model = model.to(device)
    log(f'{arm} adapt {target} seed {seed}: data on {device} in {time.time() - started:.0f}s ({data.n} cells)')
    e3 = e3_data(target)
    monitor = (e3['A'][:C1.N_MONITOR], e3['B'][:C1.N_MONITOR], e3['mask'])
    hist = train_loop(model, kind, data, n_steps, B, lr,
                      lambda: torch.as_tensor(rng_ad.choice(data.n, size=B, replace=False), device=device), gen,
                      gen_mask, monitor, device)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    unchanged = [k for k, v in state.items() if torch.equal(v, state0[k])]
    ck = {'state_dict': state, 'arm': ADAPTED_OF[arm], 'kind': kind, 'latent': 128, 'beta': init_info.get('beta'),
          'G': G, 'n_batches': n_batches, 'leaf_code': leaf_code,
          'recipe': {**C1.ADAPT, 'objective_of': arm, **({'masking': MASK} if kind in MASK_KINDS else {})},
          'adapt_target': target, 'init': init_info, 'data': data_info, 'history': hist, 'steps': n_steps, 'batch': B,
          'seed': seed, 'state_tensors_equal_to_init': len(unchanged), 'state_tensors': len(state),
          'seconds': round(time.time() - started, 1), 'environment': env()}
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out)
    write_json(out.with_suffix('.json'), {k: v for k, v in ck.items() if k != 'state_dict'} | {'sha256': sha(out)})
    log(f'saved {out} ({ck["seconds"]}s; {len(unchanged)}/{len(state)} tensors equal to the init)')
    return out


ADAPTED_OF = {v: k for k, v in ADAPTED.items()}                # corpus arm -> adapted name (s0 -> s0a, ...)


# ----------------------------------------------------------------------------------------------- encode + E3


def encode(path, device_name='cuda', limit=None):
    """Latents (posterior mean / deterministic code, full input, nothing masked) and E3 of one checkpoint: corpus arms
    (and S0) on every cell of W, C, M with E3 on corpus validation, each target's codec E3 cells (fit cells) and its
    held-out cells; adapted arms on their own target (same sets)."""
    device = C1.torch_device(device_name)
    model, kind, ck = load_arm(path, device)
    tag = 's0' if Path(path) == C1.S0_CKPT else Path(path).stem
    out_dir = LAT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = (ck['adapt_target'],) if ck.get('adapt_target') else TARGETS
    rec = {'utc': now(), 'checkpoint': str(path), 'checkpoint_sha256': sha(path), 'arm': ck['arm'], 'kind': kind,
           'seed': ck.get('seed'), 'adapt_target': ck.get('adapt_target'), 'environment': env(), 'e3': {},
           'latent': {}, 'limit': limit}
    sets = [('corpus', e3_data('corpus'))]
    for name in targets:
        sets += [(f'{name}-fit', e3_data(name)), (f'{name}-heldout', heldout_data(name))]
    for set_name, e3 in sets:
        A, B = (e3['A'], e3['B']) if limit is None else (e3['A'][:limit], e3['B'][:limit])
        nll, nb = C1.split_nll(model, kind, A, B, device, e3['mask'])
        np.savez(out_dir / f'e3-{set_name}.npz', nll=nll, n=nb)
        rec['e3'][set_name] = {'nll_per_molecule': float(nll.sum() / nb.sum()), 'cells': int(len(nll))}
        log(f'{tag} E3 {set_name}: {rec["e3"][set_name]}')
    for name in targets:
        K = target_data(name)['counts']
        Z = C1.encode_csr(model, K if limit is None else K[:limit], device)
        rec['latent'][name] = {'n': int(Z.shape[0]), 'd': int(Z.shape[1]), 'finite': bool(np.isfinite(Z).all())}
        if tag == 's0' and limit is None:                     # S0 path against the codec's S0 latents
            ref = np.load(CODEC_LAT / 's0' / f'{name}.npz')['z']
            rec['latent'][name]['max_abs_vs_codec_s0'] = float(np.abs(Z - ref).max())
        np.savez(out_dir / f'{name}.npz', z=Z)
        rec['latent'][name]['npz_sha256'] = sha(out_dir / f'{name}.npz')
        log(f'{tag} latent {name}: {rec["latent"][name]}')
    if kind in MASK_KINDS:                                     # m = 0 leaves the S0-architecture encoder unchanged
        import torch
        K = target_data(targets[0])['counts'][:512]
        x = C1.enc_input(torch.as_tensor(K.toarray(), device=device))
        with torch.no_grad():
            a, _ = model.encode(x, None)
            b, _ = masked_encode(model, x, torch.zeros_like(x))
        rec['mask_zero_equals_plain_encode'] = {'bitwise': bool(torch.equal(a, b)),
                                                'max_abs': float((a - b).abs().max())}
    write_json(out_dir / 'encode.json', rec)


# ----------------------------------------------------------------------------------------------- depth robustness

DEPTHS = (3000, 1000, 300, 100, 30, 10)
N_REP = 5
N_CELLTYPE, N_PER_LABEL, N_CLONE_MAX = 5000, 500, 5000
DEPTH_SEED = 20261002
HIGH_UMI_QUANTILE = 0.75


def depth_labels(name):
    """Per-cell labels of a target for the depth protocol: annotation (W cell type; C fate annotation; M D14 FACS bin),
    time point, clone (W: GEO clone matrix; C, M: Task metadata), sample (C, M).  Codes, -1 = none."""
    D = C1.diag_module()
    M = D.mods()
    if name == 'W':
        cf = M['cf']
        meta = cf.metadata()
        ann = meta['cell_type'].astype(str).to_numpy()
        t = meta['time'].to_numpy(dtype=float)
        clone = cf.clone_of_rows(cf.load_clone_matrix()).astype(np.int64)
        sample = np.full(len(ann), '', dtype=object)
    else:
        S = D.System(name, with_expr=False)
        m = S.task.meta
        ann = m['fate'].astype(str).to_numpy()
        t = m['time'].to_numpy(dtype=float)
        cl = m['clone'].astype(str).to_numpy()
        ok = (cl != '') & (cl != 'nan') & (cl != 'None')
        u = {c: i for i, c in enumerate(sorted(set(cl[ok])))}
        clone = np.array([u[c] if o else -1 for c, o in zip(cl, ok)], dtype=np.int64)
        sample = m['sample'].astype(str).to_numpy()

    def codes(a):
        a = np.asarray(a).astype(str)
        ok = (a != '') & (a != 'nan') & (a != 'None')
        names = sorted(set(a[ok]))
        idx = {c: i for i, c in enumerate(names)}
        return np.array([idx[c] if o else -1 for c, o in zip(a, ok)], dtype=np.int64), names

    ann_c, ann_n = codes(ann)
    t_c, t_n = codes(np.array([f'{x:g}' for x in t]))
    s_c, s_n = codes(sample)
    return {'annotation': ann_c, 'time': t_c, 'clone': clone, 'sample': s_c,
            'names': {'annotation': ann_n, 'time': t_n, 'sample': s_n}}


def depth_design():
    """For every target: the high-UMI held-out cells (non-fit cells whose vocabulary total is at least the target's 75th
    percentile over all cells), their labels, and for each of 5 replicates the cells of each task:
      annotation  up to 5,000 annotated cells (Svensson's cluster accuracy)
      time        up to 500 per time point (condition accuracy)
      sample      up to 500 per sample (C, M; sample accuracy)
      clone       every cell of a clone with >= 2 such cells at the same time point (up to 5,000, whole groups)
    The union of a replicate's cells is thinned to each depth by Binomial(x, d / L) with seed DEPTH_SEED + 100 r + k."""
    DEPTH.mkdir(parents=True, exist_ok=True)
    rec = {'utc': now(), 'environment': env(), 'depths': list(DEPTHS), 'replicates': N_REP, 'targets': {}}
    for name in TARGETS:
        target = DEPTH / f'{name}.npz'
        if target.exists():
            raise SystemExit(f'{target} exists')
        T = target_data(name)
        K = T['counts']
        tot = np.asarray(K.sum(1)).ravel()
        q = float(np.quantile(tot, HIGH_UMI_QUANTILE))
        held = np.setdiff1d(np.arange(K.shape[0]), T['fit'])
        hi = held[tot[held] >= q]
        lab = depth_labels(name)
        L = {k: lab[k][hi] for k in ('annotation', 'time', 'clone', 'sample')}
        arrays = {'rows': hi, 'totals': tot[hi], **{f'label_{k}': v for k, v in L.items()}}
        info = {'n_high_umi_heldout': int(len(hi)), 'quantile_75': q, 'min_total': float(tot[hi].min()),
                'label_names': lab['names'], 'tasks': {}}
        for r in range(N_REP):
            rng = np.random.default_rng(DEPTH_SEED + 7 * r)
            task = {}
            ann = np.flatnonzero(L['annotation'] >= 0)
            task['annotation'] = np.sort(rng.choice(ann, size=min(N_CELLTYPE, len(ann)), replace=False))
            for key in ('time', 'sample'):
                pick = []
                for c in np.unique(L[key][L[key] >= 0]):
                    pool = np.flatnonzero(L[key] == c)
                    pick.append(rng.choice(pool, size=min(N_PER_LABEL, len(pool)), replace=False))
                task[key] = np.sort(np.concatenate(pick)) if pick else np.zeros(0, np.int64)
            grp = {}
            for i in np.flatnonzero(L['clone'] >= 0):
                grp.setdefault((int(L['clone'][i]), int(L['time'][i])), []).append(i)
            groups = [np.array(g) for g in grp.values() if len(g) >= 2]
            order = rng.permutation(len(groups))
            chosen, n_c = [], 0
            for gi in order:
                if n_c + len(groups[gi]) > N_CLONE_MAX:
                    continue
                chosen.append(groups[gi])
                n_c += len(groups[gi])
            task['clone'] = np.sort(np.concatenate(chosen)) if chosen else np.zeros(0, np.int64)
            union = np.unique(np.concatenate([v for v in task.values()]))
            arrays[f'r{r}_union'] = union
            for k, v in task.items():
                arrays[f'r{r}_{k}'] = np.searchsorted(union, v)            # positions in the union
            info['tasks'][f'r{r}'] = {k: int(len(v)) for k, v in task.items()} | {'union': int(len(union))}
        np.savez(target, **arrays)
        info['npz_sha256'] = sha(target)
        rec['targets'][name] = info
        log(f'depth design {name}: {json.dumps(info)[:400]}')
    write_json(DEPTH / 'design.json', rec)


_THIN = {}                                                     # (target, replicate, depth) -> thinned CSR, shared by
                                                              # every encoder of one job (the draws are seeded)


def thin_cached(key, K, depth, seed):
    if key not in _THIN:
        _THIN[key] = thin_to(K, depth, seed)
    return _THIN[key]


def thin_to(K, depth, seed):
    """Binomial thinning of each row of an integer CSR to an expected total of `depth` (p = depth / row total)."""
    import scipy.sparse as sp
    K = sp.csr_matrix(K)
    tot = np.asarray(K.sum(1)).ravel()
    p = np.minimum(1.0, depth / np.maximum(tot, 1.0))
    rows = np.repeat(np.arange(K.shape[0]), np.diff(K.indptr))
    rng = np.random.default_rng(seed)
    a = rng.binomial(np.rint(K.data).astype(np.int64), p[rows]).astype(np.float32)
    return sp.csr_matrix((a, K.indices.copy(), K.indptr.copy()), shape=K.shape)


def nn_correct(Z, labels, groups=None):
    """1 if the nearest other cell (Euclidean) has the same label; with groups, the search stays inside each group
    (the clone task: within a time point)."""
    import torch
    out = np.zeros(len(labels), dtype=np.int8)
    parts = [np.arange(len(labels))] if groups is None else [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for idx in parts:
        if len(idx) < 2:
            continue
        z = Z[torch.as_tensor(idx, device=Z.device)]
        d = torch.cdist(z, z)
        d.fill_diagonal_(float('inf'))
        nn = d.argmin(1).cpu().numpy()
        out[idx] = (labels[idx][nn] == labels[idx]).astype(np.int8)
    return out


def depth_measure(path, device_name='cuda', smoke=False):
    """Svensson's protocol for one encoder on its targets (corpus arms: W, C, M; adapted arms: their own target): per
    replicate and depth, nearest-neighbour label agreement per task (raw latent and fit-z-scored latent), distance to
    the all-zero cell's code (absolute and relative to the full-depth distance) and the displacement from the cell's
    full-depth code (relative to the RMS spread of the full-depth codes)."""
    import torch
    device = C1.torch_device(device_name)
    model, kind, ck = load_arm(path, device)
    tag = 's0' if Path(path) == C1.S0_CKPT else Path(path).stem
    targets = (ck['adapt_target'],) if ck.get('adapt_target') else TARGETS
    out_dir = OUT / 'depth' / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    G = 16485
    with torch.no_grad():
        z0, _ = model.encode(torch.zeros(1, G, device=device), None)
    z0 = z0.float()
    for name in targets:
        target = out_dir / f'{name}.npz'
        if target.exists():
            log(f'{target} exists')
            continue
        started = time.time()
        with np.load(DEPTH / f'{name}.npz') as z:
            des = {k: z[k] for k in z.files}
        K_all = target_data(name)['counts']
        lat = np.load(LAT / tag / f'{name}.npz')['z']               # this encoder's full-depth codes of all cells
        fit = target_data(name)['fit']
        ref = lat[fit] if len(lat) == K_all.shape[0] else lat       # smoke: only the first cells were encoded
        mu = torch.as_tensor(ref.mean(0), device=device).float()
        sd = torch.as_tensor(np.maximum(ref.std(0), 1e-6), device=device).float()
        arrays, summary, digests = {}, {}, {}
        n_rep, depths = (1, DEPTHS[:2]) if smoke else (N_REP, DEPTHS)
        for r in range(n_rep):
            union = des[f'r{r}_union']
            if smoke:
                for k in [k for k in des if k.startswith(f'r{r}_') and k != f'r{r}_union']:
                    des[k] = des[k][des[k] < 300]
                union = union[:300]
            K = K_all[des['rows'][union]]
            zf = torch.as_tensor(C1.encode_csr(model, K, device), device=device).float()
            spread = float(torch.sqrt(((zf - zf.mean(0)) ** 2).sum(1).mean()))
            dist_full = torch.linalg.norm(zf - z0, dim=1)
            for k, d in enumerate(('full',) + depths):
                if d == 'full':
                    Kd, zd = K, zf
                else:
                    Kd = thin_cached((name, r, d, smoke), K, d, DEPTH_SEED + 100 * r + k)
                    digests[f'r{r}_{d}'] = digest(Kd.data)
                    zd = torch.as_tensor(C1.encode_csr(model, Kd, device), device=device).float()
                for space, Z in (('raw', zd), ('z', (zd - mu) / sd)):
                    for task in ('annotation', 'time', 'sample', 'clone'):
                        pos = des[f'r{r}_{task}']
                        if not len(pos):
                            continue
                        lab = des[f'label_{task}'][union][pos]
                        grp = des['label_time'][union][pos] if task == 'clone' else None
                        arrays[f'r{r}_{d}_{space}_{task}'] = nn_correct(Z[torch.as_tensor(pos, device=device)], lab, grp)
                bias = torch.linalg.norm(zd - z0, dim=1)
                arrays[f'r{r}_{d}_bias'] = bias.cpu().numpy().astype(np.float32)
                arrays[f'r{r}_{d}_bias_rel'] = (bias / dist_full.clamp_min(1e-12)).cpu().numpy().astype(np.float32)
                arrays[f'r{r}_{d}_disp_rel'] = (torch.linalg.norm(zd - zf, dim=1) / spread).cpu().numpy().astype(np.float32)
                summary[f'r{r}_{d}'] = {
                    'mean_total': float(np.asarray(Kd.sum(1)).mean()),
                    **{f'{space}_{task}': float(arrays[f'r{r}_{d}_{space}_{task}'].mean())
                       for space in ('raw', 'z') for task in ('annotation', 'time', 'sample', 'clone')
                       if f'r{r}_{d}_{space}_{task}' in arrays},
                    'bias_rel_mean': float(arrays[f'r{r}_{d}_bias_rel'].mean()),
                    'disp_rel_mean': float(arrays[f'r{r}_{d}_disp_rel'].mean())}
            log(f'depth {tag} {name} r{r}: ' + json.dumps({d: {k: round(v, 3) for k, v in summary[f"r{r}_{d}"].items()
                                                                if k in ('raw_annotation', 'bias_rel_mean')}
                                                            for d in ('full',) + depths}))
        np.savez_compressed(target, **arrays)
        write_json(out_dir / f'{name}.json', {'utc': now(), 'checkpoint': str(path), 'checkpoint_sha256': sha(path),
                                              'design_sha256': sha(DEPTH / f'{name}.npz'), 'thinned_digests': digests,
                                              'summary': summary, 'npz_sha256': sha(target),
                                              'bias_code_norm': float(torch.linalg.norm(z0)),
                                              'seconds': round(time.time() - started, 1), 'environment': env()})
        log(f'depth {tag} {name} done {time.time() - started:.0f}s')


# ----------------------------------------------------------------------------------------------- job


def job(tasks, device_name='cuda', steps=None, limit=None, smoke_rows=None):
    """GPU job, tasks in order; every step is skipped when its output exists, so a resubmitted job resumes:
      mk / mk#1        train the corpus arm (seed 0 / 1), then encode it
      mk@W#0           adapt the seed-0 corpus arm (s0, s2, mk, ms) on W with adaptation seed 0, then encode it
      s0               encode S0
      encode=<tag>     encode an existing checkpoint (path_of)
      depth=<tag>      the depth protocol for a checkpoint (path_of; encoded first if needed)"""
    for task in tasks:
        if task == 's0':
            if not (LAT / 's0' / 'encode.json').exists():
                encode(C1.S0_CKPT, device_name, limit)
            continue
        if task.startswith('depth='):
            tag = task.split('=', 1)[1]
            path = path_of(tag)
            if not (LAT / tag / 'encode.json').exists():
                encode(path, device_name, limit)
            depth_measure(path, device_name, smoke=limit is not None)
            continue
        if task.startswith('encode='):                      # an existing checkpoint (s2, s2-seed1, ...): latents and E3
            tag = task.split('=', 1)[1]
            if not (LAT / tag / 'encode.json').exists():
                encode(path_of(tag), device_name, limit)
            continue
        arm_seed, _, target = task.partition('@')
        if target:
            target, _, sd = target.partition('#')
            arm = arm_seed
            tag = adapt_tag(ADAPTED_OF[arm], target, int(sd))
            if not ckpt_path(tag).exists():
                adapt(arm, target, int(sd), device_name, steps, limit_fit=limit)
            if not (LAT / tag / 'encode.json').exists():
                encode(ckpt_path(tag), device_name, limit)
            continue
        arm, _, sd = arm_seed.partition('#')
        tag = corpus_tag(arm, int(sd) if sd else 0)
        if not ckpt_path(tag).exists():
            train_corpus(arm, int(sd) if sd else 0, device_name, steps, smoke_rows)
        if not (LAT / tag / 'encode.json').exists():
            encode(ckpt_path(tag), device_name, limit)


def main():
    global ROOT, CKPT, OUT, LAT, DEPTH
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('stage', choices=['job', 'depth-design'])
    ap.add_argument('--tasks', nargs='*', default=[])
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--smoke', action='store_true', help='2 steps, 2,000 corpus rows, 500 cells per set, under scratch/')
    args = ap.parse_args()
    if args.smoke:
        ROOT = ROOT / 'scratch' / f'smoke-{time.strftime("%H%M%S")}'
        CKPT, OUT = ROOT / 'ckpt', ROOT / 'out'
        LAT = OUT / 'latent'
        C1.CKPT, C1.OUT = CKPT, OUT
        log(f'smoke root {ROOT} (depth design read from {DEPTH})')
    if args.stage == 'job':
        job(args.tasks, args.device, steps=2 if args.smoke else None, limit=500 if args.smoke else None,
            smoke_rows=2000 if args.smoke else None)
    elif args.stage == 'depth-design':
        depth_design()


if __name__ == '__main__':
    main()
