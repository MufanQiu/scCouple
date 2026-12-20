#!/usr/bin/env python3
"""Output adapters on frozen generators, with a training-cell bootstrap.

Question: with the generator frozen and only a small head trained on its output, how much lower is the test energy
distance when the frozen generator is the pretrained one than when it is a randomly initialized one, and with what
interval from a bootstrap over training cells?

Encoder space.  The environment variable PROBE_SPACE selects the space: 's2xe' (the shared space; the forecasting
pipeline's output-adapter stage sets it, and the reported results use it) or 's2x' (the earlier space, the default).
The space fixes the representation root, the pretrained generator, the from-scratch recipe whose architecture the
random generators copy, and the joint tables the scoring matches.

Generators (all frozen; `--dit-size small`, time scales 19, the from-scratch recipe's architecture): the pretrained
generator (in the earlier space two pretrained variants) and R0, R1, R2 (the from-scratch recipe's model as constructed
for seed 0, 1, 2, before any update).  Head: the zero-initialized output-displacement adapter of the core package
(model/output_adapter.py, hidden width 64) on the generator's output.  Head training: the benchmark's energy fine-tuning
objective, on the head only.

Subcommands
  cache    one generator x benchmark: the frozen generator's outputs, computed once.  train: every training cell of
           every source time, for every horizon of the sampler's transitions, M = 32 noise draws (CPU generators keyed
           by benchmark and transition, the same draws for every generator); val: every validation cell of the first
           time point, 8 draws per target time; test: the unified evaluator's own query (test cells of the first time
           point, K = 8, CUDA generator seeded with the noise seed 0 / 1 / 2, batches of 512), raw coordinates.
  fit      batched head fits on the caches: one lane = (generator, replicate, learning rate); lanes of one replicate
           share every random draw (sampler batches, sample choice, head initialization, training-cell resample).
           Mirrors the core training loop for the head: losses MMD^2 (multi-sigma), energy (standardized, same-source
           pairs left out), drift (stop-gradient); the downhill term reads only the frozen generator, so it is constant
           for the head and left out (its own uncertainty weight is independent); homoscedastic uncertainty weights;
           AdamW (0.9, 0.95), weight decay 0.01, warmup-cosine, gradient clipping at 1.0 on the head; validation every
           100 updates with the recipe's val_energy_standardized_mean (core energy_distance_loss, float64, 512
           validation sources, 1,024 targets per time); selection after warmup, patience and min-delta as the recipe.
  score    test metrics of fitted heads on the cached test outputs, with the unified evaluator's protocol (target pools
           and CRC32 cuts, n per target as in the joint tables): energy distance (float64), MMD^2 (BranchSBM biased,
           fixed sigmas), variance ratio; plain (fixed test cells) and hierarchical (test cells resampled per
           replicate).
  grid     the learning-rate grid (head seeds 0-2, every arm x every grid learning rate), then the selection.
  boot     bootstrap replicates at the selected learning rates and budget, then their scores.
  collect  results.json: per benchmark the selection, the full-data fits, the bootstrap contrasts (pretrained minus
           random, Holm across benchmarks) and the comparisons with the full fine-tunes and the best baseline.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np

from experiments.common import paths

# Earlier space: outputs of earlier runs that this repository reads but does not regenerate (pretraining runs, their
# fine-tunes and joint tables), and the representation root of that space.
PV1 = paths.work('earlier_runs', 'perf1002_pretrain-v1')
ROOT = Path(os.environ.get('PROBE_ROOT', str(paths.work('earlier_runs', 'perf1005_probe-v1'))))
REPS = paths.work('earlier_runs', 'shared_space_pretraining', 'reps', 'n2nx128')
BENCHES = {  # benchmark -> (run_intermediate_eval dataset, representation directory)
    'weinreb': ('paper_weinreb_scvi128', 'weinreb'),
    'veres': ('paper_veres_scvi128', 'veres'),
    'zesta': ('paper_native_zestaspatial', 'zestaspatial'),
}
PRETRAINED = {
    'PT-SL-s2x+': PV1 / 'pretrain/PT-SL-s2xp/dyn_steps28400/model.pt',
    'PT-SL-s2x': PV1 / 'pretrain/PT-SL-s2x/dyn_steps28400/model.pt',
}
RANDOM = {'R0': 0, 'R1': 1, 'R2': 2}
BACKBONES = list(PRETRAINED) + list(RANDOM)
# The architecture and tau_init of the from-scratch recipe, read from its executed seed-0 fine-tune of each benchmark.
ARCH_RESULTS = PV1 / 'runs/a3x-es-s2x/runs/table1/{bench}/seed0/results.json'
N_PARAMS = 41_259_332
M_TRAIN = 32          # cached noise draws per (training cell, horizon)
K = 8                 # samples per source (recipe, validation and the unified evaluator)
HIDDEN = 64           # adapter width (fixed before any fit)
ADAPTER_SEED_OFFSET = 240925   # run_intermediate_eval: output_adapter_seed = seed + 240925
VAL_SOURCES, VAL_TARGETS = 512, 1024
TEST_NOISE_SEEDS = (0, 1, 2)
MAX_TARGET = 20000
# n per target time of the earlier space's joint tables (the smallest cloud of any arm); ZESTA from its baselines' size
JOINT_N = {'weinreb': {4.0: 5650, 6.0: 5650},
           'veres': {1.0: 1236, 2.0: 713, 3.0: 1238, 4.0: 1238, 5.0: 1238, 6.0: 1203, 7.0: 795}}
# the pretrained arms, the main one (the primary contrast) and the from-scratch arm of the space
PT_MAIN, PT_ARMS, ES_ARM = 'PT-SL-s2x+', ('PT-SL-s2x+', 'PT-SL-s2x'), 'E-S-s2x'
JOINT_DEFAULT = PV1 / 'a3x/tables/{bench}.json'
RECORD_PLAN = paths.repo('configs', 'forecasting', 'output_adapter_plan_earlier_space.json')
# PROBE_SPACE=s2xe runs the same design in the shared space: the pretrained generator and the from-scratch recipe's
# initializations R0-R2 of that space, its representation root (Weinreb: the pool view), the from-scratch recipe's
# seed-0 fine-tunes for the architecture and the space's joint tables; n per target is checked against those tables
# when they exist
PROBE_SPACE = os.environ.get('PROBE_SPACE', 's2x')
if PROBE_SPACE == 's2xe':
    S2XE_DYN = Path(os.environ.get('S2XE_DYN', str(paths.work('forecasting'))))
    ROOT = Path(os.environ.get('PROBE_ROOT', str(S2XE_DYN / 'output-adapter')))
    REPS = S2XE_DYN / 'space/tier1ws/reps/n2nxe128'
    PT_MAIN, PT_ARMS, ES_ARM = 'PT-SL-s2xe+', ('PT-SL-s2xe+',), 'E-S-s2xe'
    PRETRAINED = {PT_MAIN: S2XE_DYN / 'pretrain' / PT_MAIN / 'dyn_steps28400/model.pt'}
    BACKBONES = list(PRETRAINED) + list(RANDOM)
    # the from-scratch recipe's seed-0 run is the run of the learning rate selected on validation
    # (finetune/selection/<arm>-<bench>.json names it)
    ARCH_RESULTS = S2XE_DYN / 'finetune/selection' / (ES_ARM + '-{bench}.json')
    JOINT_N = {}
    for _bench in BENCHES:
        _table = S2XE_DYN / 'joint/tables' / f'{_bench}.json'
        if _table.exists():
            _n = json.loads(_table.read_text())['n_scored_per_target']   # the joint tables write [[time, n], ...]
            JOINT_N[_bench] = {float(t): int(n) for t, n in (_n.items() if isinstance(_n, dict) else _n)}
    JOINT_DEFAULT = S2XE_DYN / 'joint/tables/{bench}.json'
    RECORD_PLAN = paths.repo('configs', 'forecasting', 'forecasting_plan.json')
elif PROBE_SPACE != 's2x':
    raise SystemExit(f'PROBE_SPACE {PROBE_SPACE}: s2x or s2xe')


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def git_head(path):
    try:
        return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              check=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    import torch
    here = paths.repo()
    out = {'host': platform.node(), 'python': sys.version.split()[0], 'torch': torch.__version__,
           'numpy': np.__version__, 'slurm_job': os.environ.get('SLURM_JOB_ID'),
           'slurm_job_name': os.environ.get('SLURM_JOB_NAME'), 'outer_head': git_head(here),
           'core_head': git_head(here / 'src/cellworldmodel'), 'utc': utc()}
    if torch.cuda.is_available():
        out['gpu'] = torch.cuda.get_device_name(0)
    return out


def crc_seed(*parts):
    return zlib.crc32('|'.join(str(p) for p in ('probe-v1',) + parts).encode())


# ------------------------------------------------------------------------------------------------ data and backbones


def load_adapter(bench):
    if PROBE_SPACE == 's2xe':       # never a representation root of another space inherited from the environment
        have = os.environ.get('CWM_PAPER_BENCH_REPRESENTATION_ROOT')
        if have and Path(have).resolve() != REPS.resolve():
            raise SystemExit(f'CWM_PAPER_BENCH_REPRESENTATION_ROOT={have} is not the shared space root {REPS}')
        os.environ['CWM_PAPER_BENCH_REPRESENTATION_ROOT'] = str(REPS)
    os.environ.setdefault('CWM_PAPER_BENCH_REPRESENTATION_ROOT', str(REPS))
    os.environ.setdefault('CWM_PAPER_BENCH_STANDARDIZE_METRICS', '1')
    from cellworldmodel.benchmark.paper_bench_adapter import PaperBenchScVI128Adapter
    return PaperBenchScVI128Adapter(BENCHES[bench][1], seed=42)


def build_sampler(adapter, cfg):
    from cellworldmodel.training.transition_sampler import TimepointTransitionSampler
    return TimepointTransitionSampler(adapter, split_seed=42, endpoint_prob=cfg.get('md_endpoint_prob'),
                                      split_ratios=tuple(cfg.get('split_ratios', (0.7, 0.1, 0.2))))


def arch_results(bench):
    path = Path(str(ARCH_RESULTS).format(bench=bench))
    if PROBE_SPACE == 's2xe':                  # the selection record names the selected seed-0 run
        path = Path(json.loads(path.read_text())['run_dir']) / 'results.json'
    return path


def arch(bench):
    res = json.loads(arch_results(bench).read_text())
    return res['method'], dict(res['cfg']), float(res['tau_init'])


def build_backbone(bench, backbone, device, adapter_hidden=0, adapter_seed=0):
    """The backbone as run_intermediate_eval builds it: set_model_seed(seed), build_model, optional init checkpoint."""
    import torch
    from cellworldmodel.benchmark.registry import build_model
    from cellworldmodel.training.checkpointing import load_shape_matched_checkpoint
    method, cfg, tau = arch(bench)
    if adapter_hidden:
        cfg.update(output_adapter_hidden=int(adapter_hidden), output_adapter_seed=int(adapter_seed))
    seed = RANDOM.get(backbone, 0)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = build_model(method, 128, cfg, tau)
    info = {'backbone': backbone, 'construction_seed': seed, 'method': method, 'tau_init': tau,
            'arch_results': str(arch_results(bench))}
    if backbone in PRETRAINED:
        info['init'] = load_shape_matched_checkpoint(model, str(PRETRAINED[backbone]), min_match_ratio=1.0)
        info['checkpoint_sha256'] = sha256_file(PRETRAINED[backbone])
    n = sum(p.numel() for n_, p in model.named_parameters() if not n_.startswith('output_adapter.'))
    if n != N_PARAMS:
        raise RuntimeError(f'backbone has {n} parameters, expected {N_PARAMS}')
    info['n_params'] = n
    return model.to(device).eval(), cfg, info


def cache_path(bench, backbone):
    return ROOT / 'cache' / bench / f'{backbone}.pt'


def cmd_cache(args):
    backbones = list(args.backbone)
    if args.out and len(backbones) > 1:
        raise SystemExit('--out takes one backbone')
    for backbone in backbones:
        build_cache(argparse.Namespace(**{**vars(args), 'backbone': backbone}))
    return 0


def build_cache(args):
    import torch
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and not args.allow_cpu:
        raise SystemExit('the test cache needs the CUDA generator of the GPU scorer; --allow-cpu only for smoke tests')
    out = Path(args.out) if args.out else cache_path(args.bench, args.backbone)
    if out.exists():
        raise SystemExit(f'{out} exists')
    t0 = time.time()
    adapter = load_adapter(args.bench)
    model, cfg, info = build_backbone(args.bench, args.backbone, device)
    sampler = build_sampler(adapter, cfg)
    times = [float(t) for t in adapter.timepoints]
    t_first = times[0]
    limit = args.limit

    @torch.no_grad()
    def run(src, delta, eps):
        d = torch.full((src.shape[0],), float(delta), device=device, dtype=src.dtype)
        return model(src, d, eps)

    train, pools = {}, {}
    for s in times:
        pool = sampler.splits[s].train
        pools[str(s)] = np.asarray(pool if limit is None else pool[:limit])
    for s, t in sampler.pairs:
        pool = pools[str(s)]
        src_all = torch.from_numpy(adapter.coords_by_t[s][pool])
        gen = torch.Generator(device='cpu').manual_seed(crc_seed('train-eps', args.bench, s, t))
        out_st = torch.empty(len(pool), M_TRAIN, 128, dtype=torch.float32)
        for i in range(0, len(pool), args.chunk):
            src = src_all[i:i + args.chunk]
            eps = torch.randn(src.shape[0], M_TRAIN, 128, generator=gen)
            out_st[i:i + args.chunk] = run(src.to(device), t - s, eps.to(device)).cpu()
        train[f'{s}->{t}'] = out_st
        print(f'[{utc()}] train {s}->{t}: {tuple(out_st.shape)} {time.time() - t0:.0f}s', flush=True)
    val_pool = np.asarray(sampler.splits[t_first].val)[:limit]
    val_src = torch.from_numpy(adapter.coords_by_t[t_first][val_pool])
    val = {}
    for t in times[1:]:
        gen = torch.Generator(device='cpu').manual_seed(crc_seed('val-eps', args.bench, t))
        eps = torch.randn(len(val_pool), K, 128, generator=gen)
        val[str(t)] = torch.cat([run(val_src[i:i + 512].to(device), t - t_first, eps[i:i + 512].to(device)).cpu()
                                 for i in range(0, len(val_pool), 512)])
    test_pool = np.asarray(sampler.splits[t_first].test)[:limit]
    test_src = adapter.coords_by_t[t_first][test_pool]
    test = {}
    for n in TEST_NOISE_SEEDS:
        for t in times[1:]:
            # as the unified evaluator's predict: a fresh generator per target time, seeded with the arm seed
            gen = torch.Generator(device=device)
            gen.manual_seed(int(n))
            chunks = []
            for i in range(0, len(test_src), 512):
                zb = torch.from_numpy(test_src[i:i + 512]).to(device)
                eps = torch.randn(zb.shape[0], K, 128, device=device, generator=gen)
                chunks.append(run(zb, t - t_first, eps).cpu())
            test[f'{n}|{t}'] = torch.cat(chunks)
    payload = {
        'schema': 'probe-v1-cache-v1', 'bench': args.bench, 'backbone': args.backbone, 'times': times,
        'pairs': [list(p) for p in sampler.pairs], 'train': train, 'train_pools': pools,
        'val_pool': val_pool, 'val': val, 'test_pool': test_pool, 'test': test,
        'metric_mean': np.asarray(adapter.metric_mean, dtype=np.float32).reshape(-1),
        'metric_std': np.asarray(adapter.metric_std, dtype=np.float32).reshape(-1),
        'meta': {'created_utc': utc(), 'm_train': M_TRAIN, 'k': K, 'chunk': args.chunk, 'limit': limit,
                 'backbone_info': info, 'cfg': cfg, 'device': str(device), 'environment': environment(),
                 'eps': {'train': "CPU torch.Generator seeded crc32('probe-v1|train-eps|<bench>|<s>|<t>')",
                         'val': "CPU torch.Generator seeded crc32('probe-v1|val-eps|<bench>|<t>')",
                         'test': 'unified evaluator predict: CUDA generator seeded with the noise seed, 512 per batch'},
                 'input_fingerprints': {k: v.sha256 for k, v in adapter.input_fingerprints.items()},
                 'seconds': round(time.time() - t0, 1)},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, out)
    digest = sha256_file(out)
    (out.with_suffix('.json')).write_text(json.dumps({'path': str(out), 'sha256': digest, 'meta': payload['meta'],
                                                      'shapes': {k: list(v.shape) for k, v in train.items()}},
                                                     indent=1, default=str) + '\n')
    print(f'[{utc()}] wrote {out} sha256={digest[:12]} in {time.time() - t0:.0f}s', flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ batched head fits


def warmup_cosine(step, epochs, warmup_frac=0.05):
    """benchmark_loop.build_scheduler's lr_lambda."""
    warmup = max(1, int(round(float(warmup_frac) * epochs)))
    if step < warmup:
        return float(step + 1) / float(warmup)
    if epochs <= warmup:
        return 1.0
    progress = min(max(float(step - warmup) / float(max(1, epochs - warmup)), 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


class BatchedHeads:
    """L independent OutputDisplacementAdapter heads (hidden H) as stacked tensors, with their AdamW state."""

    def __init__(self, seeds, dim, hidden, delta_scale, shift, scale, device):
        import torch
        from cellworldmodel.model.output_adapter import OutputDisplacementAdapter
        mods = [OutputDisplacementAdapter(dim, hidden, delta_scale, int(s) + ADAPTER_SEED_OFFSET) for s in seeds]
        self.w1 = torch.stack([m.inp.weight.detach().t() for m in mods]).to(device).requires_grad_(True)
        self.b1 = torch.stack([m.inp.bias.detach() for m in mods]).to(device).requires_grad_(True)
        self.w2 = torch.stack([m.out.weight.detach().t() for m in mods]).to(device).requires_grad_(True)
        self.b2 = torch.stack([m.out.bias.detach() for m in mods]).to(device).requires_grad_(True)
        self.shift = torch.as_tensor(shift, dtype=torch.float32, device=device).reshape(-1)
        self.scale = torch.as_tensor(scale, dtype=torch.float32, device=device).reshape(-1)
        self.delta_scale = float(delta_scale)
        self.params = [self.w1, self.b1, self.w2, self.b2]

    def __call__(self, z, z_hat, delta, lanes=None):
        """z (L, B, D), z_hat (L, B, K, D), delta (L,) -> adapted (L, B, K, D)."""
        import torch
        import torch.nn.functional as F
        w1, b1, w2, b2 = (p if lanes is None else p[lanes] for p in self.params)
        L, B, Kk, D = z_hat.shape
        src = ((z - self.shift) / self.scale)[:, :, None, :].expand(L, B, Kk, D)
        disp = (z_hat - z[:, :, None, :]) / self.scale
        hor = (delta.to(z_hat.dtype) / self.delta_scale)[:, None, None, None].expand(L, B, Kk, 1)
        inp = torch.cat([src, disp, hor], dim=-1).reshape(L, B * Kk, 2 * D + 1)
        hidden = F.silu(torch.baddbmm(b1[:, None, :], inp, w1))
        corr = torch.baddbmm(b2[:, None, :], hidden, w2) * self.scale
        return z_hat + corr.reshape(L, B, Kk, D)

    def state(self, lane):
        return {name: p[lane].detach().clone() for name, p in zip(('w1', 'b1', 'w2', 'b2'), self.params)}


def adamw_step(params, grads, exp_avg, exp_avg_sq, step, lrs, mask, beta1=0.9, beta2=0.95, eps=1e-8, wd=0.01):
    """torch.optim.AdamW (single-tensor form) with a per-lane learning rate; lanes with mask 0 do not move."""
    import torch
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    for p, g, m, v in zip(params, grads, exp_avg, exp_avg_sq):
        shape = (-1,) + (1,) * (p.dim() - 1)
        lr = (lrs * mask).reshape(shape)
        with torch.no_grad():
            p.mul_(1.0 - lr * wd)
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
            p.sub_(lr / bc1 * m / denom)


def _sq_dists(a, b):
    import torch
    return torch.cdist(a, b, p=2) ** 2


def _dist(a, b):
    import torch
    sq = (a * a).sum(-1)[:, :, None] + (b * b).sum(-1)[:, None, :] - 2.0 * torch.bmm(a, b.transpose(1, 2))
    return sq.clamp_min(1e-12).sqrt()


def batched_energy(X, Y, center, std, k):
    """transport_objective.energy_distance_loss per lane (standardized coordinates, same-source K x K blocks left out),
    in float32 after a common shift (the energy distance is translation invariant; the shift keeps the Gram expansion
    accurate in float32)."""
    import torch
    L, N, _ = X.shape
    M = Y.shape[1]
    x = (X - center) / std
    y = (Y - center) / std
    cross = _dist(x, y).mean((1, 2))
    source = torch.arange(N, device=X.device) // k
    same = source[:, None] == source[None, :]
    within_x = _dist(x, x).masked_fill(same, 0.0).sum((1, 2)) / float(N * N - N * k)
    off = ~torch.eye(M, dtype=torch.bool, device=X.device)
    within_y = _dist(y, y)[:, off].mean(1)
    return 2.0 * cross - within_x - within_y


def chunk_losses(pred, tgt, sub, center, std, fmean, fstd, fscale, taus, k):
    """The three head losses of one lane chunk: MMD^2 (Gram), energy (float32), stop-gradient drift.
    pred (L, B*K, D) requires grad; taus (L, 3) tensor.  Returns (L, 3)."""
    import torch
    mmd = batched_mmd2_gram(pred, tgt, sub)
    energy = batched_energy(pred, tgt, center, std, k)
    phi = (pred - fmean) / fstd * fscale
    phi_pos = (tgt - fmean) / fstd * fscale
    V = drift_v_tensor_taus(phi.detach(), phi_pos, taus)
    drift = ((phi - (phi + V).detach()) ** 2).mean((1, 2))
    return torch.stack([mmd, energy, drift], dim=1)


def drift_v_tensor_taus(phi_gen, phi_pos, taus):
    """drift_loss.compute_V_multi_temperature per lane (negatives = the generated samples, self masked), in closed form:
    softmax_row * softmax_col = exp(2 logit - lse_row - lse_col), and W_pos @ y_pos = (sum of A_neg over its row) *
    (A_pos @ y_pos); the temperatures come as an (L, 3) tensor (no Python lists, for torch.compile)."""
    import torch
    with torch.no_grad():
        dist_pos = torch.cdist(phi_gen, phi_pos, p=2)
        dist_neg = torch.cdist(phi_gen, phi_gen, p=2)
        n = dist_neg.shape[1]
        dist_neg = dist_neg + torch.eye(n, device=phi_gen.device, dtype=phi_gen.dtype) * 1e6
        V = torch.zeros_like(phi_gen)
        for i in range(taus.shape[1]):
            inv = (1.0 / taus[:, i])[:, None, None]
            lp, ln = -dist_pos * inv, -dist_neg * inv
            lse_row = torch.logaddexp(torch.logsumexp(lp, dim=2), torch.logsumexp(ln, dim=2))[:, :, None]
            a_pos = torch.sqrt(torch.exp(2.0 * lp - lse_row - torch.logsumexp(lp, dim=1, keepdim=True)) + 1e-12)
            a_neg = torch.sqrt(torch.exp(2.0 * ln - lse_row - torch.logsumexp(ln, dim=1, keepdim=True)) + 1e-12)
            v = (a_neg.sum(2, keepdim=True) * torch.bmm(a_pos, phi_pos)
                 - a_pos.sum(2, keepdim=True) * torch.bmm(a_neg, phi_gen))
            V = V + v / torch.sqrt((v ** 2).mean((1, 2), keepdim=True) + 1e-8)
    return V


_COMPILED = {}


def get_chunk_losses(compiled):
    if not compiled:
        return chunk_losses
    if 'fn' not in _COMPILED:
        import torch
        _COMPILED['fn'] = torch.compile(chunk_losses, dynamic=False)
    return _COMPILED['fn']


class CacheSet:
    """The caches of several frozen generators of one benchmark, on the device."""

    def __init__(self, bench, backbones, device, root=None):
        import torch
        self.bench, self.device = bench, device
        self.data = {}
        meta0 = None
        for b in backbones:
            path = (Path(root) / bench / f'{b}.pt') if root else cache_path(bench, b)
            payload = torch.load(path, map_location='cpu', weights_only=False)
            if payload['schema'] != 'probe-v1-cache-v1' or payload['bench'] != bench or payload['backbone'] != b:
                raise ValueError(f'{path}: wrong cache')
            if meta0 is None:
                meta0 = payload
            else:
                for key in ('times', 'pairs'):
                    if payload[key] != meta0[key]:
                        raise ValueError(f'{path}: {key} differs between caches')
                for key in ('val_pool', 'test_pool', 'metric_mean', 'metric_std'):
                    if not np.array_equal(payload[key], meta0[key]):
                        raise ValueError(f'{path}: {key} differs between caches')
                for s, pool in payload['train_pools'].items():
                    if not np.array_equal(pool, meta0['train_pools'][s]):
                        raise ValueError(f'{path}: training pool {s} differs')
            self.data[b] = {
                'train': {k: v.to(device) for k, v in payload['train'].items()},
                'val': {k: v.to(device) for k, v in payload['val'].items()},
                'test': payload['test'],
                'sha256': sha256_file(path), 'path': str(path), 'meta': payload['meta'],
            }
        self.times = [float(t) for t in meta0['times']]
        self.pairs = [tuple(float(x) for x in p) for p in meta0['pairs']]
        self.train_pools = {float(s): np.asarray(p) for s, p in meta0['train_pools'].items()}
        self.val_pool = np.asarray(meta0['val_pool'])
        self.test_pool = np.asarray(meta0['test_pool'])
        self.metric_mean = np.asarray(meta0['metric_mean'], dtype=np.float32)
        self.metric_std = np.asarray(meta0['metric_std'], dtype=np.float32)


def resample_pools(pools, bench, replicate):
    """Training-cell bootstrap: each time point's training pool resampled with replacement (size kept)."""
    if replicate is None:
        return {t: p.copy() for t, p in pools.items()}
    rng = np.random.default_rng(crc_seed('train-resample', bench, int(replicate)))
    return {t: p[rng.integers(0, len(p), len(p))] for t, p in sorted(pools.items())}


def expand_replicates(items):
    """full:<seed>, boot:<r>, or ranges boot:<a>-<b> (inclusive)."""
    out = []
    for item in items:
        kind, val = item.split(':')
        if '-' in val:
            a, b = (int(x) for x in val.split('-'))
            out.extend(f'{kind}:{i}' for i in range(a, b + 1))
        else:
            out.append(f'{kind}:{int(val)}')
    return out


def cmd_fit(args):
    """Batched head fits; lanes = backbones x replicates x learning rates (see the module docstring)."""
    import torch
    from cellworldmodel.training.drift_loss import median_heuristic_temperatures, normalize_features
    from cellworldmodel.training.transport_objective import energy_distance_loss
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=False)
    adapter = load_adapter(args.bench)
    backbones = args.backbones
    replicates = expand_replicates(args.replicates)
    lr_map = dict(item.split('=', 1) for item in (args.lr_map or []))
    if (args.lrs is None) == (not lr_map):
        raise SystemExit('give either --lrs (every lane x every lr) or --lr-map arm=lr')
    lanes = []
    for rep in replicates:
        r_kind, r_val = rep.split(':')
        for b in backbones:
            if b == 'R':  # the random arm: backbone R(r mod 3)
                bb = f'R{int(r_val) % 3}'
            else:
                bb = b
            for lr in (args.lrs if args.lrs is not None else [lr_map[b if b in lr_map else 'R']]):
                lanes.append({'backbone': bb, 'arm': b, 'kind': r_kind, 'index': int(r_val), 'lr': float(lr)})
    needed = sorted({lane['backbone'] for lane in lanes}, key=BACKBONES.index)
    caches = CacheSet(args.bench, needed, device, root=args.cache_root)
    coords = adapter.coords_by_t
    if [float(t) for t in adapter.timepoints] != caches.times:
        raise ValueError('cache times differ from the adapter')
    for t, pool in caches.train_pools.items():
        if args.cache_root is None and not np.array_equal(pool, adapter.splits_by_t[t].train):
            raise ValueError('cache pools differ from the adapter split')
    metric_std = torch.from_numpy(caches.metric_std).to(device)
    center = torch.from_numpy(caches.metric_mean).to(device)
    std64 = torch.from_numpy(np.asarray(caches.metric_std, dtype=np.float64)).to(device)
    epochs, val_every = int(args.epochs), int(args.val_every)
    selection_start = max(1, int(round(0.05 * epochs)))
    patience = None if args.patience <= 0 else int(args.patience)
    groups = {}
    for i, lane in enumerate(lanes):
        groups.setdefault((lane['kind'], lane['index']), []).append(i)
    L = len(lanes)
    # per-replicate streams
    rep_state = {}
    inv = {}  # for every training pool entry (index into coords_by_t[t]), its row in the cache (pool order)
    for t, pool in caches.train_pools.items():
        lookup = np.full(int(pool.max()) + 1, -1, dtype=np.int64)
        lookup[pool] = np.arange(len(pool))
        inv[t] = lookup
    for key, idx in groups.items():
        kind, index = key
        seed = index  # head init, sampler stream and drift statistics follow the replicate (= head seed)
        pools = resample_pools(caches.train_pools, args.bench, index if kind == 'boot' else None)
        torch.manual_seed(seed)
        ref_times = sorted({t for _, t in caches.pairs})
        target_ref = torch.cat([torch.from_numpy(coords[t][pools[t]]) for t in ref_times]).to(device)
        _, fscale, fmean, fstd = normalize_features(target_ref)
        phi_ref = (target_ref - fmean) / fstd * fscale
        taus = median_heuristic_temperatures(phi_ref[:1024], multipliers=(0.2, 0.5, 1.5))
        rep_state[key] = {'seed': seed, 'pools': pools, 'inv': inv, 'rng': np.random.default_rng(seed),
                          'draw_rng': np.random.default_rng(crc_seed('draws', args.bench, kind, index)),
                          'mmd_gen': torch.Generator(device='cpu').manual_seed(crc_seed('mmd-sub', args.bench, kind,
                                                                                         index)),
                          'feature': (fmean, fstd, fscale), 'taus': taus}
        del target_ref, phi_ref
    heads = BatchedHeads([rep_state[(l['kind'], l['index'])]['seed'] for l in lanes], 128, HIDDEN, 19.0,
                         caches.metric_mean, caches.metric_std, device)
    log_vars = torch.zeros(L, 3, device=device, requires_grad=True)   # mmd, w2 (energy), drift
    params = heads.params + [log_vars]
    exp_avg = [torch.zeros_like(p) for p in params]
    exp_avg_sq = [torch.zeros_like(p) for p in params]
    base_lr = torch.tensor([l['lr'] for l in lanes], device=device)
    active = torch.ones(L, device=device)
    # validation data: the recipe's fixed 512 validation sources and 1,024 targets per time (seed 0 subsamples)
    t_first = caches.times[0]
    nval = len(caches.val_pool)
    vidx = (torch.randperm(nval, generator=torch.Generator(device='cpu').manual_seed(9101))[:VAL_SOURCES]
            if nval > VAL_SOURCES else torch.arange(nval))
    val_src = torch.from_numpy(coords[t_first][caches.val_pool])[vidx].to(device)
    val_targets = {}
    for i, t in enumerate(caches.times):
        if t == t_first:
            continue
        pop = torch.from_numpy(coords[t][adapter.splits_by_t[t].val])
        if pop.shape[0] > VAL_TARGETS:
            sel = torch.randperm(pop.shape[0], generator=torch.Generator(device='cpu').manual_seed(9201 + i))[:VAL_TARGETS]
            pop = pop[sel]
        val_targets[t] = pop.to(device)
    val_cached = {b: {t: caches.data[b]['val'][str(t)][vidx.to(device)] for t in val_targets} for b in needed}
    best = [{'metric': float('inf'), 'epoch': None, 'state': None, 'since': 0, 'stopped': False} for _ in range(L)]
    history = {'validation': [], 'train': []}
    lane_backbone = [l['backbone'] for l in lanes]
    chunk = int(args.lane_chunk)
    loss_fn = get_chunk_losses(bool(getattr(args, 'compile', False)) and device.type == 'cuda')
    B = 512

    def validate(ep):
        vals = np.zeros(L)
        with torch.no_grad():
            for j in range(L):
                per_t = []
                for t, target in val_targets.items():
                    zh = val_cached[lane_backbone[j]][t]
                    pred = heads(val_src[None], zh[None], torch.full((1,), t - t_first, device=device),
                                 lanes=[j])[0].reshape(-1, 128)
                    per_t.append(float(energy_distance_loss(pred.double(), target.double(), samples_per_source=K,
                                                            coordinate_std=std64).item()))
                vals[j] = float(np.mean(per_t))
        return vals

    for ep in range(epochs):
        # batches per replicate (the sampler's draw order: pair, sources, targets)
        batch = {}
        for key, st in rep_state.items():
            rng = st['rng']
            pair_idx = int(rng.integers(len(caches.pairs)))
            s, t = caches.pairs[pair_idx]
            pool_s, pool_t = st['pools'][s], st['pools'][t]
            src_idx = rng.choice(pool_s, size=B, replace=B > len(pool_s))
            tgt_idx = rng.choice(pool_t, size=B, replace=B > len(pool_t))
            draws = np.argsort(st['draw_rng'].random((B, M_TRAIN)), axis=1)[:, :K]
            sub = torch.randperm(B * K, generator=st['mmd_gen'])[:512]
            batch[key] = (s, t, src_idx, tgt_idx, draws, sub)
        frac = warmup_cosine(ep, epochs)
        lrs = base_lr * frac
        for p in params:
            p.grad = None
        info = np.zeros((L, 4))
        for c0 in range(0, L, chunk):
            idx = list(range(c0, min(L, c0 + chunk)))
            zs, zh, tg, dl, subs, feats, taus = [], [], [], [], [], [], []
            for j in idx:
                key = (lanes[j]['kind'], lanes[j]['index'])
                s, t, src_idx, tgt_idx, draws, sub = batch[key]
                st = rep_state[key]
                rows = torch.from_numpy(st['inv'][s][src_idx]).to(device)
                cached = caches.data[lane_backbone[j]]['train'][f'{s}->{t}']
                dr = torch.from_numpy(draws).to(device)
                zh.append(cached[rows][torch.arange(B, device=device)[:, None], dr])
                zs.append(torch.from_numpy(coords[s][src_idx]).to(device))
                tg.append(torch.from_numpy(coords[t][tgt_idx]).to(device))
                dl.append(t - s)
                subs.append(sub)
                feats.append(st['feature'])
                taus.append(st['taus'])
            z = torch.stack(zs)
            pred = heads(z, torch.stack(zh), torch.tensor(dl, device=device), lanes=idx).reshape(len(idx), B * K, 128)
            tgt = torch.stack(tg)
            fmean = torch.stack([f[0].reshape(-1) for f in feats])[:, None, :]
            fstd = torch.stack([f[1].reshape(-1) for f in feats])[:, None, :]
            fscale = torch.tensor([f[2] for f in feats], device=device)[:, None, None]
            comps = loss_fn(pred, tgt, torch.stack(subs).to(device), center, metric_std, fmean, fstd, fscale,
                            torch.tensor(taus, device=device, dtype=torch.float32), K)
            s_ = torch.clamp(log_vars[idx], -5.0, 5.0)
            total = (torch.exp(-s_) * comps + 0.5 * s_).sum()
            total.backward()
            info[idx] = torch.cat([comps.detach(), (torch.exp(-s_) * comps + 0.5 * s_).sum(1, keepdim=True).detach()],
                                  1).cpu().numpy()
        with torch.no_grad():
            norms = torch.sqrt(sum((p.grad.reshape(L, -1) ** 2).sum(1) for p in heads.params))
            coef = torch.clamp(1.0 / (norms + 1e-6), max=1.0)
            for p in heads.params:
                p.grad.mul_(coef.reshape((-1,) + (1,) * (p.dim() - 1)))
        adamw_step(params, [p.grad for p in params], exp_avg, exp_avg_sq, ep + 1, lrs, active)
        if ep % 100 == 0 or ep == epochs - 1:
            history['train'].append({'epoch': ep, 'lr_frac': frac, 'mmd2': info[:, 0].tolist(),
                                     'energy': info[:, 1].tolist(), 'drift': info[:, 2].tolist(),
                                     'loss': info[:, 3].tolist()})
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            vals = validate(ep)
            eligible = ep + 1 >= selection_start
            improved = []
            for j in range(L):
                bj = best[j]
                imp = eligible and not bj['stopped'] and vals[j] < bj['metric'] - float(args.min_delta)
                if imp:
                    bj.update(metric=float(vals[j]), epoch=ep, state=heads.state(j), since=0)
                elif eligible and not bj['stopped']:
                    bj['since'] += val_every
                    if patience is not None and bj['since'] >= patience:
                        bj['stopped'] = True
                        active[j] = 0.0
                improved.append(bool(imp))
            history['validation'].append({'epoch': ep, 'val_energy_standardized_mean': vals.tolist(),
                                          'improved': improved, 'eligible': bool(eligible)})
            if ep % 1000 == 999 or ep == epochs - 1:
                print(f'[{utc()}] ep {ep + 1}: val min {vals.min():.4f} median {np.median(vals):.4f} '
                      f'stopped {sum(b["stopped"] for b in best)}/{L} {time.time() - t0:.0f}s', flush=True)
            if all(b['stopped'] for b in best):
                break
    final_epoch = ep
    states = []
    for j in range(L):
        states.append(best[j]['state'] if best[j]['state'] is not None else heads.state(j))
    arrays = {f'{name}': torch.stack([s[name] for s in states]).cpu().numpy() for name in ('w1', 'b1', 'w2', 'b2')}
    np.savez(out_dir / 'heads.npz', **arrays)
    summary = {
        'schema': 'probe-v1-fit-v1', 'bench': args.bench, 'utc': utc(), 'seconds': round(time.time() - t0, 1),
        'epochs': epochs, 'final_epoch': final_epoch, 'val_every': val_every, 'selection_start': selection_start,
        'patience': patience, 'min_delta': float(args.min_delta), 'hidden': HIDDEN, 'k': K, 'batch': B,
        'lanes': [dict(l, best_epoch=best[j]['epoch'], best_val=best[j]['metric'], stopped=best[j]['stopped'],
                       head_seed=rep_state[(l['kind'], l['index'])]['seed'],
                       taus=rep_state[(l['kind'], l['index'])]['taus'])
                  for j, l in enumerate(lanes)],
        'caches': {b: {'path': caches.data[b]['path'], 'sha256': caches.data[b]['sha256']} for b in needed},
        'environment': environment(), 'argv': sys.argv,
    }
    (out_dir / 'fit.json').write_text(json.dumps(summary, indent=1, default=float) + '\n')
    (out_dir / 'history.json').write_text(json.dumps(history, default=float) + '\n')
    print(f'[{utc()}] fit done: {L} lanes, final epoch {final_epoch + 1}, {time.time() - t0:.0f}s', flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ test scoring

ARM_NAMES = {**{a: f'probe-{a}' for a in PT_ARMS}, 'R': 'probe-random', 'R0': 'probe-random'}


def scoring_setup(bench):
    """The unified evaluator's coordinates, sources, fixed target pools and n per target."""
    import pandas as pd
    from experiments.forecasting.unified_evaluator import subsample, target_pool
    rep = REPS / BENCHES[bench][1]
    z = np.load(rep / 'representations.npz')['scvi128'].astype(np.float32)
    meta = pd.read_csv(rep / 'metadata.tsv', sep='\t')
    times = sorted(float(t) for t in meta['time'].astype(float).unique())
    split = meta['split'].astype(str).to_numpy()
    tt = meta['time'].astype(float).to_numpy()
    train_ids = np.where(split == 'train')[0]
    mu = z[train_ids].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train_ids].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    source_ids = np.where(np.isclose(tt, times[0]) & (split == 'test'))[0]
    targets, n_cut = {}, {}
    for t in times[1:]:
        targets[t] = ((z[target_pool(meta, t, MAX_TARGET)] - mu) / sd).astype(np.float32)
        # the smallest cloud of any arm of the joint tables: the baselines' one prediction per test source
        n_cut[t] = int(min(len(source_ids), targets[t].shape[0]))
    if bench in JOINT_N and {float(k): v for k, v in JOINT_N[bench].items()} != n_cut:
        raise ValueError(f'n per target {n_cut} differs from the joint table {JOINT_N[bench]}')
    return {'z': z, 'meta': meta, 'times': times, 'mu': mu, 'sd': sd, 'source_ids': source_ids, 'targets': targets,
            'n_cut': n_cut, 'subsample': subsample}


def energy_distance_gpu(x, y, block=4096):
    """common_metrics.energy_distance_unbiased (float64 U-statistic) on the GPU."""
    import torch

    def mean_pairwise(a, b, exclude_diagonal):
        total = torch.zeros((), dtype=torch.float64, device=a.device)
        b_sq = (b * b).sum(1)
        for i in range(0, a.shape[0], block):
            ab = a[i:i + block]
            d2 = ((ab * ab).sum(1)[:, None] + b_sq[None, :] - 2.0 * (ab @ b.T)).clamp_min(0.0)
            total = total + d2.sqrt().sum()
        n_pairs = a.shape[0] * (b.shape[0] - 1) if exclude_diagonal else a.shape[0] * b.shape[0]
        return total / n_pairs   # the zero diagonal adds nothing to the sum

    x = torch.as_tensor(x, dtype=torch.float64).cuda() if not torch.is_tensor(x) else x.double()
    y = torch.as_tensor(y, dtype=torch.float64).cuda() if not torch.is_tensor(y) else y.double()
    return float(2.0 * mean_pairwise(x, y, False) - mean_pairwise(x, x, True) - mean_pairwise(y, y, True))


def head_predict(head_arrays, lane, z_src, z_hat, delta, shift, scale, device):
    """One lane's adapter on cached generator outputs: z_src (n, D), z_hat (n, K, D) -> (n, K, D) raw coordinates."""
    import torch
    import torch.nn.functional as F
    w1, b1, w2, b2 = (torch.as_tensor(head_arrays[k][lane], device=device) for k in ('w1', 'b1', 'w2', 'b2'))
    shift = torch.as_tensor(shift, device=device).reshape(-1)
    scale = torch.as_tensor(scale, device=device).reshape(-1)
    z_src, z_hat = z_src.to(device), z_hat.to(device)
    n, k, d = z_hat.shape
    src = ((z_src - shift) / scale)[:, None, :].expand(n, k, d)
    disp = (z_hat - z_src[:, None, :]) / scale
    hor = torch.full((n, k, 1), float(delta) / 19.0, device=device, dtype=z_hat.dtype)
    hidden = F.silu(torch.cat([src, disp, hor], -1) @ w1 + b1)
    return z_hat + (hidden @ w2 + b2) * scale


def lane_clouds(setup, caches_test, test_pool_src, arrays, lane_spec, j, device, hierarchical):
    """Cut prediction and target clouds of one lane for every target time (plain or hierarchical replicate)."""
    import torch
    times = setup['times']
    sub = setup['subsample']
    arm = ARM_NAMES[lane_spec['arm']]
    index = int(lane_spec['index'])
    noise = index % 3
    src_all = torch.from_numpy(test_pool_src)
    rng = (np.random.default_rng(crc_seed('test-resample', lane_spec['bench'], index)) if hierarchical else None)
    s_idx = None if rng is None else rng.integers(0, len(test_pool_src), len(test_pool_src))
    out = {}
    for t in times[1:]:
        z_hat = caches_test[f'{noise}|{t}']
        z_src = src_all
        if s_idx is not None:
            z_hat, z_src = z_hat[s_idx], z_src[s_idx]
        with torch.no_grad():
            raw = head_predict(arrays, j, z_src, z_hat, t - times[0], lane_spec['shift'], lane_spec['scale'],
                               device).reshape(-1, 128).cpu().numpy().astype(np.float32)
        cloud = ((raw - setup['mu']) / setup['sd']).astype(np.float32)
        target = setup['targets'][t]
        if rng is not None:
            target = target[rng.integers(0, target.shape[0], target.shape[0])]
        n_cut = setup['n_cut'][t]
        out[t] = (sub(cloud, n_cut, f'{arm}|{index}|{t}'), sub(target, n_cut, f'target|{t}'))
    return out


def cmd_score(args):
    import torch
    from cellworldmodel.benchmark.common_metrics import branchsbm_mmd2_biased_fixed_sigma
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    t0 = time.time()
    fit_dir = Path(args.fit)
    fit = json.loads((fit_dir / 'fit.json').read_text())
    arrays = dict(np.load(fit_dir / 'heads.npz'))
    bench = fit['bench']
    setup = scoring_setup(bench)
    caches = {}
    for b, c in fit['caches'].items():
        payload = torch.load(c['path'], map_location='cpu', weights_only=False)
        if sha256_file(c['path']) != c['sha256']:
            raise ValueError(f'{c["path"]} changed since the fit')
        caches[b] = payload
    any_cache = next(iter(caches.values()))
    adapter_times = [float(t) for t in any_cache['times']]
    if adapter_times != setup['times']:
        raise ValueError('cache times differ from the scorer')
    test_src = setup['z'][setup['source_ids']]
    cached_src = load_adapter(bench).coords_by_t[adapter_times[0]][any_cache['test_pool']]
    if args.smoke:  # a --limit cache holds the first test sources only
        test_src = test_src[:len(cached_src)]
    if not np.array_equal(test_src, cached_src):
        raise ValueError('cached test sources differ from the scorer sources')
    rows = []
    chosen = None
    if getattr(args, 'selection', None):   # score only the lanes at the selected lr of their arm
        chosen = {arm: float(v['lr']) for arm, v in json.loads(Path(args.selection).read_text())['arms'].items()}
    for j, lane in enumerate(fit['lanes']):
        if chosen is not None and float(lane['lr']) != chosen[lane['arm'] if lane['arm'] in chosen else 'R']:
            continue
        spec = dict(lane, bench=bench, shift=any_cache['metric_mean'], scale=any_cache['metric_std'])
        row = {k: lane[k] for k in ('arm', 'backbone', 'kind', 'index', 'lr', 'best_epoch', 'best_val')}
        row['lane'] = j
        row['noise_seed'] = int(lane['index']) % 3
        for mode in (['plain', 'hier'] if args.hierarchical else ['plain']):
            clouds = lane_clouds(setup, caches[lane['backbone']]['test'], test_src, arrays, spec, j, device,
                                 mode == 'hier')
            per_t = {}
            for t, (cut, target) in clouds.items():
                xt, yt = torch.from_numpy(cut).to(device), torch.from_numpy(target).to(device)
                per_t[str(t)] = {
                    'n': int(cut.shape[0]),
                    'energy': energy_distance_gpu(xt, yt),
                    'mmd': float(branchsbm_mmd2_biased_fixed_sigma(xt, yt).item()),
                    'variance_ratio': float(cut.var(axis=0).sum() / float(target.var(axis=0).sum())),
                }
            row[mode] = {'per_target': per_t,
                         **{m: float(np.mean([v[m] for v in per_t.values()])) for m in ('energy', 'mmd',
                                                                                         'variance_ratio')}}
        rows.append(row)
        if j % 20 == 0:
            print(f'[{utc()}] scored lane {j + 1}/{len(fit["lanes"])} {time.time() - t0:.0f}s', flush=True)
    out = Path(args.out) if args.out else fit_dir / 'scores.json'
    out.write_text(json.dumps({'schema': 'probe-v1-scores-v1', 'bench': bench, 'fit': str(fit_dir),
                               'utc': utc(), 'n_cut': {str(k): v for k, v in setup['n_cut'].items()},
                               'rows': rows, 'environment': environment(),
                               'seconds': round(time.time() - t0, 1)}, indent=1) + '\n')
    print(f'[{utc()}] wrote {out} ({len(rows)} lanes) in {time.time() - t0:.0f}s', flush=True)
    return 0


def batched_mmd2_gram(X, Y, sub, scales=(0.5, 1.0, 2.0, 4.0)):
    """common_metrics.mmd2_unbiased_multi_sigma per lane: X (L, N, D), Y (L, M, D); sigmas by the median heuristic
    on the rows `sub` (L, 512) of X (the core draws them with randperm); squared distances from the Gram expansion
    (a matmul backward instead of cdist's)."""
    import torch
    L, N, _ = X.shape
    M = Y.shape[1]
    with torch.no_grad():
        Z = torch.gather(X.detach(), 1, sub[:, :, None].expand(-1, -1, X.shape[2]))
        d2 = _sq_dists(Z, Z)
        n = Z.shape[1]
        off = ~torch.eye(n, dtype=torch.bool, device=X.device)
        med = d2[:, off].median(dim=1).values.clamp_min(1e-12)

    def gram(a, b):
        return ((a * a).sum(-1)[:, :, None] + (b * b).sum(-1)[:, None, :]
                - 2.0 * torch.bmm(a, b.transpose(1, 2))).clamp_min(0.0)

    dxx, dyy, dxy = gram(X, X), gram(Y, Y), gram(X, Y)
    vals = []
    for s in scales:
        sigma = torch.sqrt(s * med)
        beta = (1.0 / (2.0 * sigma ** 2 + 1e-12))[:, None, None]
        kxx, kyy, kxy = torch.exp(-beta * dxx), torch.exp(-beta * dyy), torch.exp(-beta * dxy)
        txx = (kxx.sum((1, 2)) - kxx.diagonal(dim1=1, dim2=2).sum(1)) / (N * (N - 1) + 1e-12)
        tyy = (kyy.sum((1, 2)) - kyy.diagonal(dim1=1, dim2=2).sum(1)) / (M * (M - 1) + 1e-12)
        vals.append(txx + tyy - 2.0 * kxy.mean((1, 2)))
    return torch.stack(vals).mean(0)


GRID_LRS = [3e-4, 1e-3, 3e-3, 1e-2]
GRID_EXTENSION = 3e-2
GRID_ARMS = [*PT_ARMS, 'R']


def select_from(fit_dirs, bench):
    """The learning-rate rule and the budget check on grid fits (validation only): per arm the grid rate with the
    lowest mean selected validation value over head seeds 0-2; a choice at the largest grid rate (below 0.03) asks for
    the grid extension; the budget binds when the selected updates average at least 90 % of U."""
    fits = [json.loads((Path(d) / 'fit.json').read_text()) for d in fit_dirs]
    U = fits[0]['epochs']
    if any(f['epochs'] != U or f['bench'] != bench for f in fits):
        raise ValueError('grid fits differ in budget or benchmark')
    lanes = [lane for f in fits for lane in f['lanes'] if lane['kind'] == 'full' and lane['index'] in (0, 1, 2)]
    out = {'schema': 'probe-v1-selection-v1', 'bench': bench, 'utc': utc(), 'U': U, 'fits': [str(d) for d in fit_dirs],
           'arms': {}, 'rule': 'lowest mean validation over head seeds 0-2; binding if mean selected update >= 0.9 U'}
    extend, binding = [], []
    for arm in GRID_ARMS:
        per_lr = {}
        for lane in lanes:
            if lane['arm'] == arm:
                per_lr.setdefault(float(lane['lr']), []).append(lane)
        complete = {lr: ls for lr, ls in per_lr.items() if sorted(l['index'] for l in ls) == [0, 1, 2]}
        if not complete:
            raise ValueError(f'no complete grid for {arm}')
        means = {lr: float(np.mean([l['best_val'] for l in ls])) for lr, ls in complete.items()}
        best = min(means, key=lambda lr: (means[lr], lr))
        updates = [int(l['best_epoch']) + 1 if l['best_epoch'] is not None else None for l in complete[best]]
        is_edge = best == max(means) and best < GRID_EXTENSION
        binds = all(u is not None for u in updates) and float(np.mean(updates)) >= 0.9 * U
        out['arms'][arm] = {'lr': best, 'mean_val_by_lr': {str(k): v for k, v in sorted(means.items())},
                            'per_seed': {str(lr): {str(l['index']): {'backbone': l['backbone'], 'best_val': l['best_val'],
                                                                     'best_update': (None if l['best_epoch'] is None
                                                                                     else int(l['best_epoch']) + 1)}
                                                   for l in ls} for lr, ls in sorted(complete.items())},
                            'selected_updates': updates, 'edge': bool(is_edge), 'budget_binding': bool(binds)}
        if is_edge:
            extend.append(arm)
        if binds:
            binding.append(arm)
    out['extend_grid_arms'] = extend
    out['budget_binding_arms'] = binding
    # the budget is doubled once (U0 = 3,000 -> 6,000): at the doubled budget a binding arm is reported, not doubled
    # again
    doubled = U >= 2 * 3000
    out['budget_doubled'] = bool(doubled)
    out['budget_binding_after_doubling'] = binding if doubled else []
    if binding and not doubled:
        out['action'] = 'double_budget'
    else:
        out['action'] = 'extend_grid' if extend else 'proceed'
    return out


def cmd_grid(args):
    """The learning-rate grid (full training data, head seeds 0-2, every arm x every grid rate), then the selection.
    With --only-if-binding the grid runs only when the U = 3,000 selection of the benchmark says double_budget."""
    if args.only_if_binding:
        first = json.loads((ROOT / 'grid' / args.bench / 'selection-U3000.json').read_text())
        if first['action'] != 'double_budget':
            print(f'U3000 selection action {first["action"]}: the doubled grid is not needed', flush=True)
            return 0
    out = ROOT / 'grid' / args.bench / (f'U{args.epochs}' + ('-ext' if args.extension else ''))
    lrs = [GRID_EXTENSION] if args.extension else GRID_LRS
    arms = args.arms or GRID_ARMS
    fit_args = argparse.Namespace(bench=args.bench, backbones=arms, replicates=['full:0-2'], lrs=lrs, lr_map=None,
                                  epochs=args.epochs, val_every=100, patience=2000, min_delta=9e-6,
                                  lane_chunk=args.lane_chunk, cache_root=None, out=str(out), compile=True)
    cmd_fit(fit_args)
    dirs = [out] + [Path(d) for d in (args.also or [])]
    sel = select_from(dirs, args.bench)
    path = ROOT / 'grid' / args.bench / f'selection-U{args.epochs}{"-ext" if args.extension else ""}.json'
    path.write_text(json.dumps(sel, indent=1) + '\n')
    print(json.dumps({'action': sel['action'], 'lr': {a: v['lr'] for a, v in sel['arms'].items()}}), flush=True)
    return 0


def resolve_selection(bench, selection):
    """'auto' = the budget rule: the U = 3,000 selection if it proceeds, else (budget binding) the doubled grid's
    selection; anything else is a path."""
    if selection != 'auto':
        return selection
    first = ROOT / 'grid' / bench / 'selection-U3000.json'
    sel = json.loads(first.read_text())
    if sel['action'] == 'proceed':
        return str(first)
    if sel['action'] == 'double_budget':
        return str(ROOT / 'grid' / bench / 'selection-U6000.json')
    raise SystemExit(f'{first}: action {sel["action"]} needs the grid extension first')


def cmd_boot(args):
    """Bootstrap replicates at the selected learning rates and budget, then their scores; with --score-grid also the
    grid lanes at the selected learning rates (the full-data fits)."""
    args.selection = resolve_selection(args.bench, args.selection)
    print(f'selection {args.selection}', flush=True)
    sel = json.loads(Path(args.selection).read_text())
    if sel['action'] != 'proceed':
        raise SystemExit(f'selection action is {sel["action"]}')
    lr_map = [f'{arm}={v["lr"]}' for arm, v in sel['arms'].items()]
    outs = []
    if args.replicates:
        out = ROOT / 'boot' / args.bench / args.tag
        cmd_fit(argparse.Namespace(bench=args.bench, backbones=GRID_ARMS, replicates=args.replicates, lrs=None,
                                   lr_map=lr_map, epochs=sel['U'], val_every=100, patience=2000, min_delta=9e-6,
                                   lane_chunk=args.lane_chunk, cache_root=None, out=str(out), compile=True))
        outs.append(out)
    if args.score:
        for out in outs:
            cmd_score(argparse.Namespace(fit=str(out), hierarchical=True, out=None, smoke=False, selection=None))
    if args.score_grid:
        grid_dir = Path(sel['fits'][0])
        cmd_score(argparse.Namespace(fit=str(grid_dir), hierarchical=True, out=str(grid_dir / 'scores-selected.json'),
                                     smoke=False, selection=args.selection))
    return 0


# ------------------------------------------------------------------------------------------------ collection

JOINT = JOINT_DEFAULT
METRICS = ('energy', 'mmd', 'w2', 'abs1mvr')


def _metric(entry, metric):
    if metric == 'abs1mvr':
        return abs(1.0 - entry['variance_ratio'])
    return entry.get(metric)


def _boot_summary(values):
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return None
    return {'n': int(v.size), 'mean': float(v.mean()), 'median': float(np.median(v)),
            'lo': float(np.percentile(v, 2.5)), 'hi': float(np.percentile(v, 97.5)), 'sd': float(v.std(ddof=1))}


def _boot_p(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    B = d.size
    return float(min(1.0, 2.0 * min((1 + (d >= 0).sum()) / (B + 1), (1 + (d <= 0).sum()) / (B + 1))))


def holm(pvals):
    """Holm step-down adjusted p-values for a dict name -> p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = running
    return out


def load_rows(paths, w2_paths=()):
    rows = []
    for path in paths:
        rows.extend(json.loads(Path(path).read_text())['rows'])
    w2 = {}
    for path in w2_paths:
        if Path(path).exists():
            for r in json.loads(Path(path).read_text())['rows']:
                w2[(r['arm'], r['backbone'], r['kind'], int(r['index']))] = r
    for r in rows:
        extra = w2.get((r['arm'], r['backbone'], r['kind'], int(r['index'])))
        for mode in ('plain', 'hier'):
            if mode in r:
                r[mode]['w2'] = None if extra is None or mode not in extra else extra[mode]['w2']
    return rows


def collect_bench(bench):
    out = {'bench': bench}
    sels = sorted((ROOT / 'grid' / bench).glob('selection-U*.json'))
    sel = None
    for path in sels:
        cand = json.loads(path.read_text())
        if cand['action'] == 'proceed':
            sel = cand
            out['selection_file'] = str(path)
    if sel is None:
        out['status'] = 'no proceeding selection yet'
        return out
    out['U'] = sel['U']
    out['lr'] = {arm: v['lr'] for arm, v in sel['arms'].items()}
    out['grid_mean_val'] = {arm: v['mean_val_by_lr'] for arm, v in sel['arms'].items()}
    out['selected_updates'] = {arm: v['selected_updates'] for arm, v in sel['arms'].items()}
    grid_dir = Path(sel['fits'][0])
    # full-data fits at the selected lrs (head seeds 0-2; random arm R_s)
    full_path = grid_dir / 'scores-selected.json'
    if full_path.exists():
        out['n_cut'] = json.loads(full_path.read_text()).get('n_cut')       # points per target cloud in every probe score
        rows = load_rows([full_path], [grid_dir / 'w2-selected.json'])
        full = {}
        for arm in GRID_ARMS:
            ar = sorted([r for r in rows if r['arm'] == arm], key=lambda r: r['index'])
            full[arm] = {m: {'per_seed': [_metric(r['plain'], m) for r in ar]} for m in METRICS}
            for m in METRICS:
                v = [x for x in full[arm][m]['per_seed'] if x is not None]
                full[arm][m].update(mean=float(np.mean(v)) if v else None,
                                    sd=float(np.std(v, ddof=1)) if len(v) > 1 else None)
            full[arm]['val'] = [r['best_val'] for r in ar]
        out['probe_full'] = full
        out['point_contrasts'] = {}
        for other in PT_ARMS:
            pt = {r['index']: r for r in rows if r['arm'] == other}
            rd = {r['index']: r for r in rows if r['arm'] == 'R'}
            idx = sorted(set(pt) & set(rd))
            out['point_contrasts'][f'{other} - random'] = {
                m: {'per_seed': [(_metric(pt[i]['plain'], m) - _metric(rd[i]['plain'], m))
                                 if _metric(pt[i]['plain'], m) is not None and _metric(rd[i]['plain'], m) is not None
                                 else None for i in idx]} for m in METRICS}
            for m in METRICS:
                v = [x for x in out['point_contrasts'][f'{other} - random'][m]['per_seed'] if x is not None]
                out['point_contrasts'][f'{other} - random'][m]['mean'] = float(np.mean(v)) if v else None
    # bootstrap
    boot_dirs = sorted(d for d in (ROOT / 'boot' / bench).glob('r*') if (d / 'scores.json').exists())
    if boot_dirs:
        rows = load_rows([d / 'scores.json' for d in boot_dirs], [d / 'w2.json' for d in boot_dirs])
        by = {}
        for r in rows:
            by.setdefault(int(r['index']), {})[r['arm']] = r
        reps = sorted(i for i, d in by.items() if all(a in d for a in GRID_ARMS))
        out['replicates'] = len(reps)
        out['bootstrap'] = {}
        out['contrasts'] = {}
        for mode in ('hier', 'plain'):
            out['bootstrap'][mode] = {arm: {m: _boot_summary([_metric(by[i][arm][mode], m) for i in reps])
                                            for m in METRICS} for arm in GRID_ARMS}
            for other in PT_ARMS:
                name = f'{other} - random'
                cur = out['contrasts'].setdefault(name, {}).setdefault(mode, {})
                for m in METRICS:
                    diffs = []
                    for i in reps:
                        a, b = _metric(by[i][other][mode], m), _metric(by[i]['R'][mode], m)
                        if a is not None and b is not None:
                            diffs.append(a - b)
                    cur[m] = None if not diffs else dict(_boot_summary(diffs), p=_boot_p(diffs))
            out['replicate_draws'] = {
                f'{PT_MAIN} - random energy hier': [_metric(by[i][PT_MAIN]['hier'], 'energy')
                                                    - _metric(by[i]['R']['hier'], 'energy') for i in reps]}
        # per target time (hierarchical), and the random arm split by its backbone seed (r mod 3)
        targets = sorted(by[reps[0]]['R']['hier']['per_target'], key=float)
        out['contrasts_per_target'] = {}
        for t in targets:
            cur = out['contrasts_per_target'][t] = {}
            for m in ('energy', 'mmd'):
                diffs = [by[i][PT_MAIN]['hier']['per_target'][t][m] - by[i]['R']['hier']['per_target'][t][m]
                         for i in reps]
                cur[m] = dict(_boot_summary(diffs), p=_boot_p(diffs))
                cur[m + '_probe'] = {arm: _boot_summary([by[i][arm]['hier']['per_target'][t][m] for i in reps])
                                     for arm in GRID_ARMS}
        out['random_by_backbone_seed'] = {
            f'R{k}': {m: _boot_summary([_metric(by[i]['R']['hier'], m) for i in reps if i % 3 == k])
                      for m in ('energy', 'mmd')} for k in range(3)}
    # full fine-tunes and baselines: the joint table of the space (every arm scored with the same scorer and the same
    # n per target)
    joint_path = Path(str(JOINT).format(bench=bench))
    joint = None
    if joint_path.exists():
        joint = json.loads(joint_path.read_text())
        out['joint_table'] = {'path': str(joint_path), 'sha256': sha256_file(joint_path), 'source': 'joint table'}
    if joint is not None:
        summ = joint['summary']
        out['fine_tune'] = {}
        for arm in (*PT_ARMS, ES_ARM):
            if arm in summ:
                out['fine_tune'][arm] = {m: {'per_seed': ([abs(1 - x) for x in summ[arm]['variance_ratio']['per_seed']]
                                                          if m == 'abs1mvr' else summ[arm][m]['per_seed'])}
                                         for m in METRICS}
                for m in METRICS:
                    v = out['fine_tune'][arm][m]['per_seed']
                    out['fine_tune'][arm][m].update(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
        out['best_baseline'] = {}
        for m, arm in joint['best_baseline'].items():
            key = 'abs1mvr' if m == 'variance_ratio' else m
            v = summ[arm][m]['per_seed']
            if key == 'abs1mvr':
                v = [abs(1 - x) for x in v]
            out['best_baseline'][key] = {'arm': arm, 'per_seed': v, 'mean': float(np.mean(v)),
                                         'sd': float(np.std(v, ddof=1))}
        # secondary: the output adapter's full-data mean (seeds 0-2, fixed test cells, the same scoring as the
        # three-seed arms) against the three-seed arms; normal 95% interval from the adapter's hierarchical bootstrap
        # variance plus the other arm's seed variance / 3 (the hierarchical mean itself is shifted up by tied test
        # cells)
        if 'bootstrap' in out and 'probe_full' in out:
            sec = {}
            pb = out['bootstrap']['hier'][PT_MAIN]
            pf = out['probe_full'][PT_MAIN]
            targets = {f'{PT_MAIN} full fine-tune': out['fine_tune'].get(PT_MAIN),
                       f'{ES_ARM} full fine-tune': out['fine_tune'].get(ES_ARM)}
            for name, ref in targets.items():
                if ref is None:
                    continue
                sec[f'{PT_MAIN} probe - {name}'] = {}
                for m in METRICS:
                    if pb[m] is None or pf[m]['mean'] is None:
                        continue
                    diff = pf[m]['mean'] - ref[m]['mean']
                    se = math.sqrt(pb[m]['sd'] ** 2 + ref[m]['sd'] ** 2 / 3.0)
                    sec[f'{PT_MAIN} probe - {name}'][m] = {'diff': diff, 'lo': diff - 1.96 * se, 'hi': diff + 1.96 * se}
            sec[f'{PT_MAIN} probe - best baseline'] = {}
            for m, ref in out['best_baseline'].items():
                if pb.get(m) is None or pf[m]['mean'] is None:
                    continue
                diff = pf[m]['mean'] - ref['mean']
                se = math.sqrt(pb[m]['sd'] ** 2 + ref['sd'] ** 2 / 3.0)
                sec[f'{PT_MAIN} probe - best baseline'][m] = {'diff': diff, 'lo': diff - 1.96 * se,
                                                              'hi': diff + 1.96 * se, 'baseline': ref['arm']}
            out['secondary'] = sec
    return out


def cmd_collect(args):
    results = {'schema': 'probe-v1-results-v1', 'utc': utc(), 'root': str(ROOT), 'benches': {}}
    plan = RECORD_PLAN    # sha256 of the design file, recorded when the file is present
    if plan.exists():
        results['plan_sha256'] = sha256_file(plan)
    for bench in args.benches:
        results['benches'][bench] = collect_bench(bench)
    for family in ('energy', 'mmd'):
        ps = {b: r['contrasts'][f'{PT_MAIN} - random']['hier'][family]['p'] for b, r in results['benches'].items()
              if r.get('contrasts', {}).get(f'{PT_MAIN} - random', {}).get('hier', {}).get(family)}
        if ps:
            adj = holm(ps)
            results.setdefault('holm', {})[family] = {b: {'p': ps[b], 'holm_p': adj[b], 'established': adj[b] <= 0.05,
                                                          'complete_family': len(ps) == 3} for b in ps}
    out = Path(args.out)
    out.write_text(json.dumps(results, indent=1, default=float) + '\n')
    print(f'wrote {out}')
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('cache', help='the frozen generator outputs of one benchmark (GPU)')
    c.add_argument('--bench', choices=list(BENCHES), required=True)
    c.add_argument('--backbone', choices=BACKBONES, nargs='+', required=True)
    c.add_argument('--chunk', type=int, default=128, help='sources per generator call (x M draws rows)')
    c.add_argument('--limit', type=int, default=None, help='smoke test: first N training cells per time only')
    c.add_argument('--out', default=None)
    c.add_argument('--allow-cpu', action='store_true')
    f = sub.add_parser('fit', help='batched head fits on the caches')
    f.add_argument('--bench', choices=list(BENCHES), required=True)
    f.add_argument('--backbones', nargs='+', required=True, help="names, or 'R' for the random arm R(r mod 3)")
    f.add_argument('--replicates', nargs='+', required=True, help="full:<seed> (all training cells) or boot:<r>")
    f.add_argument('--lrs', type=float, nargs='+', default=None)
    f.add_argument('--lr-map', nargs='+', default=None, help='arm=lr (one lr per arm instead of the --lrs product)')
    f.add_argument('--epochs', type=int, required=True)
    f.add_argument('--val-every', type=int, default=100)
    f.add_argument('--patience', type=int, default=2000)
    f.add_argument('--min-delta', type=float, default=9e-6)
    f.add_argument('--lane-chunk', type=int, default=8)
    f.add_argument('--compile', action='store_true', help='torch.compile the chunk losses (GPU)')
    f.add_argument('--cache-root', default=None)
    f.add_argument('--out', required=True)
    s = sub.add_parser('score', help='test metrics of fitted heads')
    s.add_argument('--fit', required=True)
    s.add_argument('--hierarchical', action='store_true', help='also the replicate with resampled test cells')
    s.add_argument('--out', default=None)
    s.add_argument('--smoke', action='store_true', help='caches built with --limit (first test sources only)')
    s.add_argument('--selection', default=None, help='score only the lanes at the selected lr of their arm')
    g = sub.add_parser('grid', help='the learning-rate grid and its selection')
    g.add_argument('--bench', choices=list(BENCHES), required=True)
    g.add_argument('--epochs', type=int, default=3000)
    g.add_argument('--extension', action='store_true', help='the edge rule: lr 0.03 for --arms')
    g.add_argument('--arms', nargs='+', default=None)
    g.add_argument('--also', nargs='+', default=None, help='earlier grid fit directories to select over together')
    g.add_argument('--lane-chunk', type=int, default=8)
    g.add_argument('--only-if-binding', action='store_true', help='run only if the U3000 selection says double_budget')
    bt = sub.add_parser('boot', help='bootstrap replicates at the selected learning rates, and their scores')
    bt.add_argument('--bench', choices=list(BENCHES), required=True)
    bt.add_argument('--selection', required=True)
    bt.add_argument('--replicates', nargs='+', default=None, help='boot:<a>-<b>')
    bt.add_argument('--tag', default='all')
    bt.add_argument('--score', action='store_true')
    bt.add_argument('--score-grid', action='store_true', help='also score the grid lanes at the selected lrs')
    bt.add_argument('--lane-chunk', type=int, default=8)
    co = sub.add_parser('collect', help='results.json of every benchmark')
    co.add_argument('--benches', nargs='+', default=list(BENCHES))
    co.add_argument('--out', required=True)
    args = ap.parse_args()
    return {'cache': cmd_cache, 'fit': cmd_fit, 'score': cmd_score, 'grid': cmd_grid, 'boot': cmd_boot,
            'collect': cmd_collect}[args.cmd](args)

if __name__ == '__main__':
    raise SystemExit(main())
