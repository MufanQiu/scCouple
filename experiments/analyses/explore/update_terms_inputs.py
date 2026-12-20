"""Shared paths and rows of the one-step update decomposition (exploratory inference from the saved checkpoints;
nothing is trained).

The environment, model loading and checks of the landscape analyses are reused unchanged (landscape_inputs,
checkpoint_loading). All four runs share the same core code; their exports and the labelling of their samples use the
same export, rep_array and sampling constants of the self-coupling core.

Rows (seed 0, the exported checkpoints):
- round 0 (population objective, the fate workspace), round 1 and round 2 of the main LARRY chain (lambda* = 1), and
  the potential-only ablation (round 1's tables, trained with --wdit-disable-curl, so S = 0; the ablation workspace).

Noise draws of question A: for the scored day-6 progenitor at position i (0-938) of the 939 test sources, 256 vectors
eps ~ N(0, I_128) from torch.Generator('cpu') seeded i (torch.randn(256, 128)); the same draws for every row.

Outputs go to <explore root>/pass4/{inputs,out,tables}; the explore root defaults to
paths.work('main_chain_exports', 'record', 'explore') (overridden by the environment variable CFMAIN_EXPLORE).
"""
import os
from pathlib import Path

import numpy as np

from experiments.analyses.explore.landscape_inputs import DELTA, F
from experiments.common import paths

HERE = Path(__file__).resolve().parent
P4 = Path(os.environ.get('CFMAIN_EXPLORE', str(paths.work('main_chain_exports', 'record', 'explore')))) / 'pass4'
OUT, TAB, INP = P4 / 'out', P4 / 'tables', P4 / 'inputs'
P1 = P4.parent / 'pass1'
P3 = P4.parent / 'pass3'
P1_INP = P1 / 'inputs'          # copies of the main-chain exports made for the SPRING maps

L3 = F / 'W' / 'lam' / 'L3'
CF = paths.work('self_coupling_rounds', 'W', 'L1')            # the main LARRY self-coupling chain
GPUW = paths.work('self_coupling_ablations', 'W', 'main')     # ablations of the main chain (potential only)
ROWS4 = {
    'round 0': {'tag': 'L-e-s0', 'lambda': None,
                'run': F / 'W' / 'runs' / 'L-e' / 'seed0',
                'export': F / 'W' / 'exports' / 'L-e-s0',
                'labels': F / 'W' / 'labels' / 'L-e-s0.npz'},
    'round 1': {'tag': 'D1-r1-s0', 'lambda': 1.0,             # the main chain
                'run': CF / 'runs' / 'D1-r1' / 'seed0',
                'export': CF / 'exports' / 'D1-r1-s0',
                'labels': CF / 'labels' / 'D1-r1-s0.npz'},
    'round 2': {'tag': 'D1-r2-s0', 'lambda': 1.0,
                'run': CF / 'runs' / 'D1-r2' / 'seed0',
                'export': CF / 'exports' / 'D1-r2-s0',
                'labels': CF / 'labels' / 'D1-r2-s0.npz'},
    'potential only': {'tag': 'D1-r1-nocurl-s0', 'lambda': 1.0,       # the retrained ablation row
                       'run': GPUW / 'runs' / 'D1-r1-nocurl' / 'seed0',
                       'export': GPUW / 'exports' / 'D1-r1-nocurl-s0',
                       'labels': GPUW / 'labels' / 'D1-r1-nocurl-s0.npz'},
}
N_EPS = 256
CHUNK = 8                       # progenitors per call on the GPU (the export wrapper's source_chunk); compared set
CPU_CHUNK = 2                   # progenitors per call on the CPU (memory)
NEU, MO = 1, 2                  # coarse class indices (landscape_inputs.CLASSES)
GATE3_SOURCE_POS, GATE3_SEED = 89, 0   # the landscape inference's A2 draws (clone 4141, torch.Generator('cpu') seeded 0)


def eps_for(position, n=N_EPS, dim=128):
    import torch
    gen = torch.Generator(device='cpu')
    gen.manual_seed(int(position))
    return torch.randn(n, dim, generator=gen)


DRAW_KEYS = ('samples', 'neg_grad_u', 'curl', 'noise')


def draw_terms(model, Z, rows, positions, device, chunk):
    """Question A's draws for the progenitors at metadata rows `rows` (source positions `positions`, the noise seeds).
    From decompose_deterministic_residual(z, 4, noise=eps) (the call the stochastic-landscape forward makes, with the
    same arguments): -grad U, S z and U; the additive noise sigma * eps (model._additive_noise); the samples
    z' = z + alpha(4) (det + sigma * eps), the forward's own formula.  Checks: the model's forward on the first call's
    progenitors against these samples, and det against -grad U + S z.  Returns (arrays, alpha(4), checks)."""
    import torch
    n = len(positions)
    out = {k: np.empty((n, N_EPS, 128), np.float32) for k in DRAW_KEYS}
    out['potential'] = np.empty((n, N_EPS), np.float32)
    max_det = 0.0
    forward_check = None
    with torch.no_grad():
        alpha = model.alpha_gate(torch.full((1,), DELTA, device=device))[0]
    for a in range(0, n, chunk):
        pos = positions[a:a + chunk]
        B = len(pos)
        eps = torch.stack([eps_for(p) for p in pos]).to(device)                      # (B, 256, 128)
        z = torch.from_numpy(Z[rows[a:a + chunk]]).to(device)
        d = torch.full((B,), DELTA, device=device, dtype=z.dtype)
        comp = model.decompose_deterministic_residual(
            z.repeat_interleave(N_EPS, dim=0), d.repeat_interleave(N_EPS, dim=0), create_graph=False,
            detach_eval=True, noise=eps.reshape(B * N_EPS, 128))
        with torch.no_grad():
            add = model._additive_noise(eps)
            det = comp['det'].view(B, N_EPS, 128)
            smp = z[:, None, :] + alpha * (det + add)
            max_det = max(max_det, float((det - (comp['neg_grad_u'] + comp['curl']).view(B, N_EPS, 128)).abs().max()))
            if a == 0:
                fwd = model(z, d, eps)
                forward_check = {'progenitors': B, 'max_abs_diff': float((fwd - smp).abs().max()),
                                 'bitwise_equal': bool(torch.equal(fwd, smp))}
                del fwd
        out['samples'][a:a + B] = smp.cpu().numpy()
        out['neg_grad_u'][a:a + B] = comp['neg_grad_u'].view(B, N_EPS, 128).cpu().numpy()
        out['curl'][a:a + B] = comp['curl'].view(B, N_EPS, 128).cpu().numpy()
        out['noise'][a:a + B] = add.cpu().numpy()
        out['potential'][a:a + B] = comp['potential'].view(B, N_EPS).cpu().numpy()
        del comp
    checks = {'alpha_4': float(alpha), 'progenitors_per_call': chunk, 'forward_vs_samples_first_call': forward_check,
              'det_vs_sum_max_abs': max_det, 'curl_all_zero': bool(np.all(out['curl'] == 0))}
    return out, float(alpha), checks


def draws_for_row(model, Z, test_rows, scored, device, tag, chunk):
    """Whichever job runs first (update_terms_gpu_draws or update_terms_cpu_draws) makes a row's draws for all 250
    progenitors and saves out/A_draws_<tag>.npz with its device; the other job remakes the first 8 progenitors' draws
    on its own device and compares them with the saved arrays (float tolerance)."""
    import time
    from experiments.analyses.explore.landscape_inputs import save_npz
    dev_name = 'cuda' if str(device).startswith('cuda') else 'cpu'
    path = OUT / f'A_draws_{tag}.npz'
    ts = time.time()
    if path.exists():
        with np.load(path) as zc:
            saved_device = str(zc['device'])
            ref = {k: zc[k][:CHUNK] for k in DRAW_KEYS}
        mine, _, checks = draw_terms(model, Z, test_rows[scored[:CHUNK]], scored[:CHUNK], device, chunk)
        res = {'role': 'check', 'this_device': dev_name, 'saved_device': saved_device, 'progenitors': CHUNK,
               **checks, 'seconds': round(time.time() - ts, 1)}
        for k in DRAW_KEYS:
            dd = np.abs(mine[k][:CHUNK].astype(np.float64) - ref[k].astype(np.float64))
            res[f'{k}_vs_saved'] = {'max_abs_diff': float(dd.max()), 'median_abs_diff': float(np.median(dd))}
        return res
    mine, alpha, checks = draw_terms(model, Z, test_rows[scored], scored, device, chunk)
    save_npz(path, positions=scored, rows=test_rows[scored], alpha=np.float32(alpha), device=np.str_(dev_name), **mine)
    return {'role': 'made the draws', 'this_device': dev_name, 'progenitors': int(len(scored)), **checks,
            'seconds': round(time.time() - ts, 1)}
