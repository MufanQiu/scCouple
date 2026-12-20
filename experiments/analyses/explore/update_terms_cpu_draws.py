"""One-step update decomposition, question A draws on the CPU (the job that made the draws of the reported results).

For each row (round 0, round 1, round 2, potential only), update_terms_inputs.draws_for_row makes the draws for the 250
scored day-6 progenitors x 256 draws unless the GPU job (update_terms_gpu_draws) has already saved them: -grad U, S z
and U(z, 4, eps) from decompose_deterministic_residual(z, 4, noise=eps), the additive noise sigma * eps
(model._additive_noise) and the samples z' = z + alpha(4) (det + sigma * eps), the forward's own formula (2 progenitors
per call here, 8 on the GPU), checked against the model's forward on the first call and det against -grad U + S z;
it saves out/A_draws_<tag>.npz with the device. If the draws exist, it remakes the first 8 progenitors on the CPU and
compares. The draws do not depend on the device: the noise vectors come from torch.Generator('cpu')
(update_terms_inputs.eps_for: seeded with the source position, the same draws for every row), and the forward pass and
decomposition are the model's own. For the reported results this CPU job made every row's draws (the GPU job was not
run).

Check on the CPU: zero-noise predictions: ScaledNoiseGenerator(model, 0.0, source_chunk=8) through the forecasting
evaluator's predict for the 939 test sources at day 4 and day 6 (K = 1, seed 0), against the export's mu.npz test_t4 /
test_t6 (the export's own zero-noise predictions, made on the export's GPU): equal to float tolerance if the rebuilt
model computes the exported function.
"""
import os
import time

import numpy as np

from experiments.analyses.explore.landscape_inputs import env_info, full_rep, log, metadata, sha, write_json
from experiments.analyses.explore.update_terms_inputs import (CHUNK, CPU_CHUNK, N_EPS, P1_INP, ROWS4, TAB,
                                                              draws_for_row)
from experiments.analyses.explore.checkpoint_loading import evaluator, load_chreode, noise_check


def main():
    import pandas as pd
    import torch
    t0 = time.time()
    threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    torch.set_num_threads(threads)
    cpu = torch.device('cpu')
    rec = {'env': env_info(), 'device': 'cpu', 'torch_threads': torch.get_num_threads()}
    meta = metadata()
    Z = full_rep()
    src = pd.read_csv(P1_INP / 'weinreb-sources.csv')
    scored = np.where(src['scored_day6'].to_numpy().astype(bool))[0]
    rec['question_A_sources'] = {'n_scored_day6': int(len(scored)), 'n_draws': N_EPS,
                                 'noise_rule': "torch.Generator('cpu').manual_seed(source position 0-938); "
                                               "torch.randn(256, 128); the same draws for every row",
                                 'progenitors_per_call': CPU_CHUNK, 'compared_with_the_gpu': CHUNK}
    ET = evaluator()
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    for name, R in ROWS4.items():
        g = {}
        model, summary, ck = load_chreode(R, cpu)
        g['checkpoint_sha256'] = summary['checkpoint_sha256']
        g['noise_parameters_vs_export_summary'] = noise_check(model, summary)
        g['disable_curl'] = bool(getattr(model, 'disable_curl', False))
        with np.load(R['export'] / 'fate64.npz') as z:
            test_rows = z['test_rows']
        if not np.array_equal(test_rows, src['metadata_row'].to_numpy()):
            raise SystemExit(f'{name}: test_rows differ from weinreb-sources.csv')
        # ------------------------------------------------------------------ zero-noise predictions vs mu.npz
        mu_path = R['export'] / 'mu.npz'
        g['mu_sha256_ok'] = sha(mu_path) == summary['sha256']['mu']
        zero = ScaledNoiseGenerator(model, 0.0, source_chunk=8).eval()
        with np.load(mu_path) as z:
            mu_rows = z['test_rows']
            mu_saved = {T: z[f'test_t{int(T)}'] for T in (4.0, 6.0)}
        if not np.array_equal(mu_rows, test_rows):
            raise SystemExit(f'{name}: mu.npz test rows differ')
        g['zero_noise_vs_mu_npz'] = {}
        for T in (4.0, 6.0):
            mine = ET.predict(zero, Z[test_rows], T - 2.0, 1, cpu, 0)
            dd = np.abs(mine.astype(np.float64) - mu_saved[T].astype(np.float64))
            g['zero_noise_vs_mu_npz'][f'day{int(T)}'] = {
                'values': int(dd.size), 'max_abs_diff': float(dd.max()), 'median_abs_diff': float(np.median(dd)),
                'max_rel_diff': float((dd / np.maximum(np.abs(mu_saved[T].astype(np.float64)), 1e-3)).max()),
                'saved_abs_median': float(np.median(np.abs(mu_saved[T])))}
        log(f'{name} zero-noise vs mu.npz: {g["zero_noise_vs_mu_npz"]}')
        # ------------------------------------------------------------------ question A draws (or their device check)
        g['question_A_draws'] = draws_for_row(model, Z, test_rows, scored, cpu, R['tag'], CPU_CHUNK)
        log(f'{name} question A draws: {g["question_A_draws"]}')
        rec[name] = g
        write_json(TAB / 'A_cpu_draws.json', rec)
        del model, zero
    rec['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'A_cpu_draws.json', rec)
    log('done')


if __name__ == '__main__':
    main()
