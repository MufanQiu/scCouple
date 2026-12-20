"""One-step update decomposition, GPU job: check 1 for the four rows and a GPU-versus-CPU check of question A's draws.
Not run for the reported results (update_terms_cpu_draws made every row's draws there); kept because it is the CUDA
counterpart of that job and the bitwise check of the exports.

Check 1 (as in landscape_inference): the 64 day-6 samples of the 939 test sources regenerated with the export protocol
of the self-coupling core's export -- ScaledNoiseGenerator(model, 1.0, source_chunk=8) and the forecasting evaluator's
predict(wrapped, z[test_rows], 4.0, 64, cuda, seed 0) -- and compared with the saved fate64.npz test_t6 (round 0,
round 1, round 2, potential only).

Question A's draws (update_terms_inputs.draws_for_row): 250 scored day-6 progenitors x 256 draws
(update_terms_inputs.eps_for: torch.Generator('cpu') seeded with the source position); -grad U, S z and U from
decompose_deterministic_residual(z, 4, noise=eps), sigma * eps, and the samples z + alpha(4) (det + sigma * eps), the
forward's own formula (checked against the model's forward on the first call). Whichever of this job and the CPU job
update_terms_cpu_draws reaches a row first makes and saves its draws (out/A_draws_<tag>.npz, device recorded); the
other remakes the first 8 progenitors' draws on its own device and compares them (float tolerance).
"""
import os
import time

import numpy as np

from experiments.analyses.explore.landscape_inputs import (DELTA, K, env_info, full_rep, log, metadata, save_npz, sha,
                                                            write_json, read_json)
from experiments.analyses.explore.update_terms_inputs import CHUNK, N_EPS, P1_INP, ROWS4, TAB, draws_for_row
from experiments.analyses.explore.checkpoint_loading import evaluator, load_chreode, noise_check


def main():
    import pandas as pd
    import torch
    t0 = time.time()
    threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    torch.set_num_threads(threads)
    if not torch.cuda.is_available():
        raise SystemExit('the GPU job needs its GPU')
    dev = torch.device('cuda')
    props = torch.cuda.get_device_properties(0)
    rec = {'env': env_info()}
    rec['env']['gpu'] = {'name': props.name, 'multiprocessors': props.multi_processor_count,
                         'cuda': torch.version.cuda, 'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}
    log(f'env {rec["env"]}')

    meta = metadata()
    Z = full_rep()
    src = pd.read_csv(P1_INP / 'weinreb-sources.csv')
    scored = np.where(src['scored_day6'].to_numpy().astype(bool))[0]
    rec['question_A_sources'] = {'n_scored_day6': int(len(scored)), 'n_draws': N_EPS,
                                 'noise_rule': "torch.Generator('cpu').manual_seed(source position 0-938); "
                                               "torch.randn(256, 128); the same draws for every row",
                                 'progenitors_per_call': CHUNK}
    ET = evaluator()
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    for name, R in ROWS4.items():
        g = {}
        model, summary, ck = load_chreode(R, dev)
        g['checkpoint'] = ck
        g['checkpoint_sha256'] = summary['checkpoint_sha256']
        g['noise_parameters_vs_export_summary'] = noise_check(model, summary)
        g['disable_curl'] = bool(getattr(model, 'disable_curl', False))
        g['disable_potential'] = bool(getattr(model, 'disable_potential', False))
        g['additive_noise_scale'] = float(getattr(model, 'additive_noise_scale', 1.0))
        g['export_environment'] = {k: summary['environment'].get(k) for k in
                                   ('host', 'gpu', 'torch', 'runtime_head', 'core_head', 'slurm_partition',
                                    'script_sha256')}
        fpath = R['export'] / 'fate64.npz'
        g['fate64_sha256_ok'] = sha(fpath) == summary['sha256']['fate64']
        with np.load(fpath) as z:
            test_rows, saved6 = z['test_rows'], z['test_t6']
        if not np.array_equal(test_rows, src['metadata_row'].to_numpy()):
            raise SystemExit(f'{name}: test_rows differ from weinreb-sources.csv')
        # ------------------------------------------------------------------ gate 1
        wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=8).eval()
        ts = time.time()
        regen = ET.predict(wrapped, Z[test_rows], DELTA, K, dev, 0)
        diff = np.abs(regen.astype(np.float64) - saved6.astype(np.float64))
        g['gate1'] = {'shape': list(regen.shape), 'bitwise_equal': bool(np.array_equal(regen, saved6)),
                      'elements_differing': int((diff > 0).sum()), 'max_abs_diff': float(diff.max()),
                      'seconds': round(time.time() - ts, 1)}
        log(f'{name} gate 1: {g["gate1"]}')
        del regen, diff
        # ------------------------------------------------------------------ question A draws (or their device check)
        g['question_A_draws'] = draws_for_row(model, Z, test_rows, scored, dev, R['tag'], CHUNK)
        log(f'{name} question A draws: {g["question_A_draws"]}')
        rec[name] = g
        write_json(TAB / 'G4_infer.json', rec)
        del model, wrapped
        torch.cuda.empty_cache()
    rec['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'G4_infer.json', rec)
    log('done')


if __name__ == '__main__':
    main()
