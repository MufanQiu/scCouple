"""One-step update decomposition, CPU checks before the draws (the landscape input checks extended to the four rows).

1. Each checkpoint (round 0, round 1, round 2, potential only) loads with the checkpoint loader of checkpoint_loading (sha256
   equal to the export summary; cfg and tau_init from the checkpoint); alpha(2), alpha(4) and sigma equal the export
   summary; the fate64 export and the saved label file match their records.
2. Code path of question A on the CPU: 2 progenitors x 4 noise draws (update_terms_inputs.eps_for), forward against
   z + alpha (det + sigma * eps) and det against -grad U + S z; the potential-only model's S z is zero.
3. Classifier check: the fate pipeline's 20-NN rule (landscape_inputs.Classifier) relabels the saved day-6 samples of
   each row; the fine labels are compared with the saved labels.
"""
import os
import time

import numpy as np

from experiments.analyses.explore.landscape_inputs import (CLASSES, DELTA, K, Classifier, coarse_of_labels, env_info,
                                                            full_rep, log, metadata, read_json, reference_rows, sha,
                                                            write_json)
from experiments.analyses.explore.update_terms_inputs import P1_INP, ROWS4, TAB, eps_for
from experiments.analyses.explore.checkpoint_loading import load_chreode, noise_check


def main():
    import pandas as pd
    import torch
    t0 = time.time()
    threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    torch.set_num_threads(threads)
    out = {'env': env_info()}
    meta = metadata()
    Z = full_rep()
    ref = reference_rows(meta)
    src = pd.read_csv(P1_INP / 'weinreb-sources.csv')
    scored = np.where(src['scored_day6'].to_numpy().astype(bool))[0]
    out['inputs'] = {'reference_cells': int(len(ref)), 'test_sources': int(len(src)), 'scored_day6': int(len(scored))}
    cpu = torch.device('cpu')
    for name, R in ROWS4.items():
        rec = {}
        model, summary, ck = load_chreode(R, cpu)
        rec['checkpoint'] = ck
        rec['noise_parameters_vs_export_summary'] = noise_check(model, summary)
        rec['disable_curl'] = bool(getattr(model, 'disable_curl', False))
        rec['disable_potential'] = bool(getattr(model, 'disable_potential', False))
        rec['additive_noise_scale'] = float(getattr(model, 'additive_noise_scale', 1.0))
        fpath = R['export'] / 'fate64.npz'
        rec['fate64_sha256_ok'] = sha(fpath) == summary['sha256']['fate64']
        lab_rec = read_json(R['labels'].with_suffix('.json'))
        rec['labels_record_names_this_export'] = lab_rec['export_sha256']['fate64'] == summary['sha256']['fate64']
        rec['labels_sha256_ok'] = sha(R['labels']) == lab_rec['labels_sha256']
        rec['export_environment'] = {k: summary['environment'].get(k) for k in
                                     ('host', 'gpu', 'runtime_head', 'core_head', 'script_sha256')}
        with np.load(fpath) as z:
            test_rows = z['test_rows']
        rec['test_rows_equal_sources_csv'] = bool(np.array_equal(test_rows, src['metadata_row'].to_numpy()))
        pos = scored[:2]
        eps = torch.stack([eps_for(p)[:4] for p in pos])
        z = torch.from_numpy(Z[test_rows[pos]])
        d = torch.full((2,), DELTA)
        with torch.no_grad():
            smp = model(z, d, eps)
            alpha = model.alpha_gate(torch.full((1,), DELTA))[0]
        comp = model.decompose_deterministic_residual(z.repeat_interleave(4, 0), d.repeat_interleave(4, 0),
                                                      create_graph=False, detach_eval=True, noise=eps.reshape(8, 128))
        with torch.no_grad():
            det = comp['det'].view(2, 4, 128)
            recon = z[:, None, :] + alpha * (det + model._additive_noise(eps))
        rec['cpu_code_path'] = {'forward_vs_decomposition_max_abs': float((recon - smp).abs().max()),
                                'det_vs_sum_max_abs': float((det - (comp['neg_grad_u'] + comp['curl']).view(2, 4, 128))
                                                            .abs().max()),
                                'curl_norm_max': float(comp['curl'].norm(dim=1).max()),
                                'neg_grad_u_norm_max': float(comp['neg_grad_u'].norm(dim=1).max())}
        out[name] = rec
        log(f'{name}: {rec}')
        write_json(TAB / 'A_checks4.json', out)
        del model
    clf = Classifier(Z, meta, ref, threads)
    log(f'classifier fitted ({time.time() - t0:.0f}s)')
    for name, R in ROWS4.items():
        rec = out[name]
        with np.load(R['export'] / 'fate64.npz') as z:
            saved6 = z['test_t6']
        with np.load(R['labels']) as z:
            recorded = z['test_t6'].reshape(-1)
        mine = clf.labels(saved6)
        same = mine == recorded
        comp_mine = np.stack([np.bincount(coarse_of_labels(r), minlength=len(CLASSES)) for r in mine.reshape(-1, K)])
        comp_recorded = np.stack([np.bincount(coarse_of_labels(r), minlength=len(CLASSES)) for r in recorded.reshape(-1, K)])
        rec['classifier_check_day6'] = {'samples': int(same.size), 'fine_labels_equal': int(same.sum()),
                                        'sources_with_identical_coarse_composition': int(
                                            (comp_mine == comp_recorded).all(1).sum()),
                                        'sources': int(len(comp_mine))}
        log(f'{name} classifier check: {rec["classifier_check_day6"]}')
        write_json(TAB / 'A_checks4.json', out)
    out['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'A_checks4.json', out)
    log('done')


if __name__ == '__main__':
    main()
