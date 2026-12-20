"""Landscape analyses, CPU checks before the inference job (landscape_inference).

1. Inputs: metadata, the full state array the exports read, the training view (VIEW, the representation the fate
   models were trained on) equal to the full array at its kept rows, the standardizations, the SPRING row order,
   the reference set.
2. Both checkpoints (round 2 of the main chain, round 0) load with the core's build_model from their own saved config
   (the checkpoint carries method, cfg and tau_init, written by run_intermediate_eval.checkpoint_metadata); alpha(2),
   alpha(4) and sigma equal the export summary; a 2-source CPU prediction runs through the export protocol (smoke only:
   the CPU generator differs from the CUDA one).
3. Classifier check: the fate pipeline's 20-NN rule rebuilt here relabels the saved day-6 samples of round 2 and
   round 0; the labels are compared with the saved labels (the rule then labels new samples in the inference job).
"""
import os
import time

import numpy as np

from experiments.analyses.explore.landscape_inputs import (CLASSES, DELTA, K, ROUNDS, TAB, Classifier, coarse_of_labels,
                                                            env_info, full_rep, log, metadata, read_json,
                                                            reference_rows, sha, spring_and_gate, view_checks,
                                                            write_json)
from experiments.analyses.explore.checkpoint_loading import evaluator, load_chreode, noise_check


def main():
    import torch
    t0 = time.time()
    threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    torch.set_num_threads(threads)
    out = {'env': env_info()}
    meta = metadata()
    Z = full_rep()
    out['inputs'] = view_checks(Z, meta)
    spring_and_gate(meta)
    out['inputs']['spring_row_order'] = 'pass (cell type and time equal row by row)'
    ref = reference_rows(meta)
    out['inputs']['reference_cells'] = int(len(ref))
    log(f'inputs {out["inputs"]}')

    ET = evaluator()
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    for name, R in ROUNDS.items():
        rec = {}
        model, summary, ck = load_chreode(R, torch.device('cpu'))
        rec['checkpoint'] = ck
        rec['noise_parameters_vs_export_summary'] = noise_check(model, summary)
        fpath = R['export'] / 'fate64.npz'
        rec['fate64_sha256_ok'] = sha(fpath) == summary['sha256']['fate64']
        lab_rec = read_json(R['labels'].with_suffix('.json'))
        rec['labels_record_names_this_export'] = lab_rec['export_sha256']['fate64'] == summary['sha256']['fate64']
        rec['labels_sha256_ok'] = sha(R['labels']) == lab_rec['labels_sha256']
        with np.load(fpath) as z:
            test_rows = z['test_rows']
        wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=8).eval()
        smoke = ET.predict(wrapped, Z[test_rows[:2]], DELTA, K, torch.device('cpu'), 0)
        rec['cpu_smoke_prediction'] = {'shape': list(smoke.shape), 'finite': bool(np.isfinite(smoke).all())}
        out[name] = rec
        log(f'{name} loaded: {rec}')
        write_json(TAB / 'A_checks.json', out)
    clf = Classifier(Z, meta, ref, threads)
    log(f'classifier fitted ({time.time() - t0:.0f}s)')
    for name, R in ROUNDS.items():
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
                                        'share_equal': float(same.mean()),
                                        'sources_with_identical_coarse_composition': int(
                                            (comp_mine == comp_recorded).all(1).sum()),
                                        'sources': int(len(comp_mine))}
        out[name] = rec
        log(f'{name}: {rec}')
        write_json(TAB / 'A_checks.json', out)
    out['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'A_checks.json', out)
    log('done')


if __name__ == '__main__':
    main()
