"""Landscape analyses, inference job: check 1 and the landscape inference of question A (nothing is trained).

Check 1: the 64 day-6 samples of the 939 test sources regenerated for round 2 of the main chain and round 0 (seed 0)
with the export protocol of the self-coupling core's export: ScaledNoiseGenerator(model, 1.0, source_chunk=8) and the
forecasting evaluator's predict(wrapped, z[test_rows], delta 4.0, k 64, cuda, seed 0) (one torch.Generator(device='cuda')
seeded 0 per call; noise (512, 64, 128) drawn per batch of 512 sources), compared with the saved fate64.npz test_t6.
The CUDA generator's stream depends on the GPU's launch grid, so the job records the device and its multiprocessor
count; the exports ran on NVIDIA RTX PRO 6000 Blackwell Server Edition cards. With CFMAIN_CPU_INFER=1 the job runs on
the CPU (the mode used for the reported results): check 1 then reads the saved export (sha256 against the export
summary) and relabels it with the 20-NN rule instead of regenerating it on CUDA.

A1: U(z, Delta = 4, eps = 0) (model.compute_potential) of the observed cells: every test-split cell of days 2, 4 and 6
plus 20,000 other cells drawn without replacement from the non-test cells by default_rng(20261025); rounds 2 and 0.

A2 (round 2): the rank-1 bipotent progenitor of fig3c-sources-all.json (clone 4141, source 89, row 15537).
- 256 noise vectors eps_k ~ N(0, I_128) from torch.Generator('cpu') seeded 0; samples z'_k = model(z, 4, eps_k).
- Each sample labelled by the fate pipeline's 20-NN rule; vote shares kept.
- Selection rule: eps_Neu = the neutrophil-labelled draw with the largest neutrophil vote share, eps_Mo = the
  monocyte-labelled draw with the largest monocyte vote share; ties go to the lowest draw index.
- U(z, 4, eps) of the same observed cells for eps_Neu and eps_Mo (the noise token fixed to that vector for every cell).
- Drift at the progenitor, decompose_deterministic_residual(z, 4, noise=eps_k): -grad U, rotation S z, potential, for
  all 256 draws and the zero-noise representative; additive noise sigma * eps_k; alpha(4).
- Display projections: (i) the gradient step z + alpha(4) (-grad U) placed on its nearest reference cell (all days,
  84,219 cells, train-split z-scores) and drawn as an arrow on SPRING; (ii) the coordinates of alpha(4) (-grad U) in the
  plane spanned by the directions from the progenitor to the day-6 neutrophil and monocyte reference centroids
  (Gram-Schmidt, neutrophil axis first; raw model coordinates).
"""
import os
import shutil
import time

import numpy as np

from experiments.analyses.explore.landscape_inputs import (BIPOTENT, CELLTYPES, CLASSES, COLLAPSE, DELTA, K, OUT, ROUNDS,
                                                            TAB, Classifier, coarse_of_labels, env_info, fit_nearest,
                                                            full_rep, log, metadata, nearest, reference_rows, save_npz,
                                                            sha, spring_and_gate, write_json)
from experiments.analyses.explore.checkpoint_loading import evaluator, load_chreode, noise_check

N_OTHERS, OTHERS_SEED, EPS_SEED, N_EPS = 20000, 20261025, 0, 256


def potentials(model, Z, rows, device, eps=None, batch=4096):
    """U(z, DELTA, eps) of the given cells: compute_potential (zero-noise token) when eps is None, else the U head on
    the features with the noise token eps for every cell."""
    import torch
    out = np.empty(len(rows), np.float32)
    with torch.no_grad():
        for a in range(0, len(rows), batch):
            z = torch.from_numpy(Z[rows[a:a + batch]]).to(device)
            d = torch.full((len(z),), DELTA, device=device, dtype=z.dtype)
            if eps is None:
                u = model.compute_potential(z, d)
            else:
                noise = torch.as_tensor(eps, device=device, dtype=z.dtype)[None, :].expand(len(z), -1)
                u = model.U_head(model._features(z, d, noise=noise)).squeeze(-1)
            out[a:a + len(z)] = u.float().cpu().numpy()
    return out


def main():
    import torch
    t0 = time.time()
    threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    torch.set_num_threads(threads)
    cpu_mode = os.environ.get('CFMAIN_CPU_INFER') == '1'      # CPU mode: run on the CPU, check 1 reads the saved export
    if not torch.cuda.is_available() and not cpu_mode:
        raise SystemExit('the GPU job needs its GPU')
    rec = {'env': env_info()}
    if cpu_mode:
        dev = torch.device('cpu')
        rec['env']['gpu'] = None
        rec['env']['cfmain_cpu_mode'] = ('CPU run (cfmain-v1 CPU): gate 1 does not regenerate the export on CUDA; it reads the '
                                         'saved fate64 (sha256 against the export summary) and relabels it with the 20-NN rule')
    else:
        dev = torch.device('cuda')
        props = torch.cuda.get_device_properties(0)
        rec['env']['gpu'] = {'name': props.name, 'multiprocessors': props.multi_processor_count,
                             'max_threads_per_multiprocessor': getattr(props, 'max_threads_per_multi_processor', None),
                             'cuda': torch.version.cuda,
                             'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}
    log(f'env {rec["env"]}')
    for old in OUT.glob('g_infer.partial-*'):              # left by a preempted (requeued) attempt
        shutil.rmtree(old)
    stage = OUT / f'g_infer.partial-{os.environ.get("SLURM_JOB_ID", "x")}'
    stage.mkdir(parents=True, exist_ok=True)

    meta = metadata()
    split = meta['split'].astype(str).to_numpy()
    tday = meta['time'].astype(float).to_numpy()
    Z = full_rep()
    sp = spring_and_gate(meta)
    ref = reference_rows(meta)
    clf = Classifier(Z, meta, ref, threads)
    zs = ((Z - clf.mu) / clf.sd).astype(np.float32)
    nn_all = fit_nearest(zs, ref)
    nn_d6 = fit_nearest(zs, ref[np.isclose(tday[ref], 6.0)])
    log(f'inputs, classifier and placement fitted ({time.time() - t0:.0f}s)')

    rng = np.random.default_rng(OTHERS_SEED)
    test = np.where(split == 'test')[0]
    others = np.sort(rng.choice(np.where(split != 'test')[0], N_OTHERS, replace=False))
    cells = np.concatenate([test, others])
    rec['landscape_cells'] = {'test': int(len(test)), 'others': int(len(others)), 'others_seed': OTHERS_SEED,
                              'per_day': {f'day{int(d)}': int(np.isclose(tday[cells], d).sum()) for d in (2, 4, 6)}}

    ET = evaluator()
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    U0 = {}
    for name in ('round 0', 'round 2'):
        R = ROUNDS[name]
        g = {}
        model, summary, ck = load_chreode(R, dev)
        g['checkpoint'] = ck
        g['noise_parameters_vs_export_summary'] = noise_check(model, summary)
        g['export_environment'] = {k: summary['environment'].get(k) for k in
                                   ('host', 'gpu', 'torch', 'runtime_head', 'core_head', 'slurm_partition')}
        fpath = R['export'] / 'fate64.npz'
        g['fate64_sha256_ok'] = sha(fpath) == summary['sha256']['fate64']
        with np.load(fpath) as z:
            test_rows, saved6 = z['test_rows'], z['test_t6']
        wrapped = ScaledNoiseGenerator(model, 1.0, source_chunk=8).eval()
        ts = time.time()
        if cpu_mode:
            with np.load(R['labels']) as z:
                recorded = z['test_t6'].reshape(-1)
            g['gate1'] = {'mode': 'saved export read (cfmain-v1 CPU)', 'fate64_sha256_ok': g['fate64_sha256_ok'],
                          'saved_relabelled_equal_saved_labels': float((clf.labels(saved6) == recorded).mean())}
            log(f'{name} gate 1 (CPU mode): {g["gate1"]} ({time.time() - t0:.0f}s)')
            if not g['fate64_sha256_ok'] or g['gate1']['saved_relabelled_equal_saved_labels'] < 0.999:
                raise SystemExit('gate 1 (CPU mode) failed')
            U0[name] = potentials(model, Z, cells, dev)
            u_zero_tok = potentials(model, Z, cells[:4096], dev, eps=np.zeros(128, np.float32))
            g['potential_zero_token_path_max_abs_diff'] = float(np.abs(u_zero_tok - U0[name][:4096]).max())
            rec[name] = g
            write_json(TAB / 'G_infer.json', rec)
            if name == 'round 0':
                del model, wrapped
            continue
        regen = ET.predict(wrapped, Z[test_rows], DELTA, K, dev, 0)
        g['seconds_predict'] = round(time.time() - ts, 1)
        diff = np.abs(regen.astype(np.float64) - saved6.astype(np.float64))
        g['gate1'] = {'shape_regenerated': list(regen.shape), 'shape_saved': list(saved6.shape),
                      'bitwise_equal': bool(np.array_equal(regen, saved6)),
                      'elements_differing': int((diff > 0).sum()), 'max_abs_diff': float(diff.max()),
                      'max_rel_diff': float((diff / np.maximum(np.abs(saved6), 1e-6)).max()),
                      'saved_abs_scale_median': float(np.median(np.abs(saved6)))}
        if not g['gate1']['bitwise_equal']:
            with np.load(R['labels']) as z:
                recorded = z['test_t6'].reshape(-1)
            mine_regen = clf.labels(regen)
            mine_saved = clf.labels(saved6)
            cr = coarse_of_labels(mine_regen).reshape(-1, K)
            co = coarse_of_labels(recorded).reshape(-1, K)
            comp_r = np.stack([np.bincount(r, minlength=len(CLASSES)) for r in cr]) / K
            comp_o = np.stack([np.bincount(r, minlength=len(CLASSES)) for r in co]) / K
            tvs = 0.5 * np.abs(comp_r - comp_o).sum(1)
            g['gate1']['composition_comparison'] = {
                'fine_labels_regenerated_equal_owner': float((mine_regen == recorded).mean()),
                'fine_labels_saved_relabelled_equal_owner': float((mine_saved == recorded).mean()),
                'per_source_tv_mean': float(tvs.mean()), 'per_source_tv_median': float(np.median(tvs)),
                'per_source_tv_max': float(tvs.max()),
                'pooled_composition_regenerated': comp_r.mean(0).tolist(),
                'pooled_composition_owner': comp_o.mean(0).tolist()}
        save_npz(stage / f'G1_regenerated_{R["tag"]}.npz', test_rows=test_rows, test_t6=regen)
        log(f'{name} gate 1: {g["gate1"]} ({time.time() - t0:.0f}s)')
        U0[name] = potentials(model, Z, cells, dev)
        u_zero_tok = potentials(model, Z, cells[:4096], dev, eps=np.zeros(128, np.float32))
        g['potential_zero_token_path_max_abs_diff'] = float(np.abs(u_zero_tok - U0[name][:4096]).max())
        rec[name] = g
        write_json(TAB / 'G_infer.json', rec)
        if name == 'round 0':
            del model, wrapped
            if dev.type == 'cuda':
                torch.cuda.empty_cache()

    # ---------------------------------------------------------------- A2: noise-conditioned landscape (round 2)
    b = BIPOTENT[0]
    if int(test_rows[b['source_pos']]) != b['row']:
        raise SystemExit('rank-1 progenitor row differs')
    z0 = torch.from_numpy(Z[[b['row']]]).to(dev)
    gen = torch.Generator(device='cpu')
    gen.manual_seed(EPS_SEED)
    eps = torch.randn(N_EPS, 128, generator=gen)
    eps_d = eps.to(dev)
    with torch.no_grad():
        smp = model(z0, torch.full((1,), DELTA, device=dev), eps_d[None]).reshape(N_EPS, 128)
        alpha = model.alpha_gate(torch.full((1,), DELTA, device=dev))[0]
        sigma = model.sigma
    comp = model.decompose_deterministic_residual(z0.expand(N_EPS, -1).contiguous(),
                                                  torch.full((N_EPS,), DELTA, device=dev), create_graph=False,
                                                  detach_eval=True, noise=eps_d)
    comp0 = model.decompose_deterministic_residual(z0, torch.full((1,), DELTA, device=dev), create_graph=False,
                                                   detach_eval=True)
    with torch.no_grad():
        recon = z0 + alpha * (comp['det'] + sigma[None] * eps_d)
        noise_term = (alpha * sigma[None] * eps_d).cpu().numpy().astype(np.float64)
    a = float(alpha)
    S = smp.cpu().numpy()
    ngu = comp['neg_grad_u'].cpu().numpy().astype(np.float64)
    curl = comp['curl'].cpu().numpy().astype(np.float64)
    pot = comp['potential'].cpu().numpy().astype(np.float64)
    ngu0 = comp0['neg_grad_u'].cpu().numpy().astype(np.float64)[0]
    curl0 = comp0['curl'].cpu().numpy().astype(np.float64)[0]
    zsrc = Z[b['row']].astype(np.float64)
    lab = clf.labels(S)
    proba = clf.proba(S)
    coarse = coarse_of_labels(lab)
    i_neu_cls, i_mo_cls = CELLTYPES.index('Neutrophil'), CELLTYPES.index('Monocyte')

    def pick(c, col):
        idx = np.where(coarse == c)[0]
        return int(idx[np.argmax(proba[idx, col])]) if len(idx) else None
    i_neu, i_mo = pick(1, i_neu_cls), pick(2, i_mo_cls)
    if i_neu is None or i_mo is None:
        raise SystemExit(f'no neutrophil or monocyte draw among {N_EPS}: {np.bincount(coarse, minlength=6)}')
    eps_np = eps.numpy()
    U_neu = potentials(model, Z, cells, dev, eps=eps_np[i_neu])
    U_mo = potentials(model, Z, cells, dev, eps=eps_np[i_mo])

    # display projections
    steps = {'eps=0': zsrc + a * ngu0, 'eps_Neu': zsrc + a * ngu[i_neu], 'eps_Mo': zsrc + a * ngu[i_mo]}
    step_rows, step_d = nearest(nn_all, clf.standardize(np.stack(list(steps.values())).astype(np.float32)))
    smp_rows, smp_d = nearest(nn_d6, clf.standardize(S))
    d6ref = ref[np.isclose(tday[ref], 6.0)]
    names = meta['cell_type'].astype(str).to_numpy()
    c_neu = Z[d6ref[names[d6ref] == 'Neutrophil']].astype(np.float64).mean(0)
    c_mo = Z[d6ref[names[d6ref] == 'Monocyte']].astype(np.float64).mean(0)
    e1 = (c_neu - zsrc) / np.linalg.norm(c_neu - zsrc)
    v2 = (c_mo - zsrc) - ((c_mo - zsrc) @ e1) * e1
    e2 = v2 / np.linalg.norm(v2)

    def cos(u, v):
        return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
    n_grad = a * np.linalg.norm(ngu, axis=1)
    n_curl = a * np.linalg.norm(curl, axis=1)
    n_noise = np.linalg.norm(noise_term, axis=1)
    n_step = np.linalg.norm(S.astype(np.float64) - zsrc, axis=1)

    def q(x):
        return {'median': float(np.median(x)), 'q25': float(np.quantile(x, 0.25)), 'q75': float(np.quantile(x, 0.75)),
                'min': float(x.min()), 'max': float(x.max())}
    cos0 = np.array([cos(ngu[k], ngu0) for k in range(N_EPS)])
    a2 = {'progenitor': b, 'alpha_4': a, 'eps_seed': EPS_SEED, 'n_draws': N_EPS,
          'forward_vs_decomposition_max_abs': float((recon - smp).abs().max()),
          'sample_classes': dict(zip(CLASSES, np.bincount(coarse, minlength=len(CLASSES)).tolist())),
          'selected': {'eps_Neu': {'draw': i_neu, 'vote_share_neutrophil': float(proba[i_neu, i_neu_cls])},
                       'eps_Mo': {'draw': i_mo, 'vote_share_monocyte': float(proba[i_mo, i_mo_cls])}},
          'neutrophil_labelled_vote_share_max_ties': int((np.isclose(proba[coarse == 1, i_neu_cls],
                                                                     proba[i_neu, i_neu_cls])).sum()),
          'monocyte_labelled_vote_share_max_ties': int((np.isclose(proba[coarse == 2, i_mo_cls],
                                                                   proba[i_mo, i_mo_cls])).sum()),
          'norms_256': {'alpha_neg_grad_u': q(n_grad), 'alpha_rotation_Sz': q(n_curl), 'alpha_sigma_eps': q(n_noise),
                        'sample_minus_source': q(n_step)},
          'norms_eps0': {'alpha_neg_grad_u': float(a * np.linalg.norm(ngu0)),
                         'alpha_rotation_Sz': float(a * np.linalg.norm(curl0))},
          'norms_selected': {k: {'alpha_neg_grad_u': float(n_grad[i]), 'alpha_rotation_Sz': float(n_curl[i]),
                                 'alpha_sigma_eps': float(n_noise[i]), 'sample_minus_source': float(n_step[i]),
                                 'potential_at_progenitor': float(pot[i])}
                             for k, i in (('eps_Neu', i_neu), ('eps_Mo', i_mo))},
          'potential_at_progenitor_256': q(pot),
          'cos_neg_grad_u_eps_Neu_vs_eps_Mo': cos(ngu[i_neu], ngu[i_mo]),
          'cos_neg_grad_u_draws_vs_eps0': q(cos0),
          'centroid_plane': {'axis1': 'progenitor -> day-6 neutrophil reference centroid',
                             'axis2': 'progenitor -> day-6 monocyte reference centroid, orthogonalised',
                             'cos_between_centroid_directions': cos(c_neu - zsrc, c_mo - zsrc),
                             'distance_to_neutrophil_centroid': float(np.linalg.norm(c_neu - zsrc)),
                             'distance_to_monocyte_centroid': float(np.linalg.norm(c_mo - zsrc))},
          'gradient_step_placement': {k: {'row': int(r), 'fine': names[r], 'day': float(tday[r]),
                                          'spring': sp[r].tolist(), 'nn_distance_zscored': float(dd)}
                                      for k, r, dd in zip(steps, step_rows, step_d)},
          'samples_placement_nn_distance_median': float(np.median(smp_d))}
    for k, i in (('eps_Neu', i_neu), ('eps_Mo', i_mo)):
        a2['norms_selected'][k]['cos_neg_grad_u_vs_neutrophil_direction'] = cos(ngu[i], c_neu - zsrc)
        a2['norms_selected'][k]['cos_neg_grad_u_vs_monocyte_direction'] = cos(ngu[i], c_mo - zsrc)
    a2['norms_eps0']['cos_neg_grad_u_vs_neutrophil_direction'] = cos(ngu0, c_neu - zsrc)
    a2['norms_eps0']['cos_neg_grad_u_vs_monocyte_direction'] = cos(ngu0, c_mo - zsrc)
    by_class = {}
    for c in np.unique(coarse):
        sel = coarse == c
        by_class[CLASSES[c]] = {'n': int(sel.sum()),
                                'mean_cos_vs_neutrophil_direction': float(np.mean([cos(ngu[k], c_neu - zsrc)
                                                                                    for k in np.where(sel)[0]])),
                                'mean_cos_vs_monocyte_direction': float(np.mean([cos(ngu[k], c_mo - zsrc)
                                                                                  for k in np.where(sel)[0]]))}
    a2['neg_grad_u_direction_by_sample_class'] = by_class
    rec['A2_clone4141'] = a2
    log(f'A2: {a2["sample_classes"]}, selected {a2["selected"]} ({time.time() - t0:.0f}s)')

    save_npz(stage / 'A_landscape.npz', cells=cells, is_test=np.isin(cells, test), day=tday[cells].astype(np.float32),
             coarse=np.array([COLLAPSE[n] for n in names[cells]], dtype=np.int8),
             spring=sp[cells].astype(np.float32), U_round2_eps0=U0['round 2'], U_round0_eps0=U0['round 0'],
             U_round2_epsNeu=U_neu, U_round2_epsMo=U_mo)
    proj = np.stack([ngu @ e1, ngu @ e2], 1) * a
    proj0 = np.array([ngu0 @ e1, ngu0 @ e2]) * a
    disp = S.astype(np.float64) - zsrc
    save_npz(stage / 'A_clone4141.npz', eps=eps_np, samples=S, labels=lab, coarse=coarse.astype(np.int8),
             proba=proba.astype(np.float32), neg_grad_u=ngu.astype(np.float32), curl=curl.astype(np.float32),
             potential=pot.astype(np.float32), noise_term=noise_term.astype(np.float32),
             neg_grad_u_eps0=ngu0.astype(np.float32), curl_eps0=curl0.astype(np.float32), alpha=np.float32(a),
             selected=np.array([i_neu, i_mo]), sample_rows=smp_rows, sample_nn=smp_d.astype(np.float32),
             sample_spring=sp[smp_rows].astype(np.float32), step_rows=step_rows, step_spring=sp[step_rows].astype(np.float32),
             source_spring=sp[b['row']].astype(np.float32), proj_grad=proj.astype(np.float32),
             proj_grad_eps0=proj0.astype(np.float32),
             proj_disp=np.stack([disp @ e1, disp @ e2], 1).astype(np.float32),
             centroid_neu_proj=np.array([(c_neu - zsrc) @ e1, (c_neu - zsrc) @ e2], np.float32),
             centroid_mo_proj=np.array([(c_mo - zsrc) @ e1, (c_mo - zsrc) @ e2], np.float32))
    for f in stage.iterdir():
        os.replace(f, OUT / f.name)
    shutil.rmtree(stage)
    rec['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'G_infer.json', rec)
    log('done')


if __name__ == '__main__':
    main()
