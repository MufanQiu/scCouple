"""One-step update decomposition, question A: which drift term predicts the branch (CPU, no model; reads the draws of
update_terms_cpu_draws).

1. Labels: every one of the 250 x 256 samples of each row (round 0, round 1, round 2, potential only) by the fate
   pipeline's 20-NN rule (landscape_inputs.Classifier: KNeighborsClassifier(20) on the fine annotations of the 84,219
   reference cells in train-split z-scores of the full space; fine labels collapsed to the six classes).
2. Axis: u = unit vector from the day-6 monocyte centroid to the day-6 neutrophil centroid, raw model coordinates; the
   centroids are the means of the day-6 reference cells annotated Monocyte and Neutrophil (the centroid cells of the
   landscape inference).
3. Per draw: projections on u of alpha(4)(-grad U), alpha(4) S z, alpha(4) sigma * eps, and of the displacement z' - z
   (their sum; a reference column).
4. AUROC of each projection, neutrophil-labelled (positive) against monocyte-labelled samples:
   - pooled over the progenitors of a set, with a 95% percentile bootstrap over progenitors (2,000 resamples of the
     set's progenitors with replacement, default_rng(20261025); each resampled progenitor's samples enter with its
     multiplicity; the same resamples for every row and term);
   - per progenitor with >= 5 samples of each fate; the median over those progenitors, with a 95% percentile bootstrap
     over them (2,000 resamples, default_rng(20261025)).
   Also the Neu-minus-Mo difference of the mean projection, per eligible progenitor, averaged over progenitors (it adds up
   over the three terms to the displacement's).
Sets: progenitors whose clone has both neutrophil and monocyte day-6 relatives (the stratum rule of the SPRING maps,
Neu >= 1 and Mo >= 1), and all 250 scored day-6 progenitors. tables/A_auroc_summary.json carries the reported AUROCs.
"""
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.analyses.explore.landscape_inputs import (CLASSES, FINE_TO_COARSE, Classifier, full_rep, log, metadata,
                                                            read_json, reference_rows, save_npz, write_json)
from experiments.analyses.explore.update_terms_inputs import MO, NEU, N_EPS, OUT, P1_INP, P3, P4, ROWS4, TAB

N_BOOT_A, SEED_A, MIN_EACH = 2000, 20261025, 5
TERMS = ('gradient', 'rotation', 'noise', 'displacement')
TERM_LABEL = {'gradient': 'alpha(-grad U)', 'rotation': 'alpha S z', 'noise': 'alpha sigma*eps',
              'displacement': "z' - z (sum)"}
TERM_COLOR = {'gradient': '#1f77b4', 'rotation': '#d62728', 'noise': '#7f7f7f', 'displacement': '#000000'}


def auc_prep(score, y):
    order = np.argsort(score, kind='mergesort')
    s = score[order]
    new = np.empty(len(s), bool)
    new[0] = True
    new[1:] = s[1:] != s[:-1]
    gid = np.cumsum(new) - 1
    return order, y[order].astype(bool), gid, int(gid[-1]) + 1


def auc_w(prep, w):
    """AUROC (P(score_pos > score_neg) + 0.5 P(tie)) with per-sample weights, from a sort done once."""
    order, yy, gid, ng = prep
    ww = w[order]
    pos = np.bincount(gid, weights=np.where(yy, ww, 0.0), minlength=ng)
    neg = np.bincount(gid, weights=np.where(yy, 0.0, ww), minlength=ng)
    below = np.cumsum(neg) - neg
    den = pos.sum() * neg.sum()
    return float((pos * (below + 0.5 * neg)).sum() / den) if den > 0 else np.nan


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))] if len(x) else [np.nan, np.nan]


def main():
    from sklearn.metrics import roc_auc_score
    t0 = time.time()
    threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    meta = metadata()
    Z = full_rep()
    ref = reference_rows(meta)
    tday = meta['time'].astype(float).to_numpy()
    names = meta['cell_type'].astype(str).to_numpy()
    d6 = ref[np.isclose(tday[ref], 6.0)]
    c_neu = Z[d6[names[d6] == 'Neutrophil']].astype(np.float64).mean(0)
    c_mo = Z[d6[names[d6] == 'Monocyte']].astype(np.float64).mean(0)
    u = (c_neu - c_mo) / np.linalg.norm(c_neu - c_mo)
    out = {'axis': {'centroid_cells_neutrophil': int((names[d6] == 'Neutrophil').sum()),
                    'centroid_cells_monocyte': int((names[d6] == 'Monocyte').sum()),
                    'centroid_distance': float(np.linalg.norm(c_neu - c_mo))},
           'bootstrap': {'n_boot': N_BOOT_A, 'seed': SEED_A, 'min_samples_each_fate': MIN_EACH}}

    src = pd.read_csv(P1_INP / 'weinreb-sources.csv')
    tru = pd.read_csv(P1_INP / 'truth-weinreb.csv')
    scored = np.where(src['scored_day6'].to_numpy().astype(bool))[0]
    both = ((tru['count_day6_Neutrophil'].to_numpy() >= 1) & (tru['count_day6_Monocyte'].to_numpy() >= 1))[scored]
    sets = {'both Neu and Mo relatives': np.where(both)[0], 'all 250 scored': np.arange(len(scored))}
    out['sets'] = {k: {'n_progenitors': int(len(v)), 'n_clones': int(len(np.unique(src['clone'].to_numpy()[scored][v])))}
                   for k, v in sets.items()}

    # ------------------------------------------------------------------ labels (cached)
    lab_path = OUT / 'A_labels.npz'
    if lab_path.exists():
        with np.load(lab_path) as z:
            labels = {name: z[R['tag']] for name, R in ROWS4.items()}
    else:
        clf = Classifier(Z, meta, ref, threads)
        log(f'classifier fitted ({time.time() - t0:.0f}s)')
        labels = {}
        for name, R in ROWS4.items():
            with np.load(OUT / f'A_draws_{R["tag"]}.npz') as z:
                smp = z['samples']
            labels[name] = clf.labels(smp.reshape(-1, 128)).reshape(len(scored), N_EPS)
            log(f'{name} labelled ({time.time() - t0:.0f}s)')
        save_npz(lab_path, positions=scored, **{R['tag']: labels[name] for name, R in ROWS4.items()})
        # the landscape inference's clone-4141 draws made again by update_terms_cpu_draws, labelled, against its labels
        cpu4141 = OUT / 'A_clone4141_cpu.npz'
        if cpu4141.exists():
            with np.load(cpu4141) as z, np.load(P3 / 'out' / 'A_clone4141.npz') as p3:
                mine = clf.labels(z['samples'])
                chk4141 = {
                    'fine_labels_equal': int((mine == p3['labels']).sum()), 'draws': int(len(mine)),
                    'classes_cpu': dict(zip(CLASSES, np.bincount(FINE_TO_COARSE[mine.astype(np.int64)],
                                                                 minlength=len(CLASSES)).tolist())),
                    'classes_pass3': dict(zip(CLASSES, np.bincount(p3['coarse'].astype(np.int64),
                                                                   minlength=len(CLASSES)).tolist()))}
            write_json(TAB / 'A_clone4141_cpu_labels.json', chk4141)
            log(f'clone 4141 CPU vs pass 3 labels: {chk4141}')
    if (TAB / 'A_clone4141_cpu_labels.json').exists():
        out['clone4141_cpu_vs_pass3_labels'] = read_json(TAB / 'A_clone4141_cpu_labels.json')

    # ------------------------------------------------------------------ projections and AUROCs
    rows_tab, prog_tab, proj_store = [], [], {}
    for name, R in ROWS4.items():
        with np.load(OUT / f'A_draws_{R["tag"]}.npz') as z:
            if not np.array_equal(z['positions'], scored):
                raise SystemExit('draw positions differ')
            a = float(z['alpha'])
            draws_device = str(z['device'])
            zsrc = Z[z['rows']].astype(np.float64)
            proj = {'gradient': a * (z['neg_grad_u'].astype(np.float64) @ u),
                    'rotation': a * (z['curl'].astype(np.float64) @ u),
                    'noise': a * (z['noise'].astype(np.float64) @ u),
                    'displacement': (z['samples'].astype(np.float64) - zsrc[:, None, :]) @ u}
            norms = {'gradient': a * np.linalg.norm(z['neg_grad_u'], axis=2),
                     'rotation': a * np.linalg.norm(z['curl'], axis=2),
                     'noise': a * np.linalg.norm(z['noise'], axis=2),
                     'displacement': np.linalg.norm(z['samples'].astype(np.float64) - zsrc[:, None, :], axis=2)}
        coarse = FINE_TO_COARSE[labels[name].astype(np.int64)]
        resid = np.abs(proj['gradient'] + proj['rotation'] + proj['noise'] - proj['displacement'])
        k_max = np.unravel_index(int(np.argmax(resid)), resid.shape)
        rec = {'alpha_4': a, 'draws_device': draws_device, 'projection_sum_check_max_abs': float(resid.max()),
               'projection_sum_check_at_max': {'progenitor_index': int(k_max[0]), 'draw': int(k_max[1]),
                                               **{f'norm_{t}': float(norms[t][k_max]) for t in TERMS}},
               'norm_quantiles_all_draws': {t: {q: float(np.quantile(norms[t], v)) for q, v in
                                                (('median', 0.5), ('q99', 0.99), ('q999', 0.999), ('max', 1.0))}
                                            for t in TERMS}}
        proj_store[name] = (proj, coarse)
        for sname, idx in sets.items():
            c = coarse[idx]
            comp = np.stack([(c == k).sum(1) for k in range(len(CLASSES))], 1)
            n_neu, n_mo = comp[:, NEU], comp[:, MO]
            elig = np.where((n_neu >= MIN_EACH) & (n_mo >= MIN_EACH))[0]
            srec = {'composition_share': dict(zip(CLASSES, (comp.sum(0) / comp.sum()).tolist())),
                    'n_neu_samples': int(n_neu.sum()), 'n_mo_samples': int(n_mo.sum()),
                    'progenitors_with_any_neu_and_mo': int(((n_neu >= 1) & (n_mo >= 1)).sum()),
                    'progenitors_eligible': int(len(elig)),
                    'clones_eligible': int(len(np.unique(src['clone'].to_numpy()[scored][idx][elig]))),
                    'median_norm': {t: float(np.median(norms[t][idx])) for t in TERMS}}
            rng = np.random.default_rng(SEED_A)
            boot_p = rng.integers(0, len(idx), size=(N_BOOT_A, len(idx)))
            mult = np.zeros((N_BOOT_A, len(idx)))
            np.add.at(mult, (np.repeat(np.arange(N_BOOT_A), len(idx)), boot_p.ravel()), 1.0)
            rng_e = np.random.default_rng(SEED_A)
            boot_e = rng_e.integers(0, max(len(elig), 1), size=(N_BOOT_A, len(elig))) if len(elig) else None
            nm = np.isin(c, (NEU, MO))
            prog_of = np.repeat(np.arange(len(idx)), N_EPS).reshape(len(idx), N_EPS)[nm]
            y = (c[nm] == NEU)
            per_prog_auc = {}
            per_prog_diff = {}
            for t in TERMS:
                sc_ = proj[t][idx][nm]
                prep = auc_prep(sc_, y)
                pooled = auc_w(prep, np.ones(len(sc_)))
                if len(np.unique(y)) == 2:
                    chk = abs(pooled - roc_auc_score(y, sc_))
                    if chk > 1e-9:
                        raise SystemExit(f'weighted AUROC differs from sklearn by {chk}')
                pooled_boot = [auc_w(prep, mult[b][prog_of]) for b in range(N_BOOT_A)]
                pa, pdiff = [], []
                for i in elig:
                    m_ = np.isin(c[i], (NEU, MO))
                    yi = c[i][m_] == NEU
                    si = proj[t][idx[i]][m_]
                    pa.append(float(roc_auc_score(yi, si)))
                    pdiff.append(float(si[yi].mean() - si[~yi].mean()))
                pa, pdiff = np.array(pa), np.array(pdiff)
                per_prog_auc[t], per_prog_diff[t] = pa, pdiff
                med_boot = [float(np.median(pa[b])) for b in boot_e] if len(elig) else []
                mean_diff_boot = [float(pdiff[b].mean()) for b in boot_e] if len(elig) else []
                srec[t] = {'pooled_auroc': pooled, 'pooled_ci95': ci(pooled_boot),
                           'median_auroc': float(np.median(pa)) if len(pa) else np.nan,
                           'median_ci95': ci(med_boot),
                           'share_progenitors_auroc_above_0.5': float((pa > 0.5).mean()) if len(pa) else np.nan,
                           'mean_neu_minus_mo_projection': float(pdiff.mean()) if len(pdiff) else np.nan,
                           'mean_neu_minus_mo_ci95': ci(mean_diff_boot)}
                rows_tab.append({'row': name, 'set': sname, 'term': TERM_LABEL[t], 'n_progenitors': len(idx),
                                 'n_neu_samples': srec['n_neu_samples'], 'n_mo_samples': srec['n_mo_samples'],
                                 'pooled_auroc': pooled, 'pooled_lo': srec[t]['pooled_ci95'][0],
                                 'pooled_hi': srec[t]['pooled_ci95'][1], 'n_eligible': len(elig),
                                 'median_auroc': srec[t]['median_auroc'], 'median_lo': srec[t]['median_ci95'][0],
                                 'median_hi': srec[t]['median_ci95'][1],
                                 'mean_neu_minus_mo': srec[t]['mean_neu_minus_mo_projection'],
                                 'mean_neu_minus_mo_lo': srec[t]['mean_neu_minus_mo_ci95'][0],
                                 'mean_neu_minus_mo_hi': srec[t]['mean_neu_minus_mo_ci95'][1]})
            if sname == 'all 250 scored':
                for j, i in enumerate(idx):
                    e = j in set(elig.tolist())
                    k_ = int(np.where(elig == j)[0][0]) if e else None
                    prog_tab.append({'row': name, 'source_pos': int(scored[i]), 'clone': int(src['clone'].iloc[scored[i]]),
                                     'both_neu_mo_relatives': bool(both[i]),
                                     **{f'n_{cl}': int(comp[j, kk]) for kk, cl in enumerate(CLASSES)},
                                     'eligible': e,
                                     **{f'auroc_{t}': (per_prog_auc[t][k_] if e else np.nan) for t in TERMS},
                                     **{f'neu_minus_mo_{t}': (per_prog_diff[t][k_] if e else np.nan) for t in TERMS}})
            rec[sname] = srec
            log(f'{name} / {sname}: eligible {len(elig)}; ' + ', '.join(
                f'{t} pooled {srec[t]["pooled_auroc"]:.3f} median {srec[t]["median_auroc"]:.3f}' for t in TERMS))
        out[name] = rec
        write_json(TAB / 'A_auroc_summary.json', out)
    pd.DataFrame(rows_tab).to_csv(TAB / 'A_auroc.csv', index=False, float_format='%.4f')
    pd.DataFrame(prog_tab).to_csv(TAB / 'A_per_progenitor.csv', index=False, float_format='%.4f')
    out['seconds'] = round(time.time() - t0, 1)
    write_json(TAB / 'A_auroc_summary.json', out)

    # ------------------------------------------------------------------ plot 1: AUROC by term, row and set
    pp = pd.DataFrame(prog_tab)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8.2), sharey=True)
    for ax, (sname, idx) in zip(axes, sets.items()):
        srcset = set(scored[idx].tolist())
        for r_i, name in enumerate(ROWS4):
            for t_i, t in enumerate(TERMS):
                x = r_i * 5 + t_i
                sub = pp[(pp['row'] == name) & pp['eligible'] & pp['source_pos'].isin(srcset)]
                vals = sub[f'auroc_{t}'].to_numpy()
                jit = np.random.default_rng(x).uniform(-0.28, 0.28, len(vals))
                ax.scatter(np.full(len(vals), x) + jit, vals, s=6, c=TERM_COLOR[t], alpha=0.35, linewidths=0)
                s_ = out[name][sname][t]
                if np.isfinite(s_['median_auroc']):
                    ax.errorbar([x], [s_['median_auroc']], yerr=[[s_['median_auroc'] - s_['median_ci95'][0]],
                                                                 [s_['median_ci95'][1] - s_['median_auroc']]],
                                fmt='s', c=TERM_COLOR[t], mec='k', ms=6, capsize=3, lw=1.2)
                ax.errorbar([x + 0.38], [s_['pooled_auroc']], yerr=[[s_['pooled_auroc'] - s_['pooled_ci95'][0]],
                                                                    [s_['pooled_ci95'][1] - s_['pooled_auroc']]],
                            fmt='D', c='white', mec=TERM_COLOR[t], ms=5, capsize=2, lw=1, ecolor=TERM_COLOR[t])
            ne = out[name][sname]['progenitors_eligible']
            ax.text(r_i * 5 + 1.5, 1.035, f'{name}\n{ne} progenitors with >= {MIN_EACH} Neu and >= {MIN_EACH} Mo',
                    ha='center', va='bottom', fontsize=8)
        ax.axhline(0.5, c='#999999', lw=0.7)
        ax.set_xticks([r_i * 5 + t_i for r_i in range(len(ROWS4)) for t_i in range(len(TERMS))])
        ax.set_xticklabels([TERM_LABEL[t] for _ in ROWS4 for t in TERMS], fontsize=6.5, rotation=30, ha='right')
        ax.set_ylim(-0.02, 1.16)
        ax.set_ylabel('AUROC, Neu- vs Mo-labelled draws', fontsize=8)
        n_p, n_c = out['sets'][sname]['n_progenitors'], out['sets'][sname]['n_clones']
        ax.set_title(f'{sname} ({n_p} progenitors, {n_c} clones): dots = per-progenitor AUROC; square = median '
                     f'[95% bootstrap over progenitors]; open diamond = pooled AUROC [95%]', fontsize=8.5, loc='left')
        ax.tick_params(labelsize=7)
    fig.suptitle('A. Projection of each drift term on the monocyte -> neutrophil centroid axis: does it predict the '
                 'fate label of the draw? (256 draws per progenitor, day 2 -> day 6)', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(P4 / 'A_auroc_by_term.png', dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ plot 2: pooled projections, all 250
    fig, axes = plt.subplots(len(ROWS4), len(TERMS), figsize=(13, 10))
    for r_i, name in enumerate(ROWS4):
        proj, coarse = proj_store[name]
        for t_i, t in enumerate(TERMS):
            ax = axes[r_i, t_i]
            v_neu = proj[t][coarse == NEU]
            v_mo = proj[t][coarse == MO]
            lo, hi = np.quantile(np.concatenate([v_neu, v_mo]), [0.005, 0.995])
            if hi <= lo:
                lo, hi = lo - 1, hi + 1
            bins = np.linspace(lo, hi, 60)
            ax.hist(v_mo, bins=bins, color='#d62728', alpha=0.5, density=True, label=f'Mo-labelled ({len(v_mo)})')
            ax.hist(v_neu, bins=bins, color='#1f77b4', alpha=0.5, density=True, label=f'Neu-labelled ({len(v_neu)})')
            s_ = out[name]['all 250 scored'][t]
            ax.set_title(f'{name}: {TERM_LABEL[t]}\npooled AUROC {s_["pooled_auroc"]:.3f}, median per progenitor '
                         f'{s_["median_auroc"]:.3f}', fontsize=7.5)
            ax.tick_params(labelsize=6.5)
            if t_i == 0:
                ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle('A. Per-draw projection on the monocyte -> neutrophil axis (displacement units), all 250 scored '
                 'progenitors pooled, by the draw\'s fate label', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(P4 / 'A_projection_hist.png', dpi=150)
    plt.close(fig)
    log('done')


if __name__ == '__main__':
    main()
