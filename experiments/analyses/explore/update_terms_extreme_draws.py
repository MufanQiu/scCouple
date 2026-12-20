"""One-step update decomposition, question A: extreme draws and per-progenitor spread (CPU; reads the draws and the
cached labels).

The potential-only model has rare draws with very long steps (largest |z' - z| about 56,000 against at most 23.9 in
round 2). Rule fixed before computing: a draw is extreme when |z' - z| exceeds 23.87, the largest step among round 2's
64,000 draws. Per row: the number of extreme draws and their labels; the AUROCs of question A (pooled; median over
progenitors with >= 5 Neu and >= 5 Mo draws) recomputed without the extreme draws (point estimates); and the spread of
the per-progenitor AUROCs (all 250 scored progenitors, with extreme draws kept as in A_auroc_summary.json).
"""
import numpy as np
import pandas as pd

from experiments.analyses.explore.landscape_inputs import CLASSES, FINE_TO_COARSE, full_rep, log, write_json
from experiments.analyses.explore.update_terms_inputs import MO, NEU, OUT, P1_INP, ROWS4, TAB

TERMS = ('gradient', 'rotation', 'noise', 'displacement')
MIN_EACH = 5


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def main():
    Z = full_rep()
    src = pd.read_csv(P1_INP / 'weinreb-sources.csv')
    scored = np.where(src['scored_day6'].to_numpy().astype(bool))[0]
    from common3 import metadata, reference_rows
    meta = metadata()
    ref = reference_rows(meta)
    tday = meta['time'].astype(float).to_numpy()
    names = meta['cell_type'].astype(str).to_numpy()
    d6 = ref[np.isclose(tday[ref], 6.0)]
    c_neu = Z[d6[names[d6] == 'Neutrophil']].astype(np.float64).mean(0)
    c_mo = Z[d6[names[d6] == 'Monocyte']].astype(np.float64).mean(0)
    u = (c_neu - c_mo) / np.linalg.norm(c_neu - c_mo)
    labels = np.load(OUT / 'A_labels.npz')
    data = {}
    for name, R in ROWS4.items():
        with np.load(OUT / f'A_draws_{R["tag"]}.npz') as z:
            a = float(z['alpha'])
            zsrc = Z[z['rows']].astype(np.float64)
            disp = z['samples'].astype(np.float64) - zsrc[:, None, :]
            proj = {'gradient': a * (z['neg_grad_u'].astype(np.float64) @ u),
                    'rotation': a * (z['curl'].astype(np.float64) @ u),
                    'noise': a * (z['noise'].astype(np.float64) @ u), 'displacement': disp @ u}
        data[name] = (proj, np.linalg.norm(disp, axis=2), FINE_TO_COARSE[labels[R['tag']].astype(np.int64)])
    thr = float(data['round 2'][1].max())
    out = {'threshold_step_norm': thr, 'rule': 'extreme = |z\' - z| above the largest step of round 2\'s 64,000 draws'}
    for name, (proj, norm, coarse) in data.items():
        ext = norm > thr
        rec = {'extreme_draws': int(ext.sum()), 'draws': int(ext.size),
               'progenitors_with_extreme_draws': int(ext.any(1).sum()),
               'extreme_draw_classes': dict(zip(CLASSES, np.bincount(coarse[ext], minlength=len(CLASSES)).tolist())),
               'step_norm_quantiles': {q: float(np.quantile(norm, v)) for q, v in
                                       (('median', 0.5), ('q99', 0.99), ('q999', 0.999), ('max', 1.0))},
               'steps_above_100': int((norm > 100).sum()), 'steps_above_1000': int((norm > 1000).sum())}
        keep = ~ext
        nm = np.isin(coarse, (NEU, MO)) & keep
        y = coarse[nm] == NEU
        rec['without_extreme'] = {'n_neu': int(y.sum()), 'n_mo': int((~y).sum())}
        n_neu = ((coarse == NEU) & keep).sum(1)
        n_mo = ((coarse == MO) & keep).sum(1)
        elig = np.where((n_neu >= MIN_EACH) & (n_mo >= MIN_EACH))[0]
        rec['without_extreme']['progenitors_eligible'] = int(len(elig))
        for t in TERMS:
            pa = []
            for i in elig:
                m_ = np.isin(coarse[i], (NEU, MO)) & keep[i]
                pa.append(auroc(coarse[i][m_] == NEU, proj[t][i][m_]))
            rec['without_extreme'][t] = {'pooled_auroc': auroc(y, proj[t][nm]), 'median_auroc': float(np.median(pa))}
        # spread of the per-progenitor AUROCs with all draws (as A_auroc_summary.json)
        n_neu_a = (coarse == NEU).sum(1)
        n_mo_a = (coarse == MO).sum(1)
        elig_a = np.where((n_neu_a >= MIN_EACH) & (n_mo_a >= MIN_EACH))[0]
        spread = {}
        for t in TERMS:
            pa = np.array([auroc(coarse[i][np.isin(coarse[i], (NEU, MO))] == NEU,
                                 proj[t][i][np.isin(coarse[i], (NEU, MO))]) for i in elig_a])
            spread[t] = {'q10': float(np.quantile(pa, 0.1)), 'q25': float(np.quantile(pa, 0.25)),
                         'median': float(np.median(pa)), 'q75': float(np.quantile(pa, 0.75)),
                         'min': float(pa.min()), 'share_at_least_0.9': float((pa >= 0.9).mean()),
                         'share_equal_1': float((pa == 1.0).mean())}
        rec['per_progenitor_auroc_spread_all_250'] = {'progenitors_eligible': int(len(elig_a)), **spread}
        out[name] = rec
        log(f'{name}: extreme {rec["extreme_draws"]}; without: ' + ', '.join(
            f'{t} {rec["without_extreme"][t]["pooled_auroc"]:.3f}/{rec["without_extreme"][t]["median_auroc"]:.3f}'
            for t in TERMS))
    write_json(TAB / 'A_extreme_draws.json', out)
    log('done')


if __name__ == '__main__':
    main()
