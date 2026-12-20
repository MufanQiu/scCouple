"""Map analysis D: toy double well (U = (x^2 - 1)^2 - 0.15 x + 2 y^2, sigma 0.6; fate X = x < 0 at t = 4).

Maps: the 1,000 test start cells (inputs.npz test_starts) coloured by predicted P(fate X) (per_start.npz p_hat; mean of
seeds for trained rows) for the exact process, the exact process with start cells shuffled (perm:exact), the six
published models and WOT; panel titles carry the population energy distance of the registered figure values
(values_subset.json toy_rows.<row>.population; mean over t = 1, 2, 4; mean +/- s.d. over seeds). Clouds: the 256
endpoints at t = 4 (samples.npz test_T, start-major; exact.npz ends_test) of seed 0 for three start cells chosen by rule
(exact P(fate X) closest to 0.5, 0.25, 0.75; ties by lowest index). The model's own toy rows (rounds 0, 1, 2) go on
separate sheets marked as not used in the paper. Inputs: the toy double-well workspace
(paths.work('toy_double_well'): data/, runs/, out/).
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.analyses.explore.spring_inputs import P1, TAB, INP, read_json, write_json
from experiments.common import paths

TOY = paths.work('toy_double_well')
PUBLISHED = ('otcfm', 'prescient', 'pisde', 'tigon', 'mioflow', 'scdiffeq')
CHREODE = ('chreode-r0', 'chreode-r1', 'chreode-r2')
LABEL = {'exact': 'Exact process', 'perm:exact': 'Exact, start cells shuffled', 'otcfm': 'OT-CFM', 'prescient': 'PRESCIENT',
         'pisde': 'PI-SDE', 'tigon': 'TIGON', 'mioflow': 'MIOFlow', 'scdiffeq': 'scDiffEq', 'wot': 'WOT',
         'chreode-r0': 'Chreode round 0', 'chreode-r1': 'Chreode round 1', 'chreode-r2': 'Chreode round 2'}
NOT_FOR_PAPER = 'NOT FOR THE PAPER: toy rows of the model, shown for information only'
X_COLOR, Y_COLOR = '#c0392b', '#2471a3'


def potential(x, y):
    return (x ** 2 - 1) ** 2 - 0.15 * x + 2 * y ** 2


def main():
    ps = np.load(TOY / 'out' / 'per_start.npz')
    starts = np.load(TOY / 'data' / 'inputs.npz')['test_starts']
    inputs = np.load(TOY / 'data' / 'inputs.npz')
    ex = np.load(TOY / 'data' / 'exact.npz')
    p_exact = ex['p_test']
    vals = read_json(INP / 'values_subset.json')['toy_rows']
    checks = {'p_test_equal': bool(np.array_equal(ps['p_test'], p_exact)),
              'exact_p_hat_equals_ends_share': float(np.abs(ps['exact__s0__p_hat'] - (ex['ends_test'][..., 0] < 0).mean(1)).max())}

    def seeds_of(r):
        return sorted({int(k.split('__')[1][1:]) for k in ps.files if k.startswith(f'{r}__s')})

    def p_mean(r):
        return np.mean([ps[f'{r}__s{s}__p_hat'] for s in seeds_of(r)], axis=0)

    samples = {}
    for r in PUBLISHED + CHREODE:
        z = np.load(TOY / 'runs' / r / 'seed0' / 'samples.npz')
        tT = z['test_T'].reshape(len(p_exact), -1, 2)
        samples[r] = tT
        checks[f'{r}_seed0_samples_reproduce_p_hat_max_abs'] = float(np.abs((tT[..., 0] < 0).mean(1) - ps[f'{r}__s0__p_hat']).max())
    samples['exact'] = ex['ends_test']

    rows = []
    for r in ('exact', 'perm:exact') + PUBLISHED + ('wot',) + CHREODE:
        pm = p_mean(r)
        pop = (vals.get(r) or {}).get('population')
        e = pop['value']['mean_over_t'] if pop else None
        per_seed_mae = [float(np.abs(ps[f'{r}__s{s}__p_hat'] - p_exact).mean()) for s in seeds_of(r)]
        rows.append({'row': r, 'label': LABEL[r], 'seeds': len(seeds_of(r)),
                     'energy_mean_over_t': e['mean'] if e else np.nan, 'energy_sd': (e.get('sd') if e else np.nan),
                     'mae_seed_mean_map': float(np.abs(pm - p_exact).mean()),
                     'mae_mean_of_seeds': float(np.mean(per_seed_mae)),
                     'pearson_r_seed_mean_map': float(np.corrcoef(pm, p_exact)[0, 1]) if np.ptp(pm) > 0 else np.nan,
                     'share_starts_p_hat_0_or_1_seed0': float(np.isin(ps[f'{r}__s0__p_hat'], (0.0, 1.0)).mean()),
                     'mean_p_hat': float(pm.mean()),
                     'values_json_mae': json_short((vals.get(r) or {}).get('mae'))})
    tab = pd.DataFrame(rows)
    tab.to_csv(TAB / 'D_maps_summary.csv', index=False, float_format='%.4f')

    # start-cell rule
    chosen = {}
    for target in (0.5, 0.25, 0.75):
        i = int(np.argmin(np.abs(p_exact - target)))
        chosen[target] = i
    cl_rows = []
    for target, i in chosen.items():
        for r in ('exact',) + PUBLISHED + CHREODE:
            e = samples[r][i]
            cl_rows.append({'target_p': target, 'start': i, 'start_x': float(starts[i, 0]), 'start_y': float(starts[i, 1]),
                            'p_exact': float(p_exact[i]), 'row': r, 'share_x_seed0': float((e[:, 0] < 0).mean()),
                            'distinct_endpoints': int(len(np.unique(e, axis=0))), 'sd_x': float(e[:, 0].std()),
                            'sd_y': float(e[:, 1].std())})
    pd.DataFrame(cl_rows).to_csv(TAB / 'D_clouds_starts.csv', index=False, float_format='%.4f')
    write_json(TAB / 'D_checks.json', {**checks, 'chosen_starts': {str(k): v for k, v in chosen.items()}})
    print(checks, flush=True)
    print(tab.round(4).to_string(), flush=True)

    xs = np.linspace(-2.2, 2.2, 200)
    ys = np.linspace(-1.6, 1.6, 160)
    XX, YY = np.meshgrid(xs, ys)
    UU = potential(XX, YY)
    lims = (float(starts[:, 0].min()) - 0.12, float(starts[:, 0].max()) + 0.12,
            float(starts[:, 1].min()) - 0.12, float(starts[:, 1].max()) + 0.12)   # zoom to the start cells

    def map_panel(a, r):
        a.contour(XX, YY, UU, levels=np.linspace(-0.2, 4, 12), colors='#bbbbbb', linewidths=0.4)
        a.axvline(0, c='#888888', lw=0.6, ls='--')
        sca = a.scatter(starts[:, 0], starts[:, 1], c=p_mean(r), cmap='coolwarm', vmin=0, vmax=1, s=6, linewidths=0)
        row = tab.set_index('row').loc[r]
        e = row['energy_mean_over_t']
        etxt = 'energy n/a' if np.isnan(e) else (f'energy {e:.4f}' + ('' if row['energy_sd'] is None or np.isnan(row['energy_sd'])
                                                                     else f' ± {row["energy_sd"]:.4f}'))
        a.set_title(f'{LABEL[r]} ({int(row["seeds"])} seed{"s" if row["seeds"] > 1 else ""})\n{etxt} | MAE {row["mae_seed_mean_map"]:.3f}',
                    fontsize=7.5)
        a.set_xlim(lims[0], lims[1])
        a.set_ylim(lims[2], lims[3])
        a.set_xticks([])
        a.set_yticks([])
        return sca

    def maps(rows_, path, title, extra=None):
        n = len(rows_)
        nc = 4 if n > 4 else n
        nr = int(np.ceil(n / nc))
        hgt = 2.75 * nr + 1.0
        fig, axes = plt.subplots(nr, nc, figsize=(3.2 * nc + 0.6, hgt), squeeze=False)
        fig.subplots_adjust(top=1 - 1.0 / hgt, hspace=0.45)
        for k, r in enumerate(rows_):
            sca = map_panel(axes.flat[k], r)
        for k in range(n, nr * nc):
            axes.flat[k].axis('off')
        cb = fig.colorbar(sca, ax=axes.ravel().tolist(), shrink=0.6, pad=0.02)
        cb.set_label('predicted P(fate X: x < 0 at t = 4)', fontsize=7.5)
        fig.suptitle(title, fontsize=9, y=1 - 0.12 / hgt, va='top', color='k' if extra is None else '#b00000',
                     fontweight='normal' if extra is None else 'bold')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    maps(('exact', 'perm:exact') + PUBLISHED + ('wot',), P1 / 'D_toy_maps.png',
         'D. Toy double well: 1,000 test start cells coloured by predicted P(fate X); energy = population energy distance '
         '(values.json toy, mean over t = 1, 2, 4); MAE = mean |P - exact P|')
    maps(('exact',) + CHREODE, P1 / 'D_chreode_maps_NOT_FOR_PAPER.png', NOT_FOR_PAPER + '\nmaps as D_toy_maps', extra=True)

    t4 = inputs['train_t4']
    allend = np.concatenate([t4] + [samples[r][i] for r in samples for i in chosen.values()])
    cl_lims = (float(allend[:, 0].min()) - 0.15, float(allend[:, 0].max()) + 0.15,
               float(allend[:, 1].min()) - 0.15, float(allend[:, 1].max()) + 0.15)

    def clouds(rows_, path, title, extra=None):
        fig, axes = plt.subplots(3, len(rows_), figsize=(2.3 * len(rows_) + 0.4, 2.2 * 3 + 0.8), squeeze=False)
        for rr, (target, i) in enumerate(chosen.items()):
            for c, r in enumerate(rows_):
                a = axes[rr, c]
                a.scatter(t4[:, 0], t4[:, 1], s=0.5, c='#e3e3e3', linewidths=0, rasterized=True)
                a.axvline(0, c='#888888', lw=0.6, ls='--')
                e = samples[r][i]
                col = np.where(e[:, 0] < 0, X_COLOR, Y_COLOR)
                a.scatter(e[:, 0], e[:, 1], s=4, c=col, alpha=0.6, linewidths=0)
                a.scatter([starts[i, 0]], [starts[i, 1]], marker='*', s=60, c='k', linewidths=0)
                share = (e[:, 0] < 0).mean()
                a.text(0.03, 0.97, f'P(X) {share:.2f}\n{len(np.unique(e, axis=0))} distinct', transform=a.transAxes,
                       fontsize=6.5, va='top')
                a.set_xlim(cl_lims[0], cl_lims[1])
                a.set_ylim(cl_lims[2], cl_lims[3])
                a.set_xticks([])
                a.set_yticks([])
                if rr == 0:
                    a.set_title(LABEL[r] + (' (seed 0)' if r != 'exact' else ''), fontsize=8)
                if c == 0:
                    a.set_ylabel(f'start {i}\nexact P(X) = {p_exact[i]:.3f}\n(rule: closest to {target})', fontsize=7)
        fig.suptitle(title, fontsize=9, color='k' if extra is None else '#b00000', fontweight='normal' if extra is None else 'bold')
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(path, dpi=150)
        plt.close(fig)

    clouds(('exact',) + PUBLISHED, P1 / 'D_toy_clouds.png',
           'D. Toy: 256 endpoints at t = 4 for three start cells (black star); red = fate X (x < 0), blue = Y; grey = training '
           'cells at t = 4')
    clouds(('exact',) + CHREODE, P1 / 'D_chreode_clouds_NOT_FOR_PAPER.png', NOT_FOR_PAPER + '\nclouds as D_toy_clouds',
           extra=True)


def json_short(v):
    import json
    return json.dumps(v)[:200] if v is not None else ''


if __name__ == '__main__':
    main()
