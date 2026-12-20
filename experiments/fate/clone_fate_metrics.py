"""Clone-level scoring of per-cell fate predictions on LARRY (Weinreb et al. 2020, in vitro lineage tracing).

Each barcoded test-split day-2 cell (a source) has K predicted samples at day 4 and day 6, from a generator or a
baseline.  A k-nearest-neighbour classifier on the benchmark representation gives every sample a cell type; the types
are collapsed to six fate classes, and the source's predicted class distribution is scored against the observed class
composition of its clone's descendants: the smoothed log score ((n + 0.5) / (K + 3)), the information gain (IG) over a
global prior in nats, the Brier score, per-class correlations, the neutrophil / monocyte bias of PRESCIENT (Pearson r
and AUROC against the clone's neutrophil fraction) and reliability tables.  Intervals come from a clone bootstrap whose
resamples are shared by every row, so contrasts between rows are paired; the family of tests of the main analysis is
Holm-adjusted.  The main analysis (day 6, clones with >= 2 annotated descendants, K = 64) was fixed before scoring;
the other entries of ``VARIANTS`` are sensitivity analyses.

The module is a library.  Other fate modules use its constants (cell types, classes, K, pseudocount, bootstrap size and
seed), its loaders (benchmark metadata and representation, the GEO clone matrix, the evaluation set and the sample
labels under ``OUT``), the scorer ``score_variant`` with its helpers, and the statistics ``bootstrap_weights``,
``paired_clone_test``, ``holm``, ``weighted_pearson`` and ``auroc``.  ``predict_entry`` draws K samples per source from
a generator checkpoint or a baseline SDE.  The stages that built the evaluation set, exported and classified the samples
and wrote the result tables are not part of this repository; ``OUT`` holds their outputs.

Inputs (read only): ``REP`` (metadata.tsv, representations.npz with the scVI-128 coordinates,
metric_standardization.npz), the clone matrix ``MTX`` and, under ``OUT`` (environment variable CWM_CLONE_FATE_OUT),
evalset.npz, the scoring plan of a row set (plans/<tag>/), the sample labels (labels/<tag>/) and the floor labels
(labels/floor.npz).
"""
from __future__ import annotations

from datetime import datetime, timezone
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np

from experiments.common import paths
from experiments.common.io import read_json

BASE = paths.work('earlier_runs')      # outputs of earlier runs (other modules build paths from it)
# Another analysis can score its own rows with this module by pointing CWM_CLONE_FATE_OUT at its own output directory.
OUT = Path(os.environ.get('CWM_CLONE_FATE_OUT', paths.work('fate', 'clone_fate_metrics')))
WORK = Path(__file__).resolve().parents[2]
MAIN = paths.repo()
PY = Path(sys.executable)
REP = paths.work('earlier_runs', 'matched_preprocessing_v1') / 'representations/weinreb'
GEO = paths.data('external', 'larry_geo')
MTX = GEO / 'GSM4185642_stateFate_inVitro_clone_matrix.mtx.gz'
CLONAL = paths.work('downloads', 'clonal_fate_arrays', 'weinreb_clonal.npz')
EXPECTED_INPUTS = {
    'metadata': (REP / 'metadata.tsv', 'f1346bd1e4c5dd33acdb0bc68c8e5f3bbbc1eff9c731f89390e12c8b16b682d4'),
    'representations': (REP / 'representations.npz', '150c52146ed987ac7bf83ff849e2126c763df2d90e42b5c2a5be7f7ebc4d618c'),
    'clonal_npz': (CLONAL, 'f54b22bb9e431468d18d5ebb85b3b1c7320a039f0f64b611dd28fbdf29ff4fec'),
    'standardization': (REP / 'metric_standardization.npz', None),
}
SOURCE_TIME, ENDPOINTS = 2.0, (4.0, 6.0)
K, K_SECONDARY, PSEUDO = 64, 8, 0.5
N_CLASSIFIER, N_PRIOR = 20, 50
N_BOOT, BOOT_SEED, ALPHA = 2000, 20260924, 0.05
M_MAIN = 2
# Fine labels in the order of experiments.baselines.prescient_clonal_fate_inputs (Monocyte 5, Neutrophil 6).
CELLTYPES = ('Undifferentiated', 'Baso', 'Ccr7_DC', 'Eos', 'Erythroid', 'Monocyte', 'Neutrophil', 'Mast', 'Meg',
             'Lymphoid', 'pDC')
MONOCYTE, NEUTROPHIL = 5, 6
CLASSES = ('Undifferentiated', 'Neutrophil', 'Monocyte', 'Baso/Mast/Eos', 'Meg/Erythroid', 'Lymphoid/DC')
COLLAPSE = {'Undifferentiated': 0, 'Neutrophil': 1, 'Monocyte': 2, 'Baso': 3, 'Mast': 3, 'Eos': 3, 'Meg': 4,
            'Erythroid': 4, 'Lymphoid': 5, 'Ccr7_DC': 5, 'pDC': 5}
FINE_TO_COARSE = np.array([COLLAPSE[name] for name in CELLTYPES], dtype=np.int64)
NEU_CLASS = CLASSES.index('Neutrophil')
VARIANTS = (  # the first is the pre-declared main analysis; the rest are sensitivity analyses
    {'id': 'main', 'endpoint': 6.0, 'm': 2, 'atlas': 'main', 'k': K},
    {'id': 'd6-m5', 'endpoint': 6.0, 'm': 5, 'atlas': 'main', 'k': K},
    {'id': 'd6-m10', 'endpoint': 6.0, 'm': 10, 'atlas': 'main', 'k': K},
    {'id': 'd6-m2-atlas-d6', 'endpoint': 6.0, 'm': 2, 'atlas': 'd6', 'k': K},
    {'id': 'd6-m2-K8', 'endpoint': 6.0, 'm': 2, 'atlas': 'main', 'k': K_SECONDARY},
    {'id': 'd4-m2', 'endpoint': 4.0, 'm': 2, 'atlas': 'main', 'k': K},
    {'id': 'd4-m5', 'endpoint': 4.0, 'm': 5, 'atlas': 'main', 'k': K},
    {'id': 'd4-m10', 'endpoint': 4.0, 'm': 10, 'atlas': 'main', 'k': K},
)
PRIOR_ROWS = ('global-prior', 'kNN-prior', 'kNN-prior-raw', 'global-prior-pooled')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(path):
    path = Path(path)
    return {'path': str(path), 'sha256': sha(path), 'size_bytes': path.stat().st_size}


def write_json(path, value, replace=False):
    """Write a new JSON file; with replace=True an existing file is kept as <stem>-<epoch>.json.

    Non-finite floats (for example a Pearson r of a constant prior) are written as null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if replace and path.exists():
        path.rename(path.with_name(f'{path.stem}-{int(time.time())}{path.suffix}'))
    with path.open('x') as stream:
        json.dump(clean(value), stream, indent=2, allow_nan=False)
        stream.write('\n')


def clean(value):
    """JSON-safe copy: numpy scalars and arrays to Python, NaN and infinities to None."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def head(path):
    try:
        return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@functools.lru_cache(maxsize=None)
def evaluator():
    """The generator evaluator (load_our_model, predict) of the forecasting experiments."""
    return importlib.import_module('experiments.forecasting.unified_evaluator')


@functools.lru_cache(maxsize=None)
def sde_tools():
    """The baseline SDE sampling helpers: SDEGenerator, baseline_module, load and test_export."""
    return importlib.import_module('experiments.baselines.sde_diffusion_calibration')


def environment_record():
    import numpy
    record = {'host': socket.gethostname(), 'python': sys.version.split()[0], 'numpy': numpy.__version__,
              'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'runtime_head': head(WORK), 'script_sha256': sha(Path(__file__).resolve())}
    try:
        import torch
        record['torch'] = torch.__version__
        if torch.cuda.is_available():
            record['gpu'] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return record


def representations():
    with np.load(REP / 'representations.npz') as archive:
        return archive['scvi128'].astype(np.float32)


def metadata():
    import pandas as pd
    return pd.read_csv(REP / 'metadata.tsv', sep='\t')


def standardization(z, split):
    """Train-split mean and standard deviation (floored at 1e-6) of the coordinates, as the forecasting scorer computes
    them, checked against the stored metric_standardization.npz of the representation, which the classifier read-outs
    use."""
    train = np.where(split == 'train')[0]
    mu = z[train].mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(z[train].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    with np.load(REP / 'metric_standardization.npz') as archive:
        if not (np.array_equal(archive['mean'].astype(np.float32), mu[0])
                and np.array_equal(archive['std'].astype(np.float32), sd[0])):
            raise ValueError('metric_standardization.npz differs from the scorer statistics')
    return mu, sd


def load_clone_matrix():
    from scipy.io import mmread
    return mmread(str(MTX)).tocsr()


def clone_of_rows(clone_mat):
    """Clone index per cell (-1 if none); the matrix has at most one clone per cell."""
    per_row = np.diff(clone_mat.indptr)
    if per_row.max() > 1:
        raise ValueError('a cell carries more than one clone barcode')
    clone = np.full(clone_mat.shape[0], -1, dtype=np.int64)
    clone[np.repeat(np.arange(clone_mat.shape[0]), per_row)] = clone_mat.indices
    return clone


def require_gate():
    """The input check record of the evaluation set (file gate.json under OUT): it passed (the GEO clone matrix and
    the benchmark metadata rebuild the saved clonal arrays exactly) and no input file changed since (SHA-256 of each).
    Returns the record."""
    record = read_json(OUT / 'gate.json')
    if not record['passed']:
        raise SystemExit('the clone-matrix input check failed; nothing downstream may run')
    for name, item in record['inputs'].items():
        if sha(item['path']) != item['sha256']:
            raise SystemExit(f'input {name} changed since the input check: {item["path"]}')
    return record


def bound_plan(tag):
    """The scoring plan of a row set: its rows, seeds, checkpoints and labels (plans/<tag>/plan.json under OUT)."""
    root = OUT / 'plans' / tag
    return read_json(root / 'plan.json')


def chreode_model(entry, device, *, wrap=True):
    from cellworldmodel.evaluation.prediction import ScaledNoiseGenerator
    ET = evaluator()
    model, _ = ET.load_our_model(Path(entry['run_dir']), 128, device, checkpoint_path=Path(entry['checkpoint']))
    if not wrap:
        return model
    scale = 1.0 if entry.get('noise_scale') is None else float(entry['noise_scale'])
    return ScaledNoiseGenerator(model, scale, source_chunk=entry.get('source_chunk')).eval()


def predict_chreode(entry, source, device, k, *, wrap=True):
    ET = evaluator()
    model = chreode_model(entry, device, wrap=wrap)
    out = {str(t): ET.predict(model, source, t - SOURCE_TIME, k, device, entry['prediction_seed']) for t in ENDPOINTS}
    del model
    return out


def predict_sde(entry, source, device, k, batch):
    """K samples per source from a baseline SDE, with the random number sequence of the baseline test export.

    The test export (experiments.baselines.sde_diffusion_calibration.test_export) seeds torch, numpy and CUDA with the
    test seed, then the shared baseline code loads the model (PRESCIENT re-seeds torch after loading) and runs the
    targets in order over source batches.  Here the batches go through the generator evaluator's predict with
    SDEGenerator (each source repeated K times; the SDE draws its own noise, the eps tensor is unused).
    """
    import torch
    T2 = sde_tools()
    ET = evaluator()
    module = T2.baseline_module()
    seed = int(entry['test_seed'])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model, cfg = T2.load(module, entry, device)
    if entry['method'] == 'prescient':
        torch.manual_seed(seed)
    generator = T2.SDEGenerator(module, entry, model, cfg, SOURCE_TIME)
    return {str(t): ET.predict(generator, source, t - SOURCE_TIME, k, device, seed, batch=batch) for t in ENDPOINTS}


def predict_entry(entry, source, device, k=K):
    if entry['kind'] == 'chreode':
        return predict_chreode(entry, source, device, k)
    return predict_sde(entry, source, device, k, entry['batch_sources'])


def load_predictions(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


class Classifier:
    """The cell-type classifier of the fate read-outs: KNeighborsClassifier(20) on the fine cell types in
    train-standardized coordinates, fitted on the two atlases of the evaluation set (cells of every evaluation clone
    removed)."""

    def __init__(self, threads):
        from sklearn.neighbors import KNeighborsClassifier
        meta = metadata()
        self.split = meta['split'].astype(str).to_numpy()
        self.names = meta['cell_type'].astype(str).to_numpy()
        z = representations()
        self.mu, self.sd = standardization(z, self.split)
        self.zs = ((z - self.mu) / self.sd).astype(np.float32)
        self.z = z
        ev = np.load(OUT / 'evalset.npz')
        self.ev = {key: ev[key] for key in ev.files}
        self.index = {name: i for i, name in enumerate(CELLTYPES)}
        self.models = {}
        for atlas in ('main', 'd6'):
            rows = self.ev[f'atlas_{atlas}']
            self.models[atlas] = KNeighborsClassifier(n_neighbors=N_CLASSIFIER, n_jobs=threads).fit(
                self.zs[rows], self.names[rows])

    def labels(self, raw, atlas):
        standardized = ((raw - self.mu) / self.sd).astype(np.float32)
        predicted = self.models[atlas].predict(standardized)
        return np.array([self.index[name] for name in predicted], dtype=np.int8)


def smooth_counts(counts, k):
    """phat = (n + 0.5) / (K + 3) over the six classes."""
    return (counts + PSEUDO) / (k + PSEUDO * counts.shape[-1])


def smooth_probs(probs, k):
    """The same smoothing for a distribution treated as K samples: (K p + 0.5) / (K + 3)."""
    return (k * probs + PSEUDO) / (k + PSEUDO * probs.shape[-1])


def cross_entropy(q, p):
    return -(q * np.log(p)).sum(-1)


def per_clone(values, clone_pos, n_clones):
    """Mean over each clone's sources."""
    total = np.bincount(clone_pos, weights=values, minlength=n_clones)
    count = np.bincount(clone_pos, minlength=n_clones)
    return total / count


def bootstrap_weights(n_clones, n_boot=N_BOOT, seed=BOOT_SEED):
    """Clone multiplicities of each bootstrap resample (the same resamples for every row: paired)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clones, size=(n_boot, n_clones))
    weights = np.zeros((n_boot, n_clones), dtype=np.float64)
    np.add.at(weights, (np.repeat(np.arange(n_boot), n_clones), draws.ravel()), 1.0)
    return weights


def normal_sf(x):
    from math import erfc, sqrt
    return 0.5 * erfc(x / sqrt(2.0))


def paired_clone_test(diff, weights):
    """Paired clone-level statistic: mean of per-clone differences, bootstrap interval and p-value."""
    diff = np.asarray(diff, dtype=np.float64)
    n = diff.shape[0]
    estimate = float(diff.mean())
    boot = weights @ diff / n
    se = float(boot.std(ddof=1))
    low, high = (float(x) for x in np.quantile(boot, [0.025, 0.975]))
    if se > 0:
        p = min(1.0, 2.0 * normal_sf(abs(estimate) / se))
    else:
        p = 1.0 if estimate == 0 else 0.0
    return {'estimate': estimate, 'ci95': [low, high], 'se': se, 'p': p, 'n_clones': int(n)}


def holm(pvalues):
    order = np.argsort(pvalues, kind='stable')
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[index]))
        adjusted[index] = running
    return adjusted


def established(test):
    low, high = test['ci95']
    return bool(test['p_holm'] < ALPHA and (low > 0 or high < 0))


def weighted_pearson(x, y, w):
    """Pearson r with nonnegative weights; w may be (B, n) for bootstrap resamples."""
    w = np.atleast_2d(w)
    sw = w.sum(1)
    mx = (w * x).sum(1) / sw
    my = (w * y).sum(1) / sw
    dx = x[None, :] - mx[:, None]
    dy = y[None, :] - my[:, None]
    cov = (w * dx * dy).sum(1)
    vx = (w * dx * dx).sum(1)
    vy = (w * dy * dy).sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        r = cov / np.sqrt(vx * vy)
    return r


def auroc(label, score, weight=None):
    from sklearn.metrics import roc_auc_score
    if label.min() == label.max():
        return float('nan')
    return float(roc_auc_score(label, score, sample_weight=weight))


def js_base2(p, q):
    """Jensen-Shannon divergence (base 2) row-wise; zero entries allowed."""
    m = 0.5 * (p + q)

    def kl(a, b):
        with np.errstate(divide='ignore', invalid='ignore'):
            term = np.where(a > 0, a * np.log2(a / b), 0.0)
        return term.sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def entropy(p):
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(-1)


def spearman(x, y):
    import scipy.stats
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float('nan')
    return float(scipy.stats.spearmanr(x, y).statistic)


def mean_sd(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {'mean': None, 'sd': None, 'n': 0}
    return {'mean': float(np.mean(values)), 'sd': float(np.std(values, ddof=1)) if len(values) > 1 else None,
            'n': len(values)}


class Data:
    def __init__(self, tag):
        ev = np.load(OUT / 'evalset.npz')
        self.ev = {key: ev[key] for key in ev.files}
        meta = metadata()
        self.split = meta['split'].astype(str).to_numpy()
        z = representations()
        self.mu, self.sd = standardization(z, self.split)
        self.z = z
        self.zs = ((z - self.mu) / self.sd).astype(np.float32)
        self.source_rows = self.ev['source_rows']
        self.source_clone = self.ev['source_clone']
        self.labels = {}
        self.within = {}
        plan_value = bound_plan(tag)
        self.entries = plan_value['entries']
        for entry in self.entries:
            name = f'{entry["name"]}-s{entry["seed"]}'
            path = OUT / 'labels' / tag / f'{name}.npz'
            record = read_json(path.with_suffix('.json'))
            if sha(path) != record['labels_sha256']:
                raise SystemExit(f'{name}: labels changed')
            with np.load(path) as archive:
                self.labels[(entry['name'], entry['seed'])] = {key: archive[key] for key in archive.files}
            self.within[(entry['name'], entry['seed'])] = record['within_source']
        with np.load(OUT / 'labels' / 'floor.npz') as archive:
            self.floor = {key: archive[key] for key in archive.files}

    def rows(self):
        order = []
        for entry in self.entries:
            if entry['name'] not in order:
                order.append(entry['name'])
        return order

    def seeds(self, name):
        return [e['seed'] for e in self.entries if e['name'] == name]


def variant_selection(data, variant):
    tag = f't{int(variant["endpoint"])}'
    desc = data.ev[f'desc_{tag}']
    size = desc.sum(1)
    clones = data.ev['exclusion_clones'][size[data.ev['exclusion_clones']] >= variant['m']]
    src_mask = np.isin(data.source_clone, clones)
    src_index = np.where(src_mask)[0]
    position = {c: i for i, c in enumerate(clones)}
    clone_pos = np.array([position[c] for c in data.source_clone[src_index]], dtype=np.int64)
    q = desc[clones] / size[clones, None]
    return {'clones': clones, 'src_index': src_index, 'clone_pos': clone_pos, 'q': q, 'size': size[clones],
            'tag': tag}


def prior_distributions(data, variant, sel):
    """Global and kNN fate priors from train-split day-2 barcoded cells outside the exclusion clones
    (NearestNeighbors(k = 50), the mean of the neighbours' clone outcomes)."""
    from sklearn.neighbors import NearestNeighbors
    tag = sel['tag']
    ref = data.ev[f'ref_rows_{tag}']
    desc = data.ev[f'desc_{tag}']
    ref_clone = data.ev['clone_of'][ref]
    fractions = desc[ref_clone] / desc[ref_clone].sum(1, keepdims=True)
    source_rows = data.source_rows[sel['src_index']]
    out = {'global-prior': np.repeat(fractions.mean(0, keepdims=True), len(source_rows), 0)}
    pooled = desc[np.unique(ref_clone)].sum(0)
    out['global-prior-pooled'] = np.repeat((pooled / pooled.sum())[None, :], len(source_rows), 0)
    for name, space in (('kNN-prior', data.zs), ('kNN-prior-raw', data.z)):
        nn = NearestNeighbors(n_neighbors=min(N_PRIOR, len(ref)), metric='euclidean').fit(space[ref])
        neighbours = nn.kneighbors(space[source_rows], return_distance=False)
        out[name] = fractions[neighbours].mean(1)
    return out, {'n_reference': int(len(ref)), 'n_reference_clones': int(len(np.unique(ref_clone)))}


def neumo_prior_scores(data, sel):
    from sklearn.neighbors import NearestNeighbors
    ref = data.ev['ref_rows_neumo']
    frac = data.ev['clone_neu_fraction'][data.ev['clone_of'][ref]]
    source_rows = data.source_rows[sel['src_index']]
    nn = NearestNeighbors(n_neighbors=min(N_PRIOR, len(ref)), metric='euclidean').fit(data.zs[ref])
    neighbours = nn.kneighbors(data.zs[source_rows], return_distance=False)
    return {'kNN-prior': frac[neighbours].mean(1), 'global-prior': np.full(len(source_rows), float(frac.mean()))}


def row_distributions(data, variant, sel, priors):
    """name -> list over seeds of (counts or None, unsmoothed composition, smoothed phat) per source."""
    k = variant['k']
    tag = sel['tag']
    atlas = 'd6' if variant['atlas'] == 'd6' else 'main'
    key = f'{tag}_{atlas}'
    out = {}
    for name in data.rows():
        seeds = []
        for seed in data.seeds(name):
            labels = data.labels[(name, seed)][key][sel['src_index'], :k].astype(np.int64)
            coarse = FINE_TO_COARSE[labels]
            counts = np.stack([(coarse == c).sum(1) for c in range(len(CLASSES))], 1).astype(np.float64)
            seeds.append({'seed': seed, 'counts': counts, 'fine': labels, 'p': counts / k,
                          'phat': smooth_counts(counts, k)})
        out[name] = seeds
    for name, p in priors.items():
        out[name] = [{'seed': None, 'counts': None, 'fine': None, 'p': p, 'phat': smooth_probs(p, k)}]
    # Optional distribution-valued rows (default off): data.extra_distributions maps a row name to
    # {'t4': (n_sources, 6), 't6': (n_sources, 6)} class distributions over all exported sources, for baselines
    # whose output is a fate distribution rather than K samples (for example OT coupling masses).  They are
    # smoothed like the priors, (K p + 0.5) / (K + 3).
    for name, value in getattr(data, 'extra_distributions', {}).items():
        p = np.asarray(value[tag], dtype=np.float64)[sel['src_index']]
        out[name] = [{'seed': None, 'counts': None, 'fine': None, 'p': p, 'phat': smooth_probs(p, k),
                      'distribution_row': True}]
    # Optional variant-aware distribution rows (default off): data.variant_distributions(variant, sel)
    # returns {name: (n_selected_sources, 6)} for rows whose definition depends on the variant (for example a global
    # prior whose reference pool uses the variant's descendant filter m).  Smoothed like the priors.
    hook = getattr(data, 'variant_distributions', None)
    if hook is not None:
        for name, value in hook(variant, sel).items():
            p = np.asarray(value, dtype=np.float64)
            out[name] = [{'seed': None, 'counts': None, 'fine': None, 'p': p, 'phat': smooth_probs(p, k),
                          'distribution_row': True}]
    return out


def neu_scores(fine, k):
    neu = (fine == NEUTROPHIL).sum(1)
    mono = (fine == MONOCYTE).sum(1)
    return (neu + 1.0) / (neu + mono + 2.0), (neu + mono) > 0


def reliability(pred, obs, weight, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(pred, edges[1:-1]), 0, bins - 1)
    table, ece = [], 0.0
    total = weight.sum()
    for b in range(bins):
        mask = index == b
        w = weight[mask].sum()
        if w == 0:
            table.append({'bin': [float(edges[b]), float(edges[b + 1])], 'weight': 0.0})
            continue
        mp = float((weight[mask] * pred[mask]).sum() / w)
        mo = float((weight[mask] * obs[mask]).sum() / w)
        ece += w / total * abs(mp - mo)
        table.append({'bin': [float(edges[b]), float(edges[b + 1])], 'weight': float(w / total),
                      'mean_predicted': mp, 'mean_observed': mo, 'n_sources': int(mask.sum())})
    return {'ece': float(ece), 'bins': table}


def score_variant(data, variant, family, descriptive, main):
    sel = variant_selection(data, variant)
    n_clones = len(sel['clones'])
    clone_pos = sel['clone_pos']
    q_src = sel['q'][clone_pos]
    source_weight = 1.0 / (n_clones * np.bincount(clone_pos, minlength=n_clones)[clone_pos])
    priors, prior_info = prior_distributions(data, variant, sel)
    dists = row_distributions(data, variant, sel, priors)
    weights = bootstrap_weights(n_clones)
    big = sel['size'] >= 10
    rows, per_clone_scores = {}, {}
    ce_global = cross_entropy(q_src, dists['global-prior'][0]['phat'])
    global_clone = per_clone(ce_global, clone_pos, n_clones)
    for name, seeds in dists.items():
        clone_scores, brier_clone, seed_rows = [], [], []
        for item in seeds:
            ce = cross_entropy(q_src, item['phat'])
            sc = per_clone(ce, clone_pos, n_clones)
            p = item['p']
            brier = (p ** 2).sum(1) - 2 * (p * q_src).sum(1) + 1.0
            bc = per_clone(brier, clone_pos, n_clones)
            clone_scores.append(sc)
            brier_clone.append(bc)
            ent = entropy(p)
            pooled_pred = (source_weight[:, None] * p).sum(0)
            pooled_obs = sel['q'].mean(0)
            js_src = js_base2(p, q_src)
            seed_row = {'seed': item['seed'], 'log_score': float(sc.mean()), 'ig': float(global_clone.mean() - sc.mean()),
                        'brier': float(bc.mean()),
                        'entropy_mean': float((source_weight * ent).sum()),
                        'single_class_fraction': float((source_weight * (p.max(1) >= 1.0 - 1e-12)).sum()),
                        'pooled_composition_js': float(js_base2(pooled_pred[None], pooled_obs[None])[0]),
                        'pooled_predicted': dict(zip(CLASSES, pooled_pred.tolist())),
                        'reliability_neu': reliability(p[:, NEU_CLASS], q_src[:, NEU_CLASS], source_weight)}
            if big.any():
                src_big = big[clone_pos]
                wb = source_weight[src_big] / source_weight[src_big].sum()
                h_pred = per_clone(ent, clone_pos, n_clones)[big]
                seed_row['m10'] = {'n_clones': int(big.sum()), 'js_mean': float((wb * js_src[src_big]).sum()),
                                   'entropy_pred_mean': float(h_pred.mean()),
                                   'entropy_obs_mean': float(entropy(sel['q'][big]).mean()),
                                   'entropy_spearman': spearman(h_pred, entropy(sel['q'][big]))}
            per_class = {}
            log_gain = q_src * (np.log(item['phat']) - np.log(dists['global-prior'][0]['phat']))
            for c, cls in enumerate(CLASSES):
                per_class[cls] = {
                    'observed_mean': float(sel['q'][:, c].mean()),
                    'predicted_mean': float((source_weight * p[:, c]).sum()),
                    'ig_component': float((source_weight * log_gain[:, c]).sum()),
                    'pearson_r': float(weighted_pearson(p[:, c], q_src[:, c], np.ones(len(p)))[0])}
            seed_row['per_class'] = per_class
            if item['counts'] is not None and variant['k'] == K:
                shares = [data.within[(name, item['seed'])][str(variant['endpoint'])]['within_fraction']]
                seed_row['within_source_share'] = shares[0]
            seed_rows.append(seed_row)
        per_clone_scores[name] = np.mean(clone_scores, 0)
        brier_mean = np.mean(brier_clone, 0)
        ig = paired_clone_test(global_clone - per_clone_scores[name], weights)
        row = {'label': next((e['label'] for e in data.entries if e['name'] == name), name),
               'seeds': [s['seed'] for s in seed_rows], 'log_score': float(per_clone_scores[name].mean()),
               'ig': ig, 'brier': paired_clone_test(brier_mean, weights),
               'ig_per_seed': mean_sd([s['ig'] for s in seed_rows]), 'per_seed': seed_rows}
        for field in ('entropy_mean', 'single_class_fraction', 'pooled_composition_js', 'within_source_share'):
            row[field] = mean_sd([s.get(field) for s in seed_rows])
        if big.any():
            row['m10'] = {f: mean_sd([s['m10'][f] for s in seed_rows]) for f in
                          ('js_mean', 'entropy_pred_mean', 'entropy_obs_mean', 'entropy_spearman')}
            row['m10']['n_clones'] = int(big.sum())
        row['reliability_neu_ece'] = mean_sd([s['reliability_neu']['ece'] for s in seed_rows])
        row['per_class'] = {cls: {f: mean_sd([s['per_class'][cls][f] for s in seed_rows])
                                  for f in ('observed_mean', 'predicted_mean', 'ig_component', 'pearson_r')}
                            for cls in CLASSES}
        rows[name] = row
    # Floor and ceilings (classifier limited).
    atlas = 'd6' if variant['atlas'] == 'd6' else 'main'
    floor = {}
    desc_rows = data.floor[f'desc_{sel["tag"]}_rows']
    desc_labels = data.floor[f'desc_{sel["tag"]}_{atlas}']
    clone_of = data.ev['clone_of'][desc_rows]
    oracle = np.zeros((n_clones, len(CLASSES)))
    position = {c: i for i, c in enumerate(sel['clones'])}
    for row_clone, label in zip(clone_of, FINE_TO_COARSE[desc_labels.astype(np.int64)]):
        if row_clone in position:
            oracle[position[row_clone], label] += 1
    if not np.array_equal(oracle.sum(1), sel['size']):
        raise ValueError('descendant relabel counts differ from the clone sizes')
    oracle_p = oracle / oracle.sum(1, keepdims=True)
    k = variant['k']
    oracle_clone = per_clone(cross_entropy(q_src, smooth_probs(oracle_p[clone_pos], k)), clone_pos, n_clones)
    true_clone = per_clone(cross_entropy(q_src, smooth_probs(q_src, k)), clone_pos, n_clones)
    fine_true = data.ev['fine_label'][desc_rows]
    in_eval = np.isin(clone_of, sel['clones'])
    floor['descendant_relabel_ceiling_ig'] = paired_clone_test(global_clone - oracle_clone, weights)
    floor['true_label_in_sample_ceiling_ig'] = paired_clone_test(global_clone - true_clone, weights)
    floor['descendant_accuracy_fine'] = float((desc_labels[in_eval] == fine_true[in_eval]).mean())
    floor['descendant_accuracy_collapsed'] = float((FINE_TO_COARSE[desc_labels[in_eval].astype(np.int64)]
                                                    == FINE_TO_COARSE[fine_true[in_eval]]).mean())
    floor['descendant_composition_js_clone_mean'] = float(js_base2(oracle_p, sel['q']).mean())
    # Tests.
    tests = []
    for spec in family + descriptive:
        if spec['type'] == 'ig':
            diff = global_clone - per_clone_scores[spec['a']]
        else:
            diff = per_clone_scores[spec['b']] - per_clone_scores[spec['a']]
        test = paired_clone_test(diff, weights)
        test.update({'id': spec['id'], 'type': spec['type'], 'a': spec['a'], 'b': spec.get('b'),
                     'in_family': spec in family})
        tests.append(test)
    fam = [t for t in tests if t['in_family']]
    adjusted = holm(np.array([t['p'] for t in fam]))
    for t, p in zip(fam, adjusted):
        t['p_holm'] = float(p)
        t['established'] = established(t)
    desc_tests = [t for t in tests if not t['in_family']]
    for t in desc_tests:
        t['p_holm'] = None
        low, high = t['ci95']
        t['interval_excludes_zero'] = bool(low > 0 or high < 0)
    result = {'variant': variant, 'n_clones': int(n_clones), 'n_sources': int(len(clone_pos)),
              'n_descendants': int(sel['size'].sum()), 'n_clones_m10': int(big.sum()),
              'observed_composition_clone_mean': dict(zip(CLASSES, sel['q'].mean(0).tolist())),
              'prior_reference': prior_info, 'global_prior': dict(zip(CLASSES, priors['global-prior'][0].tolist())),
              'rows': rows, 'floor': floor, 'tests': tests,
              'holm_family_size': len(fam), 'family_role': 'pre-declared reading' if main else 'sensitivity (Holm within this variant, not part of the reading)'}
    if main:
        result['neu_mo'] = neumo_block(data, variant, sel, dists, weights)
    return result


def neumo_block(data, variant, sel, dists, weights):
    truth_all = data.ev['clone_neu_fraction'][data.source_clone[sel['src_index']]]
    finite = np.isfinite(truth_all)
    truth = truth_all[finite]
    clone_pos = sel['clone_pos'][finite]
    scores, has = {}, {}
    prior = neumo_prior_scores(data, sel)
    # Optional (default off): data.extra_neumo_scores(sel) adds PRESCIENT-style Neu/Mo scores of
    # reference rows fitted on their own Neu/Mo pool (for example a logistic regression on the clone Neu fraction).
    extra_neumo = getattr(data, 'extra_neumo_scores', None)
    if extra_neumo is not None:
        prior.update(extra_neumo(sel))
    masked_auroc = bool(getattr(data, 'neumo_masked_auroc', False))
    for name, seeds in dists.items():
        if name in prior:
            scores[name] = [prior[name][finite]]
            has[name] = [np.ones(finite.sum(), bool)]
        elif seeds[0]['fine'] is not None:
            s_list, h_list = [], []
            for item in seeds:
                s, h = neu_scores(item['fine'], variant['k'])
                s_list.append(s[finite])
                h_list.append(h[finite])
            scores[name], has[name] = s_list, h_list
        elif seeds[0].get('distribution_row'):
            # the distribution treated as K samples, as in the smoothing: (K p_Neu + 1) / (K (p_Neu + p_Mo) + 2)
            k = variant['k']
            p = seeds[0]['p']
            neu, mono = p[:, CLASSES.index('Neutrophil')], p[:, CLASSES.index('Monocyte')]
            scores[name] = [((k * neu + 1.0) / (k * (neu + mono) + 2.0))[finite]]
            has[name] = [((neu + mono) > 0)[finite]]
    common = np.ones(finite.sum(), bool)
    for name in scores:
        if name == 'global-prior':
            continue
        for h in has[name]:
            common &= h
    label = (truth > 0.5).astype(int)
    source_boot = weights[:, clone_pos]
    out = {'n_sources_finite': int(finite.sum()), 'n_common_support': int(common.sum()),
           'truth': 'clone Neu / (Neu + Mo) over day-4 and day-6 descendants', 'rows': {}}
    for name in scores:
        per_seed = []
        for s, h in zip(scores[name], has[name]):
            rec = {'r_all': float(weighted_pearson(s, truth, np.ones(len(s)))[0]),
                   'r_masked': float(weighted_pearson(s[h], truth[h], np.ones(h.sum()))[0]) if h.sum() > 2 else None,
                   'r_common': float(weighted_pearson(s[common], truth[common], np.ones(common.sum()))[0]) if common.sum() > 2 else None,
                   'auroc_all': auroc(label, s), 'auroc_common': auroc(label[common], s[common]) if common.sum() > 2 else None,
                   'n_masked': int(h.sum())}
            per_seed.append(rec)
        # bootstrap interval of the seed-mean r_all and AUROC_all (clone resamples)
        r_boot = np.mean([weighted_pearson(s, truth, source_boot) for s in scores[name]], 0)
        a_boot = []
        for b in range(source_boot.shape[0]):
            w = source_boot[b]
            a_boot.append(np.mean([auroc(label, s, w) for s in scores[name]]))
        a_boot = np.array(a_boot)
        out['rows'][name] = {
            'per_seed': per_seed,
            'r_all': mean_sd([r['r_all'] for r in per_seed]),
            'r_all_ci95': [float(x) for x in np.nanquantile(r_boot, [0.025, 0.975])] if np.isfinite(r_boot).any() else None,
            'r_masked': mean_sd([r['r_masked'] for r in per_seed]),
            'r_common': mean_sd([r['r_common'] for r in per_seed]),
            'auroc_all': mean_sd([r['auroc_all'] for r in per_seed]),
            'auroc_all_ci95': [float(x) for x in np.nanquantile(a_boot, [0.025, 0.975])] if np.isfinite(a_boot).any() else None,
            'auroc_common': mean_sd([r['auroc_common'] for r in per_seed]),
            'n_masked': mean_sd([r['n_masked'] for r in per_seed])}
        if masked_auroc:
            out['rows'][name].update(masked_neumo(scores[name], has[name], truth, label, source_boot))
    return out


def masked_neumo(score_list, has_list, truth, label, source_boot):
    """Masked Neu/Mo continuity (default off): AUROC on the sources with any Neu or Mo sample, and clone-bootstrap
    intervals of the seed-mean masked r and AUROC (seeds without > 2 masked sources are skipped)."""
    usable = [(s, h) for s, h in zip(score_list, has_list) if h.sum() > 2]
    per_seed = [auroc(label[h], s[h]) if h.sum() > 2 else None for s, h in zip(score_list, has_list)]
    out = {'auroc_masked': mean_sd(per_seed), 'r_masked_ci95': None, 'auroc_masked_ci95': None}
    if not usable:
        return out

    def safe_auroc(lab, sc, w):
        try:
            return auroc(lab, sc, w)
        except ValueError:
            return float('nan')
    with np.errstate(invalid='ignore'):
        r_boot = np.nanmean([weighted_pearson(s[h], truth[h], source_boot[:, h]) for s, h in usable], 0)
        a_boot = np.array([np.nanmean([safe_auroc(label[h], s[h], source_boot[b, h]) for s, h in usable])
                           for b in range(source_boot.shape[0])])
    if np.isfinite(r_boot).any():
        out['r_masked_ci95'] = [float(x) for x in np.nanquantile(r_boot, [0.025, 0.975])]
    if np.isfinite(a_boot).any():
        out['auroc_masked_ci95'] = [float(x) for x in np.nanquantile(a_boot, [0.025, 0.975])]
    return out


def classifier_floor(data):
    out = {}
    for T in ENDPOINTS:
        tag = f't{int(T)}'
        rows = data.floor[f'test_{tag}_rows']
        true_fine = data.ev['fine_label'][rows]
        for atlas in ('main', 'd6') if T == 6.0 else ('main',):
            pred = data.floor[f'test_{tag}_{atlas}'].astype(np.int64)
            tc, pc = FINE_TO_COARSE[true_fine], FINE_TO_COARSE[pred]
            comp_t = np.bincount(tc, minlength=len(CLASSES)) / len(tc)
            comp_p = np.bincount(pc, minlength=len(CLASSES)) / len(pc)
            confusion = np.zeros((len(CLASSES), len(CLASSES)))
            np.add.at(confusion, (tc, pc), 1)
            out[f'{tag}_{atlas}'] = {
                'n_test_cells': int(len(rows)), 'accuracy_fine': float((pred == true_fine).mean()),
                'accuracy_collapsed': float((pc == tc).mean()),
                'composition_js_collapsed': float(js_base2(comp_p[None], comp_t[None])[0]),
                'true_composition': dict(zip(CLASSES, comp_t.tolist())),
                'relabeled_composition': dict(zip(CLASSES, comp_p.tolist())),
                'recall_by_class': dict(zip(CLASSES, (np.diag(confusion) / np.maximum(confusion.sum(1), 1)).tolist())),
                'confusion_rows_true_cols_predicted': confusion.astype(int).tolist()}
    return out


