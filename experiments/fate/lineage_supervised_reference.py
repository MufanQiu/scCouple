"""Lineage-supervised reference of the clone-level fate scoring on LARRY (Weinreb et al. 2020): a soft-label logistic
regression from a day-2 cell's coordinates to its clone's fate composition.

``SoftLR`` fits a multinomial (or binary) logistic regression with soft labels by row expansion: each training cell
appears once per class with a sample weight equal to its clone's class fraction, so the objective is the soft cross
entropy plus the L2 penalty.  ``fit_lr`` chooses the inverse L2 strength C on the grid ``C_GRID`` by cross-validation
with folds by clone (``clone_folds``) and a given criterion (for the six-class rows the clone-weighted smoothed log
score ``smoothed_clone_score``), refits on the whole pool and predicts the query cells.  ``load_space`` returns the
coordinates of a named space of the benchmark representation (train-standardized scVI-128, raw scVI-128, PCA-50,
z-scored PCA-50).

The module is a library; the stages that fitted and scored the references are not part of this repository.  It loads
the coupling module ``experiments.fate.clone_fate_diagnostics`` as a separate instance (``diag``) and uses that
instance's fate metrics module (``cf``) for smoothing and clone statistics; modules that load this one share both.
"""
from __future__ import annotations

import warnings

import numpy as np

from experiments.common.module_copies import fresh_copy

diag = fresh_copy('experiments.fate.clone_fate_diagnostics', name='clone_0924_fate_diag', register=False)
cf = diag.cf  # the one fate metrics instance of this module and its users (scoring hooks are looked up on it)

REP = cf.REP
SEED = 20260924
N_FOLDS = 5
C_GRID = tuple(float(c) for c in np.logspace(-4, 2, 13))


def load_space(name):
    """(n_cells, d) float32 coordinates of a named space."""
    with np.load(REP / 'representations.npz') as archive:
        if name == 'scvi':
            z = archive['scvi128'].astype(np.float32)
            meta = cf.metadata()
            mu, sd = cf.standardization(z, meta['split'].astype(str).to_numpy())
            return ((z - mu) / sd).astype(np.float32)
        if name == 'scvi-raw':
            return archive['scvi128'].astype(np.float32)
        if name == 'pca':
            return archive['pca'].astype(np.float32)
        if name == 'pcaz':
            return archive['pca_z'].astype(np.float32)
    raise KeyError(name)


def clone_folds(clones, n_folds=N_FOLDS, seed=SEED):
    """Fold index per row; folds by clone (unique clones permuted by default_rng(seed), assigned round-robin)."""
    uniq = np.unique(clones)
    order = np.random.default_rng(seed).permutation(uniq)
    fold_of = {c: i % n_folds for i, c in enumerate(order)}
    return np.array([fold_of[c] for c in clones], dtype=np.int64)


class SoftLR:
    """Multinomial (or binary) logistic regression with soft labels by row expansion."""

    def __init__(self, C):
        self.C = float(C)
        self.model = None
        self.n_classes = None
        self.converged = True

    def fit(self, X, Q):
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        Q = np.asarray(Q, dtype=np.float64)
        n, k = Q.shape
        rows = np.repeat(np.arange(n), k)
        labels = np.tile(np.arange(k), n)
        weight = Q.ravel()
        keep = weight > 0
        self.n_classes = k
        self.model = LogisticRegression(C=self.C, penalty='l2', solver='lbfgs', max_iter=20000, tol=1e-6)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            self.model.fit(np.asarray(X, dtype=np.float64)[rows[keep]], labels[keep], sample_weight=weight[keep])
        self.converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return self

    def predict(self, X):
        proba = self.model.predict_proba(np.asarray(X, dtype=np.float64))
        out = np.zeros((proba.shape[0], self.n_classes))
        out[:, self.model.classes_] = proba
        return out


def smoothed_clone_score(Q, P, clones, k=cf.K):
    """Clone-weighted mean soft cross entropy with the pipeline smoothing (K p + 0.5) / (K + 3)."""
    ce = cf.cross_entropy(Q, cf.smooth_probs(P, k))
    uniq, pos = np.unique(clones, return_inverse=True)
    return float(cf.per_clone(ce, pos, len(uniq)).mean())


def select_c(X, Q, clones, criterion, grid=C_GRID, seed=SEED):
    """Clone-grouped CV over the C grid; returns (best C, {C: criterion}, all fits converged)."""
    folds = clone_folds(clones, seed=seed)
    scores, converged = {}, True
    for C in grid:
        pred = np.zeros_like(Q, dtype=np.float64)
        for f in range(N_FOLDS):
            train, test = folds != f, folds == f
            model = SoftLR(C).fit(X[train], Q[train])
            converged &= model.converged
            pred[test] = model.predict(X[test])
        scores[C] = criterion(Q, pred, clones)
    best = min(grid, key=lambda c: (scores[c], c))
    return best, scores, bool(converged)


def fit_lr(X_train, Q_train, clones, X_query, criterion):
    best, scores, converged = select_c(X_train, Q_train, clones, criterion)
    model = SoftLR(best).fit(X_train, Q_train)
    return model.predict(X_query), {'C': best, 'cv': {str(c): v for c, v in scores.items()},
                                    'cv_converged': converged, 'final_converged': model.converged,
                                    'n_train': int(len(X_train)), 'n_train_clones': int(len(np.unique(clones)))}
