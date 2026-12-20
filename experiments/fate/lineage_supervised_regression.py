"""Soft-label logistic regression of the lineage-supervised reference rows of the per-cell fate tables.

``soft_logreg`` fits a multinomial logistic regression from a source cell's coordinates to its clone's fate composition:
each row is repeated once per class with nonzero target mass and weighted by that mass (the soft-label cross entropy).
The inverse L2 strength C is chosen by the calling module on the validation sources over ``C_GRID``.  The stages that
fitted and scored the reference rows of the earlier fate tables are not part of this repository.
"""
from __future__ import annotations

import numpy as np

C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def soft_logreg(X, Y, C, seed=0):
    """Multinomial logistic regression with soft targets: each row repeated once per class with nonzero target mass,
    weighted by that mass (the soft-label cross-entropy).  Returns a predict function giving all six columns."""
    from sklearn.linear_model import LogisticRegression
    n, k = Y.shape
    rows, cls = np.nonzero(Y > 0)
    model = LogisticRegression(C=C, max_iter=5000, random_state=seed)
    model.fit(X[rows], cls, sample_weight=Y[rows, cls])

    def predict(Z):
        p = np.zeros((len(Z), k))
        p[:, model.classes_] = model.predict_proba(Z)
        return p
    return predict, {'n_rows': int(n), 'n_weighted_rows': int(len(rows)), 'classes_present': model.classes_.tolist(),
                     'n_iter': int(np.max(model.n_iter_))}
