"""Morgan fingerprint + gradient boosting baseline.

Not deep learning, and that is the point. This is the reference the GNN and
the transformer have to beat. Published work on small ADMET datasets
repeatedly finds that a well-tuned fingerprint + GBM model is competitive with
or better than graph networks, so treating this as a throwaway would be a
mistake: a weak baseline makes a "deep learning wins" result meaningless and a
"deep learning loses" result unpublishable.
"""

from __future__ import annotations

import numpy as np
from xgboost import XGBClassifier, XGBRegressor


def build_model(kind: str, seed: int, early_stopping_rounds: int | None = 50, **overrides):
    """Construct an XGBoost model for a classification or regression task.

    Hyperparameters are deliberately modest and identical across tasks. Once
    the deep models exist, every family gets the same hyperparameter search
    budget -- stating and enforcing that is itself a methodological point for
    the report.
    """
    common = dict(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        early_stopping_rounds=early_stopping_rounds,
    )
    # Overrides exist for the matched-budget search promised in the docstring
    # above. Defaults are unchanged, so every result produced before the search
    # existed is reproduced bit for bit by calling this with no overrides.
    common.update(overrides)

    if kind == "classification":
        return XGBClassifier(eval_metric="auc", **common)
    return XGBRegressor(eval_metric="mae", **common)


def fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    X_test: np.ndarray,
    kind: str,
    seed: int,
    params: dict | None = None,
) -> tuple[np.ndarray, int]:
    """Train on train, early-stop on valid, predict on test.

    Returns (test predictions, best_iteration).

    For classification the prediction is P(y=1), not a hard label: AUROC is
    rank-based and needs a score, and the uncertainty work later needs a
    probability to be calibrated.

    Caveat you must state in the report: on DILI the validation split at some
    seeds is badly unrepresentative (positive rate 0.20 against 0.52 in test),
    so early stopping there is noisy. The best_iteration returned here is what
    lets you see that happening instead of guessing.
    """
    model = build_model(kind, seed=seed, **(params or {}))
    model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

    if kind == "classification":
        preds = model.predict_proba(X_test)[:, 1]
    else:
        preds = model.predict(X_test)

    best_iter = int(getattr(model, "best_iteration", -1) or -1)
    return np.asarray(preds, dtype=float), best_iter
