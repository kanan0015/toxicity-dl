"""Metrics, and honest error bars around them.

The bootstrap here is the point of the file. On DILI the test set is 96
molecules; on hERG it is 132. A seed-to-seed standard deviation over 5 runs
says how stable the *model* is on one fixed test set. It says nothing about
how much the score would move if you had drawn a different 96 molecules.

Those are different questions, and only the second one tells you whether a
gap between two models means anything. Report both.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, roc_auc_score


def score(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    """Compute one metric by name.

    y_pred is a probability for roc-auc and a value for mae.
    """
    if metric == "roc-auc":
        return float(roc_auc_score(y_true, y_pred))
    if metric == "mae":
        return float(mean_absolute_error(y_true, y_pred))
    raise ValueError(f"unknown metric: {metric}")


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval for a metric.

    Resamples the *test set* with replacement n_boot times and recomputes the
    metric, which approximates the sampling distribution of the score under a
    different draw of test molecules.

    Returns (lo, hi, width).

    Note the degenerate-resample guard: with 96 molecules a bootstrap sample
    can occasionally contain a single class, and AUROC is undefined there.
    Those draws are skipped rather than counted as 0.5, which would bias the
    interval downward.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    rng = np.random.default_rng(seed)
    values = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]

        if metric == "roc-auc" and len(np.unique(yt)) < 2:
            continue

        values.append(score(yt, yp, metric))

    if not values:
        return (float("nan"), float("nan"), float("nan"))

    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), float(hi - lo)


def paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    metric: str,
    higher_is_better: bool = True,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Is model A genuinely better than model B on this test set?

    The two models are scored on the *same* molecules, so their errors are
    correlated: a molecule that is hard for one is usually hard for the other.
    Resampling the test set once and scoring both models on that same resample
    cancels that shared difficulty out, which is why this is far more sensitive
    than asking whether two marginal confidence intervals overlap.

    Checking for overlap between separate intervals is the wrong test and is
    conservative to the point of being useless on a 124-molecule benchmark --
    see the hERG result, where the entire published leaderboard fits inside one
    model's interval.

    Returns the observed difference (positive = A better, whichever direction
    the metric runs), a percentile interval for it, and the fraction of
    resamples in which A wins.
    """
    y_true = np.asarray(y_true)
    pred_a = np.asarray(pred_a)
    pred_b = np.asarray(pred_b)

    sign = 1.0 if higher_is_better else -1.0
    observed = sign * (score(y_true, pred_a, metric) - score(y_true, pred_b, metric))

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if metric == "roc-auc" and len(np.unique(yt)) < 2:
            continue
        diffs.append(
            sign * (score(yt, pred_a[idx], metric) - score(yt, pred_b[idx], metric))
        )

    if not diffs:
        return {
            "diff": observed,
            "lo": float("nan"),
            "hi": float("nan"),
            "p_a_better": float("nan"),
            "significant": False,
        }

    diffs = np.asarray(diffs)
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    return {
        "diff": float(observed),
        "lo": float(lo),
        "hi": float(hi),
        "p_a_better": float(np.mean(diffs > 0)),
        # "Significant" here means the interval for the difference excludes
        # zero. With four tasks tested this is uncorrected, which the report
        # states rather than quietly ignoring.
        "significant": bool(lo > 0 or hi < 0),
    }


def minimum_detectable_gap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
    n_boot: int = 2000,
    seed: int = 0,
) -> float:
    """A rough answer to "how big must a gap be before I believe it?".

    Uses the bootstrap standard error of the score. Two independent models
    evaluated on the same test set need roughly 2 * 1.96 * se between them
    before their intervals stop overlapping.

    This is deliberately conservative and approximate: the two models are
    evaluated on the *same* molecules, so their errors are correlated, and a
    paired test would be more sensitive. Use this as a sanity threshold for
    the poster, not as a hypothesis test.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_pred[idx]
        if metric == "roc-auc" and len(np.unique(yt)) < 2:
            continue
        values.append(score(yt, yp, metric))

    if not values:
        return float("nan")

    return float(2 * 1.96 * np.std(values, ddof=1))
