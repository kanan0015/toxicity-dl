"""Selective prediction: what the model is worth once it may say "I don't know".

A risk-coverage curve answers the question a chemist actually asks. Not "what
is your AUROC" but "if I let you decline the cases you are least sure about,
how much better are you on the ones you keep, and how many do I lose?".

The arithmetic is simple -- sort by uncertainty, keep the most confident
fraction, rescore -- and that simplicity is the point. Every number here comes
from the per-molecule predictions already in results/preds/, so nothing in
this file requires a GPU or a retraining run.

Four decisions worth defending.

**1. AURC is meaningless on its own, so it is never reported alone.**
A task where the model is simply accurate has a low area under its
risk-coverage curve no matter how badly the uncertainty is ordered. The
reference points are an oracle that sorts by the true error (the best any
signal could do) and a random ordering (whose expected curve is flat at the
overall mean risk). ``normalised_aurc`` places a signal between them: 0 is
oracle, 1 is useless. That is the number to compare across tasks, and
``aurc`` deliberately returns the raw area so both get written down.

**2. Ties are broken randomly, with a fixed seed.**
Nearest-neighbour distances in particular produce exact ties, and a stable
argsort would order those by position in the file. If the file happens to be
ordered in a way that correlates with the label -- and TDC's test sets are not
shuffled -- a tied signal could score better than chance for no reason at all.
A seeded random tiebreak removes the free lunch and keeps the result
reproducible.

**3. Coverage has a floor.**
At 2% coverage on DILI you are averaging the risk of two molecules. The curve
is computed from a minimum number of retained molecules upward, so the
headline area is not dominated by noise at the left edge.

**4. Both risk definitions are reported.**
``risk_coverage_curve`` uses a per-molecule risk (Brier or absolute error),
which is what makes the area well defined. ``selective_metric_curve``
recomputes the official TDC metric on each retained subset, which is what a
reviewer will ask for. They answer the same question in two currencies and
they can disagree: AUROC on a retained subset can *fall* as coverage drops,
because discarding the uncertain molecules also discards the ones that were
easiest to rank correctly, and a ranking metric on an easier, more homogeneous
subset is not comparable to the full set. That effect is a finding, not a bug.
"""

from __future__ import annotations

import numpy as np

from toxdl.eval.metrics import score

# numpy renamed trapz -> trapezoid in 2.0 and deprecated the old name.
# Bind once here so the module works on either version.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

# Below this many retained molecules a subset score is noise, not a measurement.
MIN_RETAINED = 10


def _confidence_order(uncertainty: np.ndarray, seed: int = 0) -> np.ndarray:
    """Indices from most confident to least, ties broken randomly.

    See decision 2 in the module docstring: a stable sort would hand a tied
    signal the test file's own ordering, which on an unshuffled benchmark is
    not neutral.
    """
    u = np.asarray(uncertainty, dtype=float)
    rng = np.random.default_rng(seed)
    jitter = rng.random(len(u))
    # NaN sorts last under lexsort's default, which is what we want: a molecule
    # with no uncertainty estimate is dropped first.
    return np.lexsort((jitter, u))


def coverage_grid(n: int, step: float = 0.02) -> np.ndarray:
    """Coverage levels to evaluate, from the MIN_RETAINED floor up to 1.0."""
    lo = max(MIN_RETAINED / n, step)
    grid = np.arange(1.0, lo - 1e-9, -step)[::-1]
    if grid.size == 0 or grid[-1] < 1.0:
        grid = np.append(grid, 1.0)
    return np.unique(np.clip(grid, 0.0, 1.0))


def risk_coverage_curve(
    risk: np.ndarray,
    uncertainty: np.ndarray,
    coverages: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Mean per-molecule risk among the most confident fraction, per coverage."""
    risk = np.asarray(risk, dtype=float)
    n = len(risk)
    coverages = coverage_grid(n) if coverages is None else np.asarray(coverages)
    order = _confidence_order(uncertainty, seed=seed)

    # The mean risk of the k most confident molecules, for every k at once.
    # Written as a cumulative mean rather than a loop of slice-and-average
    # because the bootstrap in paired_aurc_bootstrap recomputes this thousands
    # of times; the two forms are arithmetically identical.
    cumulative_mean = np.cumsum(risk[order]) / np.arange(1, n + 1)

    kept = np.maximum(np.round(coverages * n).astype(int), 1)
    values = cumulative_mean[kept - 1]

    return {"coverage": coverages, "risk": values, "n_kept": kept}


def aurc(
    risk: np.ndarray,
    uncertainty: np.ndarray,
    coverages: np.ndarray | None = None,
    seed: int = 0,
) -> float:
    """Area under the risk-coverage curve, by trapezoid over the grid.

    Lower is better. Raw and therefore not comparable between tasks -- see
    ``normalised_aurc``.
    """
    curve = risk_coverage_curve(risk, uncertainty, coverages=coverages, seed=seed)
    c, r = curve["coverage"], curve["risk"]
    if len(c) < 2:
        return float(r[0]) if len(r) else float("nan")
    # Divide by the span so the result stays on the scale of a risk rather than
    # shrinking when the coverage floor rises on a small task.
    return float(_trapezoid(r, c) / (c[-1] - c[0]))


def oracle_aurc(
    risk: np.ndarray, coverages: np.ndarray | None = None
) -> float:
    """The best area any uncertainty signal could reach: sort by true risk."""
    risk = np.asarray(risk, dtype=float)
    return aurc(risk, risk, coverages=coverages, seed=0)


def random_aurc(risk: np.ndarray) -> float:
    """The area from ordering molecules at random.

    Analytic rather than simulated: under a random ordering the expected risk
    of the retained set is the overall mean risk at *every* coverage, so the
    curve is flat and its normalised area is that mean.
    """
    return float(np.nanmean(np.asarray(risk, dtype=float)))


def normalised_aurc(
    risk: np.ndarray,
    uncertainty: np.ndarray,
    coverages: np.ndarray | None = None,
    seed: int = 0,
) -> float:
    """Where a signal sits between the oracle (0) and a random ordering (1).

    Negative is impossible by construction; above 1 means the signal is
    actively anti-correlated with error, which is worth knowing and so is not
    clipped away.
    """
    observed = aurc(risk, uncertainty, coverages=coverages, seed=seed)
    best = oracle_aurc(risk, coverages=coverages)
    chance = random_aurc(risk)
    if not np.isfinite(chance - best) or abs(chance - best) < 1e-12:
        return float("nan")
    return float((observed - best) / (chance - best))


def selective_metric_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
    metric: str,
    coverages: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """The official metric recomputed on each retained subset.

    Returns NaN at a coverage where the metric is undefined -- AUROC needs
    both classes present, and discarding the confident molecules first tends to
    strip one class out at low coverage. NaN is the honest entry; a 0.5
    placeholder would flatten the curve and hide the problem.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    coverages = coverage_grid(n) if coverages is None else np.asarray(coverages)
    order = _confidence_order(uncertainty, seed=seed)

    values = np.empty(len(coverages), dtype=float)
    for i, c in enumerate(coverages):
        k = max(int(round(c * n)), 1)
        idx = order[:k]
        yt, yp = y_true[idx], y_pred[idx]
        if metric == "roc-auc" and len(np.unique(yt)) < 2:
            values[i] = np.nan
        else:
            values[i] = score(yt, yp, metric)

    return {"coverage": coverages, "value": values}


def coverage_for_risk_reduction(
    risk: np.ndarray,
    uncertainty: np.ndarray,
    fraction: float = 0.5,
    seed: int = 0,
) -> float:
    """How much coverage buys a given reduction in risk.

    Answers "to halve the error, how many molecules must the model decline?".
    Returns the highest coverage at which the retained risk is at or below
    ``fraction`` of the full-coverage risk, or NaN if no coverage above the
    floor achieves it.
    """
    curve = risk_coverage_curve(risk, uncertainty, seed=seed)
    target = fraction * curve["risk"][-1]
    ok = curve["coverage"][curve["risk"] <= target]
    return float(ok.max()) if ok.size else float("nan")


def brier_score(y_true: np.ndarray, p: np.ndarray) -> float:
    """Mean squared error of a probability. Rewards calibration and accuracy."""
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y_true) ** 2))


def expected_calibration_error(
    y_true: np.ndarray, p: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict]]:
    """ECE plus the per-bin table a reliability diagram is drawn from.

    Equal-width bins over the *confidence* max(p, 1-p), the standard
    formulation. Empty bins contribute nothing and are returned with NaN
    rather than dropped, so the diagram shows where the model never predicts.

    A caveat to state in the report: on 96 DILI molecules, ten bins hold about
    ten molecules each, so a single bin's accuracy moves in steps of 0.1. ECE
    is a noisy statistic at this sample size, and the bootstrap applies to it
    just as it does to AUROC.
    """
    y_true = np.asarray(y_true, dtype=float)
    p = np.asarray(p, dtype=float)

    confidence = np.maximum(p, 1.0 - p)
    predicted = (p >= 0.5).astype(float)
    correct = (predicted == y_true).astype(float)

    # Confidence lives in [0.5, 1.0]; binning the full [0, 1] would leave half
    # the bins structurally empty and make ECE look artificially small.
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    table: list[dict] = []

    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (confidence > lo) & (confidence <= hi) if b else (confidence <= hi)
        count = int(in_bin.sum())
        if count:
            acc = float(correct[in_bin].mean())
            conf = float(confidence[in_bin].mean())
            ece += (count / len(p)) * abs(acc - conf)
        else:
            acc = conf = float("nan")
        table.append(
            {
                "bin_lo": float(lo),
                "bin_hi": float(hi),
                "count": count,
                "accuracy": acc,
                "confidence": conf,
            }
        )

    return float(ece), table


def paired_aurc_bootstrap(
    risk: np.ndarray,
    uncertainty_a: np.ndarray,
    uncertainty_b: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Does signal A order errors better than signal B on this test set?

    The same argument as ``metrics.paired_bootstrap``: both signals rank the
    same molecules, so resampling the test set once and rescoring both on that
    resample cancels out the shared difficulty of the molecules. Without this,
    the claim "ensemble disagreement beats distance to the training set" rests
    on comparing two point estimates on 96 molecules, which the rest of this
    project spends its time arguing against.

    Lower normalised AURC is better, so a *negative* difference means A wins.
    Returns the observed difference, a percentile interval, and whether that
    interval excludes zero.
    """
    risk = np.asarray(risk, dtype=float)
    ua = np.asarray(uncertainty_a, dtype=float)
    ub = np.asarray(uncertainty_b, dtype=float)
    n = len(risk)

    observed = normalised_aurc(risk, ua, seed=seed) - normalised_aurc(
        risk, ub, seed=seed
    )

    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r = risk[idx]
        # A resample whose risk is constant has no orderable error at all, so
        # the normalisation denominator collapses; skip rather than divide.
        if not np.isfinite(r).any() or np.nanstd(r) < 1e-12:
            continue
        d = normalised_aurc(r, ua[idx], seed=seed) - normalised_aurc(
            r, ub[idx], seed=seed
        )
        if np.isfinite(d):
            diffs.append(d)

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
        # Lower normalised AURC is better, hence "< 0" for A winning.
        "p_a_better": float(np.mean(diffs < 0)),
        "significant": bool(lo > 0 or hi < 0),
        "n_boot_used": int(len(diffs)),
    }


def random_null_aurc(
    risk: np.ndarray, n_draws: int = 1000, seed: int = 0
) -> np.ndarray:
    """Normalised AURC for ``n_draws`` uncertainty signals that are pure noise.

    The normalisation puts a random signal at 1.0 *in expectation*, but one
    random ordering of 96 DILI molecules lands anywhere from roughly 0.7 to
    1.3. So "this signal scores 0.9, which is better than chance" is not a
    claim you can make from the point estimate -- it has to beat this null.

    Returns the whole distribution so the caller can take whichever percentile
    it wants to test against. This is the same argument the rest of the
    project makes about AUROC, applied to the project's own new metric.
    """
    risk = np.asarray(risk, dtype=float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_draws, dtype=float)
    for i in range(n_draws):
        out[i] = normalised_aurc(risk, rng.random(len(risk)), seed=seed)
    return out


def retained_composition(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    uncertainty: np.ndarray,
    kind: str,
    coverages: np.ndarray | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """What the retained set is *made of* at each coverage level.

    Exists because of a trap in selective prediction on imbalanced data. On
    hERG, which is 74% positive, abstaining on the least confident molecules
    raises the positive rate of what remains to 90%. AUROC on a set with six
    negatives left is not comparable to AUROC on the full set, and it falls --
    while the error rate on the very same predictions keeps improving.

    Without these two columns the AUROC curve looks like a failure of
    abstention. With them it is visibly a failure of the metric.

    Returns the positive rate and the 0/1 error rate of the retained set;
    both are NaN for regression, where neither is defined.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    coverages = coverage_grid(n) if coverages is None else np.asarray(coverages)
    order = _confidence_order(uncertainty, seed=seed)
    kept = np.maximum(np.round(coverages * n).astype(int), 1)

    if kind != "classification":
        nan = np.full(len(coverages), np.nan)
        return {"positive_rate": nan, "error_rate": nan.copy()}

    y_sorted = y_true[order]
    wrong_sorted = ((y_pred[order] >= 0.5).astype(float) != y_sorted).astype(float)
    counts = np.arange(1, n + 1)
    positive_rate = np.cumsum(y_sorted) / counts
    error_rate = np.cumsum(wrong_sorted) / counts

    return {
        "positive_rate": positive_rate[kept - 1],
        "error_rate": error_rate[kept - 1],
    }
