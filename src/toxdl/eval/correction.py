"""Multiple-testing correction, and the resolution floor that limits it.

Lives in the package rather than in the script that first needed it, because
two analyses now apply the same correction -- the benchmark's 153 pre-specified
tests and the hERG scaling check -- and two copies of a correction is how two
analyses end up quietly disagreeing about what counts as significant.
"""

from __future__ import annotations

import numpy as np

ALPHA = 0.05


def two_sided_p(p_a_better: np.ndarray, n_boot: int) -> np.ndarray:
    """Bootstrap achieved significance level, floored at the resolution limit."""
    f = np.asarray(p_a_better, dtype=float)
    p = 2.0 * np.minimum(f, 1.0 - f)
    return np.clip(p, 2.0 / n_boot, 1.0)


def holm(p: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, np.ndarray]:
    """Holm-Bonferroni step-down. Returns (reject, adjusted_p).

    Uniformly more powerful than plain Bonferroni at the same family-wise
    error rate, and it needs no independence assumption -- which matters here,
    because the comparisons share test molecules and share models, so their
    errors are heavily correlated and anything assuming independence would be
    wrong in an unknown direction.
    """
    p = np.asarray(p, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)

    order = np.argsort(p)
    ranked = p[order]

    # Adjusted p: running maximum of (m - i) * p_(i), so adjusted p-values are
    # monotone non-decreasing. Without the running max a later, larger raw p
    # could receive a smaller adjusted p, which is incoherent.
    adjusted_sorted = np.maximum.accumulate(
        np.minimum((m - np.arange(m)) * ranked, 1.0)
    )

    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted

    reject = adjusted <= alpha
    return reject, adjusted


def resolution_floor(n_tests: int, n_boot: int, alpha: float = ALPHA) -> tuple[bool, float, float]:
    """Can a family of this size be tested at all at this bootstrap resolution?

    Returns (testable, first_threshold, floor). A percentile bootstrap cannot
    report a p below ``2 / n_boot``, so if Holm's first threshold sits under
    that floor, every test in the family fails correction by arithmetic alone,
    whatever the effect size. Reporting "0 survive" without this check is the
    most misleading output either correction script can produce.
    """
    floor = 2.0 / n_boot
    first_threshold = alpha / max(n_tests, 1)
    return bool(first_threshold >= floor), float(first_threshold), float(floor)
