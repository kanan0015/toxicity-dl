"""Holm-Bonferroni across the comparisons this project actually claims.

Every `significant` flag written so far means one thing: a single 95% paired
bootstrap interval excluded zero. With four tasks and, by now, six model pairs
plus a shelf of uncertainty-signal contests, some of those flags are what you
would expect from noise alone. A poster that prints them uncorrected is
claiming more than it measured.

**Two decisions that make this honest rather than decorative.**

*The p-value.* A percentile bootstrap gives an achieved significance level,
not an exact p. Two-sided, that is `2 * min(f, 1-f)` where f is the fraction
of resamples favouring A. It is floored at `2/n_boot`: with 2000 resamples a
p-value below 0.001 is unmeasurable, so it is reported as a bound, not as 0.

*The family.* Correction only means something against a family fixed before
looking. The families below are the questions the report asks, one correction
each, and the architecture and checkpoint tests are **also** corrected jointly
as one 24-test family -- because the MTR run was launched after seeing MLM's
results, which is exactly the forking path that makes a per-family correction
too generous. A claim that survives the joint correction needs no excuse.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.utils.results import RESULTS_DIR

ALPHA = 0.05
N_BOOT = 2000       # paired_bootstrap default, for the model comparisons
N_BOOT_AURC = 1000  # run_uncertainty's N_BOOT, for the signal contests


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


def report(name: str, frame: pd.DataFrame, label_cols: list[str], n_boot: int) -> pd.DataFrame:
    """Correct one pre-specified family and print it."""
    frame = frame.copy().reset_index(drop=True)
    frame["p_raw"] = two_sided_p(frame["p_a_better"].to_numpy(), n_boot)
    reject, adjusted = holm(frame["p_raw"].to_numpy())
    frame["p_holm"] = adjusted
    frame["survives"] = reject
    frame["family"] = name

    n_before = int(frame["significant"].sum())
    n_after = int(reject.sum())

    print(f"\n=== {name} ===")
    print(f"{len(frame)} tests | uncorrected significant: {n_before} | "
          f"survives Holm: {n_after}")

    # The check that stops "0 survive" being read as "no effect". A percentile
    # bootstrap cannot report a p below 2/n_boot, so if Holm's first threshold
    # sits under that floor, every test fails correction by arithmetic alone --
    # whatever the effect size. Silence here would be the most misleading
    # possible output of this script.
    floor = 2.0 / n_boot
    first_threshold = ALPHA / max(len(frame), 1)
    frame["testable"] = first_threshold >= floor
    if first_threshold < floor:
        print(
            f"  !! UNTESTABLE AT THIS RESOLUTION: Holm needs p <= "
            f"{first_threshold:.2g} for a first rejection, but {n_boot} "
            f"resamples cannot report below {floor:.2g}.\n"
            f"     Nothing here can survive regardless of effect size. "
            f"Raise n_boot or narrow the family -- do NOT read this as a "
            f"negative result."
        )

    show = frame[label_cols + ["diff", "p_raw", "p_holm", "significant", "survives"]]
    print(show.round(4).to_string(index=False))

    lost = frame[frame["significant"] & ~frame["survives"]]
    if len(lost):
        print(f"  !! {len(lost)} claim(s) do NOT survive correction:")
        for _, r in lost.iterrows():
            labels = "  ".join(str(r[c]) for c in label_cols)
            print(f"     {labels}   raw p={r['p_raw']:.4f} -> Holm {r['p_holm']:.4f}")

    return frame


def main() -> None:
    out = []

    # --- family 1+2: the architecture comparison, ensembles only ----------
    path = f"{RESULTS_DIR}/family_paired.csv"
    if os.path.exists(path):
        fam = pd.read_csv(path)
        ens = fam[fam.seed == -1].copy()

        core = ens[~ens.model_a.str.contains("mtr") & ~ens.model_b.str.contains("mtr")]
        out.append(report(
            "architecture: 3 families pairwise, 4 tasks",
            core, ["task", "model_a", "model_b"], N_BOOT,
        ))

        ckpt = ens[
            ((ens.model_a == "chemberta") & (ens.model_b == "chemberta-mtr"))
            | ((ens.model_a == "chemberta-mtr") & (ens.model_b == "chemberta"))
        ]
        if len(ckpt):
            out.append(report(
                "checkpoint: ChemBERTa MLM vs MTR, 4 tasks",
                ckpt, ["task", "model_a", "model_b"], N_BOOT,
            ))

        # The joint correction. MTR was run after seeing MLM's numbers, so the
        # per-family correction above is the generous reading and this is the
        # defensible one.
        out.append(report(
            "JOINT: every model pair x every task (the strict reading)",
            ens, ["task", "model_a", "model_b"], N_BOOT,
        ))

    # --- family 3: multi-task, clean contrast only ------------------------
    path = f"{RESULTS_DIR}/multitask_paired.csv"
    if os.path.exists(path):
        mt = pd.read_csv(path)
        clean = mt[(mt.seed == -1) & (~mt.confounded)]
        if len(clean):
            out.append(report(
                "multi-task vs matched control, 4 tasks",
                clean, ["task", "reference"], N_BOOT,
            ))

    # --- family 4: uncertainty, one family per claim ----------------------
    # Correcting all 153 contests as one family answers a question the report
    # never asks. These are the two the report does ask.
    path = f"{RESULTS_DIR}/uncertainty_paired.csv"
    if os.path.exists(path):
        unc = pd.read_csv(path).dropna(subset=["p_a_better"])
        n_boot_unc = int(unc["n_boot_used"].min()) if "n_boot_used" in unc else N_BOOT_AURC
        cols = ["task", "ensemble", "risk_variant", "signal_a", "signal_b"]

        pair = {"epistemic_var", "confidence_ensemble"}
        f10 = unc[unc.apply(lambda r: {r.signal_a, r.signal_b} == pair, axis=1)]
        if len(f10):
            out.append(report(
                "finding 10: ensemble disagreement vs plain confidence",
                f10, cols, n_boot_unc,
            ))

        f16 = unc[(unc.ensemble == "gnn-gaussian")
                  & ((unc.signal_a == "aleatoric") | (unc.signal_b == "aleatoric"))]
        if len(f16):
            out.append(report(
                "finding 16: LD50 predicted noise vs its alternatives",
                f16, cols, n_boot_unc,
            ))

        out.append(report(
            "uncertainty: every contest (the strict reading)",
            unc, cols, n_boot_unc,
        ))

    if not out:
        raise SystemExit("no paired result files found")

    combined = pd.concat(out, ignore_index=True)
    combined.to_csv(f"{RESULTS_DIR}/multiple_testing.csv", index=False)

    print("\n\n================ WHAT SURVIVES ================")
    for name, grp in combined.groupby("family", sort=False):
        before, after = int(grp["significant"].sum()), int(grp["survives"].sum())
        if not bool(grp["testable"].iloc[0]):
            verdict = "UNTESTABLE at this n_boot"
        elif before == after:
            verdict = "unchanged"
        else:
            verdict = f"{before - after} lost"
        print(f"  {name:<52} {before:>3} -> {after:<3}  ({verdict})")

    print("\nwritten to results/multiple_testing.csv")


if __name__ == "__main__":
    main()
