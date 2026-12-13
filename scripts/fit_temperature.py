"""A temperature fitted on held-out data, not swept across a grid.

    python scripts/fit_temperature.py

Finding 25 settled the *sensitivity* question: sweeping T from 0.1 to 3.0
leaves single-model confidence ranking exactly unchanged (provably -- scaling
is strictly monotone and fixes p = 0.5), and moves ensemble disagreement by up
to 1.337 nAURC, yet confidence still won 9 of 9 contests. What it could not do
was fit T, because the benchmark runs stored no validation predictions.

`herg_karim` does store them, for all three families, on a **1,327-molecule
validation split**. That is 27x DILI's 48 and makes a fitted temperature
meaningful rather than a second source of noise. So this script closes the
last standing objection to findings 10, 25 and 29 -- *"your confidence numbers
come from uncalibrated models"* -- with a real calibration rather than an
argument.

Three things are measured, and the first two are predictions the theory makes
that can falsify the implementation:

  1. **Single-model nAURC must be bit-identical before and after.** If it is
     not, the ranking code is sensitive to something other than the ordering,
     and finding 25's proof does not apply to this code.
  2. **Calibration must actually improve** on test ECE. A fitted temperature
     that makes calibration worse on held-out data means the fit is broken or
     the validation split does not transfer -- the same failure finding 26
     found for sigma, where validation coverage of 95.0% became 91.5% on test.
  3. **Does the confidence-beats-disagreement result survive?** This is the
     one that matters for the report.

One known impurity, stated rather than hidden: XGBoost used this validation
split for early stopping, so for the baseline the fitted T is mildly
optimistic. The two neural families used it only for early stopping of
*training*, which is the same impurity. A fully clean fit needs a third
split; 13,268 molecules could support one, but the protocol being mirrored
from the benchmark does not have one, and introducing it here would make the
scaling numbers non-comparable with findings 1-28.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from toxdl.data.herg_karim import HERG_KARIM
from toxdl.eval.correction import holm, two_sided_p
from toxdl.eval.selective import (
    brier_score,
    expected_calibration_error,
    normalised_aurc,
    paired_aurc_bootstrap,
)
from toxdl.eval.uncertainty import (
    confidence_uncertainty,
    decompose,
    mutual_information,
    per_molecule_risk,
    risk_variants,
)
from toxdl.utils.results import (
    RESULTS_DIR,
    load_member_predictions,
    load_predictions,
    pred_path,
)

SEEDS = [1, 2, 3, 4, 5]
FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]
TASK = HERG_KARIM
N_BOOT = 10000
EPS = 1e-6

# Wide enough to contain any sensible optimum, and bounded away from 0 because
# float64 sigmoid saturates below about T = 0.5 -- finding 25 hit exactly this,
# where up to 68% of predictions became exactly 0 or 1 and the confidence
# ordering collapsed into random tie-breaking.
T_BOUNDS = (0.05, 10.0)


def to_logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def nll(y: np.ndarray, p: np.ndarray) -> float:
    """Mean negative log-likelihood, the standard temperature-fitting objective.

    Chosen over ECE because NLL is a strictly proper scoring rule and is
    smooth in T, whereas ECE is a binned statistic with a flat, jumpy
    landscape that a one-dimensional optimiser can sit anywhere inside.
    """
    p = np.clip(p, EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def fit_temperature(y: np.ndarray, p: np.ndarray) -> tuple[float, bool]:
    """The T minimising validation NLL. Returns (T, hit_boundary).

    A fit that lands on a boundary is reported, not silently accepted: it means
    the optimum is outside the searched range and the returned number is an
    artefact of where the range was cut.
    """
    z = to_logit(p)
    res = minimize_scalar(
        lambda t: nll(y, sigmoid(z / t)), bounds=T_BOUNDS, method="bounded"
    )
    t = float(res.x)
    on_edge = bool(
        abs(t - T_BOUNDS[0]) < 1e-3 or abs(t - T_BOUNDS[1]) < 1e-3
    )
    return t, on_edge


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    families = [
        f for f in FAMILIES
        if all(
            os.path.exists(pred_path(TASK.key, f, s, split=sp))
            for s in SEEDS for sp in ("test", "valid")
        )
    ]
    missing = [f for f in FAMILIES if f not in families]
    if missing:
        print(f"no validation predictions for {missing}; excluded")
    if not families:
        raise SystemExit("no family has both test and validation predictions")
    print(f"families: {families}")

    fit_rows, invariance_rows, contest_rows = [], [], []

    for family in families:
        test = load_member_predictions(TASK.key, family, SEEDS)
        y_test = test["y_true"].to_numpy()
        print(f"\n=== {family} ===")
        print(f"  test n={len(y_test)}")

        temps = {}
        for seed in SEEDS:
            # Each seed's own validation molecules. The protocol moves the
            # train/valid boundary with the seed, so the five validation
            # splits are different molecule sets -- joining them would fit
            # every temperature on the intersection, which is both smaller
            # than any real split and not the data that seed held out.
            vdf = load_predictions(TASK.key, family, seed, split="valid")
            y_valid = vdf["y_true"].to_numpy()
            pv = vdf["y_pred"].to_numpy()
            pt = test[f"seed{seed}"].to_numpy()

            t, on_edge = fit_temperature(y_valid, pv)
            temps[seed] = t

            pv_cal = sigmoid(to_logit(pv) / t)
            pt_cal = sigmoid(to_logit(pt) / t)

            ece_before = expected_calibration_error(y_test, pt)[0]
            ece_after = expected_calibration_error(y_test, pt_cal)[0]

            # Prediction 1: the confidence ordering is unchanged, so nAURC
            # must be identical to the last bit. Tested on error01, the risk
            # variant that is not itself a function of the probability --
            # though note that brier passes too as long as the ruler is held
            # fixed, since the invariance comes from the argsort and not from
            # the choice of variant. What the test can actually detect is
            # therefore narrow: a monotone transform cannot reorder anything,
            # so the only failure mode left is float or clip asymmetry
            # collapsing distinct confidences into ties on one side of the
            # comparison. That is a real failure mode -- it is what produced
            # the 9.8e-03 artefact this reference fixes -- but the check
            # should not be read as evidence for anything wider.
            #
            # The reference is pt put through the SAME round trip at T = 1,
            # not raw pt. to_logit clips at EPS, and clipping is not
            # order-preserving: it collapses every probability below EPS onto
            # one value. Comparing raw pt against a clipped pt_cal therefore
            # compares 2,647 distinct confidences against 2,603, and the extra
            # ties get broken at random -- which shows up as an invariance
            # "failure" that is entirely an artefact of clipping one side.
            # (It is not hypothetical: the GNN puts 1.8% of its predictions
            # below EPS, and that asymmetry alone moved nAURC by up to 0.010.)
            risk = per_molecule_risk(y_test, pt, TASK.kind, variant="error01")
            pt_ref = sigmoid(to_logit(pt))  # T = 1, same clip path
            n_before = normalised_aurc(risk, confidence_uncertainty(pt_ref), seed=0)
            n_after = normalised_aurc(risk, confidence_uncertainty(pt_cal), seed=0)

            # Two distinct numerical hazards, tracked separately.
            # clipped: predictions to_logit pins at +-log((1-EPS)/EPS). These
            #   are tied in both before and after, so they do not break the
            #   invariance test -- but they do mean the stored probabilities
            #   carry less information than their float64 width suggests.
            # sat: float64 sigmoid pinning at exactly 0/1, which destroys the
            #   ordering outright. Finding 25 hit this below T ~ 0.5.
            clipped = float(np.mean((pt <= EPS) | (pt >= 1.0 - EPS)))
            sat = float(np.mean((pt_cal <= 0.0) | (pt_cal >= 1.0)))

            fit_rows.append({
                "family": family, "seed": seed, "temperature": t,
                "hit_boundary": on_edge,
                "nll_valid_before": nll(y_valid, pv),
                "nll_valid_after": nll(y_valid, pv_cal),
                "nll_test_before": nll(y_test, pt),
                "nll_test_after": nll(y_test, pt_cal),
                "ece_test_before": ece_before,
                "ece_test_after": ece_after,
                "brier_test_before": brier_score(y_test, pt),
                "brier_test_after": brier_score(y_test, pt_cal),
                "saturated_fraction": sat,
                "clipped_fraction": clipped,
            })
            invariance_rows.append({
                "family": family, "seed": seed, "temperature": t,
                "naurc_before": n_before, "naurc_after": n_after,
                "abs_change": abs(n_after - n_before),
                "saturated_fraction": sat,
                "clipped_fraction": clipped,
            })
            flag = "  !! BOUNDARY" if on_edge else ""
            print(f"  seed {seed}: T={t:.4f}  "
                  f"test ECE {ece_before:.4f} -> {ece_after:.4f}  "
                  f"NLL {nll(y_test, pt):.4f} -> {nll(y_test, pt_cal):.4f}"
                  f"{flag}")

        # ---- the ensemble, where scaling is NOT monotone -------------------
        # Members are scaled then averaged, and the mean of monotone transforms
        # is not a monotone transform of the mean, so here the ranking can
        # genuinely move. Each member gets its own fitted T, which is the
        # correct per-model calibration rather than one shared T.
        cols = [f"seed{s}" for s in SEEDS]
        P_before = test[cols].to_numpy().T
        P_after = np.vstack([
            sigmoid(to_logit(test[f"seed{s}"].to_numpy()) / temps[s])
            for s in SEEDS
        ])

        for variant in risk_variants(TASK.kind):
            # The ruler stays fixed at the uncalibrated ensemble's risk, so
            # what moves is the signal and not the thing it is measured
            # against. Same discipline as temperature_sensitivity.py.
            mean_before = P_before.mean(axis=0)
            risk = per_molecule_risk(y_test, mean_before, TASK.kind, variant=variant)

            for label, P in (("uncalibrated", P_before), ("calibrated", P_after)):
                dec = decompose(P, TASK.kind)
                sigs = {
                    "confidence_ensemble": confidence_uncertainty(dec["mean"]),
                    "epistemic_var": dec["epistemic"],
                    "epistemic_mi": mutual_information(P),
                }
                for name, u in sigs.items():
                    contest_rows.append({
                        "family": family, "risk_variant": variant,
                        "calibration": label, "signal": name,
                        "naurc": normalised_aurc(risk, u, seed=0),
                    })

            # Prediction 3: does confidence still beat disagreement after a
            # real calibration?
            dec_after = decompose(P_after, TASK.kind)
            res = paired_aurc_bootstrap(
                risk,
                confidence_uncertainty(dec_after["mean"]),
                dec_after["epistemic"],
                n_boot=N_BOOT, seed=0,
            )
            contest_rows.append({
                "family": family, "risk_variant": variant,
                "calibration": "calibrated", "signal": "_paired_conf_vs_disagree",
                "naurc": float("nan"), **res,
            })

    fits = pd.DataFrame(fit_rows)
    inv = pd.DataFrame(invariance_rows)
    contests = pd.DataFrame(contest_rows)

    fits.to_csv(f"{RESULTS_DIR}/temperature_fitted.csv", index=False)
    inv.to_csv(f"{RESULTS_DIR}/temperature_invariance.csv", index=False)
    contests.to_csv(f"{RESULTS_DIR}/temperature_contests.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 60)

    print("\n\n================ FITTED TEMPERATURES ================")
    summary = fits.groupby("family").agg(
        T_mean=("temperature", "mean"),
        T_min=("temperature", "min"),
        T_max=("temperature", "max"),
        boundary_hits=("hit_boundary", "sum"),
        ece_before=("ece_test_before", "mean"),
        ece_after=("ece_test_after", "mean"),
        nll_before=("nll_test_before", "mean"),
        nll_after=("nll_test_after", "mean"),
        brier_before=("brier_test_before", "mean"),
        brier_after=("brier_test_after", "mean"),
        max_saturated=("saturated_fraction", "max"),
        max_clipped=("clipped_fraction", "max"),
    ).reset_index()
    print(summary.round(4).to_string(index=False))

    print("\n--- prediction 1: single-model nAURC invariance ---")
    clean = inv[inv.saturated_fraction == 0.0]
    print(f"{len(clean)} of {len(inv)} fits are free of sigmoid saturation")
    if len(clean):
        worst = clean["abs_change"].max()
        print(f"max |nAURC change| where unsaturated: {worst:.3e}")
        print("PASS -- ordering provably preserved, and the code agrees"
              if worst < 1e-12 else
              f"!! FAIL -- ordering changed by {worst:.3e}; "
              f"the ranking code depends on more than the ordering")
    if len(clean) < len(inv):
        print(f"  {len(inv) - len(clean)} fits saturate; invariance not "
              f"testable there (ties broken at random)")

    print("\n--- prediction 2: did calibration help on test? ---")
    for _, r in summary.iterrows():
        d_ece = r["ece_after"] - r["ece_before"]
        d_nll = r["nll_after"] - r["nll_before"]
        verdict = "better" if d_ece < 0 else "WORSE"
        print(f"  {r['family']:<16} T={r['T_mean']:.3f}  "
              f"ECE {r['ece_before']:.4f} -> {r['ece_after']:.4f} "
              f"({d_ece:+.4f}, {verdict})  NLL {d_nll:+.4f}")

    print("\n--- prediction 3: confidence vs disagreement, after calibration ---")
    paired = contests[contests.signal == "_paired_conf_vs_disagree"].copy()
    if len(paired):
        n_used = int(paired["n_boot_used"].min())
        paired["p_raw"] = two_sided_p(paired["p_a_better"].to_numpy(), n_used)
        reject, adjusted = holm(paired["p_raw"].to_numpy())
        paired["p_holm"] = adjusted
        paired["survives"] = reject
        # diff = nAURC(confidence) - nAURC(disagreement); lower is better,
        # so a negative diff means confidence wins.
        print(f"confidence better in {int((paired['diff'] < 0).sum())}/"
              f"{len(paired)} contests, {int(reject.sum())} surviving Holm")
        print(paired[["family", "risk_variant", "diff", "lo", "hi",
                      "p_raw", "p_holm", "survives"]]
              .round(4).to_string(index=False))
        paired.to_csv(f"{RESULTS_DIR}/temperature_contest_paired.csv", index=False)

    print("\n--- what calibration did to each signal's nAURC ---")
    pivot = contests[contests.signal != "_paired_conf_vs_disagree"].pivot_table(
        index=["family", "risk_variant", "signal"],
        columns="calibration", values="naurc",
    ).reset_index()
    if {"calibrated", "uncalibrated"} <= set(pivot.columns):
        pivot["change"] = pivot["calibrated"] - pivot["uncalibrated"]
    print(pivot.round(4).to_string(index=False))

    print(f"\nwritten to {RESULTS_DIR}/temperature_fitted.csv, "
          f"temperature_invariance.csv, temperature_contests.csv")


if __name__ == "__main__":
    main()
