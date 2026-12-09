"""Make LD50's predicted error bars mean what they say.

Finding 17: the Gaussian head orders molecules by reliability well and states
the magnitude badly -- its 95% intervals cover 76-94% of residuals instead of
95%. Finding 16 is unaffected, because a single multiplicative rescaling of
sigma is monotone and normalised AURC reads only the ordering.

So the fix is one number per model, fitted on the validation split:

    s = sqrt( mean[ ((y - mu) / sigma)^2 ] )

the maximum-likelihood scale under the model's own Gaussian, which forces the
mean squared z-score to 1. Fitted on validation and applied to test, because
fitting it on test would be grading the correction with the answer sheet.

**One subtlety, and it is the same one finding 25 found.** Each seed gets its
own scale. Per member that is monotone, so each member's own nAURC cannot
move -- asserted below. But the ensemble's aleatoric term is
`mean_m[sigma_m^2]` across members with *different* scales, which is not a
monotone transform of the uncalibrated mean. The ensemble signal can therefore
change, and whether it does is measured rather than assumed.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.eval import selective as sel
from toxdl.eval.uncertainty import per_molecule_risk
from toxdl.utils.results import RESULTS_DIR, load_predictions, pred_path

SEEDS = [1, 2, 3, 4, 5]
TASK = "ld50"
MODEL = "gnn-gaussian"
Z95 = 1.959963985  # two-sided 95% normal quantile
IDEAL_MEAN_ABS_Z = np.sqrt(2.0 / np.pi)  # 0.7979, for a standard normal


def coverage(resid: np.ndarray, sigma: np.ndarray, z: float = Z95) -> float:
    return float(np.mean(np.abs(resid) <= z * sigma))


def fit_scale(resid: np.ndarray, sigma: np.ndarray) -> float:
    """MLE multiplicative correction under the model's own Gaussian.

    Matches the second moment: forces mean z^2 to 1. Correct if the residuals
    really are Gaussian, and systematically under-covers at the 95% quantile
    if they are heavier-tailed, because variance is dominated by the bulk
    while coverage is decided in the tail.
    """
    return float(np.sqrt(np.mean((resid / sigma) ** 2)))


def fit_scale_quantile(resid: np.ndarray, sigma: np.ndarray, level: float = 0.95) -> float:
    """Scale that makes the interval cover `level` of the validation residuals.

    Distribution-free: it asks the empirical question directly rather than
    assuming the shape. Reported beside the MLE scale because the gap between
    the two *is* the measurement of how non-Gaussian the residuals are.
    """
    return float(np.quantile(np.abs(resid) / sigma, level) / Z95)


def main() -> None:
    missing = [
        s for s in SEEDS
        if not os.path.exists(pred_path(TASK, MODEL, s, split="valid"))
    ]
    if missing:
        raise SystemExit(
            f"no validation predictions for seeds {missing}.\n"
            f"Run: python scripts/run_gnn.py --head gaussian --tasks {TASK}"
        )

    rows = []
    test_mu, test_sigma_raw, test_sigma_cal, y_test = [], [], [], None

    for seed in SEEDS:
        va = load_predictions(TASK, MODEL, seed, split="valid")
        te = load_predictions(TASK, MODEL, seed)

        v_resid = va["y_true"].to_numpy() - va["y_pred"].to_numpy()
        v_sigma = va["y_sigma"].to_numpy()
        s = fit_scale(v_resid, v_sigma)
        s_q = fit_scale_quantile(v_resid, v_sigma)

        mu = te["y_pred"].to_numpy()
        sigma = te["y_sigma"].to_numpy()
        resid = te["y_true"].to_numpy() - mu

        # Each member's own ordering must be untouched by a positive scale.
        risk = per_molecule_risk(te["y_true"].to_numpy(), mu, "regression")
        naurc_raw = sel.normalised_aurc(risk, sigma**2)
        naurc_cal = sel.normalised_aurc(risk, (s * sigma) ** 2)
        if abs(naurc_raw - naurc_cal) > 1e-12:
            raise AssertionError(
                f"seed {seed}: scaling sigma by {s:.4f} moved nAURC by "
                f"{abs(naurc_raw - naurc_cal):.2e}; a positive scale is "
                "monotone, so either the ordering argument or the code is wrong"
            )

        rows.append({
            "seed": seed,
            "scale": s,
            "valid_coverage_before": coverage(
                va["y_true"].to_numpy() - va["y_pred"].to_numpy(),
                va["y_sigma"].to_numpy(),
            ),
            "test_coverage_before": coverage(resid, sigma),
            "test_coverage_after": coverage(resid, s * sigma),
            "scale_quantile": s_q,
            "test_coverage_after_quantile": coverage(resid, s_q * sigma),
            # Coverage on the split the scale was fitted on. The quantile
            # scale makes this 95% by construction, so any shortfall on test
            # is a transfer gap and not a fitting failure -- which is the
            # distinction the whole exercise turns on.
            "valid_coverage_after_quantile": coverage(v_resid, s_q * v_sigma),
            "test_mean_abs_z_before": float(np.mean(np.abs(resid / sigma))),
            "test_mean_abs_z_after": float(np.mean(np.abs(resid / (s * sigma)))),
            "naurc_before": naurc_raw,
            "naurc_after": naurc_cal,
            "n_valid": len(va),
            "n_test": len(te),
        })

        test_mu.append(mu)
        test_sigma_raw.append(sigma)
        test_sigma_cal.append(s * sigma)
        if y_test is None:
            y_test = te["y_true"].to_numpy()

    frame = pd.DataFrame(rows)
    frame.to_csv(f"{RESULTS_DIR}/sigma_recalibration.csv", index=False)

    pd.set_option("display.width", 220)
    print("================ PER-SEED RECALIBRATION ================")
    print(frame.round(4).to_string(index=False))

    print(
        f"\nmean scale {frame.scale.mean():.3f} "
        f"(>1 means the model understated its own spread)"
    )
    print(
        f"95% interval coverage: "
        f"{frame.test_coverage_before.mean():.1%} -> "
        f"{frame.test_coverage_after.mean():.1%}   (target 95%)"
    )
    print(
        f"mean |z|:              "
        f"{frame.test_mean_abs_z_before.mean():.3f} -> "
        f"{frame.test_mean_abs_z_after.mean():.3f}   "
        f"(ideal {IDEAL_MEAN_ABS_Z:.3f})"
    )
    print(
        f"\nquantile-matched scale {frame.scale_quantile.mean():.3f} "
        f"vs MLE {frame.scale.mean():.3f}"
    )
    print(
        f"95% coverage, quantile-matched: "
        f"{frame.test_coverage_after_quantile.mean():.1%}   (target 95%)"
    )
    print(
        f"  ... but on the split it was FITTED on: "
        f"{frame.valid_coverage_after_quantile.mean():.1%} (95% by construction)"
    )
    gap = (frame.valid_coverage_after_quantile.mean()
           - frame.test_coverage_after_quantile.mean())
    print(
        f"  transfer gap validation -> test: {gap:.1%}. The scale is not "
        f"mis-fitted; it does not carry over."
    )
    excess = frame.scale_quantile.mean() / frame.scale.mean()
    print(
        f"the quantile scale is {excess:.2f}x the MLE scale -- residuals are "
        f"{'heavier-tailed than' if excess > 1.02 else 'consistent with'} "
        f"Gaussian"
    )
    print("per-seed nAURC unchanged to 1e-12, as the monotone argument requires")

    # --- the ensemble, where per-member scales need not be monotone -------
    MU = np.vstack(test_mu)
    ens_mu = MU.mean(axis=0)
    risk = per_molecule_risk(y_test, ens_mu, "regression")

    alea_raw = (np.vstack(test_sigma_raw) ** 2).mean(axis=0)
    alea_cal = (np.vstack(test_sigma_cal) ** 2).mean(axis=0)

    n_raw = sel.normalised_aurc(risk, alea_raw)
    n_cal = sel.normalised_aurc(risk, alea_cal)
    order_changed = not np.array_equal(np.argsort(alea_raw), np.argsort(alea_cal))

    print("\n================ ENSEMBLE ALEATORIC ================")
    print(f"  nAURC uncalibrated : {n_raw:.4f}")
    print(f"  nAURC recalibrated : {n_cal:.4f}")
    print(f"  ordering changed   : {order_changed}")
    print(
        f"  spread of per-seed scales: "
        f"{frame.scale.min():.3f} - {frame.scale.max():.3f}"
    )
    if not order_changed:
        print(
            "  the five scales were close enough that the ensemble ordering "
            "survived; with more varied scales it need not."
        )

    print("\nwritten to results/sigma_recalibration.csv")


if __name__ == "__main__":
    main()
