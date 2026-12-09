"""Can calibration change how well a confidence signal ranks mistakes?

Finding 14 left this open. Most of it is settled on paper, and the paper part
is worth stating because it saves an experiment.

**For a single model, no — provably.** Temperature scaling maps a logit z to
z/T with T > 0. On probabilities that is a strictly increasing map fixing
p = 0.5, so |p - 0.5| is a strictly increasing function of itself and the
confidence *ordering* of molecules is identical. Normalised AURC depends only
on that ordering. The same argument retired sigma recalibration in finding 17.

**For an ensemble, it can.** Members are scaled and then averaged, and the
mean of monotone transforms is not a monotone transform of the mean. Scaling
pulls under-confident members toward 0.5 faster than confident ones, which
reorders the ensemble average. Member variance -- the disagreement signal --
changes for the same reason.

So the open question is only about ensembles, and this script answers it as a
*sensitivity* analysis rather than a point estimate: a temperature fitted on a
validation split would need validation predictions, which the stored runs do
not have. Sweeping T across a range wider than any fitted value is a stronger
answer for the purpose anyway -- if the ranking barely moves anywhere in the
range, no fitted T can move it either.

The ruler is held fixed. Signals are recomputed at each T, but the risk vector
stays the one from T = 1, so the measurement is of the signal changing and not
of the ruler changing underneath it.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.data.tdc_loader import TASKS
from toxdl.eval import selective as sel
from toxdl.eval.uncertainty import confidence_uncertainty, decompose, per_molecule_risk
from toxdl.utils.results import RESULTS_DIR, load_member_predictions, pred_path

SEEDS = [1, 2, 3, 4, 5]
FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]

# Wider than any temperature a validation fit would plausibly return. T < 1
# sharpens (more confident), T > 1 softens.
TEMPERATURES = [0.1, 0.2, 0.33, 0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
"""Extended below 0.5 after every optimum landed on that boundary, which
would have understated the effect. The small-T limit is meaningful rather than
pathological: as T -> 0 each member's probability goes to a hard 0/1 vote and
the member variance becomes the fraction of the ensemble that disagrees."""


EPS = 1e-6


def to_logit(p: np.ndarray) -> np.ndarray:
    """Recover logits from stored probabilities.

    Clipped, because a stored probability of exactly 0 or 1 has an infinite
    logit and would propagate NaN through every temperature.
    """
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []

    for key, task in TASKS.items():
        if task.kind != "classification":
            continue

        families = [
            f for f in FAMILIES
            if all(os.path.exists(pred_path(key, f, s)) for s in SEEDS)
        ]
        print(f"\n=== {key} ===")

        for family in families:
            wide = load_member_predictions(key, family, SEEDS)
            y = wide["y_true"].to_numpy()
            cols = [f"seed{s}" for s in SEEDS]
            P = wide[cols].to_numpy().T          # (members, molecules)
            Z = to_logit(P)

            # The fixed ruler: per-molecule 0/1 error of the uncalibrated
            # ensemble. Finding 12's uncoupled risk, so confidence is not
            # being graded on its own answer.
            base_mean = P.mean(axis=0)
            risk = per_molecule_risk(y, base_mean, task.kind, variant="error01")
            base_decision = (base_mean >= 0.5).astype(int)

            for T in TEMPERATURES:
                P_T = sigmoid(Z / T)
                dec = decompose(P_T, task.kind)
                mean_T = dec["mean"]

                conf = confidence_uncertainty(mean_T)
                epi = dec["epistemic"]

                flips = int((((mean_T >= 0.5).astype(int)) != base_decision).sum())

                # Saturation diagnostic. At small T the scaled logit exceeds
                # what float64 can represent inside a sigmoid, so members land
                # on exactly 0.0 or 1.0. Every such molecule gets confidence
                # exactly 0 and ties with the rest, and a tie is broken at
                # random -- so a signal that looks excellent at T = 0.1 may be
                # reporting the tiebreak rather than the model. Counting
                # distinct values is the cheapest way to see it.
                saturated = float(np.mean((P_T <= 0.0) | (P_T >= 1.0)))
                n_distinct = int(len(np.unique(np.round(conf, 12))))

                rows.append({
                    "task": key,
                    "family": family,
                    "temperature": T,
                    "scope": "ensemble",
                    "naurc_confidence": sel.normalised_aurc(risk, conf),
                    "naurc_epistemic": sel.normalised_aurc(risk, epi),
                    "brier": sel.brier_score(y, mean_T),
                    "ece": sel.expected_calibration_error(y, mean_T)[0],
                    "decision_flips": flips,
                    "saturated_fraction": saturated,
                    "distinct_confidence_values": n_distinct,
                    "n_test": len(y),
                })

                # The control: one member, where the proof says the confidence
                # nAURC must be bit-identical at every temperature.
                p1 = P_T[0]
                rows.append({
                    "task": key,
                    "family": family,
                    "temperature": T,
                    "scope": "single",
                    "naurc_confidence": sel.normalised_aurc(
                        risk, confidence_uncertainty(p1)
                    ),
                    "naurc_epistemic": float("nan"),
                    "brier": sel.brier_score(y, p1),
                    "ece": sel.expected_calibration_error(y, p1)[0],
                    "decision_flips": int(
                        (((p1 >= 0.5).astype(int)) != (P[0] >= 0.5).astype(int)).sum()
                    ),
                    "saturated_fraction": float(np.mean((p1 <= 0.0) | (p1 >= 1.0))),
                    "distinct_confidence_values": int(
                        len(np.unique(np.round(confidence_uncertainty(p1), 12)))
                    ),
                    "n_test": len(y),
                })

    frame = pd.DataFrame(rows)
    frame.to_csv(f"{RESULTS_DIR}/temperature_sensitivity.csv", index=False)

    pd.set_option("display.width", 220)

    # --- the proof, checked numerically ----------------------------------
    single = frame[frame.scope == "single"]
    print("\n================ SINGLE MODEL: the invariance ================")

    # The proof is about exact arithmetic. Test it only where float64 can
    # represent the result -- and report the boundary rather than hiding it,
    # because the saturated regime is where the ensemble numbers get
    # interesting and least trustworthy at the same time.
    clean = single[single.saturated_fraction == 0.0]
    dirty = single[single.saturated_fraction > 0.0]

    spread = clean.groupby(["task", "family"])["naurc_confidence"].agg(
        lambda v: float(np.nanmax(v) - np.nanmin(v))
    )
    worst = float(spread.max())
    # A temperature counts as clean only when NO model saturates there.
    # Taking temperatures where *some* model is clean would have printed a
    # list that contradicted the saturation warning below it.
    sat_by_temp = single.groupby("temperature")["saturated_fraction"].max()
    temps_clean = sorted(sat_by_temp[sat_by_temp == 0.0].index)
    print(f"temperatures where no model saturates: {temps_clean}")
    print(f"max nAURC spread there, per model: {worst:.2e}")
    if worst > 1e-12:
        raise AssertionError(
            f"single-model confidence nAURC moved by {worst:.2e} under a "
            "monotone transform in the unsaturated range -- the ordering "
            "argument or the code is wrong"
        )
    print("exactly zero: temperature cannot change a single model's ranking.")

    if len(dirty):
        print(
            f"\n!! below T={min(temps_clean)} float64 saturates the sigmoid for "
            f"at least one model: "
            f"up to {dirty.saturated_fraction.max():.0%} of predictions become "
            f"exactly 0 or 1, collapsing confidence to as few as "
            f"{int(dirty.distinct_confidence_values.min())} distinct values.\n"
            f"   nAURC there is partly reporting the random tiebreak, not the "
            f"signal. Treat small-T rows as a limit, not a result."
        )

    # --- the part that is not settled on paper ---------------------------
    ens = frame[frame.scope == "ensemble"]
    print("\n================ ENSEMBLE: how much does it move? ================")
    for signal in ("naurc_confidence", "naurc_epistemic"):
        piv = ens.pivot_table(index=["task", "family"], columns="temperature",
                              values=signal)
        rng = (piv.max(axis=1) - piv.min(axis=1)).rename("range")
        print(f"\n--- {signal} ---")
        print(pd.concat([piv[[0.5, 1.0, 2.0, 3.0]], rng], axis=1).round(4).to_string())

    print("\n================ TIE DIAGNOSTIC (small T) ================")
    tie = ens[ens.saturated_fraction > 0][
        ["task", "family", "temperature", "saturated_fraction",
         "distinct_confidence_values", "naurc_epistemic"]
    ]
    if len(tie):
        print(tie.round(4).to_string(index=False))
    else:
        print("no saturation at any temperature in the grid")

    print("\n================ CALIBRATION vs RANKING ================")
    for (task, family), g in ens.groupby(["task", "family"]):
        g = g.sort_values("temperature")
        best = g.loc[g.ece.idxmin()]
        at1 = g[g.temperature == 1.0].iloc[0]
        print(
            f"  {task:<5} {family:<15} ECE {at1.ece:.4f} (T=1) -> "
            f"{best.ece:.4f} (T={best.temperature})   "
            f"confidence nAURC {at1.naurc_confidence:.4f} -> "
            f"{best.naurc_confidence:.4f}   flips={int(best.decision_flips)}"
        )

    print("\nwritten to results/temperature_sensitivity.csv")


if __name__ == "__main__":
    main()
