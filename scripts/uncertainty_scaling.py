"""Does the abstention result survive a test set 21x larger?

    python scripts/uncertainty_scaling.py

The architecture half of the project got its resolution from herg_karim
(finding 29). The uncertainty half needs the same treatment, and arguably
needs it more, because normalised AURC was the one metric whose own null
distribution was embarrassingly wide: a *pure noise* ordering of 96 molecules
scores anywhere from 0.7 to 1.3 (`selective.random_null_aurc`). Every claim
of the form "this signal scores 0.9, better than chance" was therefore made
against a chance bar too wide to be useful, which is why finding 10 had to
test against the 5th percentile of 1000 random orderings rather than 1.0.

At 2,654 molecules that null should collapse towards 1.0, and the signal
contest becomes decidable. Two specific questions:

  1. Does **confidence still beat ensemble disagreement**? It won 9 of 9
     contests on the benchmark (findings 10, 25), which is the project's most
     counter-intuitive result and the one a poster visitor is most likely to
     challenge.
  2. Does **abstention actually work** at a sample size where the
     risk-coverage curve is not mostly noise?

Deliberately a separate script from run_uncertainty.py. That script is wired
to the four benchmark tasks and a 3x4 figure grid, and it carries an explicit
warning against redefining ensemble names that findings 9-17 quote exact
numbers for. Reusing its *functions* -- all of which live in the package -- is
safe; widening its loop is not.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.data.herg_karim import HERG_KARIM, load_task
from toxdl.eval.correction import holm, two_sided_p
from toxdl.eval.metrics import score
from toxdl.eval.selective import (
    brier_score,
    coverage_for_risk_reduction,
    coverage_grid,
    expected_calibration_error,
    normalised_aurc,
    paired_aurc_bootstrap,
    random_null_aurc,
    retained_composition,
    risk_coverage_curve,
    selective_metric_curve,
)
from toxdl.eval.uncertainty import (
    confidence_uncertainty,
    decompose,
    mutual_information,
    per_molecule_risk,
    risk_variants,
    tanimoto_distance_to_train,
    training_pool,
)
from toxdl.utils.results import RESULTS_DIR, load_member_predictions, pred_path

SEEDS = [1, 2, 3, 4, 5]
FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]
TASK = HERG_KARIM
N_BOOT = 10000
N_NULL_DRAWS = 1000

# The contenders in the signal contest, in the same order run_uncertainty uses
# so the pair list is comparable between the two experiments.
CONTENDERS = [
    "confidence_ensemble",
    "epistemic_var",
    "epistemic_mi",
    "distance_to_train",
    "aleatoric",
]

# Benchmark figures for the printed side-by-side, from findings 10 and 13.
# Never fed into a test.
BENCH_NULL_SPREAD = "0.70-1.30 on 96 molecules"


def pooled_training_molecules() -> tuple[list[str], bool]:
    """The molecules the ensemble collectively trained on, plus a stability check.

    Same verification as run_uncertainty.py: the split protocol claims the test
    set is fixed and only the train/valid boundary moves, so train+valid must
    be the same molecule set at every seed. If that were false, "distance to
    training data" would mean something different for each member and the
    no-model baseline would be ill-defined.
    """
    pools = []
    for seed in SEEDS:
        train, valid, _ = load_task(seed)
        pools.append(
            training_pool(
                train["smiles_canonical"].tolist(),
                valid["smiles_canonical"].tolist(),
            )
        )
    stable = all(set(p) == set(pools[0]) for p in pools[1:])
    return pools[0], stable


def signals_for(P: np.ndarray, distance: np.ndarray) -> dict[str, np.ndarray]:
    """Every uncertainty signal under test. Identical definitions to run_uncertainty.

    Higher means less trustworthy for all of them, so the selective-prediction
    code orders them all the same way.
    """
    dec = decompose(P, TASK.kind)
    return {
        "epistemic_var": dec["epistemic"],
        "epistemic_mi": mutual_information(P),
        "aleatoric": dec["aleatoric"],
        "confidence_ensemble": confidence_uncertainty(dec["mean"]),
        "confidence_single": confidence_uncertainty(P[0]),
        "distance_to_train": distance,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n-boot", type=int, default=N_BOOT,
        help="paired bootstrap resamples. Lower values are for smoke-testing "
             "only: the p-value floor is 2/n_boot, and with ~80 tests Holm "
             "needs 0.05/80 = 6.3e-4, so anything below ~3200 makes the "
             "correction fail by arithmetic rather than by evidence.",
    )
    parser.add_argument("--n-null", type=int, default=N_NULL_DRAWS)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    families = [
        f for f in FAMILIES
        if all(os.path.exists(pred_path(TASK.key, f, s)) for s in SEEDS)
    ]
    if not families:
        raise SystemExit("no family has all 5 seeds; run run_scaling.py first")
    print(f"families: {families}")

    wide = {f: load_member_predictions(TASK.key, f, SEEDS) for f in families}
    common = wide[families[0]].index
    for f in families[1:]:
        common = common.intersection(wide[f].index)
    wide = {f: w.loc[common] for f, w in wide.items()}

    y = wide[families[0]]["y_true"].to_numpy()
    for f in families[1:]:
        assert np.allclose(y, wide[f]["y_true"].to_numpy()), f"{f}: labels differ"
    test_smiles = list(common)

    print(f"\n=== {TASK.key}: {len(y)} test molecules, "
          f"positive rate {y.mean():.3f} ===")

    pool, stable = pooled_training_molecules()
    print(f"training pool {len(pool)} molecules, seed-invariant: {stable}")
    if not stable:
        print("  !! pool differs between seeds -- distance baseline is ill-defined")

    distance = tanimoto_distance_to_train(test_smiles, pool, k=1)
    print(f"nearest-neighbour distance to train: "
          f"median {np.nanmedian(distance):.3f}, max {np.nanmax(distance):.3f}")

    cols = [f"seed{s}" for s in SEEDS]
    ensembles = {f: wide[f][cols].to_numpy().T for f in families}
    # Every family's members pooled: 15 members spanning three inductive
    # biases. Under its own name, so nothing here can be confused with
    # finding 11's "both-families" on the benchmark.
    ensembles["all-families-scaling"] = np.vstack(
        [ensembles[f] for f in families]
    )

    # One shared coverage grid, so a column position means the same coverage
    # in every table below and the "at 50%" lookup is exact rather than a
    # nearest-match on floats.
    grid = coverage_grid(len(y))
    half = int(np.argmin(np.abs(grid - 0.5)))
    print(f"coverage grid: {len(grid)} levels from {grid[0]:.3f} to "
          f"{grid[-1]:.3f}; 50% slot = {grid[half]:.3f}")

    signal_rows, paired_rows, curve_rows, calib_rows = [], [], [], []

    for name, P in ensembles.items():
        mean_p = P.mean(axis=0)
        signals = signals_for(P, distance)

        ece = expected_calibration_error(y, mean_p)[0]
        calib_rows.append({
            "ensemble": name,
            "n_members": P.shape[0],
            "auroc": float(score(y, mean_p, TASK.metric)),
            "brier": brier_score(y, mean_p),
            "ece": ece,
            "n_test": len(y),
        })

        for variant in risk_variants(TASK.kind):
            risk = per_molecule_risk(y, mean_p, TASK.kind, variant=variant)

            # The chance bar, recomputed rather than assumed to be 1.0. This
            # is the number the whole script exists to shrink.
            null = random_null_aurc(risk, n_draws=args.n_null, seed=0)
            bar = float(np.percentile(null, 5))
            print(f"\n--- {name} / {variant} ---")
            print(f"random-ordering null: 5th pct {bar:.4f}, "
                  f"median {np.median(null):.4f}, "
                  f"95th pct {np.percentile(null, 95):.4f}   "
                  f"(benchmark: {BENCH_NULL_SPREAD})")

            for sig, u in signals.items():
                naurc = normalised_aurc(risk, u, coverages=grid, seed=0)
                cov = coverage_for_risk_reduction(risk, u, fraction=0.5, seed=0)

                rc = risk_coverage_curve(risk, u, coverages=grid, seed=0)
                mc = selective_metric_curve(
                    y, mean_p, u, TASK.metric, coverages=grid, seed=0
                )
                comp = retained_composition(
                    y, mean_p, u, TASK.kind, coverages=grid, seed=0
                )

                signal_rows.append({
                    "ensemble": name, "risk_variant": variant, "signal": sig,
                    "naurc": naurc,
                    "null_p5": bar,
                    "beats_chance": bool(naurc < bar),
                    "coverage_for_half_risk": cov,
                    "risk_full": float(rc["risk"][-1]),
                    "risk_at_50": float(rc["risk"][half]),
                    "auroc_full": float(mc["value"][-1]),
                    "auroc_at_50": float(mc["value"][half]),
                    "error_rate_full": float(comp["error_rate"][-1]),
                    "error_rate_at_50": float(comp["error_rate"][half]),
                    "positive_rate_full": float(comp["positive_rate"][-1]),
                    "positive_rate_at_50": float(comp["positive_rate"][half]),
                    "n_test": len(y),
                })

                for c, r, m, er, pr in zip(
                    grid, rc["risk"], mc["value"],
                    comp["error_rate"], comp["positive_rate"],
                ):
                    curve_rows.append({
                        "ensemble": name, "risk_variant": variant, "signal": sig,
                        "coverage": float(c), "risk": float(r),
                        "metric_value": float(m),
                        "error_rate": float(er), "positive_rate": float(pr),
                    })

            ranked = sorted(
                ((r["signal"], r["naurc"]) for r in signal_rows
                 if r["ensemble"] == name and r["risk_variant"] == variant),
                key=lambda t: t[1],
            )
            for sig, v in ranked:
                print(f"  {sig:<22} nAURC={v:.4f}  "
                      f"{'beats chance' if v < bar else 'NOT above chance'}")

            # ---- the contest, every pair of contenders ---------------------
            for i, a in enumerate(CONTENDERS):
                for b in CONTENDERS[i + 1:]:
                    res = paired_aurc_bootstrap(
                        risk, signals[a], signals[b], n_boot=args.n_boot, seed=0
                    )
                    paired_rows.append({
                        "ensemble": name, "risk_variant": variant,
                        "signal_a": a, "signal_b": b, **res,
                    })

    signals_df = pd.DataFrame(signal_rows)
    paired = pd.DataFrame(paired_rows)
    curves = pd.DataFrame(curve_rows)
    calib = pd.DataFrame(calib_rows)

    # ---- correction over the signal contests -------------------------------
    # One pre-specified family: every pair of contenders, on every ensemble and
    # risk variant. Declared as one family rather than split per ensemble,
    # because the ensembles share molecules and share members, so splitting
    # would understate the multiplicity.
    n_used = int(paired["n_boot_used"].min())
    paired["p_raw"] = two_sided_p(paired["p_a_better"].to_numpy(), n_used)
    reject, adjusted = holm(paired["p_raw"].to_numpy())
    paired["p_holm"] = adjusted
    paired["survives"] = reject

    signals_df.to_csv(f"{RESULTS_DIR}/scaling_signals.csv", index=False)
    paired.to_csv(f"{RESULTS_DIR}/scaling_signal_paired.csv", index=False)
    curves.to_csv(f"{RESULTS_DIR}/scaling_curves.csv", index=False)
    calib.to_csv(f"{RESULTS_DIR}/scaling_calibration.csv", index=False)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 60)

    print("\n\n================ CALIBRATION ================")
    print(calib.round(4).to_string(index=False))

    print("\n\n================ SIGNAL CONTESTS ================")
    floor = 2.0 / n_used
    print(f"{len(paired)} tests | resamples used (min) {n_used} | "
          f"p floor {floor:.2g} | Holm first threshold "
          f"{0.05 / len(paired):.2g}")
    if 0.05 / len(paired) < floor:
        print("  !! UNTESTABLE AT THIS RESOLUTION -- raise n_boot")
    print(f"uncorrected significant: {int(paired['significant'].sum())} | "
          f"survives Holm: {int(reject.sum())}")
    show = ["ensemble", "risk_variant", "signal_a", "signal_b",
            "diff", "lo", "hi", "p_raw", "p_holm", "survives"]
    print(paired[show].round(4).to_string(index=False))

    # ---- the two headline questions ---------------------------------------
    print("\n\n================ VERDICT ================")

    cvd = paired[(paired.signal_a == "confidence_ensemble")
                 & (paired.signal_b == "epistemic_var")]
    # diff = nAURC(a) - nAURC(b), and lower nAURC is better, so diff < 0
    # means confidence wins.
    print(f"confidence vs ensemble disagreement: confidence better in "
          f"{int((cvd['diff'] < 0).sum())}/{len(cvd)} contests, "
          f"{int(cvd['survives'].sum())} surviving Holm")

    print("\nchance bar (5th pct of 1000 random orderings):")
    for variant in signals_df["risk_variant"].unique():
        bars = signals_df[signals_df.risk_variant == variant]["null_p5"]
        print(f"  {variant}: {bars.min():.4f} to {bars.max():.4f}   "
              f"(benchmark: {BENCH_NULL_SPREAD})")

    print("\nbest signal per ensemble and risk variant:")
    best = signals_df.loc[
        signals_df.groupby(["ensemble", "risk_variant"])["naurc"].idxmin()
    ]
    print(best[["ensemble", "risk_variant", "signal", "naurc", "null_p5",
                "beats_chance", "coverage_for_half_risk",
                "error_rate_full", "error_rate_at_50",
                "auroc_full", "auroc_at_50", "positive_rate_at_50"]]
          .round(4).to_string(index=False))

    print(f"\nwritten to {RESULTS_DIR}/scaling_signals.csv, "
          f"scaling_signal_paired.csv, scaling_curves.csv, "
          f"scaling_calibration.csv")


if __name__ == "__main__":
    main()
