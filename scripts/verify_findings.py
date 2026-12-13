"""Check that the numbers quoted in FINDINGS.md still match the stored results.

    python scripts/verify_findings.py

This exists because the project already shipped one silent inconsistency.
`multiple_testing.csv` had been generated against an earlier
`uncertainty_paired.csv` and then committed alongside the newer source file
without being re-run, so two effect sizes and a survivor count in finding 24
were quietly wrong for a week. Nothing failed; nothing warned; the numbers
simply disagreed with the files they were supposedly read from.

A results document that is written by hand from CSVs will drift from them.
The only defence is to re-derive the comparison, which is what this does.
It trains nothing and reads only `results/*.csv`.

Exit status is 1 if anything disagrees, so it can be wired into CI or run
before submitting anything that quotes these numbers.
"""

from __future__ import annotations

import sys

import pandas as pd

from toxdl.utils.results import RESULTS_DIR

# (label, file, locator, column, quoted value, tolerance)
# Tolerance is 5e-4 by default: the findings quote four decimal places, so
# anything within half a unit of the last place is a rounding difference and
# anything larger is a real disagreement.
TOL = 5e-4


class Checker:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.n = 0

    def check(self, label: str, got: float, quoted: float, tol: float = TOL) -> None:
        self.n += 1
        if abs(got - quoted) > tol:
            self.failures.append(
                f"{label}: FINDINGS.md quotes {quoted}, results give {got:.6f}"
            )
            print(f"  FAIL {label}: quoted {quoted}, actual {got:.6f}")
        else:
            print(f"  ok   {label}: {got:.4f}")


def main() -> None:
    c = Checker()

    # ---- finding 29: the architecture verdict ------------------------------
    print("\nfinding 29 -- the scaling check")
    sc = pd.read_csv(f"{RESULTS_DIR}/scaling_scores.csv").set_index("model")
    c.check("baseline ensemble AUROC", sc.loc["morgan+xgboost", "ensemble"], 0.8583)
    c.check("GNN ensemble AUROC", sc.loc["gnn", "ensemble"], 0.8581)
    c.check("ChemBERTa ensemble AUROC", sc.loc["chemberta", "ensemble"], 0.8220)
    c.check("baseline single mean", sc.loc["morgan+xgboost", "single_mean"], 0.8533)
    c.check("GNN single mean", sc.loc["gnn", "single_mean"], 0.8402)
    c.check("ChemBERTa single mean", sc.loc["chemberta", "single_mean"], 0.8153)
    c.check("narrowest ensemble CI width", sc["ens_ci_width"].min(), 0.0280)
    c.check("n_test", float(sc["n_test"].iloc[0]), 2654.0, tol=0.5)

    paired = pd.read_csv(f"{RESULTS_DIR}/scaling_paired.csv")
    ens = paired[paired.seed == -1]

    def pair(a: str, b: str) -> pd.Series:
        hit = ens[(ens.model_a == a) & (ens.model_b == b)]
        assert len(hit) == 1, f"expected exactly one row for {a} vs {b}"
        return hit.iloc[0]

    r = pair("morgan+xgboost", "gnn")
    c.check("baseline - GNN difference", r["diff"], 0.0002)
    c.check("  its CI lower bound", r["lo"], -0.0091, tol=1e-3)
    c.check("  its CI upper bound", r["hi"], 0.0095, tol=1e-3)
    r = pair("morgan+xgboost", "chemberta")
    c.check("baseline - ChemBERTa difference", r["diff"], 0.0362)
    c.check("  its Holm-adjusted p", r["p_holm"], 0.0012)
    r = pair("gnn", "chemberta")
    c.check("GNN - ChemBERTa difference", r["diff"], 0.0361)

    # ---- finding 30: abstention at scale -----------------------------------
    print("\nfinding 30 -- abstention at 2,654 molecules")
    sig = pd.read_csv(f"{RESULTS_DIR}/scaling_signals.csv")
    base = sig[(sig.ensemble == "morgan+xgboost")
               & (sig.risk_variant == "error01")].set_index("signal")
    c.check("error rate, full coverage",
            base.loc["confidence_ensemble", "error_rate_full"], 0.2272)
    c.check("error rate, 50% coverage",
            base.loc["confidence_ensemble", "error_rate_at_50"], 0.0980)
    c.check("AUROC, 50% coverage",
            base.loc["confidence_ensemble", "auroc_at_50"], 0.9365)
    c.check("retained positive rate, 50%",
            base.loc["confidence_ensemble", "positive_rate_at_50"], 0.4506)
    c.check("chance bar (5th pct of 1000)",
            base["null_p5"].iloc[0], 0.9362, tol=2e-3)

    # Confidence must be the best signal in every panel -- finding 30's
    # headline is "8 of 8", and a silent change here would invalidate it.
    panels = sig.groupby(["ensemble", "risk_variant"])
    wins = sum(
        1 for _, g in panels
        if g.loc[g["naurc"].idxmin(), "signal"] == "confidence_ensemble"
    )
    c.check("panels where confidence ranks first", float(wins),
            float(len(panels)), tol=0.5)

    cal = pd.read_csv(f"{RESULTS_DIR}/scaling_calibration.csv").set_index("ensemble")
    c.check("cross-family ensemble AUROC",
            cal.loc["all-families-scaling", "auroc"], 0.8655)
    c.check("ChemBERTa ECE", cal.loc["chemberta", "ece"], 0.1155)
    c.check("baseline ECE", cal.loc["morgan+xgboost", "ece"], 0.0269)

    r = pair("all-families", "morgan+xgboost")
    c.check("cross-family - baseline", r["diff"], 0.0073)
    c.check("  its Holm-adjusted p", r["p_holm"], 0.0468)

    # ---- finding 31: the fitted temperature --------------------------------
    print("\nfinding 31 -- a temperature fitted on held-out data")
    fit = pd.read_csv(f"{RESULTS_DIR}/temperature_fitted.csv")
    g = fit.groupby("family").mean(numeric_only=True)
    c.check("baseline fitted T", g.loc["morgan+xgboost", "temperature"], 0.8677)
    c.check("GNN fitted T", g.loc["gnn", "temperature"], 1.7985)
    c.check("ChemBERTa fitted T", g.loc["chemberta", "temperature"], 1.8335)
    c.check("baseline ECE after (worse)",
            g.loc["morgan+xgboost", "ece_test_after"], 0.0582)
    c.check("GNN ECE after", g.loc["gnn", "ece_test_after"], 0.0604)
    c.check("ChemBERTa ECE after", g.loc["chemberta", "ece_test_after"], 0.0565)
    c.check("fits that hit a search boundary",
            float(fit["hit_boundary"].sum()), 0.0, tol=0.5)

    inv = pd.read_csv(f"{RESULTS_DIR}/temperature_invariance.csv")
    # The proof says this is exactly zero. A non-zero value means either the
    # ranking code depends on more than the ordering, or a numerical guard is
    # being applied to one side of the comparison and not the other.
    c.check("max |nAURC change| under scaling",
            inv["abs_change"].max(), 0.0, tol=1e-12)

    # ---- finding 24: the number that was stale -----------------------------
    print("\nfinding 24 -- multiple-testing survivors")
    mt = pd.read_csv(f"{RESULTS_DIR}/multiple_testing.csv")
    strict = mt[mt.family.str.startswith("uncertainty: every contest")]
    c.check("strict uncertainty family size", float(len(strict)), 153.0, tol=0.5)
    c.check("  significant uncorrected", float(strict["significant"].sum()), 71.0,
            tol=0.5)
    c.check("  surviving Holm", float(strict["survives"].sum()), 52.0, tol=0.5)
    for name, want in [
        ("architecture: 3 families pairwise, 4 tasks", 2),
        ("checkpoint: ChemBERTa MLM vs MTR, 4 tasks", 0),
        ("multi-task vs matched control, 4 tasks", 2),
    ]:
        block = mt[mt.family == name]
        if len(block):
            c.check(f"  {name[:34]} survivors",
                    float(block["survives"].sum()), float(want), tol=0.5)

    # ---- finding 32: replication on three high-power benchmarks ------------
    print("\nfinding 32 -- replication on cyp2d6 / cyp3a4 / cyp2c9")
    hp = pd.read_csv(f"{RESULTS_DIR}/highpower_scores.csv")
    hp_i = hp.set_index(["task", "model"])
    for task, n in [("cyp3a4", 2463), ("cyp2c9", 2413), ("cyp2d6", 2620)]:
        c.check(f"{task} n_test",
                float(hp[hp.task == task]["n_test"].iloc[0]), float(n), tol=0.5)
    for task, model, want in [
        ("cyp3a4", "morgan+xgboost", 0.8994), ("cyp3a4", "gnn", 0.9050),
        ("cyp3a4", "chemberta", 0.8747), ("cyp3a4", "all-families", 0.9069),
        ("cyp2c9", "morgan+xgboost", 0.8938), ("cyp2c9", "gnn", 0.8917),
        ("cyp2c9", "chemberta", 0.8786), ("cyp2c9", "all-families", 0.8999),
        ("cyp2d6", "morgan+xgboost", 0.8765), ("cyp2d6", "gnn", 0.8872),
        ("cyp2d6", "chemberta", 0.8609), ("cyp2d6", "all-families", 0.8958),
    ]:
        c.check(f"{task} {model} ensemble", hp_i.loc[(task, model), "ensemble"], want)

    hpp = pd.read_csv(f"{RESULTS_DIR}/highpower_paired.csv")
    arch = hpp[hpp.family == "architecture pairs"]
    ties = arch[arch.model_b == "gnn"]
    # The headline of finding 32: fingerprints and the GNN tie on all three.
    c.check("baseline-vs-GNN contrasts that stay unresolved",
            float((~ties.survives).sum()), float(len(ties)), tol=0.5)
    chem = arch[arch.model_b == "chemberta"]
    c.check("ChemBERTa resolvably worse contrasts",
            float((chem.survives & (chem["diff"] > 0)).sum()), 5.0, tol=0.5)
    cross = hpp[hpp.family.str.startswith("cross-family")]
    c.check("cross-family ensemble wins",
            float((cross.survives & (cross["diff"] > 0)).sum()), 7.0, tol=0.5)

    # ---- the safety constraint ---------------------------------------------
    print("\nthe contamination guard")
    # Not a quoted number but an invariant: no molecule may appear in both the
    # herg_karim training pool and its own test split. If this ever fails,
    # every number above is inflated.
    from toxdl.data.herg_karim import load_task
    from toxdl.data.standardize import assert_no_leakage

    train, valid, test = load_task(1)
    leaked = assert_no_leakage(train, test) + assert_no_leakage(valid, test)
    c.check("molecules in both train/valid and test", float(leaked), 0.0, tol=0.5)

    print(f"\n{c.n - len(c.failures)} of {c.n} checks pass")
    if c.failures:
        print("\nDISAGREEMENTS:")
        for f in c.failures:
            print(f"  - {f}")
        print("\nEither the results were regenerated and FINDINGS.md needs "
              "updating, or something upstream changed silently.")
        sys.exit(1)
    print("FINDINGS.md agrees with results/.")


if __name__ == "__main__":
    main()
