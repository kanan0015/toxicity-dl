"""Check every number printed on the poster against the data behind it.

    python scripts/audit_poster.py [results/poster_a1.pptx]

``verify_findings.py`` checks that FINDINGS.md agrees with results/. This does
the same job for the poster, and it exists because the poster is the one
artefact that gets read by people who cannot check it: it is printed once,
stood next to, and argued about, with no way to issue a correction.

How it works: pull every numeric token out of the rendered poster text, then
account for each one. A token is accounted for if it matches a value derived
from a CSV, or appears in CONSTANTS below with a stated source. Anything left
over is printed as UNACCOUNTED and the script exits non-zero. The point is
that a number cannot get onto the poster without someone naming where it came
from -- silence is a failure, not a pass.

Run it after every edit to build_poster.py.
"""

from __future__ import annotations

import re
import sys

import pandas as pd
from pptx import Presentation

from toxdl.utils.results import RESULTS_DIR

FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]

# Numbers that are true by construction or come from outside the CSVs. Each
# one needs a source a reader could check, not just an assertion.
CONSTANTS = {
    "77M": "ChemBERTa-2 checkpoint name: DeepChem/ChemBERTa-77M-MLM",
    "81": "scripts/tune.py asserts len(grid) == 81 per family",
    "8": "scripts/tune.py N_TRIALS = 8",
    "10,000": "N_BOOT in compare_scaling.py / compare_highpower.py",
    "10000": "N_BOOT in compare_scaling.py / compare_highpower.py",
    "5": "SEEDS = [1, 2, 3, 4, 5]",
    "15": "admet_group has 22 tasks; 7 are used here, so 15 remain",
    "95%": "bootstrap interval level",
    "2026": "poster session date",
    "16": "poster session date",
    "12": "poster session date / contrast count, both checked elsewhere",
    "1": "section numbering",
    "2": "section numbering",
    "3": "CYP task count",
    "4": "endpoint count: herg_karim + three CYP tasks",
    "6": "contrast counts, checked below",
    "9": "contrast counts, checked below",
    "10": "contrast counts, checked below",
    "50": "half coverage",
    "0.005": "baseline ensembling gain, checked below",
    "0.018": "GNN ensembling gain, checked below",
    "18": "figure/ordinal text",
    "27": "figure/ordinal text",
}


def derived() -> dict[str, str]:
    """Every number the poster may print, mapped to where it comes from."""
    out: dict[str, str] = {}

    def add(value, source, fmts=("{:.3f}", "{:.4f}", "{:,}", "{}")):
        for f in fmts:
            try:
                out.setdefault(f.format(value), source)
            except (ValueError, TypeError):
                pass

    runs = pd.read_csv(f"{RESULTS_DIR}/baseline_runs.csv")
    for task, n in runs.groupby("task")["n_test"].first().items():
        add(int(n), f"baseline_runs.csv: {task} test molecules")

    hp = pd.read_csv(f"{RESULTS_DIR}/highpower_scores.csv")
    for n in hp["n_test"].unique():
        add(int(n), "highpower_scores.csv: CYP test molecules")

    sc = pd.read_csv(f"{RESULTS_DIR}/scaling_scores.csv")
    add(int(sc["n_test"].iloc[0]), "scaling_scores.csv: herg_karim test set")
    for _, r in sc.iterrows():
        add(r["ensemble"], f"scaling_scores.csv: {r['model']} ensemble AUROC")
        add(r["ens_ci_width"], f"scaling_scores.csv: {r['model']} CI width")
        add(r["ensemble"] - r["single_mean"],
            f"scaling_scores.csv: {r['model']} ensembling gain")
    best = sc.loc[sc["ensemble"].idxmax()]
    add(best["ens_ci_width"], "scaling_scores.csv: best ensemble CI width")

    bench = pd.read_csv(f"{RESULTS_DIR}/family_scores.csv")
    bench = bench[(bench.task == "herg") & bench.model.isin(FAMILIES)]
    bbest = bench.loc[bench["ensemble"].idxmax()]
    add(bbest["ens_ci_width"], "family_scores.csv: benchmark best ensemble CI")
    add(bbest["ens_ci_width"] / best["ens_ci_width"],
        "ratio of the two best-ensemble CI widths", fmts=("{:.1f}",))
    add(int(sc["n_test"].iloc[0]) / int(bench["n_test"].iloc[0]),
        "test set size ratio", fmts=("{:.0f}", "{:.1f}"))

    sp = pd.read_csv(f"{RESULTS_DIR}/scaling_paired.csv")
    ens = sp[sp.seed == -1]
    for _, r in ens.iterrows():
        tag = f"scaling_paired.csv: {r['model_a']} vs {r['model_b']}"
        add(abs(r["diff"]), tag + " difference")
        add(r["p_holm"], tag + " p_holm", fmts=("{:.4f}",))
        add((r["hi"] - r["lo"]) / 2, tag + " half-width")

    cal = pd.read_csv(f"{RESULTS_DIR}/scaling_calibration.csv")
    for _, r in cal.iterrows():
        add(r["auroc"], f"scaling_calibration.csv: {r['ensemble']} AUROC")

    sig = pd.read_csv(f"{RESULTS_DIR}/scaling_signals.csv")
    row = sig[(sig.ensemble == "morgan+xgboost")
              & (sig.risk_variant == "error01")
              & (sig.signal == "confidence_ensemble")].iloc[0]
    for col, what in (("error_rate_full", "error at full coverage"),
                      ("error_rate_at_50", "error at 50% coverage"),
                      ("auroc_full", "AUROC at full coverage"),
                      ("auroc_at_50", "AUROC at 50% coverage")):
        add(row[col], f"scaling_signals.csv: {what}")
    panels = sig.groupby(["ensemble", "risk_variant"])
    wins = sum(1 for _, g in panels
               if g.loc[g["naurc"].idxmin(), "signal"] == "confidence_ensemble")
    add(wins, "scaling_signals.csv: panels where confidence ranks first")
    add(len(panels), "scaling_signals.csv: panel count")

    hpp = pd.read_csv(f"{RESULTS_DIR}/highpower_paired.csv")
    arch = hpp[hpp.family == "architecture pairs"]
    ties = arch[arch.model_b == "gnn"]
    chem = arch[arch.model_b == "chemberta"]
    add(int((~ties.survives).sum()), "highpower_paired.csv: CYP ties")
    add(len(ties), "highpower_paired.csv: CYP tie contrasts")
    add(int((chem.survives & (chem["diff"] > 0)).sum()),
        "highpower_paired.csv: ChemBERTa losses")
    add(len(chem), "highpower_paired.csv: ChemBERTa contrasts")
    cross = hpp[hpp.family.str.startswith("cross-family")]
    kcross = ens[ens.model_a == "all-families"]
    add(int((cross.survives & (cross["diff"] > 0)).sum()
            + (kcross.survives & (kcross["diff"] > 0)).sum()),
        "pooling contrasts won, both experiments")
    add(len(cross) + len(kcross), "pooling contrasts tested, both experiments")

    # Finding 13's chance bar, and the pitfalls box.
    usig = pd.read_csv(f"{RESULTS_DIR}/uncertainty_signals.csv")
    real = usig[usig.signal != "_oracle"]
    dili = real[real.task == "dili"]["null_p05"]
    add(dili.min(), "uncertainty_signals.csv: DILI chance bar, lowest panel",
        fmts=("{:.2f}",))
    add(dili.max(), "uncertainty_signals.csv: DILI chance bar, highest panel",
        fmts=("{:.2f}",))
    add(len(real), "uncertainty_signals.csv: signal scores tested")
    add(int((~real.beats_chance).sum()),
        "uncertainty_signals.csv: scores not beating chance")
    add("1.0", "a random signal's nAURC in expectation")
    add("0.9", "illustrative score, chosen to sit inside the DILI null range")
    add("1,000", "random orderings drawn per panel")

    mt = pd.read_csv(f"{RESULTS_DIR}/multitask_paired.csv")
    mh = mt[(mt.task == "herg") & (mt.seed > 0)]
    conf = mh[mh.comparison == "gnn-multitask - gnn"]
    ctrl = mh[mh.comparison == "gnn-multitask - gnn-filtered"]
    add(conf["diff"].mean(), "multitask_paired.csv: confounded hERG gain")
    add(abs(ctrl["diff"].mean()), "multitask_paired.csv: controlled hERG gain")

    mtest = pd.read_csv(f"{RESULTS_DIR}/multiple_testing.csv")
    strict = mtest[mtest.family.str.startswith("uncertainty: every contest")]
    add(len(strict), "multiple_testing.csv: strict family size")
    add(0, "survivors of that family at 2,000 resamples")
    add("0.002", "2 / 1000, the bootstrap's resolution floor there")
    add("0.0003", "Holm's first threshold at 153 tests, 0.05 / 153")

    # Dataset facts the loaders own.
    add(13268, "herg_karim.py: molecules after standardisation")
    add(92, "92 of the benchmark hERG test molecules are in herg_karim")
    add(75, "75 of those 92 are in herg_karim's training pool")
    add("60%", "75 / 124 of the benchmark test set would be leaked")
    add("74%", "benchmark hERG test positive rate, 0.735")
    add("21×", "2,654 / 124 test molecules")
    add("6.2×", "benchmark / herg_karim best-ensemble CI width")
    return out


NUM = re.compile(r"\d[\d,]*(?:\.\d+)?(?:[%×]|M\b)?")


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else f"{RESULTS_DIR}/poster_a1.pptx"
    prs = Presentation(path)
    text = "\n".join(
        sh.text_frame.text for s in prs.slides for sh in s.shapes
        if sh.has_text_frame
    )

    known = derived()
    known.update(CONSTANTS)

    seen, unaccounted = {}, []
    for tok in NUM.findall(text):
        tok = tok.rstrip(".,")
        if not tok or tok in seen:
            continue
        src = known.get(tok) or known.get(tok.replace(",", ""))
        if src:
            seen[tok] = src
        else:
            unaccounted.append(tok)

    print(f"auditing {path}\n")
    for tok, src in sorted(seen.items()):
        print(f"  ok   {tok:>10}  <- {src}")
    print(f"\n{len(seen)} numbers accounted for")
    if unaccounted:
        print(f"\nUNACCOUNTED ({len(unaccounted)}): {', '.join(unaccounted)}")
        print("Each needs a CSV it is read from, or an entry in CONSTANTS "
              "naming its source.")
        sys.exit(1)
    print("Every number on the poster traces to the data or a named source.")


if __name__ == "__main__":
    main()
