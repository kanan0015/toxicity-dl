"""Does finding 29 replicate on three independent, well-powered benchmarks?

    python scripts/compare_highpower.py

Finding 29 showed that the four-task null result was a measurement failure:
on `herg_karim`, with 2,654 test molecules instead of 124, the fingerprint
baseline and the GNN are genuinely equivalent and ChemBERTa-2 is genuinely
worse. The obvious objection is that this rests on **one endpoint and one
dataset we went and fetched ourselves** -- that we found a dataset where the
story works.

This closes that. `cyp2d6_veith`, `cyp3a4_veith` and `cyp2c9_veith` carry
2,413-2,620 test molecules each and live in the *same* `admet_group` the
project has used throughout: canonical splits, published leaderboards,
nothing imported and nothing to guard against. Each one independently has the
resolution that hERG and DILI lack.

Three things make this a real replication rather than three more numbers:

  1. Nothing about the models changes. Same constructors, same TrainConfig,
     same batch-size rule, same five seeds, same metric, same bootstrap.
  2. The three endpoints are different proteins, so a result that holds on
     all three is not a property of one assay.
  3. The predictions were made before this script existed, so the comparison
     cannot be tuned to the answer.

**These are CYP450 inhibition -- a drug-drug-interaction safety endpoint, not
toxicity.** That is a genuine difference from hERG/Ames/DILI/LD50 and it is
why they are reported as a generalisation check and never pooled into the
four-task headline. It also makes the test *harder*, not easier: if the same
ordering of architectures appears on a different kind of endpoint, the claim
is about molecular property prediction rather than about toxicity.

Reads results/preds/ and trains nothing.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.data.tdc_loader import HIGH_POWER_TASKS
from toxdl.eval.correction import ALPHA, holm, resolution_floor, two_sided_p
from toxdl.eval.metrics import bootstrap_ci, paired_bootstrap, score
from toxdl.utils.results import RESULTS_DIR, load_member_predictions, pred_path

SEEDS = [1, 2, 3, 4, 5]
FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]
N_BOOT = 10000

# What finding 29 found on herg_karim, for the replication check. Quoted for
# the printed comparison only; never fed into a test.
HERG_KARIM = {
    ("morgan+xgboost", "gnn"): 0.0002,
    ("morgan+xgboost", "chemberta"): 0.0362,
    ("gnn", "chemberta"): 0.0361,
}


def available(task_key: str, model: str) -> bool:
    return all(os.path.exists(pred_path(task_key, model, s)) for s in SEEDS)


def main() -> None:
    cols = [f"seed{s}" for s in SEEDS]
    score_rows, arch_rows, cross_rows = [], [], []

    for key, task in HIGH_POWER_TASKS.items():
        families = [f for f in FAMILIES if available(key, f)]
        if len(families) < 2:
            print(f"{key}: fewer than two families have all 5 seeds; skipped")
            continue

        wide = {f: load_member_predictions(key, f, SEEDS) for f in families}
        common = wide[families[0]].index
        for f in families[1:]:
            common = common.intersection(wide[f].index)
        wide = {f: w.loc[common] for f, w in wide.items()}

        y = wide[families[0]]["y_true"].to_numpy()
        for f in families[1:]:
            assert np.allclose(y, wide[f]["y_true"].to_numpy()), f"{key}: labels differ"

        # Columns are seeds, so the seed ensemble is a mean along axis 1.
        ens = {f: wide[f][cols].to_numpy().mean(axis=1) for f in families}
        members = np.vstack([wide[f][cols].to_numpy().T for f in families])
        assert members.shape == (len(families) * len(SEEDS), len(y))
        cross = members.mean(axis=0)

        print(f"\n=== {key}  n={len(y)}  positive rate {y.mean():.3f} ===")

        for f in families:
            singles = [score(y, wide[f][c].to_numpy(), task.metric) for c in cols]
            lo, hi, width = bootstrap_ci(y, ens[f], task.metric, seed=0)
            score_rows.append({
                "task": key, "model": f, "metric": task.metric,
                "single_mean": float(np.mean(singles)),
                "single_std": float(np.std(singles, ddof=1)),
                "ensemble": float(score(y, ens[f], task.metric)),
                "ens_ci_lo": lo, "ens_ci_hi": hi, "ens_ci_width": width,
                "n_test": len(y),
            })
        c_lo, c_hi, c_w = bootstrap_ci(y, cross, task.metric, seed=0)
        score_rows.append({
            "task": key, "model": "all-families", "metric": task.metric,
            "single_mean": float("nan"), "single_std": float("nan"),
            "ensemble": float(score(y, cross, task.metric)),
            "ens_ci_lo": c_lo, "ens_ci_hi": c_hi, "ens_ci_width": c_w,
            "n_test": len(y),
        })

        for i, a in enumerate(families):
            for b in families[i + 1:]:
                res = paired_bootstrap(
                    y, ens[a], ens[b], metric=task.metric,
                    higher_is_better=task.higher_is_better, n_boot=N_BOOT, seed=0,
                )
                arch_rows.append({"task": key, "model_a": a, "model_b": b, **res})

        for f in families:
            res = paired_bootstrap(
                y, cross, ens[f], metric=task.metric,
                higher_is_better=task.higher_is_better, n_boot=N_BOOT, seed=0,
            )
            cross_rows.append({"task": key, "model_a": "all-families",
                               "model_b": f, **res})

    if not arch_rows:
        raise SystemExit("no task had enough families; run the runners first")

    scores = pd.DataFrame(score_rows)
    scores.to_csv(f"{RESULTS_DIR}/highpower_scores.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    print("\n\n================ PER FAMILY ================")
    print(scores.round(4).to_string(index=False))

    # Two pre-specified families of tests, corrected separately because they
    # answer two different questions. Pooling them would let the ensembling
    # question inflate the correction on the architecture question, which is
    # the one this script exists to answer. compare_scaling.py declares its
    # families by the same rule, on the same design.
    #
    # The split is a judgement call, so the stricter reading -- all 18 tests
    # as one family -- is computed below and written to the same CSV. One
    # conclusion depends on which convention is used, and saying so is
    # cheaper than defending the convention.
    out = []
    for name, rows in (("architecture pairs", arch_rows),
                       ("cross-family ensemble vs each single family", cross_rows)):
        blk = pd.DataFrame(rows).reset_index(drop=True)
        blk["p_raw"] = two_sided_p(blk["p_a_better"].to_numpy(), N_BOOT)
        reject, adj = holm(blk["p_raw"].to_numpy())
        blk["p_holm"] = adj
        blk["survives"] = reject
        blk["family"] = name
        testable, thresh, floor = resolution_floor(len(blk), N_BOOT)
        blk["testable"] = testable

        print(f"\n\n================ {name.upper()} ================")
        print(f"{len(blk)} tests | uncorrected significant: "
              f"{int(blk['significant'].sum())} | survives Holm: {int(reject.sum())}")
        if not testable:
            print(f"  !! UNTESTABLE: Holm needs p <= {thresh:.2g}, floor {floor:.2g}")
        print(blk[["task", "model_a", "model_b", "diff", "lo", "hi",
                   "p_raw", "p_holm", "survives"]].round(4).to_string(index=False))
        out.append(blk)

    paired = pd.concat(out, ignore_index=True)

    # ---- the stricter reading: all 18 tests as one family ------------------
    pool_reject, pool_adj = holm(paired["p_raw"].to_numpy())
    paired["p_holm_pooled"] = pool_adj
    paired["survives_pooled"] = pool_reject

    print("\n\n================ STRICTER READING: ALL "
          f"{len(paired)} TESTS POOLED ================")
    print(f"survives Holm: split-by-question {int(paired.survives.sum())}, "
          f"pooled {int(pool_reject.sum())}")
    flipped = paired[paired.survives.astype(bool) != pool_reject]
    if len(flipped):
        print(f"  !! {len(flipped)} conclusion(s) depend on the family "
              f"boundary:")
        for _, r in flipped.iterrows():
            print(f"     {r.task} {r.model_a} vs {r.model_b}: "
                  f"split p_holm={r.p_holm:.4f} -> "
                  f"pooled p_holm={r.p_holm_pooled:.4f}")
    else:
        print("  every conclusion survives under both conventions.")

    paired.to_csv(f"{RESULTS_DIR}/highpower_paired.csv", index=False)

    # ---- the replication verdict -------------------------------------------
    arch = paired[paired.family == "architecture pairs"]
    print("\n\n================ DOES FINDING 29 REPLICATE? ================")
    print(f"{'task':8} {'contrast':34} {'here':>9} {'herg_karim':>11}  verdict")
    for _, r in arch.iterrows():
        quoted = HERG_KARIM.get((r.model_a, r.model_b), float("nan"))
        if r.model_b == "chemberta":
            expect = "ChemBERTa worse"
            agrees = bool(r["diff"] > 0 and r["survives"])
        else:
            expect = "baseline ~ GNN (tie)"
            agrees = not bool(r["survives"])
        print(f"{r.task:8} {r.model_a + ' - ' + r.model_b:34} "
              f"{r['diff']:>+9.4f} {quoted:>+11.4f}  "
              f"{'REPLICATES' if agrees else 'differs'} ({expect})")

    ties = arch[(arch.model_b == "gnn")]
    chem = arch[(arch.model_b == "chemberta")]
    print(f"\nbaseline-vs-GNN ties (no resolvable difference): "
          f"{int((~ties.survives).sum())}/{len(ties)} tasks")
    print(f"ChemBERTa resolvably worse than both others:      "
          f"{int((chem.survives & (chem['diff'] > 0)).sum())}/{len(chem)} contrasts")

    cross_blk = paired[paired.family.str.startswith("cross-family")]
    print(f"cross-family ensemble beats a single family:      "
          f"{int((cross_blk.survives & (cross_blk['diff'] > 0)).sum())}/"
          f"{len(cross_blk)} contrasts")

    print(f"\nalpha={ALPHA}, n_boot={N_BOOT}")
    print(f"written to {RESULTS_DIR}/highpower_scores.csv and highpower_paired.csv")


if __name__ == "__main__":
    main()
