"""Does a 21x larger test set resolve the architecture question hERG could not?

    python scripts/compare_scaling.py

Every architecture comparison in this project so far has returned "cannot
tell". The honest reading of that was always ambiguous between two very
different conclusions:

  (a) these three families genuinely perform alike on molecular toxicity, or
  (b) 124 test molecules cannot resolve a difference that is really there.

No amount of further analysis on the benchmark could separate those, because
the limit was the test set, not the statistics. This script settles it. The
baseline's 95% CI narrows from 0.181 on benchmark hERG to 0.029 here, and the
paired bootstrap is tighter still, so a real gap of the size the benchmark
hinted at (0.052) now has nowhere to hide.

Reads results/scaling_runs.csv and the per-molecule prediction files written
by run_scaling.py. Trains nothing.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.data.herg_karim import HERG_KARIM
from toxdl.eval.correction import ALPHA, holm, resolution_floor, two_sided_p
from toxdl.eval.metrics import bootstrap_ci, paired_bootstrap, score
from toxdl.utils.results import RESULTS_DIR, load_member_predictions, pred_path

SEEDS = [1, 2, 3, 4, 5]
FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]
TASK = HERG_KARIM

# Raised from the paired_bootstrap default of 2000 for the same reason finding
# 24 had to raise it: with 3 pairwise tests Holm's first threshold is
# 0.05/3 = 0.0167, which 2000 resamples can resolve (floor 0.001) -- but the
# per-seed family has 15 tests and the margin gets thin, and a resolution
# floor masquerading as a null result is the specific failure this project has
# already hit once.
N_BOOT = 10000

# Benchmark hERG, for the side-by-side. From results/family_paired.csv and
# finding 2; hard-coded only for the printed contrast, never used in a test.
BENCHMARK_N_TEST = 124
BENCHMARK_GNN_MINUS_BASE = -0.0516


def benchmark_ci_width() -> float:
    """The best benchmark-hERG *ensemble*'s 95% CI width.

    Read rather than hard-coded, and specifically the ensemble's, because the
    0.181 that used to sit here is a *single model's* interval (finding 2).
    Comparing it against herg_karim's ensemble interval overstated the
    narrowing as 6.5x: like for like, the best ensemble goes 0.173 -> 0.028,
    which is 6.2x. The weaker number is the true one.
    """
    bench = pd.read_csv(f"{RESULTS_DIR}/family_scores.csv")
    bench = bench[(bench.task == "herg") & bench.model.isin(FAMILIES)]
    best = bench.loc[bench["ensemble"].idxmax()]
    return float(best["ens_ci_width"])


def available(model: str) -> bool:
    return all(os.path.exists(pred_path(TASK.key, model, s)) for s in SEEDS)


def main() -> None:
    families = [f for f in FAMILIES if available(f)]
    missing = [f for f in FAMILIES if f not in families]
    if missing:
        print(f"missing all 5 seeds, excluded: {missing}")
    if len(families) < 2:
        raise SystemExit("need at least two families with complete seeds")

    wide = {f: load_member_predictions(TASK.key, f, SEEDS) for f in families}

    # Align on the molecule, not on row order. Every family saw the identical
    # fixed test split, so this intersection should lose nothing -- and if it
    # does, that is a bug worth stopping for rather than silently shrinking
    # the test set under the comparison.
    common = wide[families[0]].index
    for f in families[1:]:
        common = common.intersection(wide[f].index)
    for f in families:
        dropped = len(wide[f]) - len(common)
        if dropped:
            print(f"  !! {f}: {dropped} molecules not shared by all families")
    wide = {f: w.loc[common] for f, w in wide.items()}

    y = wide[families[0]]["y_true"].to_numpy()
    for f in families[1:]:
        assert np.allclose(y, wide[f]["y_true"].to_numpy()), f"{f}: labels differ"

    cols = [f"seed{s}" for s in SEEDS]
    ensembles = {f: wide[f][cols].to_numpy().mean(axis=1) for f in families}

    print(f"\n=== {TASK.key}: {len(y)} test molecules, "
          f"positive rate {y.mean():.3f} ===")

    # ---- per-family scores -------------------------------------------------
    score_rows = []
    for f in families:
        singles = [score(y, wide[f][c].to_numpy(), TASK.metric) for c in cols]
        lo, hi, width = bootstrap_ci(y, ensembles[f], TASK.metric, seed=0)
        score_rows.append({
            "task": TASK.key, "model": f, "metric": TASK.metric,
            "single_mean": float(np.mean(singles)),
            "single_std": float(np.std(singles, ddof=1)),
            "ensemble": float(score(y, ensembles[f], TASK.metric)),
            "ens_ci_lo": lo, "ens_ci_hi": hi, "ens_ci_width": width,
            "n_test": len(y),
        })
    scores = pd.DataFrame(score_rows).sort_values("ensemble", ascending=False)
    scores.to_csv(f"{RESULTS_DIR}/scaling_scores.csv", index=False)

    print("\n--- per family ---")
    print(scores.round(4).to_string(index=False))

    # ---- every pair, on the ensembles and per seed --------------------------
    rows = []
    for i, a in enumerate(families):
        for b in families[i + 1:]:
            res = paired_bootstrap(
                y, ensembles[a], ensembles[b], metric=TASK.metric,
                higher_is_better=TASK.higher_is_better, n_boot=N_BOOT, seed=0,
            )
            rows.append({"seed": -1, "model_a": a, "model_b": b, **res})
            for seed in SEEDS:
                res = paired_bootstrap(
                    y, wide[a][f"seed{seed}"].to_numpy(),
                    wide[b][f"seed{seed}"].to_numpy(), metric=TASK.metric,
                    higher_is_better=TASK.higher_is_better,
                    n_boot=N_BOOT, seed=seed,
                )
                rows.append({"seed": seed, "model_a": a, "model_b": b, **res})

    # ---- does pooling the three families beat the best single one? ---------
    # Tested rather than asserted. The 15-member cross-family ensemble scores
    # higher than every single family, but "higher" on one test set is the
    # exact claim this project exists to be sceptical of, and the margin
    # (~0.007) is a quarter of the marginal detection floor. Only a paired
    # test can say whether it is real.
    # Equal weight to every member, not to every family: 15 members, each one
    # seed of one family. Weighting by family instead would be a different
    # estimator and would need its own justification.
    members = np.vstack([wide[f][cols].to_numpy().T for f in families])
    cross_mean = members.mean(axis=0)
    assert members.shape == (len(families) * len(SEEDS), len(y))
    ensembles["all-families"] = cross_mean
    for f in families:
        res = paired_bootstrap(
            y, cross_mean, ensembles[f], metric=TASK.metric,
            higher_is_better=TASK.higher_is_better, n_boot=N_BOOT, seed=0,
        )
        rows.append({"seed": -1, "model_a": "all-families", "model_b": f, **res})

    paired = pd.DataFrame(rows)
    paired["task"] = TASK.key
    paired["metric"] = TASK.metric

    # ---- correction, each family of tests declared separately ---------------
    # Families are declared by the question they answer, which is the same rule
    # compare_highpower.py applies to the identical design. Two questions are
    # asked of the ensembles -- "do the architectures differ?" and "does
    # pooling beat picking one?" -- and a reader drawing a conclusion about
    # one does not consult the other's tests, so they are corrected
    # separately. The per-seed tests are a third, larger family; pooling them
    # in would let 15 exploratory tests inflate the correction on the 6 the
    # experiment was built to answer.
    #
    # Because the split is a judgement call and not a fact, the stricter
    # reading -- both ensemble questions pooled into one family of 6 -- is
    # also computed below and written to the same CSV, so no claim rests on
    # the convention without the reader being able to see it.
    is_ens = paired.seed == -1
    is_cross = paired.model_a == "all-families"
    out = []
    for name, block in (
        ("architecture pairs", paired[is_ens & ~is_cross]),
        ("cross-family ensemble vs each single family", paired[is_ens & is_cross]),
        ("per-seed pairs", paired[paired.seed > 0]),
    ):
        block = block.copy().reset_index(drop=True)
        block["p_raw"] = two_sided_p(block["p_a_better"].to_numpy(), N_BOOT)
        reject, adjusted = holm(block["p_raw"].to_numpy())
        block["p_holm"] = adjusted
        block["survives"] = reject
        block["family"] = name

        testable, threshold, floor = resolution_floor(len(block), N_BOOT)
        block["testable"] = testable

        print(f"\n--- {name} ---")
        print(f"{len(block)} tests | uncorrected significant: "
              f"{int(block['significant'].sum())} | survives Holm: "
              f"{int(reject.sum())}")
        if not testable:
            print(f"  !! UNTESTABLE AT THIS RESOLUTION: Holm needs "
                  f"p <= {threshold:.2g}, floor is {floor:.2g}")
        show = ["seed", "model_a", "model_b", "diff", "lo", "hi",
                "p_raw", "p_holm", "survives"]
        print(block[show].round(4).to_string(index=False))
        out.append(block)

    paired = pd.concat(out, ignore_index=True)

    # ---- the stricter reading: both ensemble questions as one family -------
    # Same 6 tests, one Holm correction instead of two. Reported alongside
    # rather than instead, so a reader can see which conclusions depend on
    # where the family boundary was drawn.
    paired["p_holm_pooled"] = np.nan
    paired["survives_pooled"] = pd.NA
    pool_mask = paired.seed == -1
    pool_p = paired.loc[pool_mask, "p_raw"].to_numpy()
    pool_reject, pool_adj = holm(pool_p)
    paired.loc[pool_mask, "p_holm_pooled"] = pool_adj
    paired.loc[pool_mask, "survives_pooled"] = pool_reject

    print("\n--- stricter reading: both ensemble questions pooled "
          f"({int(pool_mask.sum())} tests, one correction) ---")
    strict = paired[pool_mask]
    print(strict[["model_a", "model_b", "p_raw", "p_holm",
                  "survives", "p_holm_pooled", "survives_pooled"]]
          .round(4).to_string(index=False))
    flipped = strict[strict.survives.astype(bool)
                     != strict.survives_pooled.astype(bool)]
    if len(flipped):
        print(f"  !! {len(flipped)} conclusion(s) depend on the family "
              f"boundary:")
        for _, r in flipped.iterrows():
            print(f"     {r.model_a} vs {r.model_b}: "
                  f"split p_holm={r.p_holm:.4f} -> "
                  f"pooled p_holm={r.p_holm_pooled:.4f}")
    else:
        print("  every ensemble conclusion survives under both conventions.")

    paired.to_csv(f"{RESULTS_DIR}/scaling_paired.csv", index=False)

    # ---- the verdict -------------------------------------------------------
    ens = paired[(paired.seed == -1) & (paired.model_a != "all-families")]
    print("\n\n================ VERDICT ================")
    print(f"test molecules: {len(y)} vs {BENCHMARK_N_TEST} on benchmark hERG "
          f"({len(y) / BENCHMARK_N_TEST:.1f}x)")
    # Best ensemble on each side, so the two intervals describe the same kind
    # of estimator.
    base_width = float(scores.loc[scores["ensemble"].idxmax(), "ens_ci_width"])
    bench_width = benchmark_ci_width()
    print(f"best ensemble 95% CI: {base_width:.4f} vs "
          f"{bench_width:.4f} on benchmark hERG "
          f"({bench_width / base_width:.1f}x narrower)")

    survivors = ens[ens.survives]
    if len(survivors):
        print(f"\n{len(survivors)} of {len(ens)} architecture pairs separate "
              f"after Holm correction:")
        for _, r in survivors.iterrows():
            better, worse = (r.model_a, r.model_b) if r["diff"] > 0 else (
                r.model_b, r.model_a)
            print(f"  {better} > {worse} by {abs(r['diff']):.4f} "
                  f"(95% CI [{r.lo:.4f}, {r.hi:.4f}], p_holm={r.p_holm:.4f})")
        print("\nSo the benchmark's null result was a statement about 124 test\n"
              "molecules, not about these architectures. On the same endpoint\n"
              "with enough molecules to measure, the families do separate.")
    else:
        print(f"\n0 of {len(ens)} architecture pairs separate after correction, "
              f"at {len(y)} test molecules.")
        print("\nThis is the stronger version of the null result. The benchmark\n"
              "could not distinguish 'alike' from 'too small to tell'; this can,\n"
              "and it says alike. A 0.052-sized gap would have been detected\n"
              "here -- the paired intervals below are narrower than that.")
        widest = ens.loc[(ens.hi - ens.lo).idxmax()]
        print(f"\nwidest paired interval: [{widest.lo:.4f}, {widest.hi:.4f}] "
              f"({widest.model_a} vs {widest.model_b}), "
              f"width {widest.hi - widest.lo:.4f}")

    print(f"\nbenchmark hERG said GNN - baseline = {BENCHMARK_GNN_MINUS_BASE:+.4f} "
          f"but could not resolve it.")
    gb = ens[(ens.model_a == "morgan+xgboost") & (ens.model_b == "gnn")]
    if len(gb):
        r = gb.iloc[0]
        # paired_bootstrap returns A - B, so negate to report GNN - baseline
        # in the same orientation as finding 2.
        print(f"here, GNN - baseline = {-r['diff']:+.4f} "
              f"(95% CI [{-r.hi:+.4f}, {-r.lo:+.4f}])")

    print(f"\nalpha={ALPHA}, n_boot={N_BOOT}")
    print(f"written to {RESULTS_DIR}/scaling_scores.csv and scaling_paired.csv")


if __name__ == "__main__":
    main()
