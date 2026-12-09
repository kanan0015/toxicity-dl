"""Did sharing an encoder help? Paired, per task, against two baselines.

Two contrasts, and the second is the one that answers the question.

  multi-task  vs  single-task GNN
      The headline number, but confounded: the multi-task pool cannot hold any
      task's test molecule, so it trained on less data than the single-task
      model was entitled to -- 16% less for DILI.

  multi-task  vs  single-task GNN on the SAME filtered data
      The clean contrast. Identical architecture, identical training data,
      identical hyperparameters; the only difference is whether the encoder is
      shared. Any gap here is multi-task learning and nothing else.

Run scripts/run_gnn.py --leak-filtered first to produce the second baseline.
Without it this script still runs and reports only the confounded contrast,
saying so rather than quietly presenting it as the answer.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.data.tdc_loader import TASKS
from toxdl.eval.metrics import bootstrap_ci, paired_bootstrap, score
from toxdl.utils.results import RESULTS_DIR, load_member_predictions, pred_path

SEEDS = [1, 2, 3, 4, 5]
MULTITASK = "gnn-multitask"
SINGLE = "gnn"
FILTERED = "gnn-filtered"


def available(model: str) -> bool:
    return all(
        os.path.exists(pred_path(key, model, seed))
        for key in TASKS
        for seed in SEEDS
    )


def main() -> None:
    models = [SINGLE, MULTITASK]
    if available(FILTERED):
        models.append(FILTERED)
    else:
        print(
            f"!! {FILTERED} predictions not found -- reporting only the "
            "confounded contrast.\n"
            "   Run: python scripts/run_gnn.py --leak-filtered\n"
        )

    rows, ens_rows = [], []

    for key, task in TASKS.items():
        wide = {m: load_member_predictions(key, m, SEEDS) for m in models}

        # Same molecules for every model, or the pairing is void.
        common = wide[models[0]].index
        for m in models[1:]:
            common = common.intersection(wide[m].index)
        wide = {m: w.loc[common] for m, w in wide.items()}

        y = wide[models[0]]["y_true"].to_numpy()
        for m in models[1:]:
            assert np.allclose(y, wide[m]["y_true"].to_numpy()), f"{key}: labels differ"

        cols = [f"seed{s}" for s in SEEDS]

        for reference in [m for m in models if m != MULTITASK]:
            # --- per seed ---------------------------------------------------
            for seed in SEEDS:
                res = paired_bootstrap(
                    y,
                    wide[MULTITASK][f"seed{seed}"].to_numpy(),
                    wide[reference][f"seed{seed}"].to_numpy(),
                    metric=task.metric,
                    higher_is_better=task.higher_is_better,
                    seed=seed,
                )
                rows.append({
                    "task": key, "metric": task.metric, "seed": seed,
                    "comparison": f"{MULTITASK} - {reference}",
                    "reference": reference,
                    "confounded": reference == SINGLE,
                    **res,
                })

            # --- 5-seed ensembles ------------------------------------------
            ens_mt = wide[MULTITASK][cols].to_numpy().mean(axis=1)
            ens_ref = wide[reference][cols].to_numpy().mean(axis=1)
            res = paired_bootstrap(
                y, ens_mt, ens_ref,
                metric=task.metric,
                higher_is_better=task.higher_is_better,
                seed=0,
            )
            rows.append({
                "task": key, "metric": task.metric, "seed": -1,
                "comparison": f"{MULTITASK}-ens - {reference}-ens",
                "reference": reference,
                "confounded": reference == SINGLE,
                **res,
            })

        for m in models:
            ens = wide[m][cols].to_numpy().mean(axis=1)
            singles = [score(y, wide[m][c].to_numpy(), task.metric) for c in cols]
            lo, hi, width = bootstrap_ci(y, ens, task.metric, seed=0)
            ens_rows.append({
                "task": key, "model": m, "metric": task.metric,
                "single_mean": float(np.mean(singles)),
                "single_std": float(np.std(singles, ddof=1)),
                "ensemble": float(score(y, ens, task.metric)),
                "ens_ci_lo": lo, "ens_ci_hi": hi, "ens_ci_width": width,
                "n_test": len(y),
            })

    paired = pd.DataFrame(rows)
    ensemble = pd.DataFrame(ens_rows)
    paired.to_csv(f"{RESULTS_DIR}/multitask_paired.csv", index=False)
    ensemble.to_csv(f"{RESULTS_DIR}/multitask_ensemble.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)

    print("================ SCORES ================")
    print(
        ensemble[["task", "model", "metric", "single_mean", "single_std",
                  "ensemble", "ens_ci_width"]]
        .round(4).to_string(index=False)
    )

    for reference in [m for m in models if m != MULTITASK]:
        label = "CONFOUNDED (different training data)" if reference == SINGLE \
            else "CLEAN (identical training data)"
        print(f"\n======== {MULTITASK} vs {reference} -- {label} ========")
        sub = paired[paired.reference == reference]

        ens = sub[sub.seed == -1]
        print("\n  5-seed ensembles (positive = multi-task better):")
        print(
            ens[["task", "metric", "diff", "lo", "hi", "significant"]]
            .round(4).to_string(index=False)
        )

        print("\n  per seed:")
        per_seed = sub[sub.seed > 0]
        for key in TASKS:
            s = per_seed[per_seed.task == key]
            if len(s) != len(SEEDS):
                raise AssertionError(
                    f"{key}: {len(s)} rows for {len(SEEDS)} seeds against "
                    f"{reference} -- the contrast selection is matching extra rows"
                )
            wins = int((s["diff"] > 0).sum())
            print(
                f"    {key:<5} mean diff={s['diff'].mean():+.4f}   "
                f"multi-task better in {wins}/5 seeds   "
                f"significant: {int(s['significant'].sum())}/5"
            )

    print("\nwritten to results/")


if __name__ == "__main__":
    main()
