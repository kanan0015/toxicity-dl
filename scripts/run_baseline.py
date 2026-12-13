"""Run the fingerprint baseline across all four tasks and five seeds.

    python scripts/run_baseline.py

Writes three files into results/:
    data_summary.csv      split sizes, label balance, cleaning counts
    baseline_runs.csv     one row per (task, seed)
    baseline_summary.csv  one row per task, with seed spread and bootstrap CI

The TDC protocol is five seeds. Remember what the two spreads mean:
  - the seed std measures model initialisation + train/valid reshuffling
  - the bootstrap CI measures what a different draw of test molecules would do
Only the second tells you whether a gap between two models is real.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.data.featurize import fingerprint_features
from toxdl.data.standardize import assert_no_leakage, standardize_splits
from toxdl.data.tdc_loader import ALL_TASKS, TASKS, load_task
from toxdl.eval.metrics import bootstrap_ci, minimum_detectable_gap, score
from toxdl.models.baseline_xgb import fit_predict
from toxdl.utils.results import save_predictions

SEEDS = [1, 2, 3, 4, 5]
RESULTS_DIR = "results"
MODEL_NAME = "morgan+xgboost"


def run_one(task, seed: int) -> dict:
    """One (task, seed) run, end to end."""
    train, valid, test = load_task(task, seed=seed)

    train, valid, test, reports = standardize_splits(
        train, valid, test, task_key=task.key, kind=task.kind
    )

    leaked = assert_no_leakage(train, test)
    if leaked:
        print(f"  !! {task.key} seed={seed}: {leaked} molecules in BOTH train and test")

    X_train = fingerprint_features(train["smiles_canonical"].tolist())
    X_valid = fingerprint_features(valid["smiles_canonical"].tolist())
    X_test = fingerprint_features(test["smiles_canonical"].tolist())

    y_train = train["Y"].to_numpy()
    y_valid = valid["Y"].to_numpy()
    y_test = test["Y"].to_numpy()

    preds, best_iter = fit_predict(
        X_train, y_train, X_valid, y_valid, X_test, kind=task.kind, seed=seed
    )

    value = score(y_test, preds, task.metric)
    lo, hi, width = bootstrap_ci(y_test, preds, task.metric, seed=seed)
    mdg = minimum_detectable_gap(y_test, preds, task.metric, seed=seed)

    # Per-molecule predictions, so the paired model comparison later does not
    # require retraining anything.
    save_predictions(
        task.key,
        MODEL_NAME,
        seed,
        test["smiles_canonical"].tolist(),
        y_test,
        preds,
    )

    return {
        "task": task.key,
        "model": MODEL_NAME,
        "seed": seed,
        "metric": task.metric,
        "value": value,
        "ci_lo": lo,
        "ci_hi": hi,
        "ci_width": width,
        "min_detectable_gap": mdg,
        "best_iteration": best_iter,
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
        "leaked_molecules": leaked,
        "_reports": reports,
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks", nargs="*", default=list(TASKS),
        help="defaults to the original four, so a bare run reproduces "
             "baseline_runs.csv exactly",
    )
    parser.add_argument(
        "--out", default=None,
        help="basename for the runs CSV; defaults to 'baseline'",
    )
    args = parser.parse_args()

    unknown = [k for k in args.tasks if k not in ALL_TASKS]
    if unknown:
        raise SystemExit(
            f"unknown task(s) {unknown}; choose from {sorted(ALL_TASKS)}"
        )
    # Only the canonical four-task run owns baseline_runs.csv and
    # data_summary.csv. Testing the stem alone is not enough: `--tasks cyp2d6`
    # with no `--out` leaves the stem at "baseline" and would overwrite both
    # files with a one-task subset, which is how findings 1-28 would quietly
    # lose their source data. Checked here, before anything is trained.
    stem = args.out or "baseline"
    if stem == "baseline" and list(args.tasks) != list(TASKS):
        raise SystemExit(
            f"--tasks is a subset ({args.tasks}) but --out was not given. "
            f"Writing would overwrite baseline_runs.csv and data_summary.csv, "
            f"which belong to the canonical {list(TASKS)} run. Pass --out to "
            f"keep this run in its own file."
        )

    os.makedirs(RESULTS_DIR, exist_ok=True)

    runs, cleaning_rows = [], []

    for task in [ALL_TASKS[k] for k in args.tasks]:
        print(f"\n=== {task.key} ({task.kind}, {task.metric}) ===")
        for seed in SEEDS:
            row = run_one(task, seed)

            for rep in row.pop("_reports"):
                r = rep.as_row()
                r["seed"] = seed
                cleaning_rows.append(r)
                if seed == SEEDS[0]:
                    print("   ", rep)

            runs.append(row)
            print(
                f"    seed={seed}  {task.metric}={row['value']:.4f}  "
                f"95% CI [{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]  "
                f"best_iter={row['best_iteration']}"
            )

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(f"{RESULTS_DIR}/{stem}_runs.csv", index=False)
    if stem == "baseline":
        pd.DataFrame(cleaning_rows).to_csv(
            f"{RESULTS_DIR}/data_summary.csv", index=False)

    summary = (
        runs_df.groupby(["task", "model", "metric"])
        .agg(
            mean=("value", "mean"),
            seed_std=("value", "std"),
            ci_lo=("ci_lo", "mean"),
            ci_hi=("ci_hi", "mean"),
            ci_width=("ci_width", "mean"),
            min_detectable_gap=("min_detectable_gap", "mean"),
            n_test=("n_test", "first"),
        )
        .reset_index()
    )
    summary.to_csv(f"{RESULTS_DIR}/{stem}_summary.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)

    print("\n\n================ BASELINE SUMMARY ================")
    print(summary.round(4).to_string(index=False))

    print("\n--- how the two spreads compare ---")
    for _, r in summary.iterrows():
        ratio = r["ci_width"] / (r["seed_std"] * 2 * 1.96) if r["seed_std"] else np.inf
        print(
            f"{r['task']:<6} seed-std={r['seed_std']:.4f}  "
            f"bootstrap 95% width={r['ci_width']:.4f}  "
            f"ratio={ratio:.1f}x"
        )

    print("\nwritten to results/")


if __name__ == "__main__":
    main()
