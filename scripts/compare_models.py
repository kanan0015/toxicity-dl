"""Compare the model families properly, and build the report figure.

Three things happen here, in increasing order of how much they matter.

1. **Per-seed paired comparison.** For each task and seed, a paired bootstrap
   on the GNN's and the baseline's predictions over the same test molecules.

2. **Seed-ensemble comparison.** The TDC protocol fixes the test set and varies
   only the train/valid boundary, so the five seeds give five models scored on
   identical molecules. Averaging their predictions is therefore a legitimate
   five-member ensemble at no extra training cost, and it is the first piece of
   the project's uncertainty story rather than a trick.

3. **Does ensembling help at all?** The ensemble is compared against the mean
   single-model score, paired on the same molecules.

Everything is written to results/ as CSV, plus one figure for the report.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # no display on a headless run; must precede pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from toxdl.data.tdc_loader import TASKS
from toxdl.eval.metrics import bootstrap_ci, paired_bootstrap, score
from toxdl.utils.results import RESULTS_DIR, load_predictions, load_runs, summarise

SEEDS = [1, 2, 3, 4, 5]
MODELS = ["morgan+xgboost", "gnn"]


def aligned_predictions(task_key: str, model: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Per-seed predictions for one model, aligned on canonical SMILES.

    Joining on the molecule rather than trusting row order is the whole point.
    Two runs of the same pipeline do produce the same order here, but an
    assumption that silently breaks would corrupt every paired statistic below
    without raising anything.
    """
    frames = []
    for seed in SEEDS:
        df = load_predictions(task_key, model, seed)
        frames.append(
            df.set_index("smiles_canonical")["y_pred"].rename(f"seed{seed}")
        )

    truth = load_predictions(task_key, model, SEEDS[0]).set_index("smiles_canonical")[
        "y_true"
    ]
    wide = pd.concat(frames + [truth], axis=1).dropna()
    return wide, wide["y_true"].to_numpy()


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    paired_rows, ensemble_rows = [], []

    for key, task in TASKS.items():
        wide_a, y = aligned_predictions(key, "morgan+xgboost")
        wide_b, y_b = aligned_predictions(key, "gnn")

        # Same molecules, same order, same labels -- or the comparison is void.
        common = wide_a.index.intersection(wide_b.index)
        wide_a, wide_b = wide_a.loc[common], wide_b.loc[common]
        y = wide_a["y_true"].to_numpy()
        assert np.allclose(y, wide_b["y_true"].to_numpy()), f"{key}: labels disagree"

        # --- 1. per-seed paired comparison -------------------------------
        for seed in SEEDS:
            res = paired_bootstrap(
                y,
                wide_b[f"seed{seed}"].to_numpy(),  # A = GNN
                wide_a[f"seed{seed}"].to_numpy(),  # B = baseline
                metric=task.metric,
                higher_is_better=task.higher_is_better,
                seed=seed,
            )
            paired_rows.append(
                {
                    "task": key,
                    "metric": task.metric,
                    "seed": seed,
                    "comparison": "gnn - baseline",
                    **res,
                }
            )

        # --- 2. five-member seed ensembles --------------------------------
        cols = [f"seed{s}" for s in SEEDS]
        ens_base = wide_a[cols].to_numpy().mean(axis=1)
        ens_gnn = wide_b[cols].to_numpy().mean(axis=1)

        for name, ens, wide in (
            ("morgan+xgboost", ens_base, wide_a),
            ("gnn", ens_gnn, wide_b),
        ):
            singles = [score(y, wide[c].to_numpy(), task.metric) for c in cols]
            lo, hi, width = bootstrap_ci(y, ens, task.metric, seed=0)
            ensemble_rows.append(
                {
                    "task": key,
                    "model": name,
                    "metric": task.metric,
                    "single_mean": float(np.mean(singles)),
                    "single_std": float(np.std(singles, ddof=1)),
                    "single_best": float(
                        max(singles) if task.higher_is_better else min(singles)
                    ),
                    "ensemble": float(score(y, ens, task.metric)),
                    "ens_ci_lo": lo,
                    "ens_ci_hi": hi,
                    "ens_ci_width": width,
                    "n_test": len(y),
                }
            )

        # --- 3. ensemble vs ensemble --------------------------------------
        res = paired_bootstrap(
            y,
            ens_gnn,
            ens_base,
            metric=task.metric,
            higher_is_better=task.higher_is_better,
            seed=0,
        )
        paired_rows.append(
            {
                "task": key,
                "metric": task.metric,
                "seed": -1,  # -1 marks the ensemble rather than a single seed
                "comparison": "gnn-ens - baseline-ens",
                **res,
            }
        )

    paired = pd.DataFrame(paired_rows)
    ensemble = pd.DataFrame(ensemble_rows)
    paired.to_csv(f"{RESULTS_DIR}/paired_comparison.csv", index=False)
    ensemble.to_csv(f"{RESULTS_DIR}/ensemble_comparison.csv", index=False)

    runs = load_runs()
    summary = summarise(runs)
    summary.to_csv(f"{RESULTS_DIR}/model_summary.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)

    print("================ ALL MODELS ================")
    print(summary.round(4).to_string(index=False))

    print("\n================ PAIRED: GNN vs BASELINE ================")
    print(
        paired[paired.seed == -1][
            ["task", "metric", "diff", "lo", "hi", "p_a_better", "significant"]
        ]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- per-seed, how many of 5 seeds show a significant gap ---")
    per_seed = paired[paired.seed > 0]
    for key in TASKS:
        sub = per_seed[per_seed.task == key]
        print(
            f"{key:<6} significant: {int(sub['significant'].sum())}/5   "
            f"mean diff={sub['diff'].mean():+.4f}   "
            f"GNN wins in {sub['p_a_better'].mean():.0%} of resamples"
        )

    print("\n================ DOES ENSEMBLING HELP ================")
    print(ensemble.round(4).to_string(index=False))

    _figure(summary, ensemble)
    print("\nwritten to results/")


def _figure(summary: pd.DataFrame, ensemble: pd.DataFrame) -> None:
    """One figure, four panels: score with both kinds of error bar.

    The thick bar is the bootstrap interval over test molecules, the thin
    marker spread is the seed-to-seed range. Showing them together is the
    figure's argument: on the small tasks the first dwarfs the second, so a
    seed standard deviation alone would misrepresent the uncertainty.
    """
    tasks = list(TASKS)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4))

    for ax, key in zip(axes, tasks):
        task = TASKS[key]
        for i, model in enumerate(MODELS):
            row = summary[(summary.task == key) & (summary.model == model)]
            if row.empty:
                continue
            row = row.iloc[0]
            ens = ensemble[(ensemble.task == key) & (ensemble.model == model)].iloc[0]

            color = f"C{i}"
            ax.errorbar(
                i,
                row["mean"],
                yerr=[[row["mean"] - row["ci_lo"]], [row["ci_hi"] - row["mean"]]],
                fmt="o",
                color=color,
                capsize=6,
                elinewidth=2.5,
                markersize=8,
                label=model if key == tasks[0] else None,
            )
            ax.errorbar(
                i,
                row["mean"],
                yerr=row["seed_std"],
                fmt="none",
                ecolor="black",
                capsize=12,
                elinewidth=1.2,
            )
            ax.scatter(
                i + 0.18, ens["ensemble"], marker="*", s=130, color=color, zorder=5
            )

        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels(["FP+XGB", "GNN"])
        ax.set_xlim(-0.6, len(MODELS) - 0.2)
        ax.set_title(f"{key}  (n_test={int(summary[summary.task == key]['n_test'].iloc[0])})")
        ax.set_ylabel(task.metric)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Coloured bar: 95% bootstrap CI over test molecules.  Black bar: "
        "seed std.  Star: 5-seed ensemble.",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/model_comparison.png", dpi=160)
    print(f"figure -> {RESULTS_DIR}/model_comparison.png")


if __name__ == "__main__":
    main()
