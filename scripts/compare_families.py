"""The three-family architecture comparison, pairwise and paired.

Generalises compare_models.py from two families to three. The older script is
left untouched because its output is quoted in findings 1-7; this one
reproduces its GNN-vs-baseline numbers as a subset and **asserts** that it
does, so the generalisation cannot silently disagree with the results already
written up.

Deliberately excludes the multi-task GNN. That is the same architecture as the
single-task GNN trained differently, so it belongs in findings 18-20 and not
in a comparison of inductive biases.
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
from toxdl.utils.results import RESULTS_DIR, load_member_predictions, pred_path

SEEDS = [1, 2, 3, 4, 5]

# Fixed order, and colour follows the family rather than its rank, so a family
# keeps its colour in every panel and in every later version of the figure.
# Slots 1-3 of the reference categorical palette, which are the three that
# validate on the all-pairs test small multiples require.
FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]
LABELS = {
    "morgan+xgboost": "Morgan + XGBoost",
    "gnn": "Message-passing GNN",
    "chemberta": "ChemBERTa-2",
    "chemberta-mtr": "ChemBERTa-2 (MTR)",
}
COLORS = {
    "morgan+xgboost": "#257de0",
    "gnn": "#f47230",
    "chemberta": "#00b894",
    "chemberta-mtr": "#f2a600",
}

# Small multiples put every pair of colours side by side, and only the first
# three slots of the categorical palette clear the colourblind separation
# floors on that all-pairs test -- the fourth brings yellow next to orange,
# which fails it. So extra families passed with --families are included in the
# statistics and left out of the figure rather than given an unvalidated hue.
MAX_PLOTTED = 3
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"


def available(model: str) -> bool:
    return all(
        os.path.exists(pred_path(key, model, seed))
        for key in TASKS
        for seed in SEEDS
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--families",
        nargs="*",
        default=FAMILIES,
        help="model names to compare; the first three are plotted, the rest "
        "appear in the statistics only",
    )
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    requested = list(args.families)
    families = [f for f in requested if available(f)]
    missing = [f for f in requested if f not in families]
    if missing:
        print(f"!! no predictions for {missing} -- comparing {families} only\n")
    if len(families) < 2:
        raise SystemExit("need at least two families to compare")

    paired_rows, score_rows = [], []

    for key, task in TASKS.items():
        wide = {f: load_member_predictions(key, f, SEEDS) for f in families}

        common = wide[families[0]].index
        for f in families[1:]:
            common = common.intersection(wide[f].index)
        wide = {f: w.loc[common] for f, w in wide.items()}

        y = wide[families[0]]["y_true"].to_numpy()
        for f in families[1:]:
            assert np.allclose(y, wide[f]["y_true"].to_numpy()), f"{key}: labels differ"

        cols = [f"seed{s}" for s in SEEDS]
        ensembles = {f: wide[f][cols].to_numpy().mean(axis=1) for f in families}

        for f in families:
            singles = [score(y, wide[f][c].to_numpy(), task.metric) for c in cols]
            lo, hi, width = bootstrap_ci(y, ensembles[f], task.metric, seed=0)
            s_lo, s_hi, _ = bootstrap_ci(
                y, wide[f]["seed1"].to_numpy(), task.metric, seed=0
            )
            score_rows.append({
                "task": key, "model": f, "metric": task.metric,
                "single_mean": float(np.mean(singles)),
                "single_std": float(np.std(singles, ddof=1)),
                "single_best": float(
                    max(singles) if task.higher_is_better else min(singles)
                ),
                "ensemble": float(score(y, ensembles[f], task.metric)),
                "ens_ci_lo": lo, "ens_ci_hi": hi, "ens_ci_width": width,
                "n_test": len(y),
            })

        # --- every pair, per seed and on the ensembles --------------------
        for i, a in enumerate(families):
            for b in families[i + 1:]:
                for seed in SEEDS:
                    res = paired_bootstrap(
                        y,
                        wide[a][f"seed{seed}"].to_numpy(),
                        wide[b][f"seed{seed}"].to_numpy(),
                        metric=task.metric,
                        higher_is_better=task.higher_is_better,
                        seed=seed,
                    )
                    paired_rows.append({
                        "task": key, "metric": task.metric, "seed": seed,
                        "model_a": a, "model_b": b, **res,
                    })

                res = paired_bootstrap(
                    y, ensembles[a], ensembles[b],
                    metric=task.metric,
                    higher_is_better=task.higher_is_better,
                    seed=0,
                )
                paired_rows.append({
                    "task": key, "metric": task.metric, "seed": -1,
                    "model_a": a, "model_b": b, **res,
                })

    paired = pd.DataFrame(paired_rows)
    scores = pd.DataFrame(score_rows)
    paired.to_csv(f"{RESULTS_DIR}/family_paired.csv", index=False)
    scores.to_csv(f"{RESULTS_DIR}/family_scores.csv", index=False)

    _verify_against_compare_models(paired)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)

    print("================ FAMILY SCORES ================")
    print(
        scores[["task", "model", "metric", "single_mean", "single_std",
                "ensemble", "ens_ci_width"]].round(4).to_string(index=False)
    )

    print("\n================ EVERY PAIR, 5-SEED ENSEMBLES ================")
    print("(positive diff = model_a better, whichever way the metric runs)")
    ens = paired[paired.seed == -1]
    print(
        ens[["task", "metric", "model_a", "model_b", "diff", "lo", "hi",
             "significant"]].round(4).to_string(index=False)
    )

    print("\n--- per seed: how often does each pair resolve? ---")
    per_seed = paired[paired.seed > 0]
    for key in TASKS:
        print(f"  {key}:")
        for (a, b), grp in per_seed[per_seed.task == key].groupby(
            ["model_a", "model_b"], sort=False
        ):
            print(
                f"    {a:<15} vs {b:<12} mean diff={grp['diff'].mean():+.4f}   "
                f"a better in {int((grp['diff'] > 0).sum())}/5   "
                f"significant: {int(grp['significant'].sum())}/5"
            )

    plotted = families[:MAX_PLOTTED]
    if len(families) > MAX_PLOTTED:
        print(
            f"\nfigure shows {plotted}; "
            f"{families[MAX_PLOTTED:]} are in the tables only "
            f"(categorical palette validates to {MAX_PLOTTED} series for "
            f"small multiples)"
        )
    _figure(scores, plotted)
    print("\nwritten to results/")


def _verify_against_compare_models(paired: pd.DataFrame) -> None:
    """The generalisation must reproduce the two-family script exactly.

    Same molecules, same metric, same bootstrap seed and draw count, so the
    GNN-vs-baseline ensemble difference should agree to floating point. If it
    does not, one of the two scripts is wrong and findings 1-7 are in doubt --
    which is worth knowing immediately rather than after the poster is printed.
    """
    path = f"{RESULTS_DIR}/paired_comparison.csv"
    if not os.path.exists(path):
        print("!! paired_comparison.csv absent -- cannot cross-check\n")
        return

    old = pd.read_csv(path)
    old = old[(old.seed == -1) & (old.comparison == "gnn-ens - baseline-ens")]
    # This script emits pairs in FAMILIES order, so the baseline is model_a and
    # the sign is the opposite of the old script's "gnn - baseline". Comparing
    # the magnitudes without accounting for that would have made a genuine
    # disagreement look like an orientation quirk, or the reverse.
    new = paired[
        (paired.seed == -1)
        & (paired.model_a == "morgan+xgboost")
        & (paired.model_b == "gnn")
    ]
    if old.empty or new.empty:
        print("!! no overlapping rows to cross-check\n")
        return

    merged = old.merge(new, on="task", suffixes=("_old", "_new"))
    gap = (merged["diff_old"] + merged["diff_new"]).abs().max()
    if gap > 1e-9:
        raise AssertionError(
            f"disagreement with compare_models.py: max |diff| gap {gap:.3e}"
        )
    print(
        f"cross-check vs compare_models.py: {len(merged)} tasks agree "
        f"to {gap:.1e}\n"
    )


def _figure(scores: pd.DataFrame, families: list[str]) -> None:
    """Four small multiples, one per task; families on the y-axis.

    Horizontal rather than vertical so each family's name and its value fit as
    direct labels -- which the palette's relief rule requires, two of the three
    hues sitting below 3:1 contrast on white, and which a print figure wants
    anyway. One x-axis per panel because the four tasks share no scale, and
    the axis label states which direction is better, since three panels are
    AUROC (up) and one is MAE (down).
    """
    tasks = list(TASKS)
    fig, axes = plt.subplots(1, len(tasks), figsize=(15, 3.6))

    for ax, key in zip(axes, tasks):
        task = TASKS[key]
        rows = [scores[(scores.task == key) & (scores.model == f)] for f in families]

        for i, (f, row) in enumerate(zip(families, rows)):
            if row.empty:
                continue
            r = row.iloc[0]
            y_pos = len(families) - 1 - i  # first family on top
            color = COLORS[f]

            # Thick bar: bootstrap CI over test molecules. The quantity that
            # decides whether a gap means anything on a 96-molecule test set.
            ax.plot(
                [r["ens_ci_lo"], r["ens_ci_hi"]], [y_pos, y_pos],
                color=color, linewidth=2.0, solid_capstyle="round", zorder=2,
            )
            # Thin bar: seed-to-seed spread of single models. Deliberately
            # drawn differently, because it answers a different question and
            # reporting only one of the two is how small-benchmark results get
            # overstated.
            ax.plot(
                [r["single_mean"] - r["single_std"], r["single_mean"] + r["single_std"]],
                [y_pos + 0.22, y_pos + 0.22],
                color=color, linewidth=1.0, alpha=0.55, zorder=2,
            )
            ax.scatter(
                [r["ensemble"]], [y_pos], s=70, color=color, zorder=4,
                edgecolors="white", linewidths=1.2,  # 2px surface ring
            )
            ax.scatter(
                [r["single_mean"]], [y_pos + 0.22], s=22, facecolors="white",
                edgecolors=color, linewidths=1.4, zorder=3,
            )
            ax.annotate(
                f"{r['ensemble']:.3f}",
                (r["ensemble"], y_pos), textcoords="offset points",
                xytext=(0, -14), ha="center", fontsize=8, color=TEXT_PRIMARY,
            )

        ax.set_yticks(range(len(families)))
        ax.set_yticklabels(
            [LABELS[f] for f in reversed(families)] if key == tasks[0]
            else ["" for _ in families],
            fontsize=8.5, color=TEXT_PRIMARY,
        )
        ax.set_ylim(-0.6, len(families) - 0.35)

        arrow = "higher is better →" if task.higher_is_better \
            else "← lower is better"
        ax.set_xlabel(f"{task.metric}   ({arrow})", fontsize=8, color=TEXT_SECONDARY)
        n_test = int(scores[scores.task == key]["n_test"].iloc[0])
        ax.set_title(f"{key}   n={n_test}", fontsize=10, color=TEXT_PRIMARY)

        # Breathing room, so a confidence interval never runs into the frame
        # and gets read as truncated.
        ax.margins(x=0.09)
        ax.grid(axis="x", alpha=0.25, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(axis="both", length=0, labelsize=8, colors=TEXT_SECONDARY)

    # Identity in the legend; the encoding in a caption. Mixing the two put the
    # families on different rows, because a matplotlib legend fills
    # column-major and five entries over three columns splits them.
    handles = [
        plt.Line2D([], [], color=COLORS[f], marker="o", linewidth=2.0,
                   markersize=7, markeredgecolor="white", label=LABELS[f])
        for f in families
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=len(families), frameon=False,
        fontsize=8.5, labelcolor=TEXT_PRIMARY, bbox_to_anchor=(0.5, 0.015),
    )
    fig.text(
        0.5, -0.05,
        "Filled dot + thick bar: 5-seed ensemble with 95% bootstrap CI over test "
        "molecules.   Hollow dot + thin bar: mean single model \u00b1 seed std.\n"
        "Each panel has its own x-scale \u2014 compare within a panel, not across.",
        ha="center", va="top", fontsize=7.5, color=TEXT_SECONDARY, linespacing=1.6,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{RESULTS_DIR}/family_comparison.png", dpi=200,
                bbox_inches="tight", facecolor="white")
    print(f"figure -> {RESULTS_DIR}/family_comparison.png")


if __name__ == "__main__":
    main()
