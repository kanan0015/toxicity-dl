"""Does the ensemble know when it is wrong?

    python scripts/run_uncertainty.py

This is the project's main experiment, and it trains nothing. Every number
comes from the per-molecule test predictions already in results/preds/, which
is why it runs in under a minute on a laptop with no GPU.

Writes into results/:
    uncertainty_signals.csv   one row per (task, ensemble, signal): nAURC, AURC,
                              Spearman rank correlation with error, and the
                              coverage at which error halves
    uncertainty_paired.csv    paired bootstrap between competing signals
    selective_curves.csv      full risk-coverage and metric-vs-coverage curves
    calibration.csv           ECE and Brier, single members vs the ensemble
    selective_prediction.png  the poster figure

Three things this script is careful about.

**It separates signal quality from prediction quality.** Within one task every
signal is scored against the *same* risk vector -- the ensemble's own
per-molecule error. So a signal that scores well is better at *ordering* the
same mistakes, not better at making fewer of them. Whether ensembling improves
the predictions themselves is a different question, and compare_models.py
already answered it (it does, in 8 of 8 task-model combinations).

**It compares against two baselines that need no ensemble.** A single model's
own probability (confidence) and a nearest-neighbour Tanimoto distance to the
training molecules (no model at all). An ensemble that cannot beat both of
those has not earned its five-fold cost, and saying so is a result.

**Note on total uncertainty for classification.** Total predictive variance is
p(1-p), which is a strictly decreasing function of |p - 0.5|. As a *ranking*
of molecules it is therefore identical to confidence, so it is not reported as
a separate signal -- it would be the same column under another name. The
decomposition still matters, because epistemic and aleatoric split that total
into a part more data could fix and a part it could not.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # no display on a headless run; must precede pyplot
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from toxdl.data.standardize import standardize_splits
from toxdl.data.tdc_loader import TASKS, load_task
from toxdl.eval import selective as sel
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
# The two point-prediction families, which are the ones that can be compared
# like for like. The Gaussian-head GNN is added separately per task, because it
# exists only for regression and carries an extra per-molecule column.
FAMILIES = ["morgan+xgboost", "gnn"]
GAUSSIAN_FAMILY = "gnn-gaussian"

# Families included when their predictions exist, and skipped silently when
# they do not, so this script still runs on a fresh clone that has only the two
# core families trained. The multi-task GNN is a third inductive bias for the
# cross-family ensemble -- which is now its main reason to be here, given it
# loses on the two large tasks.
OPTIONAL_FAMILIES = ["gnn-multitask", "chemberta"]


def families_for(task_key: str) -> list[str]:
    extra = [
        f for f in OPTIONAL_FAMILIES
        if all(os.path.exists(pred_path(task_key, f, s)) for s in SEEDS)
    ]
    return FAMILIES + extra

# The family plotted in the figure. The CSVs carry every ensemble, but a
# four-panel figure with three curves each is already dense, and this is the
# family that wins on three of the four tasks.
FIGURE_FAMILY = "morgan+xgboost"

# ...except on LD50, where only the Gaussian head has a predicted-noise signal
# at all, and plotting a family without one would hide the section's result.
FIGURE_FAMILY_BY_TASK = {"ld50": "gnn-gaussian"}


def figure_family(task_key: str) -> str:
    return FIGURE_FAMILY_BY_TASK.get(task_key, FIGURE_FAMILY)

N_BOOT = 10000
"""Resamples for the paired signal contests.

Raised from 1000 because a percentile bootstrap cannot report a p-value below
2/n_boot, and multiple-testing correction over this many contests needs
thresholds well under that floor. At 1000 the smallest reportable p was 0.002
while Holm's first threshold across 153 contests is 0.000327 -- so every test
failed correction automatically, whatever the effect size. That is a
resolution limit masquerading as a negative result."""

N_NULL = 1000

# Curves are computed down to MIN_RETAINED molecules but only plotted to
# here: below 20% coverage DILI has 19 molecules left and the curves are noise.
PLOT_MIN_COVERAGE = 0.2


def pooled_training_molecules(task) -> tuple[list[str], bool]:
    """The molecules the ensemble collectively trained on.

    Also checks the claim this rests on: TDC fixes the test split and moves
    only the train/valid boundary, so train+valid should be the same molecule
    set at every seed. Verified rather than asserted in a comment, because if
    it were false then "distance to training data" would mean something
    different for every member and the whole baseline would be ill-defined.
    """
    pools = []
    for seed in SEEDS:
        train, valid, test = load_task(task, seed=seed)
        train, valid, test, _ = standardize_splits(
            train, valid, test, task_key=task.key, kind=task.kind
        )
        pools.append(
            training_pool(
                train["smiles_canonical"].tolist(),
                valid["smiles_canonical"].tolist(),
            )
        )

    stable = all(set(p) == set(pools[0]) for p in pools[1:])
    return pools[0], stable


def signals_for(
    P: np.ndarray,
    kind: str,
    distance: np.ndarray,
    sigma: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Every uncertainty signal under test, for one ensemble.

    Higher means less trustworthy for all of them, so they are all ordered the
    same way by the selective-prediction code.
    """
    dec = decompose(P, kind, sigma)
    out: dict[str, np.ndarray] = {
        # Disagreement between members: the part more data could fix.
        "epistemic_var": dec["epistemic"],
        # The no-model baseline.
        "distance_to_train": distance,
    }
    if kind == "classification":
        out["epistemic_mi"] = mutual_information(P)
        out["aleatoric"] = dec["aleatoric"]
        # The ensemble's own averaged probability, and one single member's.
        # Both are "confidence"; the second is what you have without ensembling.
        out["confidence_ensemble"] = confidence_uncertainty(dec["mean"])
        out["confidence_single"] = confidence_uncertainty(P[0])
    elif sigma is not None:
        # A regression model that predicts its own spread. This is the
        # counterpart of the confidence signal that dominates on the
        # classification tasks, and the reason the Gaussian head was built.
        out["aleatoric"] = dec["aleatoric"]
        out["total"] = dec["total"]
    return out


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    signal_rows, paired_rows, curve_rows, calib_rows = [], [], [], []

    for key, task in TASKS.items():
        print(f"\n=== {key} ({task.kind}, {task.metric}) ===")

        # ---- the molecules, shared by every analysis below ---------------
        families = families_for(key)
        wide = {f: load_member_predictions(key, f, SEEDS) for f in families}
        common = wide[families[0]].index
        for f in families[1:]:
            common = common.intersection(wide[f].index)
        wide = {f: w.loc[common] for f, w in wide.items()}

        y = wide[families[0]]["y_true"].to_numpy()
        for f in families[1:]:
            assert np.allclose(y, wide[f]["y_true"].to_numpy()), f"{key}: labels differ"
        test_smiles = list(common)

        pool, stable = pooled_training_molecules(task)
        print(f"  training pool {len(pool)} molecules, seed-invariant: {stable}")
        if not stable:
            print("  !! pool differs between seeds -- distance baseline is ill-defined")

        distance = tanimoto_distance_to_train(test_smiles, pool, k=1)
        print(
            f"  nearest-neighbour distance to train: "
            f"median {np.nanmedian(distance):.3f}, max {np.nanmax(distance):.3f}"
        )

        # ---- one entry per ensemble, including the cross-family one ------
        cols = [f"seed{s}" for s in SEEDS]
        ensembles = {f: (wide[f][cols].to_numpy().T, None) for f in families}
        # Ten members spanning two inductive biases. If disagreement is the
        # useful signal, members that differ by more than a random seed should
        # carry more of it -- this is the cheapest available test of that.
        #
        # Deliberately still the original two families. Finding 11 quotes exact
        # nAURC numbers for "both-families", and silently redefining the name
        # to mean three families would invalidate those numbers while leaving
        # the label in place -- the worst kind of change to a results file.
        ensembles["both-families"] = (
            np.vstack([ensembles[f][0] for f in FAMILIES]),
            None,
        )
        if len(families) > len(FAMILIES):
            # A third inductive bias, under its own name. The multi-task
            # encoder saw 9,641 molecules instead of one task's few hundred, so
            # its errors should decorrelate from both point families -- which is
            # the only mechanism by which finding 11 got its rescue.
            ensembles["all-families"] = (
                np.vstack([ensembles[f][0] for f in families]),
                None,
            )

        # The Gaussian-head GNN, where it has been trained. Its members carry a
        # predicted sigma per molecule, which is what gives regression an
        # aleatoric term at all.
        if all(os.path.exists(pred_path(key, GAUSSIAN_FAMILY, s)) for s in SEEDS):
            g_mu = load_member_predictions(key, GAUSSIAN_FAMILY, SEEDS).loc[common]
            g_sd = load_member_predictions(
                key, GAUSSIAN_FAMILY, SEEDS, column="y_sigma"
            ).loc[common]
            ensembles[GAUSSIAN_FAMILY] = (
                g_mu[cols].to_numpy().T,
                g_sd[cols].to_numpy().T,
            )
            print(f"  + {GAUSSIAN_FAMILY}: median predicted sigma "
                  f"{np.median(g_sd[cols].to_numpy()):.3f}")

        for name, (P, S) in ensembles.items():
            dec = decompose(P, task.kind, S)
            ens_pred = dec["mean"]
            # The signals describe the ensemble, not the risk, so they are
            # built once and then graded against every risk definition.
            signals = signals_for(P, task.kind, distance, S)

            for variant in risk_variants(task.kind):
                risk = per_molecule_risk(y, ens_pred, task.kind, variant=variant)

                # What a signal that knows nothing scores on THIS risk vector
                # with THIS many molecules. Without it, "0.9 is better than
                # chance" is not a claim the sample size supports.
                null = sel.random_null_aurc(risk, n_draws=N_NULL)
                null_p05 = float(np.percentile(null, 5))

                graded = dict(signals)
                graded["_oracle"] = risk  # the best any signal could do

                for sig_name, sig in graded.items():
                    n_aurc = sel.normalised_aurc(risk, sig)
                    rho = spearmanr(sig, risk, nan_policy="omit").statistic
                    signal_rows.append(
                        {
                            "task": key,
                            "ensemble": name,
                            "n_members": P.shape[0],
                            "risk_variant": variant,
                            "signal": sig_name,
                            "metric": task.metric,
                            "normalised_aurc": n_aurc,
                            "aurc": sel.aurc(risk, sig),
                            "spearman_with_error": float(rho),
                            "coverage_to_halve_error": sel.coverage_for_risk_reduction(
                                risk, sig, fraction=0.5
                            ),
                            "null_mean": float(null.mean()),
                            "null_p05": null_p05,
                            # The minimum bar for claiming the signal carries
                            # any information at this sample size.
                            "beats_chance": bool(n_aurc < null_p05),
                            "n_test": len(risk),
                        }
                    )

                    rc = sel.risk_coverage_curve(risk, sig)
                    mc = sel.selective_metric_curve(y, ens_pred, sig, task.metric)
                    comp = sel.retained_composition(y, ens_pred, sig, task.kind)
                    for c, r, k_kept, v, pos, err in zip(
                        rc["coverage"],
                        rc["risk"],
                        rc["n_kept"],
                        mc["value"],
                        comp["positive_rate"],
                        comp["error_rate"],
                    ):
                        curve_rows.append(
                            {
                                "task": key,
                                "ensemble": name,
                                "signal": sig_name,
                                "risk_variant": variant,
                                "coverage": float(c),
                                "n_kept": int(k_kept),
                                "risk": float(r),
                                "metric": task.metric,
                                "metric_value": float(v),
                                # Recorded because they explain the AUROC
                                # curves: abstaining on an imbalanced task
                                # strips the minority class, and AUROC on the
                                # remainder is not comparable to the full set.
                                "positive_rate": float(pos),
                                "error_rate": float(err),
                            }
                        )

                # ---- the comparisons the contribution stands on ----------
                contests = [("epistemic_var", "distance_to_train")]
                if "aleatoric" in signals and task.kind == "regression":
                    # Does the model's own noise estimate beat the no-model
                    # baseline, and does it beat member disagreement?
                    contests += [
                        ("aleatoric", "distance_to_train"),
                        ("aleatoric", "epistemic_var"),
                    ]
                if task.kind == "classification":
                    contests += [
                        ("confidence_ensemble", "distance_to_train"),
                        ("epistemic_var", "confidence_ensemble"),
                        ("confidence_ensemble", "confidence_single"),
                    ]
                for a, b in contests:
                    res = sel.paired_aurc_bootstrap(
                        risk, signals[a], signals[b], n_boot=N_BOOT
                    )
                    paired_rows.append(
                        {
                            "task": key,
                            "ensemble": name,
                            "risk_variant": variant,
                            "signal_a": a,
                            "signal_b": b,
                            **res,
                        }
                    )

            # ---- calibration: does averaging members help? ---------------
            if task.kind == "classification":
                member_ece, member_brier = [], []
                for m in range(P.shape[0]):
                    e, _ = sel.expected_calibration_error(y, P[m])
                    member_ece.append(e)
                    member_brier.append(sel.brier_score(y, P[m]))
                ens_ece, table = sel.expected_calibration_error(y, ens_pred)
                calib_rows.append(
                    {
                        "task": key,
                        "ensemble": name,
                        "member_ece_mean": float(np.mean(member_ece)),
                        "ensemble_ece": ens_ece,
                        "member_brier_mean": float(np.mean(member_brier)),
                        "ensemble_brier": sel.brier_score(y, ens_pred),
                        "n_test": len(y),
                    }
                )
                if name == figure_family(key):
                    pd.DataFrame(table).assign(task=key).to_csv(
                        f"{RESULTS_DIR}/reliability_{key}.csv", index=False
                    )

    signals_df = pd.DataFrame(signal_rows)
    paired_df = pd.DataFrame(paired_rows)
    curves_df = pd.DataFrame(curve_rows)
    calib_df = pd.DataFrame(calib_rows)

    signals_df.to_csv(f"{RESULTS_DIR}/uncertainty_signals.csv", index=False)
    paired_df.to_csv(f"{RESULTS_DIR}/uncertainty_paired.csv", index=False)
    curves_df.to_csv(f"{RESULTS_DIR}/selective_curves.csv", index=False)
    calib_df.to_csv(f"{RESULTS_DIR}/calibration.csv", index=False)

    _report(signals_df, paired_df, curves_df, calib_df)
    _figure(curves_df, signals_df)
    print("\nwritten to results/")


def _report(signals_df, paired_df, curves_df, calib_df) -> None:
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 80)

    for variant in signals_df.risk_variant.unique():
        sub = signals_df[signals_df.risk_variant == variant]
        print(f"\n============ SIGNAL QUALITY, risk={variant} "
              "(normalised AURC: 0=oracle, 1=chance, lower is better) ============")
        pivot = sub.pivot_table(
            index=["task", "ensemble"], columns="signal", values="normalised_aurc"
        )
        print(pivot.round(3).to_string())
        print("\n  chance bar (5th percentile of 1000 random signals) -- a signal")
        print("  must come in BELOW this to be claimed informative:")
        bar = sub.groupby("task")[["null_p05", "n_test"]].first()
        print("   " + "  ".join(
            f"{k}: {v.null_p05:.3f} (n={int(v.n_test)})" for k, v in bar.iterrows()
        ))
        informative = sub[sub.beats_chance & ~sub.signal.str.startswith("_")]
        print(f"\n  signals clearing that bar: {len(informative)} of "
              f"{len(sub[~sub.signal.str.startswith('_')])}")
        if not informative.empty:
            print(informative.groupby(["task", "ensemble"])["signal"]
                  .apply(lambda s: ", ".join(sorted(s))).to_string())

    print("\n================ PAIRED BOOTSTRAP (negative diff = A better) ================")
    sig_only = paired_df[paired_df.significant]
    print(f"{len(sig_only)} of {len(paired_df)} contests resolve.")
    print(
        paired_df[
            ["task", "ensemble", "risk_variant", "signal_a", "signal_b",
             "diff", "lo", "hi", "significant"]
        ].round(3).to_string(index=False)
    )

    print("\n================ CALIBRATION ================")
    if not calib_df.empty:
        c = calib_df.copy()
        c["ece_improved"] = c.ensemble_ece < c.member_ece_mean
        c["brier_improved"] = c.ensemble_brier < c.member_brier_mean
        print(c.round(4).to_string(index=False))
        print(f"\n  ensembling improved ECE in {int(c.ece_improved.sum())}/{len(c)} "
              f"and Brier in {int(c.brier_improved.sum())}/{len(c)} cases")

    print("\n================ WHAT ABSTENTION ACTUALLY BUYS ================")
    print("official metric on the retained molecules, ordered by each signal\n")
    for task in curves_df.task.unique():
        base = curves_df[(curves_df.task == task)
                         & (curves_df.ensemble == figure_family(task))
                         & (curves_df.risk_variant.isin(["brier", "abs"]))]
        if base.empty:
            continue
        metric = base.metric.iloc[0]
        print(f"  {task} ({metric}, {figure_family(task)}):")
        for sig in ("confidence_ensemble", "aleatoric", "epistemic_var",
                    "distance_to_train"):
            s = base[base.signal == sig]
            if s.empty:
                continue
            full = s[np.isclose(s.coverage, 1.0)].iloc[0]
            at70 = s.iloc[(s.coverage - 0.70).abs().argmin()]
            at50 = s.iloc[(s.coverage - 0.50).abs().argmin()]
            arrow = "improves" if (
                (at70.metric_value > full.metric_value) == (metric == "roc-auc")
            ) else "WORSENS"
            line = (f"    {sig:<20} {metric} 100%: {full.metric_value:.3f}  "
                    f"70%: {at70.metric_value:.3f}  50%: {at50.metric_value:.3f}"
                    f"  -> {arrow}")
            if np.isfinite(full.error_rate):
                # The same predictions judged by error rate instead. Where this
                # disagrees with the metric column, the metric is the problem.
                line += (f"\n{'':<24} err  100%: {full.error_rate:.3f}  "
                         f"70%: {at70.error_rate:.3f}  50%: {at50.error_rate:.3f}"
                         f"   positives {full.positive_rate:.0%}"
                         f" -> {at50.positive_rate:.0%}")
            print(line)


def _figure(curves_df: pd.DataFrame, signals_df: pd.DataFrame) -> None:
    """Two rows: per-molecule risk, then the official metric, against coverage."""
    tasks = list(TASKS)
    shown = [
        ("epistemic_var", "C0", "ensemble disagreement"),
        ("confidence_ensemble", "C1", "confidence"),
        ("distance_to_train", "C2", "distance to train"),
        ("aleatoric", "C3", "aleatoric (expected noise)"),
        ("_oracle", "0.35", "oracle (best possible)"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(15, 10))

    for col, key in enumerate(tasks):
        task = TASKS[key]
        sub = curves_df[
            (curves_df.task == key)
            & (curves_df.ensemble == figure_family(key))
            & (curves_df.risk_variant.isin(["brier", "abs"]))
        ]

        for sig, color, label in shown:
            s = sub[sub.signal == sig].sort_values("coverage")
            if s.empty:
                continue
            style = "--" if sig.startswith("_") else "-"
            axes[0, col].plot(
                s.coverage, s.risk, style, color=color,
                label=label if col == 0 else None, lw=1.8,
            )
            axes[1, col].plot(
                s.coverage, s.metric_value, style, color=color,
                label=label if col == 0 else None, lw=1.8,
            )
            if not sig.startswith("_") and np.isfinite(s.error_rate).any():
                axes[2, col].plot(
                    s.coverage, s.error_rate, style, color=color,
                    label=label if col == 0 else None, lw=1.8,
                )

        full = sub[(sub.signal == "epistemic_var") & np.isclose(sub.coverage, 1.0)]
        if not full.empty:
            # Full-coverage risk IS the expected risk of a random ordering at
            # every coverage, so this flat line is the chance reference --
            # analytic rather than one noisy random draw.
            axes[0, col].axhline(
                full.iloc[0].risk, ls=":", color="0.55", lw=1.4,
                label="chance" if col == 0 else None,
            )
            axes[1, col].axhline(
                full.iloc[0].metric_value, ls=":", color="0.55", lw=1.4,
                label="no abstention" if col == 0 else None,
            )

        # Third row: the error rate on the same retained molecules, plus how
        # the class balance drifts. Together these explain the second row.
        conf = sub[sub.signal == "confidence_ensemble"].sort_values("coverage")
        if not conf.empty and np.isfinite(conf.positive_rate).any():
            twin = axes[2, col].twinx()
            twin.plot(conf.coverage, conf.positive_rate, ":", color="0.3", lw=1.4)
            twin.set_ylim(0, 1)
            twin.set_ylabel("positive rate (dotted)" if col == 3 else "", fontsize=8)
        elif conf.empty or not np.isfinite(conf.positive_rate).any():
            axes[2, col].text(
                0.5, 0.5, "regression:\nno 0/1 error", ha="center", va="center",
                transform=axes[2, col].transAxes, fontsize=9, color="0.5",
            )

        axes[0, col].set_title(
            f"{key}  (n={int(sub.n_kept.max())})\n{figure_family(key)}", fontsize=10
        )
        axes[0, col].set_ylabel("mean risk of retained" if col == 0 else "")
        axes[1, col].set_ylabel(task.metric)
        axes[2, col].set_ylabel("error rate" if col == 0 else "")
        for row in (0, 1, 2):
            axes[row, col].set_xlabel("coverage")
            axes[row, col].grid(alpha=0.3)
            # Reversed so abstention increases to the right, and stopped at
            # 20%: below that DILI is down to 19 molecules and every curve is
            # noise. The CSV keeps the full range down to MIN_RETAINED.
            axes[row, col].set_xlim(1.02, PLOT_MIN_COVERAGE)

    axes[0, 0].legend(fontsize=7, loc="lower left")
    axes[1, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(
        "Selective prediction  --  5-seed ensembles\n"
        "top: per-molecule risk of the molecules kept   |   "
        "middle: official metric recomputed on them   |   "
        "bottom: 0/1 error rate, retained positive rate dotted\n"
        "x reversed: abstention increases to the right   |   "
        "aleatoric is mean p(1-p) for classification, the Gaussian head's "
        "predicted variance for LD50",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f"{RESULTS_DIR}/selective_prediction.png", dpi=160)
    print(f"figure -> {RESULTS_DIR}/selective_prediction.png")


if __name__ == "__main__":
    main()
