"""A valid paired test between signals that come from different ensembles.

Findings 20 and 22 both say a bigger cross-family ensemble gives a better
disagreement signal, and both carry the same caveat: the numbers compared are
not comparable. Each ensemble's normalised AURC is computed against *its own*
per-molecule errors, so a column mixes "orders mistakes better" with "makes
different mistakes", and no paired bootstrap applies.

The fix is to separate the two roles that an ensemble plays.

  * **The deployed model** decides which molecules are wrong. That fixes the
    risk vector -- the thing being ordered.
  * **The signal** only proposes an ordering of those molecules.

Nothing requires them to be the same ensemble. So: fix one deployed model,
then score every candidate signal against its errors. All signals now face an
identical risk vector on identical molecules, which is exactly the setting
``paired_aurc_bootstrap`` is valid in.

The deployed model is a choice, so the test is run under two of them -- the
10-member and the 20-member ensemble -- and a conclusion is only reported if
it holds under both. A result that depends on which model you deploy is a
result about that choice, not about the signals.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from toxdl.data.tdc_loader import TASKS
from toxdl.eval import selective as sel
from toxdl.eval.uncertainty import confidence_uncertainty, decompose, per_molecule_risk
from toxdl.utils.results import RESULTS_DIR, load_member_predictions, pred_path

SEEDS = [1, 2, 3, 4, 5]
CORE = ["morgan+xgboost", "gnn"]
EXTRA = ["gnn-multitask", "chemberta"]
N_BOOT = 10000


def families_for(task_key: str) -> list[str]:
    return CORE + [
        f for f in EXTRA
        if all(os.path.exists(pred_path(task_key, f, s)) for s in SEEDS)
    ]


def main() -> None:
    rows = []

    for key, task in TASKS.items():
        families = families_for(key)
        wide = {f: load_member_predictions(key, f, SEEDS) for f in families}

        common = wide[families[0]].index
        for f in families[1:]:
            common = common.intersection(wide[f].index)
        wide = {f: w.loc[common] for f, w in wide.items()}
        y = wide[families[0]]["y_true"].to_numpy()

        cols = [f"seed{s}" for s in SEEDS]
        members = {f: wide[f][cols].to_numpy().T for f in families}

        both = np.vstack([members[f] for f in CORE])
        allf = np.vstack([members[f] for f in families])
        if both.shape[0] == allf.shape[0]:
            print(f"{key}: no extra families present, nothing to compare")
            continue

        dec_both, dec_all = decompose(both, task.kind), decompose(allf, task.kind)

        # Candidate signals, all defined on the same molecules.
        signals = {
            "disagreement_10": dec_both["epistemic"],
            "disagreement_20": dec_all["epistemic"],
            "confidence_10": confidence_uncertainty(dec_both["mean"])
            if task.kind == "classification" else None,
            "confidence_20": confidence_uncertainty(dec_all["mean"])
            if task.kind == "classification" else None,
        }
        signals = {k: v for k, v in signals.items() if v is not None}

        # Two deployed models, i.e. two risk vectors. A conclusion has to hold
        # under both or it is about the deployment choice, not the signal.
        deployments = {"deployed_10": dec_both["mean"], "deployed_20": dec_all["mean"]}
        variants = ["error01", "abs"] if task.kind == "regression" else ["error01"]

        for dep_name, dep_pred in deployments.items():
            for variant in variants:
                if task.kind == "regression" and variant == "error01":
                    continue
                risk = per_molecule_risk(y, dep_pred, task.kind, variant=variant)

                for a, b in (
                    ("disagreement_20", "disagreement_10"),
                    ("confidence_20", "confidence_10"),
                ):
                    if a not in signals or b not in signals:
                        continue
                    res = sel.paired_aurc_bootstrap(
                        risk, signals[a], signals[b], n_boot=N_BOOT, seed=0
                    )
                    rows.append({
                        "task": key,
                        "deployed": dep_name,
                        "risk_variant": variant,
                        "signal_a": a,
                        "signal_b": b,
                        "naurc_a": sel.normalised_aurc(risk, signals[a]),
                        "naurc_b": sel.normalised_aurc(risk, signals[b]),
                        **res,
                    })

    if not rows:
        raise SystemExit("nothing to compare")

    frame = pd.DataFrame(rows)
    frame.to_csv(f"{RESULTS_DIR}/ensemble_signal_paired.csv", index=False)

    pd.set_option("display.width", 220)
    print("================ MORE MEMBERS: DOES THE SIGNAL IMPROVE? ================")
    print("(negative diff = the 20-member signal orders mistakes better)")
    print(
        frame[["task", "deployed", "signal_a", "signal_b", "naurc_a", "naurc_b",
               "diff", "lo", "hi", "significant"]].round(4).to_string(index=False)
    )

    print("\n--- does each conclusion hold under BOTH deployed models? ---")
    for (task, a, b), g in frame.groupby(["task", "signal_a", "signal_b"], sort=False):
        signs = set(np.sign(g["diff"].to_numpy()))
        agree = len(signs) == 1
        n_sig = int(g["significant"].sum())
        verdict = (
            f"robust, significant under {n_sig}/{len(g)}" if agree and n_sig
            else "robust in sign, not significant" if agree
            else "!! DIRECTION FLIPS with the deployed model"
        )
        print(f"  {task:<5} {a:<16} vs {b:<16} {verdict}")

    print("\nwritten to results/ensemble_signal_paired.csv")


if __name__ == "__main__":
    main()
