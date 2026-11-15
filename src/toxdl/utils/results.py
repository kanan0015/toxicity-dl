"""The single results store.

Every model family writes rows with the same columns, and nothing downstream
knows which model produced a row. Two reasons that matters:

  1. The comparison table, the plots and the statistics are then written once,
     not once per model. Divergent reporting code is how two models get
     compared under two different metrics without anyone noticing.
  2. The paired statistics need per-molecule predictions from two models
     aligned on the same molecule. Storing predictions keyed on canonical
     SMILES makes that alignment a join rather than an assumption about row
     order.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

RESULTS_DIR = "results"
PREDS_DIR = os.path.join(RESULTS_DIR, "preds")

RUN_COLUMNS = [
    "task",
    "model",
    "seed",
    "metric",
    "value",
    "ci_lo",
    "ci_hi",
    "ci_width",
    "min_detectable_gap",
    "n_train",
    "n_valid",
    "n_test",
    "leaked_molecules",
]


def ensure_dirs() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PREDS_DIR, exist_ok=True)


def pred_path(task: str, model: str, seed: int) -> str:
    """One file per (task, model, seed). Model names are slugified because
    'morgan+xgboost' contains characters that are awkward in filenames.
    """
    slug = model.replace("+", "-").replace(" ", "-")
    return os.path.join(PREDS_DIR, f"{task}__{slug}__seed{seed}.csv")


def save_predictions(
    task: str,
    model: str,
    seed: int,
    smiles: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> str:
    """Persist per-molecule test predictions.

    These are what make the paired model comparison and the whole abstention
    analysis possible without retraining anything, so they are written on every
    run rather than regenerated on demand.
    """
    ensure_dirs()
    path = pred_path(task, model, seed)
    pd.DataFrame(
        {
            "smiles_canonical": smiles,
            "y_true": np.asarray(y_true, dtype=float),
            "y_pred": np.asarray(y_pred, dtype=float),
        }
    ).to_csv(path, index=False)
    return path


def load_predictions(task: str, model: str, seed: int) -> pd.DataFrame:
    return pd.read_csv(pred_path(task, model, seed))


def summarise(runs: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-seed rows into one row per (task, model).

    Carries both spreads deliberately. The seed standard deviation describes
    model stability on a fixed test set; the bootstrap width describes what a
    different draw of test molecules would do. Reporting only one of them is
    the single most common way small-benchmark results get overstated.
    """
    return (
        runs.groupby(["task", "model", "metric"])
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


def load_runs(filenames: list[str] | None = None) -> pd.DataFrame:
    """Concatenate every per-model run table that exists."""
    filenames = filenames or ["baseline_runs.csv", "gnn_runs.csv"]
    frames = []
    for name in filenames:
        path = os.path.join(RESULTS_DIR, name)
        if os.path.exists(path):
            frames.append(pd.read_csv(path))
    if not frames:
        return pd.DataFrame(columns=RUN_COLUMNS)
    return pd.concat(frames, ignore_index=True)
