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


def pred_path(task: str, model: str, seed: int, split: str = "test") -> str:
    """One file per (task, model, seed, split). Model names are slugified
    because 'morgan+xgboost' contains characters awkward in filenames.

    The test split keeps its original unsuffixed filename, so every file
    written before this argument existed is still found by the same call.
    Validation predictions get a suffix, and they exist for one reason:
    fitting a calibration on the test set is not calibration, it is cheating,
    so any temperature or sigma scale has to come from a held-out split.
    """
    slug = model.replace("+", "-").replace(" ", "-")
    suffix = "" if split == "test" else f"__{split}"
    return os.path.join(PREDS_DIR, f"{task}__{slug}__seed{seed}{suffix}.csv")


def save_predictions(
    task: str,
    model: str,
    seed: int,
    smiles: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
    split: str = "test",
) -> str:
    """Persist per-molecule test predictions.

    These are what make the paired model comparison and the whole abstention
    analysis possible without retraining anything, so they are written on every
    run rather than regenerated on demand.

    ``extra`` adds further per-molecule columns -- ``y_sigma`` for a model that
    predicts its own spread, for instance. Extra columns are additive, so files
    written before a column existed stay readable and nothing that reads
    ``y_pred`` needs to know about them.
    """
    ensure_dirs()
    path = pred_path(task, model, seed, split=split)
    frame = {
        "smiles_canonical": smiles,
        "y_true": np.asarray(y_true, dtype=float),
        "y_pred": np.asarray(y_pred, dtype=float),
    }
    for name, values in (extra or {}).items():
        values = np.asarray(values, dtype=float)
        if len(values) != len(frame["y_pred"]):
            raise ValueError(
                f"extra column {name!r} has {len(values)} values for "
                f"{len(frame['y_pred'])} molecules"
            )
        frame[name] = values
    pd.DataFrame(frame).to_csv(path, index=False)
    return path


def load_predictions(
    task: str, model: str, seed: int, split: str = "test"
) -> pd.DataFrame:
    return pd.read_csv(pred_path(task, model, seed, split=split))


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


def load_member_predictions(
    task: str, model: str, seeds: list[int], column: str = "y_pred",
    split: str = "test",
) -> pd.DataFrame:
    """Every seed's predictions for one model, aligned on canonical SMILES.

    Returns a frame indexed by canonical SMILES with one ``seed{n}`` column per
    seed plus ``y_true``. ``column`` selects which per-molecule quantity to
    gather -- the prediction by default, or ``y_sigma`` for a model that
    predicts its own spread. ``split`` defaults to the test predictions, so
    every call written before it existed behaves identically; ``"valid"`` is
    what a calibration has to be fitted on.

    One caveat for ``split="valid"``: the validation molecules differ between
    seeds by construction, since the protocol moves the train/valid boundary
    with the seed. The inner join below therefore returns only the molecules
    every seed happened to hold out, which is a *smaller* set than any single
    seed's validation split. That is correct for anything comparing seeds on
    shared molecules, and wrong for fitting a per-seed temperature -- fit those
    one seed at a time from ``load_predictions``.

    Joining on the molecule rather than trusting row order is the whole point.
    Two runs of the same pipeline do produce the same order today, but that
    assumption breaking would silently corrupt every paired statistic and
    every ensemble built downstream, with nothing raising.

    This lives here, not in a script, because the paired comparison and the
    uncertainty analysis both need it and two copies of a join is how two
    analyses end up disagreeing about what "the test set" is.
    """
    frames = [
        load_predictions(task, model, seed, split=split)
        .set_index("smiles_canonical")[column]
        .rename(f"seed{seed}")
        for seed in seeds
    ]
    truth = (
        load_predictions(task, model, seeds[0], split=split)
        .set_index("smiles_canonical")["y_true"]
    )
    return pd.concat(frames + [truth], axis=1).dropna()
