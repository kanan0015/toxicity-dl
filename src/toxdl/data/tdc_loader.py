"""Wrapper around the TDC ADMET benchmark group.

Everything downstream gets molecules from here and nowhere else. Keeping a
single door into the data is what makes the model comparison fair: if the
XGBoost baseline and the GNN both call load_task(), they cannot drift apart.

Two TDC behaviours drive the design of this file:

1. You must go through ``admet_group``, not the standalone dataset loaders.
   The standalone loaders let you choose your own split, which silently makes
   your numbers incomparable to the public leaderboard.

2. The *test* split is fixed by TDC. Only the train/valid boundary moves with
   the seed. This has a large consequence for how you report variance, and
   ``verify_test_split_is_fixed`` below exists to prove it rather than assert it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

import pandas as pd

TaskKind = Literal["classification", "regression"]


@dataclass(frozen=True)
class TaskSpec:
    """Static description of one benchmark task.

    Frozen (immutable) on purpose: this is configuration, not state. If some
    later code could mutate a TaskSpec, a bug in your training loop could
    quietly change what "the hERG task" means halfway through a sweep.
    """

    key: str
    """Our short name. Used in configs, filenames and results rows."""

    tdc_name: str
    """The exact string TDC expects. Note ld50 -> 'ld50_zhu'."""

    kind: TaskKind
    """Decides the loss, the output head, and which metric applies."""

    metric: str
    """The official TDC leaderboard metric for this task."""

    higher_is_better: bool
    """Direction of `metric`.

    This is the single most dangerous field in the file. MAE is an *error*:
    lower is better. If this were hardcoded as True somewhere downstream,
    model selection on LD50 would silently choose your *worst* checkpoint and
    nothing would crash to tell you. Centralising it here means the inversion
    is written once, not re-derived in the training loop, the ensembler and
    the risk-coverage curves.
    """


TASKS: dict[str, TaskSpec] = {
    "herg": TaskSpec(
        key="herg",
        tdc_name="herg",
        kind="classification",
        metric="roc-auc",
        higher_is_better=True,
    ),
    "ames": TaskSpec(
        key="ames",
        tdc_name="ames",
        kind="classification",
        metric="roc-auc",
        higher_is_better=True,
    ),
    "dili": TaskSpec(
        key="dili",
        tdc_name="dili",
        kind="classification",
        metric="roc-auc",
        higher_is_better=True,
    ),
    "ld50": TaskSpec(
        key="ld50",
        tdc_name="ld50_zhu",  # NOT "ld50" -- TDC's name carries the author
        kind="regression",
        metric="mae",
        higher_is_better=False,  # <- the inversion lives here and only here
    ),
}

# The three high-resolution tasks in the same benchmark group, kept separate
# from TASKS so that every number in findings 1-28 keeps its exact meaning.
#
# Why these exist as a second group. The four tasks above include the two
# smallest in admet_group -- DILI has 96 test molecules and hERG 132 -- and
# finding 1 showed that at that size the published leaderboard fits inside one
# model's confidence interval. These three carry 2,419-2,626 test molecules
# each, which is the resolution herg_karim had to be imported to get, except
# that these are standard benchmark tasks on the canonical splits with
# published leaderboards and no contamination to guard against.
#
# They are CYP450 inhibition, a drug-drug-interaction safety endpoint rather
# than toxicity proper. That is a real difference from hERG/Ames/DILI/LD50 and
# is the point: it tests whether finding 29's result is a fact about hERG or
# about molecular property prediction generally. Reported as a generalisation
# check, never folded into the four-task headline.
HIGH_POWER_TASKS: dict[str, TaskSpec] = {
    "cyp2d6": TaskSpec(
        key="cyp2d6",
        tdc_name="cyp2d6_veith",
        kind="classification",
        metric="roc-auc",
        higher_is_better=True,
    ),
    "cyp3a4": TaskSpec(
        key="cyp3a4",
        tdc_name="cyp3a4_veith",
        kind="classification",
        metric="roc-auc",
        higher_is_better=True,
    ),
    "cyp2c9": TaskSpec(
        key="cyp2c9",
        tdc_name="cyp2c9_veith",
        kind="classification",
        metric="roc-auc",
        higher_is_better=True,
    ),
}

ALL_TASKS: dict[str, TaskSpec] = {**TASKS, **HIGH_POWER_TASKS}

CLASSIFICATION_TASKS = [t for t in TASKS.values() if t.kind == "classification"]
REGRESSION_TASKS = [t for t in TASKS.values() if t.kind == "regression"]


# Instantiating admet_group re-reads every CSV from disk, which takes a couple
# of seconds. Called once per task per seed that becomes minutes of waiting
# across a sweep, so we hand back the same object.
_GROUP_CACHE: dict[str, object] = {}


def get_group(data_path: str = "data/tdc"):
    """Return the TDC ADMET benchmark group, downloading on first use.

    The makedirs call is not defensive padding. PyTDC's downloader calls
    ``os.mkdir(path)``, which creates exactly one directory level, so asking
    for "data/tdc" when "data/" does not exist raises FileNotFoundError from
    deep inside the library. Since data/ is gitignored, every fresh clone of
    this repo hits that -- including your teammate's.
    """
    os.makedirs(data_path, exist_ok=True)

    if data_path not in _GROUP_CACHE:
        from tdc.benchmark_group import admet_group

        _GROUP_CACHE[data_path] = admet_group(path=data_path)

    return _GROUP_CACHE[data_path]


def load_task(
    task: TaskSpec,
    seed: int,
    data_path: str = "data/tdc",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load one task's train / valid / test frames for a given seed.

    Each frame has columns ``Drug_ID``, ``Drug`` (SMILES) and ``Y`` (label).

    Deliberately does NOT standardise the molecules. Loading and cleaning stay
    separate so that the cleaning report can state exactly what cleaning
    removed -- a number that goes on the poster. Mixing the two would make
    "how many molecules did RDKit reject?" unanswerable.
    """
    group = get_group(data_path)

    benchmark = group.get(task.tdc_name)
    test = benchmark["test"]

    # Careful: seed is the FIRST positional argument in this TDC version.
    # Passing by keyword so a future reordering fails loudly instead of
    # silently swapping the seed and the benchmark name.
    train, valid = group.get_train_valid_split(
        seed=seed,
        benchmark=task.tdc_name,
        split_type="default",
    )

    return train, valid, test


def describe_task(task: TaskSpec, seed: int = 1, data_path: str = "data/tdc") -> dict:
    """Split sizes and label statistics for one task.

    Returns a flat dict so a list of these goes straight into a DataFrame.
    """
    train, valid, test = load_task(task, seed=seed, data_path=data_path)

    row = {
        "task": task.key,
        "tdc_name": task.tdc_name,
        "kind": task.kind,
        "metric": task.metric,
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
        "n_total": len(train) + len(valid) + len(test),
    }

    if task.kind == "classification":
        # Positive-class rate. If train and test differ a lot, AUROC is still
        # meaningful (it is rank-based) but accuracy and calibration are not
        # comparable across the splits -- worth knowing before you quote either.
        row["pos_rate_train"] = round(float(train["Y"].mean()), 4)
        row["pos_rate_valid"] = round(float(valid["Y"].mean()), 4)
        row["pos_rate_test"] = round(float(test["Y"].mean()), 4)
    else:
        row["y_mean_train"] = round(float(train["Y"].mean()), 4)
        row["y_std_train"] = round(float(train["Y"].std()), 4)
        row["y_min_train"] = round(float(train["Y"].min()), 4)
        row["y_max_train"] = round(float(train["Y"].max()), 4)

    return row


def verify_test_split_is_fixed(
    task: TaskSpec,
    seeds: tuple[int, int] = (1, 2),
    data_path: str = "data/tdc",
) -> dict:
    """Check empirically whether the test set changes with the seed.

    This produces the evidence for a claim in your report: that a standard
    deviation computed over 5 seeds measures *model initialisation* variance,
    not sampling variance over molecules. With a test set of ~130 molecules,
    those two quantities differ by a lot, and seed-std alone understates your
    real uncertainty.

    Returns a dict rather than a bool so the numbers can go in the write-up.
    """
    seed_a, seed_b = seeds

    train_a, _, test_a = load_task(task, seed=seed_a, data_path=data_path)
    train_b, _, test_b = load_task(task, seed=seed_b, data_path=data_path)

    ids_test_a = sorted(test_a["Drug_ID"].astype(str))
    ids_test_b = sorted(test_b["Drug_ID"].astype(str))
    ids_train_a = sorted(train_a["Drug_ID"].astype(str))
    ids_train_b = sorted(train_b["Drug_ID"].astype(str))

    test_identical = ids_test_a == ids_test_b
    train_identical = ids_train_a == ids_train_b

    return {
        "task": task.key,
        "seeds": f"{seed_a} vs {seed_b}",
        "n_test": len(ids_test_a),
        "test_identical": test_identical,
        "train_identical": train_identical,
        # The expected result: test fixed, train shuffled. Anything else means
        # an assumption in the variance analysis needs revisiting.
        "as_expected": test_identical and not train_identical,
    }


if __name__ == "__main__":
    # Block 2 checkpoint. Run with:  python -m toxdl.data.tdc_loader
    rows = [describe_task(task) for task in TASKS.values()]
    summary = pd.DataFrame(rows)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print("\n=== split sizes and label statistics (seed=1) ===")
    print(summary.to_string(index=False))

    print("\n=== is the test split fixed across seeds? ===")
    for task in TASKS.values():
        print(verify_test_split_is_fixed(task))
