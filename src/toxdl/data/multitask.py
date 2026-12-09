"""Pool the four tasks into one labelled set, honestly.

The multi-task hypothesis in this project is *not* that toxicity labels are
correlated. For the two small tasks they barely co-occur at all: hERG shares
19 molecules with DILI. The hypothesis is about the encoder -- that a shared
representation trained on 11,281 molecules generalises better than one trained
on hERG's 453.

Testing that honestly runs into a problem the single-task setup never had.

TDC fixes each task's test set independently, so a molecule can sit in LD50's
*training* split and Ames's *test* split at the same time. There are 296 such
molecules; LD50's pool alone contains 117 Ames test molecules. A shared
encoder trained on the naive union would therefore have seen a tenth of
Ames's test set, and Ames's multi-task score would be inflated by an amount
nobody could estimate after the fact.

So every molecule appearing in *any* task's test set is removed from the
*whole* pool. This costs the multi-task model training data that the
single-task models were entitled to use, which biases the comparison against
the new model. That is the right direction for the bias to run, and the exact
count removed per task is reported rather than absorbed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from toxdl.data.graphs import mol_to_graph
from toxdl.data.standardize import standardize_splits
from toxdl.data.tdc_loader import TASKS, load_task


_HELD_OUT_CACHE: dict[tuple, frozenset] = {}


def held_out_molecules(
    task_keys: list[str] | None = None, data_path: str = "data/tdc"
) -> frozenset[str]:
    """Every canonical molecule appearing in any task's test split.

    Nothing in this set may be trained on by a model that will be scored on
    any of the four test sets.

    Cached and seed-free, which is sound because TDC fixes the test splits --
    only the train/valid boundary moves with the seed. ``run_multitask.py``
    re-verifies that on every seed rather than taking it on faith, so if the
    assumption ever broke a run would fail loudly instead of quietly reusing a
    stale set.
    """
    task_keys = task_keys or list(TASKS)
    cache_key = (tuple(sorted(task_keys)), data_path)

    if cache_key not in _HELD_OUT_CACHE:
        molecules: set[str] = set()
        for key in task_keys:
            task = TASKS[key]
            train, valid, test = load_task(task, seed=1, data_path=data_path)
            _, _, test, _ = standardize_splits(
                train, valid, test, task_key=key, kind=task.kind
            )
            molecules |= set(test["smiles_canonical"])
        _HELD_OUT_CACHE[cache_key] = frozenset(molecules)

    return _HELD_OUT_CACHE[cache_key]


def filter_held_out(
    frame, task_keys: list[str] | None = None, data_path: str = "data/tdc"
) -> tuple[object, int]:
    """Drop rows whose molecule sits in any task's test split.

    Exists so the single-task control can train on *exactly* the data the
    multi-task model was allowed, leaving the shared encoder as the only
    difference between the two runs. Without that control a multi-task result
    on DILI would be uninterpretable: DILI loses 16% of its training molecules
    to the guard, so a drop could be negative transfer or could be the missing
    data, and no amount of staring at the numbers would separate them.
    """
    keep = ~frame["smiles_canonical"].isin(held_out_molecules(task_keys, data_path))
    return frame[keep].reset_index(drop=True), int((~keep).sum())


def _per_task_splits(task_keys: list[str], seed: int, data_path: str) -> dict[str, dict]:
    """Cleaned train / valid / test frames per task, exactly as the
    single-task scripts build them. Same loader, same standardisation call --
    anything else here would be a confound in the comparison."""
    out = {}
    for key in task_keys:
        task = TASKS[key]
        train, valid, test = load_task(task, seed=seed, data_path=data_path)
        train, valid, test, _ = standardize_splits(
            train, valid, test, task_key=key, kind=task.kind
        )
        out[key] = {"train": train, "valid": valid, "test": test, "task": task}
    return out


def _assemble(frames: dict[str, pd.DataFrame], task_keys: list[str]) -> pd.DataFrame:
    """One row per unique molecule, with a label and a mask column per task.

    The mask is what makes a partially labelled pool trainable: a molecule
    measured for Ames but not DILI contributes to Ames's loss term and is
    invisible to DILI's. Without it, an unlabelled task would have to be filled
    with a sentinel, and the model would be trained to predict the sentinel.
    """
    rows: dict[str, dict] = {}

    for key in task_keys:
        frame = frames[key]
        for smiles, y in zip(frame["smiles_canonical"], frame["Y"]):
            row = rows.setdefault(
                smiles,
                {"smiles_canonical": smiles}
                | {f"y_{k}": 0.0 for k in task_keys}
                | {f"m_{k}": 0.0 for k in task_keys},
            )
            # A molecule can be duplicated across a task's own splits only if
            # standardisation deduplicated them separately; last write wins,
            # and the mask stays 1 either way.
            row[f"y_{key}"] = float(y)
            row[f"m_{key}"] = 1.0

    return pd.DataFrame(list(rows.values())).reset_index(drop=True)


def build_multitask_frames(
    seed: int,
    task_keys: list[str] | None = None,
    data_path: str = "data/tdc",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict]:
    """Return (train_pool, valid_pool, per-task test frames, report).

    The test frames come back untouched and per task, so multi-task evaluation
    runs on byte-identical molecules to the single-task runs and the two sets
    of numbers are directly comparable.
    """
    task_keys = task_keys or list(TASKS)
    splits = _per_task_splits(task_keys, seed, data_path)

    # --- the leakage guard ------------------------------------------------
    # One definition, shared with the single-task control, so "trained on the
    # same molecules" is enforced by the code rather than by coincidence.
    held_out = held_out_molecules(task_keys, data_path)

    report: dict = {"seed": seed, "n_held_out_molecules": len(held_out)}

    clean_train, clean_valid = {}, {}
    for key in task_keys:
        for which, store in (("train", clean_train), ("valid", clean_valid)):
            frame = splits[key][which]
            keep = ~frame["smiles_canonical"].isin(held_out)
            store[key] = frame[keep].reset_index(drop=True)
            report[f"dropped_{which}_{key}"] = int((~keep).sum())

    train_pool = _assemble(clean_train, task_keys)
    valid_pool = _assemble(clean_valid, task_keys)

    # A molecule in task A's train split and task B's valid split would make
    # early stopping read a metric on a molecule the encoder has already seen.
    # Train keeps it; validation is what must stay clean, and it is only used
    # to choose an epoch, so losing a few rows there costs nothing.
    seen = set(train_pool["smiles_canonical"])
    overlap = valid_pool["smiles_canonical"].isin(seen)
    report["dropped_valid_seen_in_train"] = int(overlap.sum())
    valid_pool = valid_pool[~overlap].reset_index(drop=True)

    report["n_train_pool"] = len(train_pool)
    report["n_valid_pool"] = len(valid_pool)
    for key in task_keys:
        report[f"n_train_labelled_{key}"] = int(train_pool[f"m_{key}"].sum())
        report[f"n_valid_labelled_{key}"] = int(valid_pool[f"m_{key}"].sum())

    test_frames = {key: splits[key]["test"] for key in task_keys}
    return train_pool, valid_pool, test_frames, report


def pool_to_graphs(
    pool: pd.DataFrame, task_keys: list[str]
) -> tuple[list, int]:
    """Featurise a multi-task pool. Each graph carries y and y_mask of width
    len(task_keys), so one batch serves every head at once.

    Shape (1, n_tasks) rather than (n_tasks,) on purpose: PyG concatenates
    along dimension 0 when batching, which turns B molecules into (B, n_tasks)
    as the loss expects. A flat vector would concatenate into one long 1-D
    tensor and the masking would silently address the wrong molecules.
    """
    y_cols = [f"y_{k}" for k in task_keys]
    m_cols = [f"m_{k}" for k in task_keys]

    labels = pool[y_cols].to_numpy(dtype=np.float32)
    masks = pool[m_cols].to_numpy(dtype=np.float32)

    graphs, n_failed = [], 0
    for i, smiles in enumerate(pool["smiles_canonical"]):
        graph = mol_to_graph(smiles)
        if graph is None:
            n_failed += 1
            continue
        graph.y = torch.from_numpy(labels[i]).reshape(1, -1)
        graph.y_mask = torch.from_numpy(masks[i]).reshape(1, -1)
        graphs.append(graph)

    return graphs, n_failed


if __name__ == "__main__":
    # Checkpoint: what does pooling cost, and what does it buy?
    train_pool, valid_pool, test_frames, report = build_multitask_frames(seed=1)

    print("=== multi-task pool, seed 1 ===")
    for k, v in report.items():
        print(f"  {k:<32} {v}")

    keys = list(TASKS)
    n_tasks_per_molecule = train_pool[[f"m_{k}" for k in keys]].sum(axis=1)
    print("\nmolecules carrying n labels:")
    print(n_tasks_per_molecule.value_counts().sort_index().to_string())
