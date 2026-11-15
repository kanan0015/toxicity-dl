"""Run the single-task message-passing GNN across all four tasks and five seeds.

    python scripts/run_gnn.py
    python scripts/run_gnn.py --tasks herg dili --seeds 1 2

Deliberately a near-copy of run_baseline.py's structure: same loader, same
standardisation call, same leakage check, same metric and bootstrap code. The
only difference is the model. Anything else differing between the two scripts
would be a confound in the headline comparison.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from toxdl.data.graphs import frame_to_graphs
from toxdl.data.standardize import assert_no_leakage, standardize_splits
from toxdl.data.tdc_loader import TASKS, load_task
from toxdl.eval.metrics import bootstrap_ci, minimum_detectable_gap, score
from toxdl.models.gnn import build_model
from toxdl.train.loop import TrainConfig, predict, train_model
from toxdl.train.seeding import device, set_seed
from toxdl.utils.results import RESULTS_DIR, ensure_dirs, save_predictions, summarise

SEEDS = [1, 2, 3, 4, 5]
MODEL_NAME = "gnn"


def run_one(task, seed: int, dev, verbose: bool = False) -> dict:
    """One (task, seed) run, end to end."""
    set_seed(seed)

    train, valid, test = load_task(task, seed=seed)
    train, valid, test, _ = standardize_splits(
        train, valid, test, task_key=task.key, kind=task.kind
    )

    leaked = assert_no_leakage(train, test)
    if leaked:
        print(f"  !! {task.key} seed={seed}: {leaked} molecules in BOTH train and test")

    g_train, f_train = frame_to_graphs(
        train["smiles_canonical"].tolist(), train["Y"].to_numpy()
    )
    g_valid, f_valid = frame_to_graphs(
        valid["smiles_canonical"].tolist(), valid["Y"].to_numpy()
    )
    g_test, f_test = frame_to_graphs(
        test["smiles_canonical"].tolist(), test["Y"].to_numpy()
    )

    if f_train or f_valid or f_test:
        # Must stay zero: a molecule the GNN silently skips but XGBoost keeps
        # breaks the identical-input-set invariant.
        print(
            f"  !! graph featurisation dropped molecules: "
            f"train={f_train} valid={f_valid} test={f_test}"
        )

    # Small datasets get small batches: with 450 training molecules a batch of
    # 128 leaves three gradient steps per epoch, which is too few to converge
    # before early stopping loses patience.
    batch_size = 32 if len(g_train) < 1000 else 128
    config = TrainConfig(batch_size=batch_size)

    model = build_model(task.kind)
    history = train_model(
        model,
        g_train,
        g_valid,
        kind=task.kind,
        metric=task.metric,
        higher_is_better=task.higher_is_better,
        device=dev,
        config=config,
        verbose=verbose,
    )

    test_loader = DataLoader(g_test, batch_size=256, shuffle=False)
    preds, y_test = predict(
        model,
        test_loader,
        dev,
        mean=model._target_mean,
        std=model._target_std,
        kind=task.kind,
    )

    value = score(y_test, preds, task.metric)
    lo, hi, width = bootstrap_ci(y_test, preds, task.metric, seed=seed)
    mdg = minimum_detectable_gap(y_test, preds, task.metric, seed=seed)

    save_predictions(
        task.key, MODEL_NAME, seed, test["smiles_canonical"].tolist(), y_test, preds
    )

    n_params = sum(p.numel() for p in model.parameters())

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
        "best_epoch": history.best_epoch,
        "best_valid": history.best_valid,
        "epochs_run": len(history.train_loss),
        "stopped_early": history.stopped_early,
        "n_params": n_params,
        "n_train": len(g_train),
        "n_valid": len(g_valid),
        "n_test": len(g_test),
        "leaked_molecules": leaked,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    dev = device()
    print(f"device: {dev}")

    runs = []
    for key in args.tasks:
        task = TASKS[key]
        print(f"\n=== {task.key} ({task.kind}, {task.metric}) ===")
        for seed in args.seeds:
            row = run_one(task, seed, dev, verbose=args.verbose)
            runs.append(row)
            print(
                f"    seed={seed}  {task.metric}={row['value']:.4f}  "
                f"95% CI [{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]  "
                f"best_epoch={row['best_epoch']}/{row['epochs_run']}"
            )

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(f"{RESULTS_DIR}/gnn_runs.csv", index=False)

    summary = summarise(runs_df)
    summary.to_csv(f"{RESULTS_DIR}/gnn_summary.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 50)
    print("\n\n================ GNN SUMMARY ================")
    print(summary.round(4).to_string(index=False))
    print(f"\nparameters: {runs_df['n_params'].iloc[0]:,}")
    print("written to results/")


if __name__ == "__main__":
    main()
