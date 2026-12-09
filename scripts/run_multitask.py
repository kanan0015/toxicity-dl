"""Run the shared-encoder multi-task GNN across all four tasks and five seeds.

    python scripts/run_multitask.py
    python scripts/run_multitask.py --seeds 1 --verbose

One model per seed, trained on the pooled set, then evaluated on each task's
own test set -- the same test molecules the single-task runs used, so the two
tables compare directly.

Writes prediction files under the model name ``gnn-multitask``, which means the
whole uncertainty and abstention analysis picks the multi-task model up with no
changes: it is a third family for the cross-family ensemble that rescued
epistemic uncertainty on all four tasks (finding 11).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader

from toxdl.data.graphs import frame_to_graphs
from toxdl.data.multitask import build_multitask_frames, pool_to_graphs
from toxdl.data.tdc_loader import TASKS
from toxdl.eval.metrics import bootstrap_ci, minimum_detectable_gap, score
from toxdl.models.multitask import build_multitask_model
from toxdl.train.loop import TrainConfig
from toxdl.train.multitask_loop import predict_task, train_multitask
from toxdl.train.seeding import device, set_seed
from toxdl.utils.results import RESULTS_DIR, ensure_dirs, save_predictions, summarise

SEEDS = [1, 2, 3, 4, 5]
MODEL_NAME = "gnn-multitask"
BATCH_SIZE = 128


def run_one_seed(seed: int, task_keys: list[str], dev, test_cache: dict, verbose: bool):
    """Train one pooled model and evaluate every task on its own test set."""
    set_seed(seed)

    train_pool, valid_pool, test_frames, report = build_multitask_frames(
        seed, task_keys=task_keys
    )

    # Must hold by construction; checked anyway, because the entire point of
    # the pooling code is this guarantee and a silent regression in it would
    # inflate every number below.
    pooled = set(train_pool["smiles_canonical"]) | set(valid_pool["smiles_canonical"])
    for key in task_keys:
        shared = pooled & set(test_frames[key]["smiles_canonical"])
        if shared:
            raise AssertionError(
                f"seed {seed}: {len(shared)} {key} test molecules reached the "
                f"training pool -- the leakage guard is broken"
            )

    g_train, f_train = pool_to_graphs(train_pool, task_keys)
    g_valid, f_valid = pool_to_graphs(valid_pool, task_keys)
    if f_train or f_valid:
        print(f"  !! featurisation dropped train={f_train} valid={f_valid}")

    # Test sets are fixed by TDC, so featurise them once and verify the claim
    # on every later seed rather than trusting it.
    for key in task_keys:
        smiles = test_frames[key]["smiles_canonical"].tolist()
        if key not in test_cache:
            graphs, failed = frame_to_graphs(smiles, test_frames[key]["Y"].to_numpy())
            if failed:
                print(f"  !! {key} test featurisation dropped {failed}")
            test_cache[key] = {"graphs": graphs, "smiles": smiles}
        elif test_cache[key]["smiles"] != smiles:
            raise AssertionError(
                f"seed {seed}: {key} test set differs from seed {SEEDS[0]}'s -- "
                "the fixed-test-set assumption this project relies on is wrong"
            )

    model = build_multitask_model(task_keys)
    config = TrainConfig(batch_size=BATCH_SIZE)
    history = train_multitask(
        model, g_train, g_valid, task_keys, dev, config=config, verbose=verbose
    )

    own_best = history.best_task_epochs()
    rows = []

    for key in task_keys:
        task = TASKS[key]
        loader = DataLoader(test_cache[key]["graphs"], batch_size=256, shuffle=False)
        preds, y_test = predict_task(
            model, loader, dev, key,
            mean=model._target_mean, std=model._target_std,
        )

        value = score(y_test, preds, task.metric)
        lo, hi, width = bootstrap_ci(y_test, preds, task.metric, seed=seed)
        mdg = minimum_detectable_gap(y_test, preds, task.metric, seed=seed)

        save_predictions(
            key, MODEL_NAME, seed, test_cache[key]["smiles"], y_test, preds
        )

        rows.append({
            "task": key,
            "model": MODEL_NAME,
            "seed": seed,
            "metric": task.metric,
            "value": value,
            "ci_lo": lo,
            "ci_hi": hi,
            "ci_width": width,
            "min_detectable_gap": mdg,
            "best_epoch": history.best_epoch,
            "own_best_epoch": own_best[key],
            "best_combined_skill": history.best_combined,
            "final_task_skill": history.task_skill[key][history.best_epoch],
            "epochs_run": len(history.train_loss),
            "stopped_early": history.stopped_early,
            "n_params": sum(p.numel() for p in model.parameters()),
            "n_shared_params": model.n_shared_parameters(),
            # The task's own labelled molecules in the pool, not the pool size:
            # that is the number comparable to the single-task n_train.
            "n_train": report[f"n_train_labelled_{key}"],
            "n_valid": report[f"n_valid_labelled_{key}"],
            "n_test": len(y_test),
            "n_train_pool": report["n_train_pool"],
            "dropped_by_leak_guard": report[f"dropped_train_{key}"],
            "leaked_molecules": 0,
        })

    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    task_keys = list(args.tasks)
    if len([k for k in task_keys if TASKS[k].kind == "regression"]) > 1:
        raise SystemExit("one shared target scale cannot serve two regression tasks")

    ensure_dirs()
    dev = device()
    print(f"device: {dev}")
    print(f"tasks:  {task_keys}")

    runs, pool_reports, test_cache = [], [], {}
    started = time.time()

    for seed in args.seeds:
        print(f"\n=== seed {seed} ===")
        rows, report = run_one_seed(seed, task_keys, dev, test_cache, args.verbose)
        runs.extend(rows)
        pool_reports.append(report)

        row0 = rows[0]
        print(
            f"  pool={report['n_train_pool']}  best_epoch={row0['best_epoch']}"
            f"/{row0['epochs_run']}  combined_skill={row0['best_combined_skill']:.4f}"
        )
        for r in rows:
            print(
                f"    {r['task']:<5} {r['metric']:<7}={r['value']:.4f}  "
                f"95% CI [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  "
                f"own_best_epoch={r['own_best_epoch']}"
            )

    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(f"{RESULTS_DIR}/multitask_runs.csv", index=False)
    pd.DataFrame(pool_reports).to_csv(f"{RESULTS_DIR}/multitask_pool.csv", index=False)

    summary = summarise(runs_df)
    summary.to_csv(f"{RESULTS_DIR}/multitask_summary.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    print("\n\n================ MULTI-TASK SUMMARY ================")
    print(summary.round(4).to_string(index=False))

    print("\n--- cost of one shared stopping decision ---")
    for key in task_keys:
        sub = runs_df[runs_df.task == key]
        print(
            f"  {key:<5} chosen epoch {sub['best_epoch'].mean():5.1f}   "
            f"own best {sub['own_best_epoch'].mean():5.1f}   "
            f"lost to leak guard: {int(sub['dropped_by_leak_guard'].mean())} molecules"
        )

    print(
        f"\nparameters: {runs_df['n_params'].iloc[0]:,} total, "
        f"{runs_df['n_shared_params'].iloc[0]:,} shared "
        f"(four single-task GNNs: {4 * 239105:,})"
    )
    print(f"elapsed: {time.time() - started:.0f}s")
    print("written to results/")


if __name__ == "__main__":
    main()
