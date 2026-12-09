"""Matched-budget hyperparameter search across all three families.

`baseline_xgb.py` promised this in its docstring: "every family gets the same
hyperparameter search budget -- stating and enforcing that is itself a
methodological point for the report." This enforces it.

The point is not to win a leaderboard. It is to answer the one objection that
would sink the project's headline: *the architectures do not separate because
the deep models were not tuned.* If tuning every family under an identical
budget leaves them still inseparable, that objection is closed.

**How the budget is made equal, structurally rather than by assertion.** Each
family's search space is four hyperparameters with three values each -- 81
configurations exactly -- and each family draws the same number of random
trials from its own 81. No family can be advantaged by a larger space or more
trials without that being visible in these constants.

**Selection never sees the test set.** Trials are scored on the validation
split of seed 1 only, which is the same signal early stopping already uses.
Searching on one seed is itself part of the budget, and it means the winner is
selected under exactly the noise a practitioner would face.
"""

from __future__ import annotations

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from toxdl.data.featurize import fingerprint_features
from toxdl.data.graphs import frame_to_graphs
from toxdl.data.standardize import standardize_splits
from toxdl.data.tdc_loader import TASKS, load_task
from toxdl.data.tokens import frame_to_tokens, text_loader_factory
from toxdl.eval.metrics import score
from toxdl.models.baseline_xgb import build_model as build_xgb
from toxdl.models.chemberta import MLM_CHECKPOINT, build_chemberta
from toxdl.models.gnn import build_model as build_gnn
from toxdl.train.loop import TrainConfig, train_model
from toxdl.train.seeding import device, set_seed
from toxdl.utils.results import RESULTS_DIR

SEARCH_SEED = 1
N_TRIALS = 8

SPACES = {
    "gnn": {
        "hidden": [64, 128, 256],
        "n_layers": [2, 3, 4],
        "dropout": [0.0, 0.2, 0.4],
        "lr": [3e-4, 1e-3, 3e-3],
    },
    "morgan+xgboost": {
        "max_depth": [3, 6, 9],
        "learning_rate": [0.02, 0.05, 0.1],
        "subsample": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 5, 20],
    },
    "chemberta": {
        "backbone_lr": [1e-5, 3e-5, 1e-4],
        "lr": [3e-4, 1e-3, 3e-3],
        "dropout": [0.0, 0.2, 0.4],
        "weight_decay": [0.0, 1e-5, 1e-3],
    },
}


def sample_configs(family: str, n: int, rng: np.random.Generator) -> list[dict]:
    """n distinct configurations drawn from this family's 81."""
    space = SPACES[family]
    grid = [dict(zip(space, values)) for values in itertools.product(*space.values())]
    if len(grid) != 81:
        raise AssertionError(
            f"{family} space has {len(grid)} points, not 81 -- the budgets are "
            "no longer matched, which is the one thing this script guarantees"
        )
    idx = rng.choice(len(grid), size=min(n, len(grid)), replace=False)
    return [grid[i] for i in idx]


def evaluate_gnn(cfg, task, data, dev) -> float:
    set_seed(SEARCH_SEED)
    model = build_gnn(task.kind, hidden=cfg["hidden"], n_layers=cfg["n_layers"],
                      dropout=cfg["dropout"])
    config = TrainConfig(batch_size=data["batch_size"], lr=cfg["lr"])
    history = train_model(
        model, data["train"], data["valid"], kind=task.kind, metric=task.metric,
        higher_is_better=task.higher_is_better, device=dev, config=config,
    )
    return history.best_valid


def evaluate_chemberta(cfg, task, data, dev) -> float:
    set_seed(SEARCH_SEED)
    model = build_chemberta(task.kind, checkpoint=MLM_CHECKPOINT,
                            dropout=cfg["dropout"])
    config = TrainConfig(
        batch_size=data["batch_size"], lr=cfg["lr"],
        backbone_lr=cfg["backbone_lr"], weight_decay=cfg["weight_decay"],
        epochs=40, patience=10, min_epochs=5,
    )
    history = train_model(
        model, data["train"], data["valid"], kind=task.kind, metric=task.metric,
        higher_is_better=task.higher_is_better, device=dev, config=config,
        loader_factory=data["factory"],
    )
    return history.best_valid


def evaluate_xgb(cfg, task, data, dev) -> float:
    model = build_xgb(task.kind, seed=SEARCH_SEED, **cfg)
    model.fit(data["X_train"], data["y_train"],
              eval_set=[(data["X_valid"], data["y_valid"])], verbose=False)
    if task.kind == "classification":
        pred = model.predict_proba(data["X_valid"])[:, 1]
    else:
        pred = model.predict(data["X_valid"])
    return score(data["y_valid"], pred, task.metric)


EVALUATORS = {
    "gnn": evaluate_gnn,
    "chemberta": evaluate_chemberta,
    "morgan+xgboost": evaluate_xgb,
}


def prepare(task, family: str, tokenizer=None) -> dict:
    """Featurise once per (task, family); trials differ only in hyperparameters."""
    train, valid, test = load_task(task, seed=SEARCH_SEED)
    train, valid, _, _ = standardize_splits(
        train, valid, test, task_key=task.key, kind=task.kind
    )
    batch_size = 32 if len(train) < 1000 else 128

    if family == "morgan+xgboost":
        return {
            "X_train": fingerprint_features(train["smiles_canonical"].tolist()),
            "y_train": train["Y"].to_numpy(),
            "X_valid": fingerprint_features(valid["smiles_canonical"].tolist()),
            "y_valid": valid["Y"].to_numpy(),
        }

    if family == "chemberta":
        t_train, _ = frame_to_tokens(
            train["smiles_canonical"].tolist(), train["Y"].to_numpy(), tokenizer)
        t_valid, _ = frame_to_tokens(
            valid["smiles_canonical"].tolist(), valid["Y"].to_numpy(), tokenizer)
        return {
            "train": t_train, "valid": t_valid, "batch_size": batch_size,
            "factory": text_loader_factory(tokenizer.pad_token_id),
        }

    g_train, _ = frame_to_graphs(
        train["smiles_canonical"].tolist(), train["Y"].to_numpy())
    g_valid, _ = frame_to_graphs(
        valid["smiles_canonical"].tolist(), valid["Y"].to_numpy())
    return {"train": g_train, "valid": g_valid, "batch_size": batch_size}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--families", nargs="*", default=list(SPACES))
    parser.add_argument("--trials", type=int, default=N_TRIALS)
    args = parser.parse_args()

    dev = device()
    print(f"device: {dev}   budget: {args.trials} trials per family per task")

    tokenizer = None
    if "chemberta" in args.families:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MLM_CHECKPOINT)

    rows = []
    started = time.time()

    for key in args.tasks:
        task = TASKS[key]
        print(f"\n=== {key} ({task.metric}) ===")

        for family in args.families:
            data = prepare(task, family, tokenizer)
            # One RNG per (task, family) so each draws from its own 81 under
            # the same stream position -- reproducible and not shared.
            rng = np.random.default_rng(abs(hash((key, family))) % (2**32))
            configs = sample_configs(family, args.trials, rng)

            best, best_cfg = None, None
            for i, cfg in enumerate(configs):
                t0 = time.time()
                value = EVALUATORS[family](cfg, task, data, dev)
                improved = (
                    best is None
                    or (value > best if task.higher_is_better else value < best)
                )
                if improved:
                    best, best_cfg = value, cfg
                rows.append({
                    "task": key, "family": family, "trial": i,
                    "valid_metric": value, "seconds": time.time() - t0, **cfg,
                })
                print(f"  {family:<15} trial {i+1}/{len(configs)}  "
                      f"valid {task.metric}={value:.4f}  ({time.time()-t0:.0f}s)")

            print(f"  -> best {family}: {best:.4f}  {best_cfg}")

    frame = pd.DataFrame(rows)
    frame.to_csv(f"{RESULTS_DIR}/tuning_trials.csv", index=False)

    best_rows = []
    for (key, family), g in frame.groupby(["task", "family"], sort=False):
        task = TASKS[key]
        pick = g.loc[g.valid_metric.idxmax() if task.higher_is_better
                     else g.valid_metric.idxmin()]
        best_rows.append(pick)
    best = pd.DataFrame(best_rows)
    best.to_csv(f"{RESULTS_DIR}/tuning_best.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    print("\n\n================ BEST CONFIG PER FAMILY ================")
    print(best.round(4).to_string(index=False))

    print("\n--- spread across the budget (how much did tuning matter?) ---")
    for (key, family), g in frame.groupby(["task", "family"], sort=False):
        print(f"  {key:<5} {family:<15} valid {g.valid_metric.min():.4f} - "
              f"{g.valid_metric.max():.4f}   spread "
              f"{g.valid_metric.max() - g.valid_metric.min():.4f}")

    print(f"\nelapsed: {time.time() - started:.0f}s")
    print("written to results/tuning_trials.csv and tuning_best.csv")


if __name__ == "__main__":
    main()
