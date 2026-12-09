"""Evaluate the matched-budget winners on the test sets, five seeds each.

Reads results/tuning_best.csv, which was selected on validation only. This is
the first time those configurations meet a test molecule, which is the whole
point of having kept the two phases apart.

Predictions are saved under `<family>-tuned`, so every comparison script picks
them up and the untuned results stay exactly where they are. Nothing here
overwrites a number that findings 1-27 quote.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from torch_geometric.loader import DataLoader

from toxdl.data.featurize import fingerprint_features
from toxdl.data.graphs import frame_to_graphs
from toxdl.data.standardize import assert_no_leakage, standardize_splits
from toxdl.data.tdc_loader import TASKS, load_task
from toxdl.data.tokens import frame_to_tokens, text_loader_factory
from toxdl.eval.metrics import bootstrap_ci, minimum_detectable_gap, score
from toxdl.models.baseline_xgb import fit_predict
from toxdl.models.chemberta import MLM_CHECKPOINT, build_chemberta
from toxdl.models.gnn import build_model as build_gnn
from toxdl.train.loop import TrainConfig, predict, train_model
from toxdl.train.seeding import device, set_seed
from toxdl.utils.results import RESULTS_DIR, ensure_dirs, save_predictions, summarise

SEEDS = [1, 2, 3, 4, 5]
GNN_KEYS = ["hidden", "n_layers", "dropout", "lr"]
XGB_KEYS = ["max_depth", "learning_rate", "subsample", "min_child_weight"]
CB_KEYS = ["backbone_lr", "lr", "dropout", "weight_decay"]
INT_KEYS = {"hidden", "n_layers", "max_depth", "min_child_weight"}


def config_from(row: pd.Series, keys: list[str]) -> dict:
    cfg = {}
    for k in keys:
        v = row[k]
        if pd.isna(v):
            raise ValueError(f"missing hyperparameter {k!r} for {row['family']}")
        cfg[k] = int(v) if k in INT_KEYS else float(v)
    return cfg


def run_seed(task, family: str, cfg: dict, seed: int, dev, tokenizer) -> dict:
    set_seed(seed)
    train, valid, test = load_task(task, seed=seed)
    train, valid, test, _ = standardize_splits(
        train, valid, test, task_key=task.key, kind=task.kind
    )
    leaked = assert_no_leakage(train, test)
    batch_size = 32 if len(train) < 1000 else 128
    smiles = test["smiles_canonical"].tolist()

    if family == "morgan+xgboost":
        preds, _ = fit_predict(
            fingerprint_features(train["smiles_canonical"].tolist()),
            train["Y"].to_numpy(),
            fingerprint_features(valid["smiles_canonical"].tolist()),
            valid["Y"].to_numpy(),
            fingerprint_features(smiles),
            kind=task.kind, seed=seed, params=cfg,
        )
        y_test = test["Y"].to_numpy()
        n_params, best_epoch = np.nan, np.nan

    else:
        if family == "gnn":
            model = build_gnn(task.kind, hidden=cfg["hidden"],
                              n_layers=cfg["n_layers"], dropout=cfg["dropout"])
            config = TrainConfig(batch_size=batch_size, lr=cfg["lr"])
            factory = None
            featurise = lambda f: frame_to_graphs(  # noqa: E731
                f["smiles_canonical"].tolist(), f["Y"].to_numpy())[0]
        else:
            model = build_chemberta(task.kind, checkpoint=MLM_CHECKPOINT,
                                    dropout=cfg["dropout"])
            config = TrainConfig(
                batch_size=batch_size, lr=cfg["lr"],
                backbone_lr=cfg["backbone_lr"], weight_decay=cfg["weight_decay"],
                epochs=40, patience=10, min_epochs=5,
            )
            factory = text_loader_factory(tokenizer.pad_token_id)
            featurise = lambda f: frame_to_tokens(  # noqa: E731
                f["smiles_canonical"].tolist(), f["Y"].to_numpy(), tokenizer)[0]

        d_train, d_valid, d_test = featurise(train), featurise(valid), featurise(test)
        history = train_model(
            model, d_train, d_valid, kind=task.kind, metric=task.metric,
            higher_is_better=task.higher_is_better, device=dev, config=config,
            loader_factory=factory,
        )
        loader = (factory(d_test, 256, False, False) if factory
                  else DataLoader(d_test, batch_size=256, shuffle=False))
        preds, y_test = predict(
            model, loader, dev, mean=model._target_mean, std=model._target_std,
            kind=task.kind,
        )
        n_params = sum(p.numel() for p in model.parameters())
        best_epoch = history.best_epoch

    value = score(y_test, preds, task.metric)
    lo, hi, width = bootstrap_ci(y_test, preds, task.metric, seed=seed)
    mdg = minimum_detectable_gap(y_test, preds, task.metric, seed=seed)
    save_predictions(task.key, f"{family}-tuned", seed, smiles, y_test, preds)

    return {
        "task": task.key, "model": f"{family}-tuned", "seed": seed,
        "metric": task.metric, "value": value, "ci_lo": lo, "ci_hi": hi,
        "ci_width": width, "min_detectable_gap": mdg, "best_epoch": best_epoch,
        "n_params": n_params, "n_train": len(train), "n_valid": len(valid),
        "n_test": len(y_test), "leaked_molecules": leaked,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--families", nargs="*",
                        default=["morgan+xgboost", "gnn", "chemberta"])
    args = parser.parse_args()

    best = pd.read_csv(f"{RESULTS_DIR}/tuning_best.csv")
    ensure_dirs()
    dev = device()
    tokenizer = None
    if "chemberta" in args.families:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MLM_CHECKPOINT)

    keys = {"gnn": GNN_KEYS, "morgan+xgboost": XGB_KEYS, "chemberta": CB_KEYS}
    runs, started = [], time.time()

    for key in args.tasks:
        task = TASKS[key]
        print(f"\n=== {key} ({task.metric}) ===")
        for family in args.families:
            row = best[(best.task == key) & (best.family == family)]
            if row.empty:
                print(f"  no tuned config for {family}")
                continue
            cfg = config_from(row.iloc[0], keys[family])
            print(f"  {family}: {cfg}")
            for seed in SEEDS:
                r = run_seed(task, family, cfg, seed, dev, tokenizer)
                runs.append(r)
                print(f"    seed={seed}  {task.metric}={r['value']:.4f}")

    frame = pd.DataFrame(runs)
    frame.to_csv(f"{RESULTS_DIR}/tuned_runs.csv", index=False)
    summary = summarise(frame)
    summary.to_csv(f"{RESULTS_DIR}/tuned_summary.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n\n================ TUNED SUMMARY ================")
    print(summary.round(4).to_string(index=False))
    print(f"\nelapsed: {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
