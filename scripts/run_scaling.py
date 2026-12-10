"""The scaling check: all three families on hERG with 21x the test molecules.

    python scripts/run_scaling.py --families morgan+xgboost
    python scripts/run_scaling.py --families gnn --seeds 1
    python scripts/run_scaling.py --families chemberta

One question survives every analysis done on the four benchmark tasks: is the
null result a fact about these architectures, or a fact about 124 test
molecules? Nothing computed on 124 molecules can answer it, because the
benchmark's confidence interval is wider than every gap being argued about
(finding 1). ``herg_karim`` is the same endpoint with 13,268 molecules and a
test split of 2,654, which is twice what the power calculation says is needed
to resolve the 0.052 baseline-vs-GNN gap. So this is the one experiment in the
project that can come back with a winner.

**Each family is run by a separate invocation, on purpose.** Three model
families held in memory at once is how a 15 GB laptop dies; and separate
invocations mean a crash in one family does not cost the other two their
results. The runs CSV is appended to, not overwritten, so the three
invocations accumulate into one table.

**What is held identical to the benchmark runs,** so that a difference between
the two experiments is attributable to dataset size and not to a changed
setting: the model constructors, TrainConfig, the batch-size rule, the
early-stopping criterion, the metric, the bootstrap, the five seeds, and the
rule that the test split is fixed once and only the train/valid boundary
follows the seed.

**What necessarily differs, and is reported rather than defended:** the
batch-size rule resolves to 128 here and 32 on benchmark hERG, because this
training set crosses the rule's 1000-molecule threshold. The rule is part of
the protocol and applying it consistently is the point, but it does mean the
two hERG experiments are not identical in batch size.
"""

from __future__ import annotations

import argparse
import os
import time

import pandas as pd

from toxdl.data.herg_karim import HERG_KARIM, load_task
from toxdl.data.standardize import assert_no_leakage
from toxdl.eval.metrics import bootstrap_ci, minimum_detectable_gap, score
from toxdl.utils.results import RESULTS_DIR, ensure_dirs, save_predictions, summarise

SEEDS = [1, 2, 3, 4, 5]
FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]
RUNS_CSV = f"{RESULTS_DIR}/scaling_runs.csv"

# Mirrors run_chemberta.py exactly. Not re-tuned for the larger dataset: a
# changed budget would confound dataset size with training budget, which is
# the one thing this experiment exists to isolate.
CB_EPOCHS = 40
CB_PATIENCE = 10
CB_MIN_EPOCHS = 5


def _splits(seed: int):
    """Clean train/valid/test frames, plus the leakage count.

    No standardisation call here: the herg_karim loader standardises the whole
    dataset once before splitting, which it must, since the scaffold split is
    computed on canonical SMILES. Re-standardising the splits afterwards would
    be a no-op at best and a second canonicalisation pass at worst.
    """
    train, valid, test = load_task(seed)
    leaked = assert_no_leakage(train, test) + assert_no_leakage(valid, test)
    if leaked:
        # Must stay zero. The loader's own checkpoint asserts this, but the
        # split is cached across calls, so checking per run is nearly free.
        print(f"  !! seed={seed}: {leaked} molecules in BOTH train/valid and test")
    return train, valid, test, leaked


def _common_row(task, model: str, seed: int, y_test, preds, train, valid, test) -> dict:
    value = score(y_test, preds, task.metric)
    lo, hi, width = bootstrap_ci(y_test, preds, task.metric, seed=seed)
    mdg = minimum_detectable_gap(y_test, preds, task.metric, seed=seed)
    return {
        "task": task.key,
        "model": model,
        "seed": seed,
        "metric": task.metric,
        "value": value,
        "ci_lo": lo,
        "ci_hi": hi,
        "ci_width": width,
        "min_detectable_gap": mdg,
        "n_train": len(train),
        "n_valid": len(valid),
        "n_test": len(test),
    }


def run_baseline(seed: int, task) -> dict:
    """Morgan fingerprints + XGBoost, identical call to run_baseline.py."""
    from toxdl.data.featurize import fingerprint_features
    from toxdl.models.baseline_xgb import fit_predict

    train, valid, test, leaked = _splits(seed)

    X_train = fingerprint_features(train["smiles_canonical"].tolist())
    X_valid = fingerprint_features(valid["smiles_canonical"].tolist())
    X_test = fingerprint_features(test["smiles_canonical"].tolist())

    y_valid = valid["Y"].to_numpy()
    preds, best_iter = fit_predict(
        X_train, train["Y"].to_numpy(), X_valid, y_valid, X_test,
        kind=task.kind, seed=seed,
    )
    y_test = test["Y"].to_numpy()

    save_predictions(
        task.key, "morgan+xgboost", seed,
        test["smiles_canonical"].tolist(), y_test, preds,
    )

    # Validation predictions, for fitting a temperature later. Note what this
    # split is here: XGBoost used it for early stopping, so it is not pristine
    # held-out data for the baseline the way it is for the two neural families.
    # A temperature fitted on it is therefore slightly optimistic, and that is
    # recorded rather than hidden -- it is also the only honest option short of
    # a third split, which 13,268 molecules could support but the benchmark
    # protocol being mirrored here does not have.
    valid_preds, _ = fit_predict(
        X_train, train["Y"].to_numpy(), X_valid, y_valid, X_valid,
        kind=task.kind, seed=seed,
    )
    save_predictions(
        task.key, "morgan+xgboost", seed,
        valid["smiles_canonical"].tolist(), y_valid, valid_preds,
        split="valid",
    )

    row = _common_row(task, "morgan+xgboost", seed, y_test, preds, train, valid, test)
    row.update({"best_iteration": best_iter, "leaked_molecules": leaked})
    return row


def run_gnn(seed: int, task, dev, verbose: bool = False) -> dict:
    """The message-passing GNN, identical constructor and config to run_gnn.py."""
    from torch_geometric.loader import DataLoader

    from toxdl.data.graphs import frame_to_graphs
    from toxdl.models.gnn import build_model
    from toxdl.train.loop import TrainConfig, predict, train_model
    from toxdl.train.seeding import set_seed

    set_seed(seed)
    train, valid, test, leaked = _splits(seed)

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
        print(
            f"  !! graph featurisation dropped molecules: "
            f"train={f_train} valid={f_valid} test={f_test}"
        )

    batch_size = 32 if len(g_train) < 1000 else 128
    config = TrainConfig(batch_size=batch_size)

    model = build_model(task.kind)
    history = train_model(
        model, g_train, g_valid,
        kind=task.kind, metric=task.metric,
        higher_is_better=task.higher_is_better,
        device=dev, config=config, verbose=verbose,
    )

    test_loader = DataLoader(g_test, batch_size=256, shuffle=False)
    preds, y_test = predict(
        model, test_loader, dev,
        mean=model._target_mean, std=model._target_std, kind=task.kind,
    )

    save_predictions(
        task.key, "gnn", seed, test["smiles_canonical"].tolist(), y_test, preds
    )

    # Validation predictions from the same trained model, for any calibration
    # fitted later. Same reasoning as run_gnn.py: a temperature fitted on a
    # differently seeded re-run silently mismatches the model it corrects.
    valid_loader = DataLoader(g_valid, batch_size=256, shuffle=False)
    valid_preds, y_valid = predict(
        model, valid_loader, dev,
        mean=model._target_mean, std=model._target_std, kind=task.kind,
    )
    valid_smiles = valid["smiles_canonical"].tolist()
    if len(valid_smiles) == len(valid_preds):
        save_predictions(
            task.key, "gnn", seed, valid_smiles, y_valid, valid_preds, split="valid"
        )

    row = _common_row(task, "gnn", seed, y_test, preds, g_train, g_valid, g_test)
    row.update({
        "best_epoch": history.best_epoch,
        "best_valid": history.best_valid,
        "epochs_run": len(history.train_loss),
        "stopped_early": history.stopped_early,
        "batch_size": batch_size,
        "n_params": sum(p.numel() for p in model.parameters()),
        "leaked_molecules": leaked,
    })
    return row


def run_chemberta(seed: int, task, dev, tokenizer, verbose: bool = False) -> dict:
    """ChemBERTa-2 MLM, identical constructor and budget to run_chemberta.py."""
    from toxdl.data.tokens import MAX_LENGTH, frame_to_tokens, text_loader_factory
    from toxdl.models.chemberta import MLM_CHECKPOINT, build_chemberta
    from toxdl.train.loop import TrainConfig, predict, train_model
    from toxdl.train.seeding import set_seed

    set_seed(seed)
    train, valid, test, leaked = _splits(seed)

    t_train, tr_a = frame_to_tokens(
        train["smiles_canonical"].tolist(), train["Y"].to_numpy(), tokenizer
    )
    t_valid, tr_b = frame_to_tokens(
        valid["smiles_canonical"].tolist(), valid["Y"].to_numpy(), tokenizer
    )
    t_test, tr_c = frame_to_tokens(
        test["smiles_canonical"].tolist(), test["Y"].to_numpy(), tokenizer
    )
    if tr_a or tr_b or tr_c:
        # Benchmark hERG truncated nothing at 192 tokens, but this dataset is
        # 20x larger and may well contain longer SMILES, so the count is
        # reported rather than assumed to be zero.
        print(
            f"  !! tokenisation truncated at {MAX_LENGTH}: "
            f"train={tr_a} valid={tr_b} test={tr_c}"
        )

    batch_size = 32 if len(t_train) < 1000 else 128
    config = TrainConfig(
        batch_size=batch_size,
        epochs=CB_EPOCHS,
        patience=CB_PATIENCE,
        min_epochs=CB_MIN_EPOCHS,
    )

    model = build_chemberta(task.kind, checkpoint=MLM_CHECKPOINT, pooling="mean")
    factory = text_loader_factory(tokenizer.pad_token_id)

    history = train_model(
        model, t_train, t_valid,
        kind=task.kind, metric=task.metric,
        higher_is_better=task.higher_is_better,
        device=dev, config=config, verbose=verbose,
        loader_factory=factory,
    )

    test_loader = factory(t_test, 256, False, False)
    preds, y_test = predict(
        model, test_loader, dev,
        mean=model._target_mean, std=model._target_std, kind=task.kind,
    )

    save_predictions(
        task.key, "chemberta", seed, test["smiles_canonical"].tolist(), y_test, preds
    )

    valid_loader = factory(t_valid, 256, False, False)
    valid_preds, y_valid = predict(
        model, valid_loader, dev,
        mean=model._target_mean, std=model._target_std, kind=task.kind,
    )
    valid_smiles = valid["smiles_canonical"].tolist()
    if len(valid_smiles) == len(valid_preds):
        save_predictions(
            task.key, "chemberta", seed, valid_smiles, y_valid, valid_preds,
            split="valid",
        )

    row = _common_row(task, "chemberta", seed, y_test, preds, t_train, t_valid, t_test)
    row.update({
        "best_epoch": history.best_epoch,
        "best_valid": history.best_valid,
        "epochs_run": len(history.train_loss),
        "stopped_early": history.stopped_early,
        "batch_size": batch_size,
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_backbone_params": model.n_backbone_parameters(),
        "truncated": tr_a + tr_b + tr_c,
        "leaked_molecules": leaked,
    })
    return row


def append_runs(rows: list[dict]) -> pd.DataFrame:
    """Append to the runs CSV, replacing any earlier rows for the same cells.

    Appending rather than overwriting is what lets the three families run as
    three separate invocations. Replacing matching (model, seed) rows means a
    re-run of one family corrects its rows instead of duplicating them.
    """
    fresh = pd.DataFrame(rows)
    if os.path.exists(RUNS_CSV):
        old = pd.read_csv(RUNS_CSV)
        keys = set(zip(fresh["model"], fresh["seed"]))
        keep = ~old.apply(lambda r: (r["model"], r["seed"]) in keys, axis=1)
        fresh = pd.concat([old[keep], fresh], ignore_index=True)
    fresh = fresh.sort_values(["model", "seed"]).reset_index(drop=True)
    fresh.to_csv(RUNS_CSV, index=False)
    return fresh


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", nargs="+", choices=FAMILIES, required=True)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if len(args.families) > 1:
        print(
            "note: running several families in one process holds more than one "
            "in memory at a time. One invocation per family is the safer shape."
        )

    ensure_dirs()
    task = HERG_KARIM
    rows = []
    started = time.time()

    dev = None
    tokenizer = None
    if {"gnn", "chemberta"} & set(args.families):
        from toxdl.train.seeding import device

        dev = device()
        print(f"device: {dev}")
    if "chemberta" in args.families:
        from transformers import AutoTokenizer

        from toxdl.models.chemberta import MLM_CHECKPOINT

        tokenizer = AutoTokenizer.from_pretrained(MLM_CHECKPOINT)

    for family in args.families:
        print(f"\n=== {family} on {task.key} ({task.metric}) ===")
        for seed in args.seeds:
            t0 = time.time()
            if family == "morgan+xgboost":
                row = run_baseline(seed, task)
            elif family == "gnn":
                row = run_gnn(seed, task, dev, verbose=args.verbose)
            else:
                row = run_chemberta(seed, task, dev, tokenizer, verbose=args.verbose)
            rows.append(row)
            print(
                f"    seed={seed}  {task.metric}={row['value']:.4f}  "
                f"95% CI [{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]  "
                f"MDG={row['min_detectable_gap']:.4f}  "
                f"{time.time() - t0:.0f}s"
            )

    all_runs = append_runs(rows)
    summary = summarise(all_runs)
    summary.to_csv(f"{RESULTS_DIR}/scaling_summary.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    print("\n\n============ SCALING CHECK: hERG, 2654 test molecules ============")
    print(summary.round(4).to_string(index=False))
    print(f"\nelapsed: {time.time() - started:.0f}s")
    print(f"written to {RUNS_CSV} and {RESULTS_DIR}/scaling_summary.csv")


if __name__ == "__main__":
    main()
