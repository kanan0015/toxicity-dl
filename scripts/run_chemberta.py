"""Fine-tune ChemBERTa-2 across all four tasks and five seeds.

    python scripts/run_chemberta.py
    python scripts/run_chemberta.py --tasks dili --seeds 1 --verbose
    python scripts/run_chemberta.py --checkpoint mtr    # the descriptor-pretrained variant
    python scripts/run_chemberta.py --pooling cls       # the conventional alternative

Structurally a near-copy of run_baseline.py and run_gnn.py, for the same
reason those two mirror each other: same loader, same standardisation call,
same leakage check, same metric, same bootstrap, and -- because of the
pluggable loader in train/loop.py -- the same training loop. The differences
that remain are the encoder, the batch assembly, and the backbone learning
rate, and all three are listed in the report as deliberate.
"""

from __future__ import annotations

import argparse
import time

import pandas as pd

from toxdl.data.standardize import assert_no_leakage, standardize_splits
from toxdl.data.tdc_loader import ALL_TASKS, TASKS, load_task
from toxdl.data.tokens import MAX_LENGTH, frame_to_tokens, text_loader_factory
from toxdl.eval.metrics import bootstrap_ci, minimum_detectable_gap, score
from toxdl.models.chemberta import MLM_CHECKPOINT, MTR_CHECKPOINT, build_chemberta
from toxdl.train.loop import TrainConfig, predict, train_model
from toxdl.train.seeding import device, set_seed
from toxdl.utils.results import RESULTS_DIR, ensure_dirs, save_predictions, summarise

SEEDS = [1, 2, 3, 4, 5]
MODEL_NAME = "chemberta"
CHECKPOINTS = {"mlm": MLM_CHECKPOINT, "mtr": MTR_CHECKPOINT}

# A transformer epoch costs roughly an order of magnitude more than a GNN
# epoch on these datasets, so the budget is epochs, not patience. Patience
# stays generous relative to the epoch count so early stopping still protects
# the small tasks, where it is the mechanism that caught the DILI failure in
# the baseline. The reduced epoch ceiling is a compute budget and is reported
# as a known asymmetry, not defended as equivalent.
EPOCHS = 40
PATIENCE = 10
MIN_EPOCHS = 5


def model_name(checkpoint_key: str, pooling: str) -> str:
    name = MODEL_NAME
    if checkpoint_key != "mlm":
        name += f"-{checkpoint_key}"
    if pooling != "mean":
        name += f"-{pooling}"
    return name


def run_one(
    task,
    seed: int,
    dev,
    tokenizer,
    checkpoint_key: str = "mlm",
    pooling: str = "mean",
    verbose: bool = False,
) -> dict:
    """One (task, seed) run, end to end."""
    set_seed(seed)

    train, valid, test = load_task(task, seed=seed)
    train, valid, test, _ = standardize_splits(
        train, valid, test, task_key=task.key, kind=task.kind
    )

    leaked = assert_no_leakage(train, test)
    if leaked:
        print(f"  !! {task.key} seed={seed}: {leaked} molecules in BOTH train and test")

    t_train, trunc_train = frame_to_tokens(
        train["smiles_canonical"].tolist(), train["Y"].to_numpy(), tokenizer
    )
    t_valid, trunc_valid = frame_to_tokens(
        valid["smiles_canonical"].tolist(), valid["Y"].to_numpy(), tokenizer
    )
    t_test, trunc_test = frame_to_tokens(
        test["smiles_canonical"].tolist(), test["Y"].to_numpy(), tokenizer
    )

    if trunc_train or trunc_valid or trunc_test:
        # Must stay zero: a truncated SMILES is a molecule this model saw less
        # of than the GNN did, which breaks the identical-input-set invariant
        # in exactly the way that is hardest to notice.
        print(
            f"  !! tokenisation truncated at {MAX_LENGTH}: "
            f"train={trunc_train} valid={trunc_valid} test={trunc_test}"
        )

    # Same batch-size rule as the GNN, so batch size is not a confound.
    batch_size = 32 if len(t_train) < 1000 else 128
    config = TrainConfig(
        batch_size=batch_size,
        epochs=EPOCHS,
        patience=PATIENCE,
        min_epochs=MIN_EPOCHS,
    )

    model = build_chemberta(
        task.kind, checkpoint=CHECKPOINTS[checkpoint_key], pooling=pooling
    )
    factory = text_loader_factory(tokenizer.pad_token_id)

    history = train_model(
        model,
        t_train,
        t_valid,
        kind=task.kind,
        metric=task.metric,
        higher_is_better=task.higher_is_better,
        device=dev,
        config=config,
        verbose=verbose,
        loader_factory=factory,
    )

    test_loader = factory(t_test, 256, False, False)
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

    name = model_name(checkpoint_key, pooling)
    save_predictions(
        task.key, name, seed, test["smiles_canonical"].tolist(), y_test, preds
    )

    return {
        "task": task.key,
        "model": name,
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
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_backbone_params": model.n_backbone_parameters(),
        "n_train": len(t_train),
        "n_valid": len(t_valid),
        "n_test": len(t_test),
        "truncated": trunc_train + trunc_valid + trunc_test,
        "leaked_molecules": leaked,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=list(TASKS))
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--checkpoint", choices=list(CHECKPOINTS), default="mlm")
    parser.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    ensure_dirs()
    dev = device()
    name = model_name(args.checkpoint, args.pooling)
    print(f"device:     {dev}")
    print(f"checkpoint: {CHECKPOINTS[args.checkpoint]}")
    print(f"pooling:    {args.pooling}   -> model name {name!r}")

    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINTS[args.checkpoint])

    runs = []
    started = time.time()

    for key in args.tasks:
        task = ALL_TASKS[key]
        print(f"\n=== {task.key} ({task.kind}, {task.metric}) ===")
        for seed in args.seeds:
            t0 = time.time()
            row = run_one(
                task, seed, dev, tokenizer,
                checkpoint_key=args.checkpoint,
                pooling=args.pooling,
                verbose=args.verbose,
            )
            runs.append(row)
            print(
                f"    seed={seed}  {task.metric}={row['value']:.4f}  "
                f"95% CI [{row['ci_lo']:.4f}, {row['ci_hi']:.4f}]  "
                f"best_epoch={row['best_epoch']}/{row['epochs_run']}  "
                f"{time.time() - t0:.0f}s"
            )

    stem = args.out or name.replace("-", "_")
    runs_df = pd.DataFrame(runs)
    runs_df.to_csv(f"{RESULTS_DIR}/{stem}_runs.csv", index=False)

    summary = summarise(runs_df)
    summary.to_csv(f"{RESULTS_DIR}/{stem}_summary.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 60)
    print("\n\n================ CHEMBERTA SUMMARY ================")
    print(summary.round(4).to_string(index=False))
    print(
        f"\nparameters: {runs_df['n_params'].iloc[0]:,} "
        f"({runs_df['n_backbone_params'].iloc[0]:,} pretrained backbone)"
    )
    print(f"truncated molecules: {int(runs_df['truncated'].sum())}")
    print(f"elapsed: {time.time() - started:.0f}s")
    print("written to results/")


if __name__ == "__main__":
    main()
