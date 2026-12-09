"""Training loop for the shared-encoder model.

A separate file from ``train/loop.py``, which the comment at the top of that
file warns against -- so the reason has to be good. It is this: a multi-task
step differs from a single-task step in three ways that cannot be expressed as
arguments without turning the single-task loop into a maze of branches.

  1. The loss is a *masked sum over tasks*, not one loss.
  2. Early stopping needs one scalar built from four metrics that do not share
     a scale or even a direction (three AUROCs and an MAE).
  3. A batch is drawn from a pool where any molecule may be labelled for any
     subset of the tasks.

What is NOT duplicated: the optimiser, learning rate, weight decay, patience,
minimum epochs and gradient clipping all come from the same ``TrainConfig``
the single-task runs used, and the target standardisation and metric functions
are imported. So the only deliberate difference between the two models is the
sharing itself, plus one unavoidable difference recorded in the report: hERG
and DILI trained at batch size 32 alone and train at 128 here, because a
pooled loader can only have one batch size.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from toxdl.data.tdc_loader import TASKS
from toxdl.eval.metrics import score
from toxdl.train.loop import TrainConfig, _target_scale


@dataclass
class MultiTaskHistory:
    """Per-epoch record, kept per task as well as combined.

    The per-task curves are the diagnostic that matters here. A combined score
    can improve while one task quietly gets worse, and with four tasks sharing
    one stopping decision that is not a hypothetical -- it is the expected
    behaviour. Recording only the combined score would hide it.
    """

    train_loss: list[float] = field(default_factory=list)
    combined_skill: list[float] = field(default_factory=list)
    task_skill: dict[str, list[float]] = field(default_factory=dict)
    task_metric: dict[str, list[float]] = field(default_factory=dict)
    best_epoch: int = -1
    best_combined: float = float("nan")
    stopped_early: bool = False

    def best_task_epochs(self) -> dict[str, int]:
        """Which epoch each task would have chosen for itself.

        The gap between these and ``best_epoch`` is the price of sharing one
        stopping decision, in a number rather than an assertion.
        """
        out = {}
        for key, curve in self.task_skill.items():
            finite = [(v, i) for i, v in enumerate(curve) if np.isfinite(v)]
            out[key] = max(finite)[1] if finite else -1
        return out


def _skill(y_true: np.ndarray, y_pred: np.ndarray, task_key: str, mae_null: float) -> float:
    """One task's validation metric mapped onto a common 0-to-1 scale.

    Needed because early stopping has to compare three AUROCs against an MAE,
    and averaging them raw is meaningless: AUROC's floor is 0.5 and rising,
    MAE's floor is 0 and falling. Both scales below put *no skill* at 0 and
    *perfect* at 1, which is what makes an unweighted mean of the four a
    defensible quantity rather than an arbitrary one.

      classification:  2 * AUROC - 1     (0.5 -> 0, 1.0 -> 1)
      regression:      1 - MAE / MAE_null  (predicting the train mean -> 0)

    Deliberately not clipped at zero: a task doing worse than chance should
    drag the combined score down, not look merely mediocre.
    """
    task = TASKS[task_key]
    if task.kind == "classification":
        if len(np.unique(y_true)) < 2:
            return float("nan")  # AUROC undefined; this task abstains this epoch
        return 2.0 * score(y_true, y_pred, "roc-auc") - 1.0
    if not np.isfinite(mae_null) or mae_null <= 0:
        return float("nan")
    return 1.0 - score(y_true, y_pred, "mae") / mae_null


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    y: torch.Tensor,
    y_mask: torch.Tensor,
    task_keys: list[str],
    target_mean: float,
    target_std: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean over tasks of each task's loss on its own labelled molecules.

    Equal weight per task, which is a choice with teeth. Ames contributes
    4,968 labelled molecules and DILI 272, so weighting by molecule count
    would make DILI roughly 5% of the gradient and the experiment would be
    "does adding DILI to Ames help Ames". Equal weighting states the actual
    hypothesis: that the small tasks are sample-starved and should get a full
    say in the shared representation.

    A task with no labelled molecule in a batch contributes no term at all.
    Contributing a zero instead would silently shrink its average weight on
    exactly the small tasks this is meant to help.
    """
    terms, per_task = [], {}

    for i, key in enumerate(task_keys):
        labelled = y_mask[:, i] > 0.5
        if not bool(labelled.any()):
            continue

        pred = outputs[key][labelled]
        target = y[labelled, i]

        if TASKS[key].kind == "classification":
            loss = F.binary_cross_entropy_with_logits(pred, target)
        else:
            loss = F.smooth_l1_loss(pred, (target - target_mean) / target_std)

        terms.append(loss)
        per_task[key] = float(loss)

    if not terms:
        raise ValueError("a batch contained no labels for any task")

    return torch.stack(terms).mean(), per_task


@torch.no_grad()
def predict_pool(model, loader, device, task_keys: list[str]) -> dict[str, dict]:
    """Every head's prediction over a pooled loader, with the labels and masks.

    One pass serves all four tasks, which is what makes per-epoch validation
    on four tasks affordable.
    """
    model.eval()
    preds = {key: [] for key in task_keys}
    ys, masks = [], []

    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        for key in task_keys:
            preds[key].append(out[key].detach().cpu().numpy())
        ys.append(batch.y.detach().cpu().numpy())
        masks.append(batch.y_mask.detach().cpu().numpy())

    y = np.concatenate(ys)
    mask = np.concatenate(masks)
    return {
        key: {
            "pred": np.concatenate(preds[key]),
            "y": y[:, i],
            "labelled": mask[:, i] > 0.5,
        }
        for i, key in enumerate(task_keys)
    }


@torch.no_grad()
def predict_task(
    model, loader, device, task_key: str, mean: float = 0.0, std: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Test-time predictions for one task, in that task's own units.

    Same convention as the single-task ``predict``: a probability for
    classification, a value in the target's units for regression. Set once in
    both places so the prediction files are interchangeable and the whole
    uncertainty analysis reads multi-task output without a special case.
    """
    model.eval()
    preds, trues = [], []

    for batch in loader:
        batch = batch.to(device)
        out = model.forward_task(batch, task_key)
        if TASKS[task_key].kind == "classification":
            out = torch.sigmoid(out)
        else:
            out = out * std + mean
        preds.append(out.detach().cpu().numpy())
        trues.append(batch.y.detach().cpu().numpy())

    return np.concatenate(preds), np.concatenate(trues)


def train_multitask(
    model,
    train_graphs,
    valid_graphs,
    task_keys: list[str],
    device,
    config: TrainConfig | None = None,
    verbose: bool = False,
) -> MultiTaskHistory:
    """Train the shared encoder with early stopping on the combined skill.

    Restores the best weights before returning, as the single-task loop does,
    so the caller holds the selected model and not the last epoch's.
    """
    config = config or TrainConfig(batch_size=128)
    model = model.to(device)

    regression_keys = [k for k in task_keys if TASKS[k].kind == "regression"]
    if len(regression_keys) > 1:
        raise ValueError("one shared target scale cannot serve two regression tasks")

    # Target scale from the pooled TRAIN set's labelled molecules only. Using
    # the valid pool here would leak, and using every molecule would average in
    # the zeros sitting under the unset mask bits.
    target_mean, target_std = 0.0, 1.0
    mae_null = float("nan")
    if regression_keys:
        idx = task_keys.index(regression_keys[0])
        train_y = np.array([float(g.y[0, idx]) for g in train_graphs
                            if float(g.y_mask[0, idx]) > 0.5])
        target_mean, target_std = _target_scale(train_y, "regression")
        # The null model for the regression skill score: predict the training
        # mean for everything. Computed against the validation labels, so the
        # skill score answers "better than guessing?" on the same molecules
        # the metric is read on.
        valid_y = np.array([float(g.y[0, idx]) for g in valid_graphs
                            if float(g.y_mask[0, idx]) > 0.5])
        if len(valid_y):
            mae_null = float(np.mean(np.abs(valid_y - target_mean)))

    drop_last = len(train_graphs) > config.batch_size
    train_loader = DataLoader(
        train_graphs, batch_size=config.batch_size, shuffle=True, drop_last=drop_last
    )
    valid_loader = DataLoader(valid_graphs, batch_size=256, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )

    history = MultiTaskHistory(
        task_skill={k: [] for k in task_keys},
        task_metric={k: [] for k in task_keys},
    )
    best_state = copy.deepcopy(model.state_dict())
    best_combined = -np.inf
    epochs_without_improvement = 0

    for epoch in range(config.epochs):
        model.train()
        epoch_loss, n_batches = 0.0, 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            outputs = model(batch)
            loss, _ = multitask_loss(
                outputs, batch.y, batch.y_mask, task_keys, target_mean, target_std
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss)
            n_batches += 1

        # --- validation, all four tasks in one pass -----------------------
        gathered = predict_pool(model, valid_loader, device, task_keys)
        skills = []

        for key in task_keys:
            g = gathered[key]
            y_true, raw = g["y"][g["labelled"]], g["pred"][g["labelled"]]

            if TASKS[key].kind == "classification":
                y_pred = 1.0 / (1.0 + np.exp(-raw))
            else:
                y_pred = raw * target_std + target_mean

            if len(y_true) == 0:
                skill, metric = float("nan"), float("nan")
            else:
                skill = _skill(y_true, y_pred, key, mae_null)
                try:
                    metric = score(y_true, y_pred, TASKS[key].metric)
                except ValueError:
                    metric = float("nan")

            history.task_skill[key].append(skill)
            history.task_metric[key].append(metric)
            skills.append(skill)

        # nanmean, so a task whose validation split went single-class this
        # epoch abstains instead of poisoning the stopping decision with NaN.
        combined = float(np.nanmean(skills)) if np.any(np.isfinite(skills)) else -np.inf

        history.train_loss.append(epoch_loss / max(n_batches, 1))
        history.combined_skill.append(combined)

        if combined > best_combined:
            best_combined = combined
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and epoch % 10 == 0:
            parts = " ".join(
                f"{k}={history.task_metric[k][-1]:.3f}" for k in task_keys
            )
            print(
                f"      epoch {epoch:>3}  loss={history.train_loss[-1]:.4f}  "
                f"skill={combined:.4f}  {parts}"
            )

        if (
            epoch + 1 >= config.min_epochs
            and epochs_without_improvement >= config.patience
        ):
            history.stopped_early = True
            break

    model.load_state_dict(best_state)
    history.best_combined = float(best_combined)
    model._target_mean, model._target_std = target_mean, target_std
    return history
