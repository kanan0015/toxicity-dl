"""One training loop, model-agnostic.

Everything task-specific is passed in: the loss, the metric, and whether the
metric improves upwards or downwards. The alternative -- a loop per task -- is
how two models end up trained under subtly different conditions, which would
invalidate the comparison this project exists to make.

Early stopping is on the *validation metric*, not the validation loss. These
are not the same thing: a model can keep reducing cross-entropy while its
ranking of molecules gets worse, and AUROC is what the benchmark scores.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from toxdl.eval.metrics import score


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 30
    min_epochs: int = 10


@dataclass
class TrainHistory:
    """Kept so the report can show *why* a run stopped where it did.

    The DILI failure found in the baseline -- early stopping firing at
    iteration 3 on an unrepresentative validation split -- was only diagnosable
    because the baseline recorded its stopping iteration. Same reasoning here.
    """

    train_loss: list[float] = field(default_factory=list)
    valid_metric: list[float] = field(default_factory=list)
    best_epoch: int = -1
    best_valid: float = float("nan")
    stopped_early: bool = False


def _target_scale(y: np.ndarray, kind: str) -> tuple[float, float]:
    """Standardisation constants for regression targets, from train only.

    LD50 is in log(1/(mol/kg)) units with a mean around 2.5. Regressing raw
    values with a default-initialised network wastes the first epochs just
    shifting the output bias, and the loss scale interacts with the learning
    rate. Computed on train only -- using valid or test statistics is leakage.
    """
    if kind != "regression":
        return 0.0, 1.0
    mean, std = float(np.mean(y)), float(np.std(y))
    return mean, std if std > 1e-8 else 1.0


@torch.no_grad()
def predict(model, loader, device, mean: float = 0.0, std: float = 1.0, kind: str = "classification"):
    """Predictions on a loader, in the task's own units.

    Classification returns a probability, not a logit: AUROC needs only a
    ranking, but the calibration and abstention analysis later needs a
    probability, so the convention is set here once.
    """
    model.eval()
    preds, trues = [], []

    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        if kind == "classification":
            out = torch.sigmoid(out)
        else:
            out = out * std + mean
        preds.append(out.detach().cpu().numpy())
        trues.append(batch.y.detach().cpu().numpy())

    return np.concatenate(preds), np.concatenate(trues)


def train_model(
    model,
    train_graphs,
    valid_graphs,
    kind: str,
    metric: str,
    higher_is_better: bool,
    device,
    config: TrainConfig | None = None,
    verbose: bool = False,
) -> TrainHistory:
    """Train with early stopping on the validation metric. Restores the best
    weights before returning, so the caller always holds the selected model
    rather than whatever the last epoch happened to produce.
    """
    config = config or TrainConfig()
    model = model.to(device)

    y_train = np.array([float(g.y.item()) for g in train_graphs])
    mean, std = _target_scale(y_train, kind)

    # BatchNorm cannot normalise a batch of one. Dropping the last partial
    # batch is the standard fix; with 450 molecules it costs at most one batch
    # of gradient signal per epoch.
    drop_last = len(train_graphs) > config.batch_size

    train_loader = DataLoader(
        train_graphs, batch_size=config.batch_size, shuffle=True, drop_last=drop_last
    )
    valid_loader = DataLoader(valid_graphs, batch_size=256, shuffle=False)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss() if kind == "classification" else nn.SmoothL1Loss()

    history = TrainHistory()
    best_state = copy.deepcopy(model.state_dict())
    best_valid = -np.inf if higher_is_better else np.inf
    epochs_without_improvement = 0

    for epoch in range(config.epochs):
        model.train()
        epoch_loss, n_seen = 0.0, 0

        for batch in train_loader:
            batch = batch.to(device)
            target = batch.y
            if kind == "regression":
                target = (target - mean) / std

            optimizer.zero_grad()
            loss = criterion(model(batch), target)
            loss.backward()
            # Small graphs plus sum aggregation can produce large gradients on
            # a highly connected molecule; clipping keeps one outlier from
            # destroying a run that was converging.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss) * batch.num_graphs
            n_seen += batch.num_graphs

        preds, trues = predict(model, valid_loader, device, mean, std, kind)
        try:
            valid_metric = score(trues, preds, metric)
        except ValueError:
            # A validation split with one class present gives undefined AUROC.
            valid_metric = -np.inf if higher_is_better else np.inf

        history.train_loss.append(epoch_loss / max(n_seen, 1))
        history.valid_metric.append(valid_metric)

        improved = (
            valid_metric > best_valid if higher_is_better else valid_metric < best_valid
        )
        if improved:
            best_valid = valid_metric
            history.best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and epoch % 10 == 0:
            print(
                f"      epoch {epoch:>3}  loss={history.train_loss[-1]:.4f}  "
                f"valid {metric}={valid_metric:.4f}"
            )

        if (
            epoch + 1 >= config.min_epochs
            and epochs_without_improvement >= config.patience
        ):
            history.stopped_early = True
            break

    model.load_state_dict(best_state)
    history.best_valid = float(best_valid)
    model._target_mean, model._target_std = mean, std
    return history
