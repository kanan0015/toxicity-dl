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

# exp(log_var) underflows to zero below about -745 and the NLL's division then
# returns inf. Clamping well inside that keeps a confident molecule from
# producing a non-finite gradient that destroys the run.
LOG_VAR_MIN, LOG_VAR_MAX = -7.0, 7.0


def gaussian_nll(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Negative log likelihood of a Gaussian with a predicted variance.

        0.5 * ( log sigma^2  +  (y - mu)^2 / sigma^2 )

    The first term penalises claiming uncertainty, the second penalises being
    wrong while claiming confidence. Together they are what makes the predicted
    sigma mean something rather than drift anywhere.
    """
    mu = out[:, 0]
    log_var = out[:, 1].clamp(LOG_VAR_MIN, LOG_VAR_MAX)
    return (0.5 * (log_var + (target - mu) ** 2 / torch.exp(log_var))).mean()


@dataclass
class TrainConfig:
    epochs: int = 200
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 30
    min_epochs: int = 10
    backbone_lr: float = 3e-5
    """Learning rate for a pretrained backbone, where a model defines
    param_groups. Unused by the GNN, which has no pretrained part.

    Not a tuned advantage: 1e-3 is a normal rate for a network trained from
    scratch and a destructive one for pretrained weights, which is why
    transformer fine-tuning conventionally sits near 1e-5 to 5e-5. The
    asymmetry is necessary, and it is listed in the report as a known
    difference between the two families rather than defended as fair."""

    nll_warmup_epochs: int = 20
    """Epochs to train a Gaussian head on the point loss before the likelihood.

    A heteroscedastic network can reduce its loss by declaring a molecule
    hopeless and inflating its variance, which lets the mean stop fitting it.
    Early in training, when everything looks hopeless, that failure mode is
    easy to fall into and hard to climb out of. Fitting the mean first and
    switching the likelihood on afterwards avoids it, and keeps the mean
    predictions comparable with the point-head GNN they are measured against.
    """


@dataclass
class TrainHistory:
    """Kept so the report can show *why* a run stopped where it did.

    The DILI failure found in the baseline -- early stopping firing at
    iteration 3 on an unrepresentative validation split -- was only diagnosable
    because the baseline recorded its stopping iteration. Same reasoning here.
    """

    train_loss: list[float] = field(default_factory=list)
    valid_metric: list[float] = field(default_factory=list)
    valid_nll: list[float] = field(default_factory=list)
    """Gaussian heads only. Early stopping still selects on the task metric so
    the mean predictions stay comparable with the point head, which means the
    chosen epoch is not necessarily the best one for the variance. Recording
    both is how that tension stays visible instead of being assumed away."""
    best_epoch: int = -1
    best_valid: float = float("nan")
    stopped_early: bool = False


def _graph_loader_factory(dataset, batch_size: int, shuffle: bool, drop_last: bool):
    """The default batch assembler: PyG's, for molecular graphs.

    Passed as a function so a model whose batches are not graphs -- ChemBERTa's
    token tensors -- can supply its own without this loop being duplicated. The
    comment at the top of this file is the reason: a second copy of the loop is
    how two architectures end up trained under different conditions, and the
    architecture comparison is the thing this project exists to make.
    """
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last
    )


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
def predict(
    model,
    loader,
    device,
    mean: float = 0.0,
    std: float = 1.0,
    kind: str = "classification",
    head: str = "point",
):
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
        if head == "gaussian":
            out = out[:, 0]  # the mean channel; sigma comes from predict_sigma
        if kind == "classification":
            out = torch.sigmoid(out)
        else:
            out = out * std + mean
        preds.append(out.detach().cpu().numpy())
        trues.append(batch.y.detach().cpu().numpy())

    return np.concatenate(preds), np.concatenate(trues)


@torch.no_grad()
def predict_sigma(model, loader, device, std: float = 1.0) -> np.ndarray:
    """Predicted standard deviation per molecule, in the target's own units.

    A separate pass rather than a second return value from ``predict``, so no
    existing call site has to care how many things come back. On 1466 test
    molecules the duplicated forward pass costs well under a second.
    """
    model.eval()
    sigmas = []
    for batch in loader:
        batch = batch.to(device)
        log_var = model(batch)[:, 1].clamp(LOG_VAR_MIN, LOG_VAR_MAX)
        # sigma is scaled, not shifted: standardisation divided by std, so
        # undoing it multiplies the spread and leaves the offset alone.
        sigma = torch.exp(0.5 * log_var) * std
        sigmas.append(sigma.detach().cpu().numpy())
    return np.concatenate(sigmas)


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
    head: str = "point",
    loader_factory=None,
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

    build_loader = loader_factory or _graph_loader_factory
    train_loader = build_loader(train_graphs, config.batch_size, True, drop_last)
    valid_loader = build_loader(valid_graphs, 256, False, False)

    # A model may ask for per-group learning rates. A pretrained backbone must
    # not be updated at the rate a freshly initialised head needs -- 1e-3 would
    # destroy in one epoch what 77M molecules of pretraining produced. Models
    # that define no param_groups are unaffected.
    params = (
        model.param_groups(config)
        if hasattr(model, "param_groups")
        else model.parameters()
    )
    optimizer = torch.optim.AdamW(
        params, lr=config.lr, weight_decay=config.weight_decay
    )
    criterion = nn.BCEWithLogitsLoss() if kind == "classification" else nn.SmoothL1Loss()
    if head == "gaussian" and kind != "regression":
        raise ValueError("the Gaussian head is for regression only")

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
            out = model(batch)
            if head == "gaussian":
                # Warm-up: fit the mean under the point loss first, then hand
                # over to the likelihood. See TrainConfig.nll_warmup_epochs.
                if epoch < config.nll_warmup_epochs:
                    loss = criterion(out[:, 0], target)
                else:
                    loss = gaussian_nll(out, target)
            else:
                loss = criterion(out, target)
            loss.backward()
            # Small graphs plus sum aggregation can produce large gradients on
            # a highly connected molecule; clipping keeps one outlier from
            # destroying a run that was converging.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss) * batch.num_graphs
            n_seen += batch.num_graphs

        preds, trues = predict(model, valid_loader, device, mean, std, kind, head=head)
        if head == "gaussian":
            sigma = predict_sigma(model, valid_loader, device, std)
            resid = trues - preds
            history.valid_nll.append(
                float(np.mean(0.5 * (np.log(sigma**2) + resid**2 / sigma**2)))
            )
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
