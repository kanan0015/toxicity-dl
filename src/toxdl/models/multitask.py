"""One shared encoder, four task heads.

The only structural difference from the single-task GNN is that the encoder is
shared. Everything else is imported, not re-written: ``GraphEncoder`` and
``task_head`` are the same objects ``MoleculeGNN`` is built from, so a reader
checking "is this really the same architecture?" checks an import rather than
comparing two code blocks that could have drifted.

Parameter budget, for the poster: the four single-task GNNs cost 4 x 239,105 =
956,420 parameters to cover four tasks. This covers the same four with roughly
a third of that, because 206,208 encoder parameters are shared instead of
learned four times over. Whether that is a *better* use of them is the
experiment, not the claim.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from toxdl.models.gnn import GraphEncoder, task_head


class MultiTaskGNN(nn.Module):
    """Shared GINE encoder, one independent two-layer head per task.

    Separate heads rather than one linear layer with four outputs: a single
    four-output layer forces every task to read the same final hidden
    representation, which is a much stronger assumption about how related the
    tasks are than this project has any evidence for. Only 21 molecules in the
    pool carry three or more labels, so the sharing has to earn its keep in
    the encoder -- the heads stay free to disagree.
    """

    def __init__(
        self,
        task_keys: list[str],
        hidden: int = 128,
        n_layers: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean+max",
    ) -> None:
        super().__init__()
        if not task_keys:
            raise ValueError("a multi-task model needs at least one task")
        # Order is fixed at construction and reused for every label column and
        # mask column downstream. If it were re-derived from a dict somewhere
        # else, a task's predictions could be scored against another task's
        # labels with nothing raising.
        self.task_keys = list(task_keys)

        self.encoder = GraphEncoder(
            hidden=hidden, n_layers=n_layers, dropout=dropout, pooling=pooling
        )
        self.heads = nn.ModuleDict(
            {key: task_head(self.encoder.out_dim, hidden, dropout, n_out=1)
             for key in self.task_keys}
        )

    def forward(self, data) -> dict[str, torch.Tensor]:
        """Every head's output for the batch, one encoder pass.

        One pass is the point: four separate passes would cost four times the
        message passing for an identical result, and training reads all four
        heads on every batch.
        """
        z = self.encoder(data)
        return {key: self.heads[key](z).squeeze(-1) for key in self.task_keys}

    def forward_task(self, data, task_key: str) -> torch.Tensor:
        """One head only -- what test-time evaluation of a single task needs."""
        if task_key not in self.heads:
            raise KeyError(f"no head for task {task_key!r}; have {self.task_keys}")
        return self.heads[task_key](self.encoder(data)).squeeze(-1)

    def n_shared_parameters(self) -> int:
        return sum(p.numel() for p in self.encoder.parameters())


def build_multitask_model(
    task_keys: list[str],
    hidden: int = 128,
    n_layers: int = 3,
    dropout: float = 0.2,
) -> MultiTaskGNN:
    """Same hyperparameters as build_model, so the comparison isolates sharing."""
    return MultiTaskGNN(
        task_keys=task_keys, hidden=hidden, n_layers=n_layers, dropout=dropout
    )
