"""Message-passing graph neural network, single-task.

Architecture: GINE convolutions (GIN with edge features) over the atom graph,
batch norm and residual connections, then concatenated mean + max pooling into
a two-layer head.

Why GINE rather than GCN: the baseline this has to beat is a *count-based*
Morgan fingerprint, which encodes how many times each substructure occurs. GIN
is the message-passing architecture whose aggregation (sum) can represent
multiset counts; mean-aggregating convolutions such as GCN provably cannot
distinguish a molecule from one with the same neighbourhood proportions. Using
GCN here would hand the baseline an advantage and then report it as a finding
about deep learning, which would be wrong.

Edge features are used because bond order and conjugation are chemistry the
model should not have to rediscover from connectivity alone.

The encoder and the head are separate classes so the multi-task model can
share this exact encoder rather than a copy of it. See GraphEncoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool

from toxdl.data.graphs import ATOM_DIM, BOND_DIM


class GraphEncoder(nn.Module):
    """Molecular graph -> one vector per molecule. Carries no task head.

    Pulled out of MoleculeGNN so that the multi-task model shares *this code*,
    not a second implementation of it. That matters more than it looks: if the
    two models had separate encoders, any gap between single-task and
    multi-task results would be unattributable. It could be multi-task
    learning, or it could be a typo in the copy, and no experiment in this
    project could tell those apart.

    Construction order is load-bearing. Parameters are drawn from the RNG in
    the order their modules are built, so reordering the loop -- or building a
    head before the convolutions -- changes every initial weight, and with it
    every number in the results directory, for no reason a reader could see.
    """

    def __init__(
        self,
        hidden: int = 128,
        n_layers: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean+max",
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.dropout = dropout

        self.atom_encoder = nn.Linear(ATOM_DIM, hidden)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden, 2 * hidden),
                nn.ReLU(),
                nn.Linear(2 * hidden, hidden),
            )
            self.convs.append(GINEConv(mlp, edge_dim=BOND_DIM))
            self.norms.append(nn.BatchNorm1d(hidden))

        self.out_dim = hidden * (2 if pooling == "mean+max" else 1)
        """Width of the vector forward() returns -- what a head must accept."""

    def forward(self, data) -> torch.Tensor:
        h = self.atom_encoder(data.x)

        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, data.edge_index, data.edge_attr)
            h_new = norm(h_new)
            h_new = torch.relu(h_new)
            h_new = torch.dropout(h_new, self.dropout, self.training)
            h = h + h_new  # residual: keeps 3+ layers trainable on 450 molecules

        if self.pooling == "mean+max":
            return torch.cat(
                [global_mean_pool(h, data.batch), global_max_pool(h, data.batch)],
                dim=-1,
            )
        if self.pooling == "sum":
            return global_add_pool(h, data.batch)
        return global_mean_pool(h, data.batch)


def task_head(in_dim: int, hidden: int, dropout: float, n_out: int = 1) -> nn.Sequential:
    """The two-layer head every model in this project puts on the encoder.

    One function rather than one literal per model, so "the multi-task model
    has the same head as the single-task model" is enforced by construction
    instead of by a reader comparing two code blocks.
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, n_out),
    )


class MoleculeGNN(nn.Module):
    """A single-task GNN producing one scalar per molecule.

    The output is a logit for classification and a (standardised) value for
    regression -- the module itself is task-agnostic, and the loss decides how
    the scalar is interpreted. That keeps one model class for all four tasks,
    which is what makes the multi-task model a change of head rather than a
    rewrite.
    """

    def __init__(
        self,
        hidden: int = 128,
        n_layers: int = 3,
        dropout: float = 0.2,
        pooling: str = "mean+max",
        heteroscedastic: bool = False,
    ) -> None:
        super().__init__()
        # With heteroscedastic=True the head emits (mean, log variance) and the
        # loop trains it against a Gaussian likelihood, so the model states how
        # uncertain it is about each molecule instead of only guessing a value.
        # Regression only: for classification the probability already carries
        # that information, which is exactly the signal that beat ensemble
        # disagreement on all three classification tasks.
        self.heteroscedastic = heteroscedastic

        self.encoder = GraphEncoder(
            hidden=hidden, n_layers=n_layers, dropout=dropout, pooling=pooling
        )
        self.head = task_head(
            self.encoder.out_dim, hidden, dropout, n_out=2 if heteroscedastic else 1
        )

    def encode(self, data) -> torch.Tensor:
        """Graph-level embedding, before the task head.

        Exposed separately because the fusion model later concatenates this
        with a ChemBERTa embedding, and the uncertainty work needs a
        representation to measure distance-to-training-set in.
        """
        return self.encoder(data)

    def forward(self, data) -> torch.Tensor:
        """(n_molecules,) for a point head, (n_molecules, 2) for a Gaussian one.

        The Gaussian head's channels are (mean, log variance) in *standardised*
        target units; the loop converts them back.
        """
        out = self.head(self.encoder(data))
        return out if self.heteroscedastic else out.squeeze(-1)


def build_model(
    kind: str,
    hidden: int = 128,
    n_layers: int = 3,
    dropout: float = 0.2,
    heteroscedastic: bool = False,
):
    """Identical architecture for every task.

    ``kind`` was accepted but unused when both task kinds shared one point
    head, and it is still what decides nothing about the layers -- but it now
    guards the one combination that is not meaningful. A Gaussian likelihood
    over a binary label is not a model of anything; classification already
    expresses its uncertainty through the probability.
    """
    if heteroscedastic and kind != "regression":
        raise ValueError(
            "a Gaussian likelihood head is only meaningful for regression; "
            "for classification the predicted probability is the uncertainty"
        )
    return MoleculeGNN(
        hidden=hidden,
        n_layers=n_layers,
        dropout=dropout,
        heteroscedastic=heteroscedastic,
    )
