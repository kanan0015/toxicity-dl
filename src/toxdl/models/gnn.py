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
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool

from toxdl.data.graphs import ATOM_DIM, BOND_DIM


class MoleculeGNN(nn.Module):
    """A single-task GNN producing one scalar per molecule.

    The output is a logit for classification and a (standardised) value for
    regression -- the module itself is task-agnostic, and the loss decides how
    the scalar is interpreted. That keeps one model class for all four tasks,
    which is what makes the multi-task extension later a change of head rather
    than a rewrite.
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

        pooled_dim = hidden * (2 if pooling == "mean+max" else 1)
        self.head = nn.Sequential(
            nn.Linear(pooled_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def encode(self, data) -> torch.Tensor:
        """Graph-level embedding, before the task head.

        Exposed separately because the fusion model later concatenates this
        with a ChemBERTa embedding, and the uncertainty work needs a
        representation to measure distance-to-training-set in.
        """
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

    def forward(self, data) -> torch.Tensor:
        return self.head(self.encode(data)).squeeze(-1)


def build_model(kind: str, hidden: int = 128, n_layers: int = 3, dropout: float = 0.2):
    """Identical architecture for every task.

    ``kind`` is accepted but unused: classification and regression differ only
    in the loss and the metric, not the network. Keeping the argument makes the
    call site symmetric with the XGBoost baseline's build_model, and documents
    that the symmetry is intentional rather than an oversight.
    """
    return MoleculeGNN(hidden=hidden, n_layers=n_layers, dropout=dropout)
