"""ChemBERTa-2: a SMILES transformer, pretrained on 77M molecules.

The third inductive bias. Where the GNN is told the molecular graph and the
baseline is told which substructures occur, this model is told only the SMILES
string and has to have learned chemistry from predicting masked characters.

Two decisions that need defending.

**Mean pooling over tokens, not the [CLS] token.** ChemBERTa is a RoBERTa, and
RoBERTa's pretraining is masked language modelling *only* -- there is no
next-sentence objective, so [CLS] receives no sequence-level training signal
and arrives at fine-tuning as an ordinary token. Fine-tuning can teach it to
summarise, but on 272 DILI molecules that is a lot to ask of one position.
Mean pooling also matches the GNN's mean pooling, which removes one more
difference between the two families. ``pooling="cls"`` runs the conventional
alternative for comparison.

**The MLM checkpoint, not MTR.** ChemBERTa-2 ships two: ``77M-MLM`` is purely
self-supervised, ``77M-MTR`` was additionally pretrained by multi-task
regression on ~200 computed molecular descriptors. MTR usually scores better
downstream -- and those descriptors are close kin to the Morgan features the
baseline already supplies, so using MTR would blur the "genuinely different
inductive bias" claim this model is here to test. MLM is the default and MTR is
one flag away, so the comparison can be reported both ways rather than argued.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from toxdl.models.gnn import task_head

MLM_CHECKPOINT = "DeepChem/ChemBERTa-77M-MLM"
MTR_CHECKPOINT = "DeepChem/ChemBERTa-77M-MTR"


class ChemBERTaModel(nn.Module):
    """Pretrained SMILES encoder plus the project's standard task head.

    The head is ``task_head``, the same function the GNN and the multi-task
    model call. So across all three families the head is identical by
    construction and only the encoder differs, which is what makes the
    comparison a comparison of encoders.
    """

    def __init__(
        self,
        checkpoint: str = MLM_CHECKPOINT,
        hidden: int = 128,
        dropout: float = 0.2,
        pooling: str = "mean",
        heteroscedastic: bool = False,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        if pooling not in ("mean", "cls"):
            raise ValueError(f"pooling must be 'mean' or 'cls', got {pooling!r}")

        # add_pooling_layer=False: the checkpoint has no trained pooler, so
        # loading one would silently add 147k randomly initialised parameters
        # that never receive a gradient and inflate every parameter count.
        self.backbone = AutoModel.from_pretrained(checkpoint, add_pooling_layer=False)
        self.pooling = pooling
        self.heteroscedastic = heteroscedastic

        self.head = task_head(
            self.backbone.config.hidden_size,
            hidden,
            dropout,
            n_out=2 if heteroscedastic else 1,
        )

    def encode(self, batch) -> torch.Tensor:
        """One vector per molecule. Named to match the GNN's ``encode``, so the
        fusion model later concatenates the two without a special case."""
        out = self.backbone(
            input_ids=batch.input_ids, attention_mask=batch.attention_mask
        )
        h = out.last_hidden_state

        if self.pooling == "cls":
            return h[:, 0]

        # Masked mean: padding must not enter the average, or a short molecule's
        # representation would depend on which molecules were batched with it
        # and training would be irreproducible for a reason no seed captures.
        mask = batch.attention_mask.unsqueeze(-1).to(h.dtype)
        return (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    def forward(self, batch) -> torch.Tensor:
        out = self.head(self.encode(batch))
        return out if self.heteroscedastic else out.squeeze(-1)

    def param_groups(self, config) -> list[dict]:
        """Backbone at the fine-tuning rate, fresh head at the full rate.

        Read by the shared training loop. One rate for both would either crawl
        on the head or wreck the backbone; this is the standard resolution and
        it is the only hyperparameter this family does not share with the GNN.
        """
        return [
            {"params": list(self.backbone.parameters()), "lr": config.backbone_lr},
            {"params": list(self.head.parameters()), "lr": config.lr},
        ]

    def n_backbone_parameters(self) -> int:
        return sum(p.numel() for p in self.backbone.parameters())


def build_chemberta(
    kind: str,
    checkpoint: str = MLM_CHECKPOINT,
    hidden: int = 128,
    dropout: float = 0.2,
    pooling: str = "mean",
    heteroscedastic: bool = False,
) -> ChemBERTaModel:
    """Same guard as build_model: a Gaussian head is regression-only."""
    if heteroscedastic and kind != "regression":
        raise ValueError(
            "a Gaussian likelihood head is only meaningful for regression; "
            "for classification the predicted probability is the uncertainty"
        )
    return ChemBERTaModel(
        checkpoint=checkpoint,
        hidden=hidden,
        dropout=dropout,
        pooling=pooling,
        heteroscedastic=heteroscedastic,
    )
