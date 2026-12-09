"""SMILES -> token tensors, shaped to satisfy the shared training loop.

The project's one training loop reads exactly three things off a batch:
``.to(device)``, ``.y`` and ``.num_graphs``. Rather than fork that loop for a
transformer -- which the comment at the top of ``train/loop.py`` warns is how
two models end up trained under different conditions -- the batch produced
here provides those three members and nothing else has to change. The GNN and
ChemBERTa then share the optimiser, the learning-rate schedule, the early
stopping rule, the gradient clipping and the best-weight restore, so the
architecture comparison is between architectures.

Padding is per batch, not to a global maximum. Median SMILES here tokenise to
27-45 tokens and the longest in any of the four datasets is 176, so padding
everything to a fixed 192 would spend roughly four times the compute on
attention over pad tokens for no change in result.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

# Nothing in the four datasets exceeds 176 tokens, so this truncates zero
# molecules. Stated as a measured fact rather than a safe-looking default:
# silent truncation would hand the GNN whole substructures the transformer
# never saw, and the fair-comparison invariant would be broken invisibly.
MAX_LENGTH = 192


@dataclass
class TextExample:
    """One molecule. ``y`` is a 1-element tensor so the shared loop's target
    standardisation (`float(example.y.item())`) works unchanged."""

    input_ids: torch.Tensor
    y: torch.Tensor
    smiles: str


class TextBatch:
    """A padded batch that quacks like the graph batches the loop expects.

    ``num_graphs`` is named for the loop's contract, not for what it holds --
    it is the number of molecules, which is the same quantity the loop uses it
    for (weighting the running loss average by batch size).
    """

    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, y: torch.Tensor):
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.y = y

    @property
    def num_graphs(self) -> int:
        return int(self.input_ids.shape[0])

    def to(self, device) -> "TextBatch":
        return TextBatch(
            self.input_ids.to(device),
            self.attention_mask.to(device),
            self.y.to(device),
        )


def make_collate(pad_token_id: int):
    """Collate into a right-padded batch with the matching attention mask.

    The mask is what keeps padding from affecting the result: without it the
    pooled representation of a short molecule in a long batch would depend on
    which other molecules happened to be sampled with it, which would make
    training non-reproducible for reasons no seed could capture.
    """

    def collate(examples: list[TextExample]) -> TextBatch:
        width = max(len(e.input_ids) for e in examples)
        n = len(examples)

        input_ids = torch.full((n, width), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((n, width), dtype=torch.long)

        for i, example in enumerate(examples):
            length = len(example.input_ids)
            input_ids[i, :length] = example.input_ids
            attention_mask[i, :length] = 1

        y = torch.cat([e.y for e in examples]).float()
        return TextBatch(input_ids, attention_mask, y)

    return collate


def frame_to_tokens(
    smiles: list[str],
    labels,
    tokenizer,
    max_length: int = MAX_LENGTH,
) -> tuple[list[TextExample], int]:
    """Tokenise a split. Returns (examples, n_truncated).

    n_truncated is returned rather than ignored for the same reason
    ``frame_to_graphs`` returns n_failed: a non-zero value means this model saw
    less of a molecule than the others did, and that has to appear in the run
    log instead of quietly shifting a score.
    """
    encoded = tokenizer(
        list(smiles),
        truncation=True,
        max_length=max_length,
        padding=False,
    )["input_ids"]

    examples, n_truncated = [], 0
    for i, ids in enumerate(encoded):
        if len(ids) >= max_length:
            n_truncated += 1
        examples.append(
            TextExample(
                input_ids=torch.tensor(ids, dtype=torch.long),
                y=torch.tensor([float(labels[i])], dtype=torch.float),
                smiles=smiles[i],
            )
        )

    return examples, n_truncated


def text_loader_factory(pad_token_id: int):
    """A loader builder with the signature the shared loop expects.

    Mirrors the loop's own default (shuffle on train, drop_last to protect
    batch norm) so the only difference between the graph and text paths is how
    a batch is assembled.
    """
    from torch.utils.data import DataLoader

    collate = make_collate(pad_token_id)

    def factory(dataset, batch_size: int, shuffle: bool, drop_last: bool):
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            collate_fn=collate,
        )

    return factory
