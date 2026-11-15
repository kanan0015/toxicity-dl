"""Shared molecule standardisation -- the fairness guarantee.

Every model family trains on the output of this module. If XGBoost sees 7,278
molecules and the GNN sees 7,251 because RDKit quietly rejected a few, the
comparison at the heart of the project is invalid.

So: standardise once, record exactly what was removed and why, and let the
report print those numbers.

Decisions made here, all of them contestable, all of them written down:

  1. Mixtures and salts -> keep the largest organic fragment, not drop the row.
     A sodium counter-ion is not what the model should be learning from, and
     dropping would throw away real molecules from already-tiny datasets.
  2. Stereochemistry -> kept. Morgan fingerprints and SMILES tokenisers both
     see it; plain message-passing graphs mostly do not. That asymmetry is
     noted in the report rather than hidden by stripping stereo everywhere.
  3. Duplicates, classification -> same molecule with the same label is one
     measurement recorded twice, so collapse it. Same molecule with opposite
     labels cannot be adjudicated, so drop the whole group.
  4. Duplicates, regression -> average the replicate measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from rdkit import Chem, RDLogger

# RDKit prints a warning to stderr for every unparseable SMILES. On a 7k-row
# dataset that buries your actual output, and we count failures ourselves.
RDLogger.DisableLog("rdApp.*")


@dataclass
class CleaningReport:
    """What standardisation did, in numbers you can put on the poster."""

    split: str = ""
    n_input: int = 0
    n_parse_failed: int = 0
    n_dropped_mixture: int = 0
    n_fragment_reduced: int = 0
    n_duplicate_consistent: int = 0
    n_duplicate_conflicting: int = 0
    n_output: int = 0
    failed_smiles: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"[{self.split:<14}] {self.n_input:>5} in -> {self.n_output:>5} out "
            f"| parse_fail={self.n_parse_failed:<3} "
            f"frag={self.n_fragment_reduced:<3} "
            f"mix_drop={self.n_dropped_mixture:<3} "
            f"dup_same={self.n_duplicate_consistent:<3} "
            f"dup_conflict={self.n_duplicate_conflicting:<3}"
        )

    def as_row(self) -> dict:
        d = dict(self.__dict__)
        d.pop("failed_smiles", None)
        return d


def canonical_smiles(smiles: str, keep_stereo: bool = True) -> str | None:
    """Return a canonical SMILES string, or None if RDKit cannot parse it.

    Why canonicalise: duplicate detection only works if two spellings of the
    same molecule produce the same string. 'OCC' and 'CCO' are the same
    molecule; only after canonicalisation do they compare equal.
    """
    if not isinstance(smiles, str) or not smiles:
        return None

    mol = Chem.MolFromSmiles(smiles)  # returns None on failure, does not raise
    if mol is None:
        return None

    return Chem.MolToSmiles(mol, isomericSmiles=keep_stereo)


def largest_fragment(smiles: str) -> str | None:
    """Reduce a multi-fragment record (a salt, a mixture) to its biggest piece.

    "Largest" is measured in heavy atoms (non-hydrogen). That is a choice, not
    a law.
    """
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None

    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None

    biggest = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    return Chem.MolToSmiles(biggest)


def is_mixture(smiles: str) -> bool:
    """True if the record holds more than one disconnected fragment."""
    return isinstance(smiles, str) and "." in smiles


def standardize_frame(
    df: pd.DataFrame,
    split: str = "",
    kind: str = "classification",
    smiles_col: str = "Drug",
    label_col: str = "Y",
    keep_stereo: bool = True,
    drop_mixtures: bool = False,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Standardise one split and report what changed.

    Returns the cleaned frame with an added ``smiles_canonical`` column, plus
    a filled-in CleaningReport.
    """
    report = CleaningReport(split=split, n_input=len(df))
    out = df.copy().reset_index(drop=True)

    # --- 1. mixtures and salts -------------------------------------------
    mixture_mask = out[smiles_col].map(is_mixture)
    report.n_fragment_reduced = int(mixture_mask.sum())

    if drop_mixtures:
        report.n_dropped_mixture = int(mixture_mask.sum())
        report.n_fragment_reduced = 0
        out = out[~mixture_mask].reset_index(drop=True)
        resolved = out[smiles_col]
    else:
        resolved = out[smiles_col].where(
            ~mixture_mask, out[smiles_col].map(largest_fragment)
        )

    out = out.assign(_resolved=resolved)

    # --- 2. canonicalise --------------------------------------------------
    out["smiles_canonical"] = out["_resolved"].map(
        lambda s: canonical_smiles(s, keep_stereo=keep_stereo)
        if isinstance(s, str)
        else None
    )

    failed = out["smiles_canonical"].isna()
    report.n_parse_failed = int(failed.sum())
    report.failed_smiles = out.loc[failed, smiles_col].astype(str).tolist()
    out = out[~failed].reset_index(drop=True)

    # --- 3. duplicates ----------------------------------------------------
    # Handled differently per task kind. For classification a disagreement is
    # unresolvable; for regression two measurements of a continuous quantity
    # are naturally averaged.
    if kind == "regression":
        n_before = len(out)
        agg = {c: "first" for c in out.columns if c != "smiles_canonical"}
        agg[label_col] = "mean"
        out = (
            out.groupby("smiles_canonical", as_index=False)
            .agg(agg)
            .reset_index(drop=True)
        )
        report.n_duplicate_consistent = n_before - len(out)
    else:
        n_labels = out.groupby("smiles_canonical")[label_col].nunique()

        conflicting = set(n_labels[n_labels > 1].index)
        report.n_duplicate_conflicting = len(conflicting)
        out = out[~out["smiles_canonical"].isin(conflicting)].reset_index(drop=True)

        n_before = len(out)
        out = out.drop_duplicates(subset="smiles_canonical", keep="first")
        out = out.reset_index(drop=True)
        report.n_duplicate_consistent = n_before - len(out)

    out = out.drop(columns=["_resolved"])
    report.n_output = len(out)
    return out, report


def standardize_splits(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    task_key: str = "",
    kind: str = "classification",
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[CleaningReport]]:
    """Apply standardize_frame to all three splits with identical settings.

    The point of this function existing at all is that it makes "same settings
    everywhere" structural, rather than something you must remember at each
    call site. Passing different kwargs to train and test is the silent bug
    this prevents.
    """
    frames, reports = [], []
    for name, frame in (("train", train), ("valid", valid), ("test", test)):
        cleaned, report = standardize_frame(
            frame, split=f"{task_key}/{name}", kind=kind, **kwargs
        )
        frames.append(cleaned)
        reports.append(report)

    return frames[0], frames[1], frames[2], reports


def assert_no_leakage(
    train: pd.DataFrame, test: pd.DataFrame, col: str = "smiles_canonical"
) -> int:
    """Return how many canonical molecules appear in both train and test.

    Should be zero under a scaffold split. If it is not, something upstream is
    wrong and every score in the project is inflated. Cheap to check, so check.
    """
    return len(set(train[col]) & set(test[col]))
