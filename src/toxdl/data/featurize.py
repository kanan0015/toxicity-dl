"""Turn canonical SMILES into model inputs.

Only the fingerprint path is implemented so far. Graph and token featurisers
land here later so that all three model families read from the same module and
therefore the same canonical molecule list.

Design note worth defending on Wednesday: the baseline is deliberately a
*strong* one. If the headline finding might be "fingerprints beat deep
learning", a weak baseline makes that claim worthless. So this uses count-based
Morgan fingerprints plus a small block of physicochemical descriptors, not a
bare 1024-bit binary fingerprint.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")


# A compact, cheap descriptor block. These capture size, lipophilicity,
# polarity and flexibility -- the properties that drive a lot of ADMET
# behaviour and that a bit-vector fingerprint represents only indirectly.
_DESCRIPTORS = {
    "MolWt": Descriptors.MolWt,
    "MolLogP": Descriptors.MolLogP,
    "TPSA": Descriptors.TPSA,
    "NumHDonors": Descriptors.NumHDonors,
    "NumHAcceptors": Descriptors.NumHAcceptors,
    "NumRotatableBonds": Descriptors.NumRotatableBonds,
    "RingCount": Descriptors.RingCount,
    "FractionCSP3": Descriptors.FractionCSP3,
    "HeavyAtomCount": Descriptors.HeavyAtomCount,
    "NumAromaticRings": Descriptors.NumAromaticRings,
    "NHOHCount": Descriptors.NHOHCount,
    "NOCount": Descriptors.NOCount,
}

DESCRIPTOR_NAMES = list(_DESCRIPTORS)


def morgan_matrix(
    smiles: list[str],
    radius: int = 2,
    n_bits: int = 2048,
    counts: bool = True,
) -> np.ndarray:
    """Morgan (circular) fingerprints as a dense float32 matrix.

    counts=True uses occurrence counts rather than presence/absence. Counts
    carry strictly more information and usually help tree models, which can
    split on "how many" and not just "whether".
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

    X = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue  # standardisation should already have removed these
        if counts:
            X[i] = gen.GetCountFingerprintAsNumPy(mol)
        else:
            X[i] = gen.GetFingerprintAsNumPy(mol)
    return X


def descriptor_matrix(smiles: list[str]) -> np.ndarray:
    """Physicochemical descriptors as a dense float32 matrix."""
    X = np.zeros((len(smiles), len(_DESCRIPTORS)), dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for j, fn in enumerate(_DESCRIPTORS.values()):
            try:
                X[i, j] = fn(mol)
            except Exception:
                X[i, j] = 0.0  # a few descriptors fail on exotic valences

    # Descriptors can produce inf (e.g. logP on degenerate structures).
    # Trees tolerate NaN but not inf, so clamp once here rather than debugging
    # it inside a training loop later.
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def fingerprint_features(
    smiles: list[str],
    radius: int = 2,
    n_bits: int = 2048,
    counts: bool = True,
    with_descriptors: bool = True,
) -> np.ndarray:
    """The baseline feature matrix: Morgan fingerprint (+ descriptors)."""
    blocks = [morgan_matrix(smiles, radius=radius, n_bits=n_bits, counts=counts)]
    if with_descriptors:
        blocks.append(descriptor_matrix(smiles))
    return np.hstack(blocks)
