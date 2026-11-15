"""SMILES -> molecular graph, for the message-passing models.

Reads the same ``smiles_canonical`` column that the fingerprint path reads, so
the two model families see an identical molecule list. That is the project's
one invariant; see the README.

Feature choice is deliberately conventional (atom type, degree, charge,
hydrogen count, hybridisation, aromaticity, ring membership; bond order,
conjugation, ring membership). The point of the project is the comparison and
the uncertainty analysis, not a novel featuriser -- so the featuriser should be
a standard one that a reader can recognise and reproduce.

Known asymmetry, stated rather than hidden: these graphs carry no
stereochemistry, while Morgan fingerprints and SMILES tokenisers both do. Any
task where stereochemistry drives the label therefore handicaps the GNN.
"""

from __future__ import annotations

import numpy as np
import torch
from rdkit import Chem, RDLogger
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")


# Elements covered explicitly; everything else falls into the "other" slot.
# Chosen to cover the common organic drug-like set without inflating the
# feature dimension on elements that appear two or three times in 7k molecules.
_ATOMS = ["B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]

_HYBRIDISATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

_BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

# 11 elements + other, 6 degrees, 5 charges + other, 5 H counts, 5 hybrids +
# other, aromatic, in-ring.
ATOM_DIM = (len(_ATOMS) + 1) + 6 + 6 + 5 + (len(_HYBRIDISATIONS) + 1) + 2
BOND_DIM = len(_BOND_TYPES) + 2


def _one_hot(value, choices: list) -> list[float]:
    """One-hot with a trailing catch-all slot for unseen values.

    The catch-all matters: a test molecule containing selenium must not crash
    featurisation, and silently mapping it onto the first slot would be worse
    than giving it an explicit "something else" bit.
    """
    vec = [0.0] * (len(choices) + 1)
    try:
        vec[choices.index(value)] = 1.0
    except ValueError:
        vec[-1] = 1.0
    return vec


def atom_features(atom: Chem.Atom) -> list[float]:
    return (
        _one_hot(atom.GetSymbol(), _ATOMS)
        + _one_hot(min(atom.GetDegree(), 5), [0, 1, 2, 3, 4, 5])[:-1]
        + _one_hot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])
        + _one_hot(min(atom.GetTotalNumHs(), 4), [0, 1, 2, 3, 4])[:-1]
        + _one_hot(atom.GetHybridization(), _HYBRIDISATIONS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]
    )


def bond_features(bond: Chem.Bond) -> list[float]:
    return _one_hot(bond.GetBondType(), _BOND_TYPES)[:-1] + [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]


def mol_to_graph(smiles: str, y: float | None = None) -> Data | None:
    """One molecule as a PyG ``Data`` object, or None if RDKit rejects it.

    Edges are stored in both directions: message passing is not directional
    here, and PyG's convolutions expect an explicit reverse edge.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor(
        [atom_features(a) for a in mol.GetAtoms()], dtype=torch.float
    )

    src, dst, attrs = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feats = bond_features(bond)
        src += [i, j]
        dst += [j, i]
        attrs += [feats, feats]

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(attrs, dtype=torch.float)
    else:
        # A single-atom molecule has no bonds. Empty tensors of the right shape
        # keep the batching code uniform instead of needing a special case.
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, BOND_DIM), dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
    data.smiles = smiles
    if y is not None:
        data.y = torch.tensor([float(y)], dtype=torch.float)
    return data


def frame_to_graphs(
    smiles: list[str], labels: np.ndarray | None = None
) -> tuple[list[Data], int]:
    """Featurise a whole split. Returns (graphs, n_failed).

    n_failed should be zero, because standardisation already dropped anything
    RDKit cannot parse. It is returned anyway so that a non-zero value shows up
    in the run log rather than silently shrinking the GNN's training set
    relative to the baseline's -- which would break the fair-comparison
    invariant in exactly the way that is hardest to notice.
    """
    graphs, n_failed = [], 0
    for i, smi in enumerate(smiles):
        y = None if labels is None else labels[i]
        g = mol_to_graph(smi, y=y)
        if g is None:
            n_failed += 1
            continue
        graphs.append(g)
    return graphs, n_failed
