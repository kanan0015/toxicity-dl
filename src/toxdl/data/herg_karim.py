"""hERG at 100x the molecules, as a scaling check on the null result.

The four benchmark tasks cannot resolve an architecture difference: hERG has
124 test molecules and the whole published leaderboard fits inside one model's
confidence interval (finding 1). That leaves one question open that no amount
of extra analysis on those four tasks can answer -- is the null result a fact
about these architectures, or a fact about 124 molecules?

``herg_karim`` is the same endpoint with **13,268 molecules after cleaning**,
against the benchmark's 641. Its test split here holds ~2,650, which is twice
the ~1,300 the power calculation says is needed to resolve the 0.052 gap
between the fingerprint baseline and the GNN. So this dataset can answer the
question the benchmark cannot.

**Why it is never scored against the benchmark test set.** 92 of those 124
benchmark test molecules are inside ``herg_karim``. A model trained here and
evaluated there would have seen 74% of its test set during training, and would
post a spectacular, meaningless score. This module therefore builds its own
split and the scaling check reports only on that; the two hERG results are
compared as two separate experiments, never pooled.

**The split protocol mirrors admet_group deliberately.** The test set is fixed
once by a scaffold split and never moves; only the train/valid boundary
follows the seed. That is what makes a 5-seed ensemble legitimate -- five
models scored on identical molecules -- and it keeps every downstream analysis
(paired bootstrap, ensembles, risk-coverage curves) valid without change. A
per-seed test split would quietly fold test-set variance into the seed spread
and break the comparison with the benchmark results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from toxdl.data.standardize import standardize_frame
from toxdl.data.tdc_loader import TaskSpec

HERG_KARIM = TaskSpec(
    key="herg_karim",
    tdc_name="herg_karim",
    kind="classification",
    metric="roc-auc",
    higher_is_better=True,
)

# The scaffold split that fixes the test set. Chosen once and hard-coded, so
# every run of the scaling check scores on identical molecules; changing it
# would silently invalidate every stored prediction file.
TEST_SPLIT_SEED = 0
TEST_FRACTION = 0.2
VALID_FRACTION_OF_DEV = 0.125  # ~10% of the whole, matching the benchmark

_CACHE: dict = {}


def _load_clean(data_path: str = "data/tdc") -> pd.DataFrame:
    """The whole dataset, standardised exactly as the benchmark tasks are."""
    # Keyed on data_path, not on a bare string: a second call with a different
    # path must not silently be served the first path's dataset.
    key = ("clean", data_path)
    if key not in _CACHE:
        from tdc.single_pred import Tox

        raw = Tox(name=HERG_KARIM.tdc_name, path=data_path).get_data()
        clean, _ = standardize_frame(
            raw, split="herg_karim", kind=HERG_KARIM.kind
        )
        _CACHE[key] = clean
    return _CACHE[key]


def _scaffold_of(smiles: str) -> str:
    """Bemis-Murcko scaffold, or '' for a molecule that has none.

    Splitting on scaffolds rather than at random is what makes the test set a
    test of generalisation to new chemistry instead of to new copies of
    chemistry already seen -- the same reason the ADMET benchmarks use it.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except ValueError:
        return ""


def _fixed_test_mask(frame: pd.DataFrame) -> np.ndarray:
    """A scaffold split: whole scaffold groups go to test, never split across.

    Groups are shuffled and taken until the test fraction is reached, largest
    groups last, so no single huge scaffold family can swallow the test set.
    """
    # Keyed on the frame's own molecule list, so a different dataset cannot be
    # served a mask computed for another one. The mask is positional, so the
    # key has to pin the exact rows it indexes, not just their count.
    key = ("test_mask", tuple(frame["smiles_canonical"]))
    if key in _CACHE:
        return _CACHE[key]

    scaffolds = frame["smiles_canonical"].map(_scaffold_of)
    groups: dict[str, list[int]] = {}
    for idx, scaffold in enumerate(scaffolds):
        groups.setdefault(scaffold, []).append(idx)

    # Singletons first, big families last. Note that the acyclic molecules,
    # which have no Murcko scaffold, all share the empty-string key and so
    # form one group rather than many singletons -- 17 molecules, which
    # therefore land in the training pool rather than the test set.
    #
    # Consequence worth knowing when reading any number from this split: the
    # test set ends up being singleton scaffolds *only*, while ~1,173 other
    # singletons stay in the training pool. That guarantees zero scaffold
    # leakage, but it makes the test set the most chemically isolated fifth of
    # the data rather than a representative sample, and it is why the test
    # positive rate (43.1%) sits below the dataset's own (50.1%).
    order = sorted(groups.values(), key=len)
    rng = np.random.default_rng(TEST_SPLIT_SEED)
    order = [order[i] for i in rng.permutation(len(order))]
    order.sort(key=len)

    target = int(round(TEST_FRACTION * len(frame)))
    mask = np.zeros(len(frame), dtype=bool)
    taken = 0
    for members in order:
        if taken >= target:
            break
        mask[members] = True
        taken += len(members)

    _CACHE[key] = mask
    return mask


def load_task(
    seed: int, data_path: str = "data/tdc"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, valid, test) with the same column contract as tdc_loader.

    The test frame is identical for every seed; the seed moves only the
    train/valid boundary inside the development set.
    """
    clean = _load_clean(data_path)
    test_mask = _fixed_test_mask(clean)

    test = clean[test_mask].reset_index(drop=True)
    dev = clean[~test_mask].reset_index(drop=True)

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(dev))
    n_valid = int(round(VALID_FRACTION_OF_DEV * len(dev)))

    valid = dev.iloc[shuffled[:n_valid]].reset_index(drop=True)
    train = dev.iloc[shuffled[n_valid:]].reset_index(drop=True)
    return train, valid, test


if __name__ == "__main__":
    # Checkpoint: the split must be fixed across seeds and leak-free.
    from toxdl.data.standardize import assert_no_leakage

    test_ids = None
    for seed in (1, 2, 3, 4, 5):
        train, valid, test = load_task(seed)
        leaked = assert_no_leakage(train, test) + assert_no_leakage(valid, test)
        ids = tuple(sorted(test["smiles_canonical"]))
        if test_ids is None:
            test_ids = ids
        same = ids == test_ids
        print(
            f"seed {seed}: train={len(train):>6} valid={len(valid):>5} "
            f"test={len(test):>5}  test identical: {same}  leaked: {leaked}  "
            f"pos_rate train={train['Y'].mean():.3f} test={test['Y'].mean():.3f}"
        )
