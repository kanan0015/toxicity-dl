"""Turning an ensemble into an uncertainty estimate, and the baseline it must beat.

This is the file the project now rests on. The architecture comparison
concluded that on three of four benchmarks no difference between a graph
network and a fingerprint baseline can be resolved at this sample size. What
is still open, and still useful to a chemist, is the other question: given a
prediction, can the model tell us whether to trust it?

Three decisions in here are worth defending.

**1. The variance decomposition is exact, not an approximation.**
For an ensemble of Bernoulli predictors the total predictive variance splits
cleanly:

    total      = p_bar * (1 - p_bar)                 (variance of the mean model)
    aleatoric  = mean_m[ p_m * (1 - p_m) ]           (noise each member expects)
    epistemic  = Var_m[ p_m ]                        (disagreement between members)

and ``total == aleatoric + epistemic`` holds as an algebraic identity, because
p_bar(1-p_bar) - E[p(1-p)] = E[p^2] - p_bar^2 = Var(p). ``decompose`` asserts
it, so a bug in the member handling fails loudly instead of producing a
plausible-looking column.

The distinction matters for what you can *do* about a prediction. High
epistemic uncertainty means the members disagree, which more data or a better
model could fix. High aleatoric uncertainty means the members agree that the
answer is near a coin flip, which more data cannot fix. Only the first is a
reason to go and measure the molecule.

**2. Regression gets no aleatoric term, and that is reported as NaN.**
Our regression head emits a point estimate, not a distribution, so the members
carry no opinion about noise. Writing some surrogate into an ``aleatoric``
column would be inventing a number. The honest options are to leave it missing
or to train a variance head with a Gaussian likelihood, which is future work.

**3. Distance to the training set is the baseline to beat, not a nice extra.**
Any claim that ensemble disagreement is informative has to survive the
question "isn't that just telling you the molecule looks unfamiliar?". A
nearest-neighbour Tanimoto distance to the training molecules needs no model
at all. If it orders errors as well as the ensemble does, the ensemble has
contributed nothing and we should say so.

Note that the distance is well defined across the ensemble: TDC fixes the test
split and moves only the train/valid boundary, so train+valid is the same set
of molecules at every seed. ``training_pool`` relies on that and
``scripts/run_uncertainty.py`` verifies it rather than trusting it.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# Guards logs and divisions. Member probabilities can be exactly 0 or 1 after
# a confident sigmoid saturates in float32.
EPS = 1e-12


def decompose(
    member_preds: np.ndarray,
    kind: str,
    member_sigma: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Split ensemble uncertainty into epistemic and aleatoric parts.

    member_preds has shape (n_members, n_molecules): probabilities for
    classification, values in the original target units for regression.

    ``member_sigma``, the same shape, is each member's predicted standard
    deviation. Supplying it gives regression the decomposition that a point
    head cannot support, by the law of total variance:

        total      = Var_m[mu_m] + mean_m[sigma_m^2]
        epistemic  = Var_m[mu_m]           (the members disagree)
        aleatoric  = mean_m[sigma_m^2]     (each member expects noise)

    Returns per-molecule arrays: mean, total, aleatoric, epistemic.
    """
    P = np.asarray(member_preds, dtype=float)
    if P.ndim != 2:
        raise ValueError(f"expected (n_members, n_molecules), got {P.shape}")
    if P.shape[0] < 2:
        raise ValueError("uncertainty from an ensemble needs at least 2 members")

    mean = P.mean(axis=0)
    # ddof=0 on purpose: this is the variance of the ensemble we actually have,
    # not an estimate of the variance of some larger population of models.
    # Using ddof=1 here would inflate epistemic uncertainty by 25% at 5 members
    # and make the decomposition identity below fail.
    epistemic = P.var(axis=0, ddof=0)

    if kind == "classification":
        total = mean * (1.0 - mean)
        aleatoric = (P * (1.0 - P)).mean(axis=0)
        # The identity from the module docstring. If this ever trips, the
        # member matrix is not what this function thinks it is.
        assert np.allclose(total, aleatoric + epistemic, atol=1e-9), (
            "variance decomposition broken -- are member_preds probabilities?"
        )
    elif kind == "regression":
        if member_sigma is None:
            # See decision 3 in the module docstring: a point head carries no
            # opinion about noise, and inventing one would be a fabrication.
            total = epistemic
            aleatoric = np.full_like(mean, np.nan)
        else:
            S = np.asarray(member_sigma, dtype=float)
            if S.shape != P.shape:
                raise ValueError(
                    f"member_sigma {S.shape} does not match member_preds {P.shape}"
                )
            aleatoric = (S**2).mean(axis=0)
            total = epistemic + aleatoric
    else:
        raise ValueError(f"unknown task kind: {kind}")

    return {
        "mean": mean,
        "total": total,
        "aleatoric": aleatoric,
        "epistemic": epistemic,
    }


def mutual_information(member_preds: np.ndarray) -> np.ndarray:
    """Epistemic uncertainty as mutual information (the BALD score).

    Classification only. This is the entropy-based twin of ``Var_m[p_m]``:

        MI = H(mean of members) - mean of H(member)

    It is the more commonly cited epistemic measure in the Bayesian deep
    learning literature, so it is reported alongside the variance version. The
    two usually rank molecules almost identically; where they disagree it is
    because entropy weights disagreement near p=0.5 differently from variance.
    Reporting both costs nothing and pre-empts the question.
    """
    P = np.clip(np.asarray(member_preds, dtype=float), EPS, 1.0 - EPS)
    mean = P.mean(axis=0)

    def h(p: np.ndarray) -> np.ndarray:
        return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))

    return h(mean) - h(P).mean(axis=0)


def confidence_uncertainty(p: np.ndarray) -> np.ndarray:
    """Uncertainty read off a single probability: how close it sits to 0.5.

    This is the cheapest possible signal -- it needs one model, no ensemble --
    which is exactly why it belongs in the comparison. If the ensemble cannot
    beat "distrust the predictions near the decision boundary", the ensemble
    is not earning its five-fold training cost.
    """
    p = np.asarray(p, dtype=float)
    return 0.5 - np.abs(p - 0.5)


def per_molecule_risk(
    y_true: np.ndarray, y_pred: np.ndarray, kind: str, variant: str = "default"
) -> np.ndarray:
    """A risk that is defined for one molecule at a time.

    Classification: ``brier`` is the squared error of the probability,
    ``error01`` is whether the thresholded decision is wrong.
    Regression: ``abs`` matches LD50's MAE metric, ``squared`` is available.
    ``default`` means brier / abs.

    **Why two classification variants.** Brier risk is a function of the
    predicted probability, and so is the confidence signal, so the two are
    structurally coupled: a prediction at p=0.99 has Brier risk of at most
    0.0001 when correct, and no confident prediction can score badly unless it
    is actually wrong. Grading confidence against Brier therefore hands it
    part of its answer. Under ``error01`` a confident mistake costs exactly
    what an unconfident mistake costs, which breaks that coupling and makes
    "confidence versus member disagreement" a fair contest. Both are reported;
    where they disagree, error01 is the one to believe.

    Why not AUROC: a risk-coverage curve needs a risk that decomposes into a
    per-molecule contribution, so "the risk of the molecules we kept" is the
    mean of their individual risks. AUROC is a ranking statistic over a *set*
    and has no per-molecule value. ``selective.selective_metric_curve``
    recomputes AUROC on each retained subset instead, which answers the same
    practical question in the official metric. Both are reported.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if kind == "classification":
        if variant in ("default", "brier"):
            return (y_pred - y_true) ** 2
        if variant == "error01":
            return ((y_pred >= 0.5).astype(float) != y_true).astype(float)
        raise ValueError(f"unknown classification risk variant: {variant}")

    if kind == "regression":
        if variant in ("default", "abs"):
            return np.abs(y_pred - y_true)
        if variant == "squared":
            return (y_pred - y_true) ** 2
        raise ValueError(f"unknown regression risk variant: {variant}")

    raise ValueError(f"unknown task kind: {kind}")


def risk_variants(kind: str) -> list[str]:
    """The risk definitions reported for a task kind."""
    return ["brier", "error01"] if kind == "classification" else ["abs"]


def _binary_fingerprints(
    smiles: list[str], radius: int = 2, n_bits: int = 2048
) -> list:
    """Binary Morgan fingerprints as RDKit bit vectors.

    Binary, not the count fingerprints the baseline model uses. Tanimoto
    similarity on count vectors is a different (and less standard) quantity,
    and every published applicability-domain number uses binary ECFP, so this
    keeps the baseline signal comparable to the literature.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        # Standardisation has already dropped unparseable molecules; an empty
        # vector here keeps indices aligned if one ever slips through.
        fps.append(gen.GetFingerprint(mol) if mol is not None else None)
    return fps


def tanimoto_distance_to_train(
    test_smiles: list[str],
    train_smiles: list[str],
    k: int = 1,
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """1 - (mean Tanimoto similarity to the k nearest training molecules).

    The classical applicability-domain signal, and the baseline the ensemble
    has to beat. k=1 is the nearest neighbour; larger k is less sensitive to a
    single near-duplicate in the training set.
    """
    test_fps = _binary_fingerprints(test_smiles, radius=radius, n_bits=n_bits)
    train_fps = [
        fp
        for fp in _binary_fingerprints(train_smiles, radius=radius, n_bits=n_bits)
        if fp is not None
    ]
    if not train_fps:
        raise ValueError("no usable training fingerprints")

    out = np.empty(len(test_fps), dtype=float)
    for i, fp in enumerate(test_fps):
        if fp is None:
            out[i] = np.nan
            continue
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, train_fps))
        if k == 1:
            best = sims.max()
        else:
            # np.partition is O(n) where a full sort is O(n log n); on Ames
            # this runs 1453 times over 5400 training molecules.
            top = np.partition(sims, -k)[-k:]
            best = top.mean()
        out[i] = 1.0 - float(best)
    return out


def training_pool(train_smiles: list[str], valid_smiles: list[str]) -> list[str]:
    """The molecules the ensemble as a whole has seen.

    Each member trains on a different train/valid split of the same pool, so
    the pool -- not any one member's training set -- is what "distance to
    training data" means for the ensemble. TDC moves only that boundary, so
    this set is identical at every seed.
    """
    return sorted(set(train_smiles) | set(valid_smiles))
