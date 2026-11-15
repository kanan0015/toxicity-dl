# Findings — 15 November

Fingerprint baseline and single-task GNN complete on all four tasks, 5 seeds,
official TDC benchmark-group splits. Submitted as `report/intermediate_report.pdf`.

**Setup.** Both families consume the same canonical molecule list and are
scored by the same metric code. Baseline: count-based Morgan fingerprints
(radius 2, 2048 bits) + 12 physicochemical descriptors into XGBoost, early
stopping on validation. GNN: 3 GINE layers, 239,105 parameters, residual +
batch norm, mean⊕max pooling, early stopping on the validation *metric*.

## Headline numbers

| task | metric | baseline (mean ± seed sd) | GNN (mean ± seed sd) | bootstrap 95% CI width | n_test |
|------|--------|---------------------------|----------------------|------------------------|--------|
| hERG | AUROC  | 0.825 ± 0.018             | 0.751 ± 0.042        | **0.181 / 0.205**      | 124    |
| Ames | AUROC  | 0.835 ± 0.014             | 0.830 ± 0.006        | 0.041 / 0.042          | 1453   |
| DILI | AUROC  | 0.895 ± 0.049             | 0.864 ± 0.022        | **0.123 / 0.145**      | 96     |
| LD50 | MAE    | 0.635 ± 0.008             | 0.629 ± 0.026        | 0.065 / 0.068          | 1466   |

## 1. The hERG leaderboard spread is smaller than the noise

The proposal cited a plain GCN at 0.738 and the best entry at 0.880 — a spread
of **0.142**. The 95% bootstrap CI on a single model's hERG score is **0.181**
wide. The entire published leaderboard fits inside one model's error bar on 124
test molecules.

The proposal's target, "beat the plain-GNN baselines clearly", is not
achievable as a statistical claim on hERG, by us or by anyone.

## 2. Paired bootstrap: one resolvable difference out of four tasks

Marginal CI overlap is the wrong test — both models score the same molecules,
so their errors are correlated. Paired bootstrap on the 5-seed ensembles:

| task | GNN − baseline | 95% CI of difference | resolvable? |
|------|----------------|----------------------|-------------|
| hERG | −0.0516 | [−0.1290, +0.0259] | no |
| Ames | −0.0002 | [−0.0143, +0.0134] | no |
| DILI | −0.0409 | [−0.1062, +0.0202] | no |
| LD50 | **+0.0179** | [+0.0057, +0.0301] | **yes, GNN better** |

The only resolvable architecture difference is on the regression task — the one
with the most training molecules and a continuous target. On Ames the two
families are indistinguishable to four decimal places.

"GNN beats fingerprints" is not a defensible conclusion from this suite. That
is the finding, and it is why uncertainty is the headline, not a side
experiment.

## 3. Single-seed comparisons contradict each other

On LD50, **seed 1 says the GNN is significantly better** (+0.0376, CI
[+0.0205, +0.0535]) and **seed 4 says it is significantly worse** (−0.0249, CI
[−0.0388, −0.0104]). Same protocol, same molecules, same test — opposite
significant conclusions. Ames shows the same contradiction (seeds 2 and 4
negative, seed 3 positive).

Never claim anything from one seed.

## 4. Two defects in the official hERG benchmark data

Visible only after canonicalisation, which the raw benchmark does not do.

- **3 test molecules carry contradictory labels** — same canonical structure,
  opposite toxicity labels. Dropped; no principled way to adjudicate.
- **1 molecule appears in both train and test** at every seed. Two SMILES
  spellings of one structure landed on opposite sides of the scaffold split.

Cleaning takes hERG test from 132 → 124.

**Open tension:** cleaning makes the internal comparison fair but breaks exact
leaderboard comparability (which scores on 132). Report both, labelled.

## 5. The DILI validation split is unusable at some seeds

Seed 1 validation positive rate **0.20** vs 0.54 train / 0.52 test — about 11
positives in 54 molecules. At seed 5 early stopping fired at **iteration 3** and
test AUROC collapsed to 0.809 against 0.900–0.928 elsewhere. That one seed
drives essentially all of DILI's 0.049 seed spread, and is why DILI is the only
task where seed sd exceeds the bootstrap width.

Fix: k-fold CV inside `train_val` for DILI and hERG. Test set untouched.

## 6. Seed spread and bootstrap width measure different things

| task | seed sd × 2 × 1.96 | bootstrap 95% width | ratio |
|------|--------------------|---------------------|-------|
| hERG | 0.071 | 0.181 | 2.6× |
| LD50 | 0.031 | 0.065 | 2.1× |
| Ames | 0.055 | 0.041 | 0.8× |
| DILI | 0.192 | 0.123 | 0.6× |

TDC fixes the test set and varies only the train/valid boundary, so seed sd
measures *model* stability, not what a different draw of test molecules would
do. Both are needed; neither alone is honest.

## 7. Seed ensembling is free and it works

The fixed test set means the 5 prescribed seeds are already 5 models scored on
identical molecules — averaging them is a legitimate 5-member ensemble at zero
extra cost. It improves on the member mean in **8 of 8** task-model
combinations, most for the GNN (the higher-variance family).

Per-molecule predictions are stored in `results/preds/`, so risk–coverage
curves, calibration and the abstention analysis need no retraining.

## Next

1. k-fold CV inside `train_val` for DILI and hERG.
2. Report raw-test numbers alongside cleaned ones.
3. ChemBERTa-2, same loop and same metric code.
4. Multi-task GNN — shared encoder, four heads. Best shot at a real gain, since
   the small tasks' problem is sample size and the two large tasks have it.
5. Independent-init ensembles, epistemic/aleatoric split, ECE, AURC.
6. Graph + transformer fusion.
