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

---

# Uncertainty and abstention — 28 November

Added `eval/uncertainty.py` and `eval/selective.py`, run by
`scripts/run_uncertainty.py`. **No model was trained for any of this.** Every
number below comes from the 40 per-molecule prediction files already in
`results/preds/`, which is why the whole analysis runs in a minute on a laptop.

**How signals are scored.** Normalised AURC: the area under the risk-coverage
curve, placed between an oracle that sorts by the true error (0) and a random
ordering (1). Lower is better. Every signal in a task is graded against the
*same* risk vector — the ensemble's own per-molecule error — so a good score
means better *ordering* of the same mistakes, not fewer mistakes.

Three signals compete, and two of them need no ensemble at all:

| signal | what it is | cost |
|--------|------------|------|
| confidence | how close the predicted probability is to 0.5 | one model |
| distance to train | 1 − Tanimoto similarity to the nearest training molecule | no model |
| ensemble disagreement | variance across the five members (epistemic) | five models |

## 8. Abstention buys far more than architecture ever could

Letting the model decline the half of the molecules it is least sure about:

*Restated 02/12.* The original table took the **minimum across signals** at
each task, which silently mixed `confidence_single` (hERG, DILI) with
`confidence_ensemble` (Ames) — three tasks, two different signals, presented
as one row each. The figures below use **one signal throughout**: the 5-seed
ensemble's own confidence, which is the signal attached to the model whose
accuracy is quoted everywhere else in this document, and the one a deployment
would actually have.

| task | error rate 100% → 50% coverage | relative |
|------|-------------------------------|----------|
| DILI | 0.177 → 0.042 | **−76%** |
| Ames | 0.217 → 0.114 | **−47%** |
| hERG | 0.161 → 0.097 | **−40%** |
| LD50 | MAE 0.609 → 0.401 (predicted noise) | **−34%** |

Picking the best signal per task gives better numbers still (DILI −88%, hERG
−50%), and they are not reported as the headline because choosing the signal
after seeing the result is how a selective-prediction paper overstates itself.

For comparison, no architecture difference on the three classification tasks
resolves at all (finding 21), and the LD50 architecture gap that does resolve
is ChemBERTa being 0.060 **worse**. **The decision of whether to answer
matters more than the choice of model.** That is the project's headline, and
it is the opposite of what the proposal expected to find.

## 9. Ensemble disagreement is the *worst* of the three signals

The proposal's premise was that ensemble disagreement identifies predictions
that should not be trusted. It does not — not here, and not compared to simply
reading the predicted probability.

Paired bootstrap, disagreement versus plain confidence, over every task,
ensemble and risk definition:

**18 of 18 contests favour confidence. 12 are significant. None favour
disagreement.**

**Extended 01/12, and it holds.** Those 18 contests are unchanged to the digit
after adding three more ensembles and raising the bootstrap from 1,000 to
10,000 resamples — still 18 of 18, still 12 significant. Across all six
ensembles the tally is **32 of 36 for confidence**, and **20 of the 24
significant contests survive Holm–Bonferroni** (finding 24). The four
exceptions are all on hERG, the smallest classification task; the two where
disagreement edges ahead (`gnn-multitask`, `all-families`) are not
significant.

This is not an artefact of the risk definition. Brier risk is a function of the
predicted probability, so confidence is partly graded on its own answer — which
is exactly why every result is also computed under a 0/1 error risk, where a
confident mistake costs the same as an unconfident one. The verdict is
unchanged.

## 10. Why: member disagreement is a small slice of the total uncertainty

Median epistemic as a share of total predictive variance:

| task | Morgan+XGBoost | GNN |
|------|----------------|-----|
| Ames | 2.0% | 4.0% |
| hERG | 4.7% | 9.3% |
| DILI | 14.3% | 28.3% |

Five XGBoost models trained on the same molecules with a reshuffled
train/valid boundary barely disagree, so their variance is mostly numerical
noise. The GNN, the higher-variance family, has roughly double the epistemic
share and a correspondingly better signal every time.

Worse than weak: for Morgan+XGBoost the signal fails the chance bar on hERG
(1.06), DILI (1.60) and LD50 (1.05) — **above 1.0 means it is anti-correlated
with error**, i.e. actively misleading. On DILI it is significantly worse than
distance-to-train (+0.99, CI [+0.67, +1.31]).

## 11. Diversity beyond the random seed is what makes disagreement informative

Normalised AURC of the disagreement signal, by what the members differ in:

| task | XGBoost only | GNN only | both families (10 members) |
|------|--------------|----------|----------------------------|
| Ames | 0.887 | 0.559 | **0.537** |
| DILI | 1.599 | 0.534 | 0.591 |
| hERG | 1.062 | 0.639 | **0.614** |
| LD50 | 1.047 | 0.816 | 0.902 |

Members that differ only by a random seed disagree about nothing useful.
Members drawn from two different inductive biases disagree informatively. This
was predicted before the run and it held on all four tasks.

**It also gives the two model families a job.** They could not be separated on
accuracy — but they are worth more together than either is alone, which is a
better reason to have built both than a horse race would have been.

## 12. AUROC cannot see that abstention worked

On hERG, abstaining by confidence takes AUROC *down* from 0.838 to 0.726 while
the error rate on the very same predictions goes *down* from 0.161 to 0.081.
The two metrics give opposite verdicts.

The cause is class balance. hERG is 74% positive; abstention removes the
uncertain molecules, which are disproportionately the negatives, and the
retained set reaches 90% positive at 50% coverage — six negatives left. AUROC
is a ranking statistic over a set, and a set with six negatives is not the task
AUROC was measuring at full coverage.

| coverage | n | positives | AUROC | error rate |
|----------|---|-----------|-------|------------|
| 100% | 124 | 74% | 0.838 | 0.161 |
| 80% | 99 | 85% | 0.716 | 0.121 |
| 70% | 87 | 87% | 0.677 | 0.126 |
| 50% | 62 | 90% | 0.738 | 0.097 |

**AUROC is the official TDC metric on three of our four tasks, and it is the
wrong metric for selective prediction on an imbalanced one.** Report the error
rate alongside it, always, with the retained class balance next to both.

## 13. The new metric needed its own error bars, and it changed conclusions

A random uncertainty signal scores 1.0 *in expectation*, but one random
ordering of 96 DILI molecules lands anywhere between roughly 0.7 and 1.3. So a
point estimate of 0.9 is not evidence of anything. The chance bar — the 5th
percentile of 1000 random signals — is:

| task | n_test | chance bar |
|------|--------|-----------|
| DILI | 96 | 0.75 |
| hERG | 124 | 0.74 |
| LD50 | 1466 | 0.93 |
| Ames | 1453 | 0.93 |

Against that bar, **distance-to-train fails on hERG at every ensemble** (0.76 –
0.90 against a bar of 0.74) and 21 of 75 signal scores overall cannot be
distinguished from noise. Without this the write-up would have claimed
information where there was none — the same mistake this project spent its
first half documenting in other people's leaderboards, now caught in its own
new metric.

## 14. Ensembling improves sharpness reliably, calibration only sometimes

Averaging the five members improves the Brier score in **9 of 9** task-ensemble
combinations but ECE in only **5 of 9**. "Ensembles are better calibrated" is
too strong a claim; they are more accurate and sharper, and their reliability
can get worse. On DILI, Morgan+XGBoost ECE degrades from 0.099 to 0.127.

## 15. The one task where only the no-model baseline worked

LD50 was the only task where distance-to-train beat disagreement significantly
(+0.18, CI [+0.08, +0.28]) and the only signal that improved MAE at all (0.626
→ 0.575 at 50% coverage). It was also the task with no confidence signal
available, because the regression head emitted a point estimate and carried no
opinion about its own noise.

Finding 16 is what happened when that was fixed.

---

# A regression head that states its own uncertainty — 29 November

`MoleculeGNN(heteroscedastic=True)` emits (mean, log variance) instead of one
number, trained against a Gaussian likelihood:

    0.5 * ( log sigma^2  +  (y - mu)^2 / sigma^2 )

The first term penalises claiming uncertainty, the second penalises being wrong
while claiming confidence. Run on LD50, five seeds, `--head gaussian`.

**Two engineering decisions worth defending.** The log variance is clamped to
[−7, 7], because `exp(log_var)` underflows to zero and the NLL's division then
returns a non-finite gradient that destroys the run. And the first 20 epochs
train the mean under the point loss before the likelihood switches on: a
heteroscedastic network can otherwise reduce its loss by declaring a molecule
hopeless and inflating its variance, which lets the mean stop fitting it. That
failure mode is easiest to fall into early, when everything looks hopeless.

## 16. The predicted variance is the signal LD50 was missing

*Numbers refreshed 02/12*: the Gaussian head was retrained to capture
validation predictions for finding 26, so these moved slightly. Every
conclusion is unchanged and the margins are a little wider.

| signal on LD50 | normalised AURC | beats chance (bar 0.930)? |
|----------------|-----------------|---------------------------|
| **predicted noise (Gaussian head)** | **0.520** | **yes** |
| distance to train | 0.850 | barely |
| ensemble disagreement | 1.073 | **no — worse than chance** |

Paired bootstrap on the same test molecules: the predicted variance beats
distance-to-train by **−0.331, CI [−0.405, −0.257]**, and beats member
disagreement by **−0.554, CI [−0.647, −0.457]**. Both resolve, and both
survive Holm–Bonferroni (finding 24).

What it buys in practice, declining the least certain molecules:

| coverage | MAE |
|----------|-----|
| 100% | 0.609 |
| 70% | 0.453 |
| 50% | **0.401 (−34%)** |

The best LD50 could manage before was distance-to-train at −8%. The predicted
variance is worth three and a half times as much, and it puts regression in
the same range as the confidence signal that dominates the classification
tasks (0.30 – 0.56).

**And it is free.** The variance head costs 129 parameters out of 239,105, and
the accuracy difference against the point-head GNN is −0.0012 MAE with a CI of
[−0.0069, +0.0046] — not resolvable. The project's own standard of evidence
says there is no measurable accuracy price for a model that states how sure it
is.

This also completes the uncertainty decomposition for regression. A point head
supports no aleatoric term and `decompose` returned NaN rather than invent one;
with predicted variances the law of total variance applies and the split is
exact, as it already was for classification.

## 17. The predicted variance is well *ordered* but over-confident

Fraction of test residuals falling inside the model's own 95% interval, which
should be 95%:

*Numbers refreshed 02/12*, same retraining as finding 16:

| seed | coverage of 95% interval | mean \|z\| (ideal 0.80) |
|------|--------------------------|------------------------|
| 1 | 86.0% | 1.06 |
| 2 | 80.5% | 1.28 |
| 3 | 84.6% | 1.11 |
| 4 | **80.3%** | 1.27 |
| 5 | 81.0% | 1.24 |

**All five** seeds understate their uncertainty — more consistently than the
first run suggested, where one seed happened to land at 94%. Finding 26 fixes
this as far as it can be fixed. **This does not
affect finding 16.** Normalised AURC depends only on the *order* the signal
puts molecules in, and a single multiplicative recalibration of sigma — which
is the standard fix, fitted on the validation split — is monotone and leaves
every ordering untouched. It would fix the interval coverage and change
nothing else.

Stated plainly: the model is reliable about *which* predictions to distrust
and unreliable about *how much* to distrust them. For abstention, only the
first matters. For an error bar shown to a chemist, both do.

## 18. Multi-task learning looked like a win, and the control killed it

A shared GINE encoder with four task heads, covering all four tasks in
**338,180 parameters against 956,420** for four separate GNNs. Same
convolutions, same head shape, same learning rate, weight decay, patience and
gradient clipping — `GraphEncoder` and `task_head` are imported by both models,
not re-implemented, and the extracted encoder was verified bit-identical
(same 239,105 parameters, same initial weight sum to eight decimals).

Against the single-task GNN this reads as the textbook result:

| task | single-task GNN | multi-task | multi-task better in |
|------|-----------------|------------|----------------------|
| hERG (AUROC) | 0.7515 | **0.7726** | **5/5 seeds**, +0.0211 |
| DILI (AUROC) | 0.8637 | **0.8839** | **4/5 seeds**, +0.0202 |
| Ames (AUROC) | **0.8299** | 0.7987 | 0/5 seeds, −0.0312 |
| LD50 (MAE) | **0.6286** | 0.6915 | 0/5 seeds, −0.0629 |

Small tasks gain, large tasks lose — exactly what sample starvation predicts.
It is also wrong, and the reason is in finding 19.

## 19. The multi-task comparison was confounded by its own leakage guard

TDC fixes each task's test set independently, so a molecule can sit in LD50's
*training* split and Ames's *test* split at once. There are **296** such
molecules; LD50's pool alone holds 117 Ames test molecules. A shared encoder
trained on the naive union would have seen a tenth of Ames's test set.

So every molecule in any task's test set is removed from the whole pool. The
cost is not evenly spread:

| task | training molecules lost to the guard |
|------|--------------------------------------|
| DILI | 45 of 324 (**16%**) |
| LD50 | 113 |
| Ames | 106 |
| hERG | 13 |

That means finding 18 compares two models trained on *different data*. Running
the single-task GNN again on the identical filtered data — same architecture,
same hyperparameters, the shared encoder as the only remaining difference —
gives the comparison that actually answers the question:

| task | vs single-task (confounded) | vs matched control (clean) |
|------|------------------------------|-----------------------------|
| hERG | +0.0211, **5/5 seeds** | **−0.0165, 1/5 seeds**, CI [−0.035, +0.043] |
| DILI | +0.0202, 4/5 seeds | **−0.0003, 2/5 seeds**, CI [−0.017, +0.061] |
| Ames | −0.0312, 0/5 | −0.0294, 0/5, CI [−0.024, −0.004] **significant** |
| LD50 | −0.0629, 0/5 | −0.0627, 0/5, CI [−0.079, −0.053] **significant** |

**The entire small-task gain was the data difference.** hERG goes from winning
5 of 5 seeds to winning 1 of 5; DILI's advantage becomes −0.0003. Both
confidence intervals straddle zero. The two large tasks are significantly
worse either way.

Honest conclusion: **multi-task learning did not improve any of the four
tasks.** Two are indistinguishable and two are measurably worse. Without the
control run this project would have reported the opposite, with 5/5 seed
agreement behind it — and 5/5 would have looked like strong evidence.

Two secondary costs, both measured rather than argued:

- **One stopping decision for four tasks.** Early stopping maximises the mean
  of four skill scores (`2·AUROC − 1`, and `1 − MAE/MAE_null` for regression,
  so both put chance at 0 and perfect at 1). The chosen epoch averaged 44;
  each task's own best epoch averaged 26 (hERG), 38 (DILI), 53 (Ames), 67
  (LD50). No task trained for as long as it wanted.
- **Batch size.** hERG and DILI train at batch 32 alone and at 128 here,
  because a pooled loader has one batch size. Unavoidable, and recorded.

Why it plausibly failed: only **21 molecules** in the pool carry three or more
labels, and 8,571 carry exactly one. There is almost no multi-label structure
to exploit, so the sharing had to pay off purely through the encoder — and a
shared encoder is also a constraint, which on the two tasks with enough data
of their own is a cost with no matching benefit.

## 20. The failed model is still useful — as a third opinion

Ensemble disagreement needs members that disagree for the right reasons, which
is why finding 11's cross-family ensemble rescued it. The multi-task GNN is a
genuinely different inductive bias: its encoder saw 9,641 molecules instead of
one task's few hundred.

Epistemic (disagreement) normalised AURC, lower is better:

| task | XGBoost (5) | GNN (5) | both-families (10) | **all-families (15)** | chance bar |
|------|-------------|---------|--------------------|------------------------|------------|
| hERG | 1.062 | 0.639 | 0.614 | **0.516** | 0.735 |
| DILI | 1.599 | 0.534 | 0.591 | **0.464** | 0.759 |
| Ames | 0.887 | 0.559 | 0.537 | **0.534** | 0.931 |
| LD50 | 1.047 | 0.816 | 0.902 | 0.919 | 0.932 |

Adding the third family improves the disagreement signal on hERG (0.614 →
0.516) and DILI (0.591 → 0.464), and does nothing on Ames or LD50. The
`both-families` column is unchanged from finding 11 — verified byte-identical
after the rerun, because redefining a name while leaving it in place would
have silently invalidated those numbers.

**Caveat, and it is a real one.** Each ensemble's nAURC is computed against
*its own* per-molecule errors, so these columns are not a paired comparison.
A model that makes different mistakes is being graded on ordering different
mistakes.

**Resolved by finding 27, and not in this finding's favour.** Once the ruler
is held fixed so a paired test is valid, the improvement is real in sign but
**does not resolve** on any task. The point estimates below still go the right
way; the evidence does not support calling them an improvement.

So the honest version is narrower than "the multi-task model earns a place as
an uncertainty contributor": its members move the disagreement signal in the
right direction, by an amount this benchmark cannot confirm.

## 21. Three families now, and the comparison still does not resolve

ChemBERTa-2 fine-tuned on all four tasks, five seeds: **3,329,009 parameters,
of which 3,279,600 are a backbone pretrained on 77 million molecules.** That
is 14x the GNN's 239,105. It trains through the *same loop* as the GNN — the
loop takes a pluggable batch assembler rather than being duplicated — so the
optimiser, early stopping rule, gradient clipping, best-weight restore and
batch-size rule are shared, and the encoder is the difference.

Zero molecules were truncated: the longest SMILES in any of the four datasets
is 176 tokens against a 192 limit, so the transformer saw every molecule whole,
exactly as the GNN did.

| task | Morgan+XGBoost | GNN | ChemBERTa-2 |
|------|----------------|-----|-------------|
| hERG | **0.838** | 0.786 | 0.795 |
| Ames | **0.846** | **0.846** | 0.842 |
| DILI | **0.925** | 0.884 | 0.884 |
| LD50 (MAE) | 0.626 | **0.608** | 0.668 |

5-seed ensembles. **On hERG, Ames and DILI not one of the three pairwise
comparisons resolves** — every confidence interval straddles zero, including
Morgan+XGBoost's 0.052 lead over the GNN on hERG, which it wins in 5 of 5
seeds and still cannot separate on 124 molecules.

Where it does resolve, the transformer loses:

| LD50, paired | diff | CI | seeds |
|--------------|------|-----|-------|
| GNN better than ChemBERTa | 0.0603 | [0.0469, 0.0750] | **5/5** |
| XGBoost better than ChemBERTa | 0.0424 | [0.0264, 0.0574] | **5/5** |
| GNN better than XGBoost | 0.0179 | [0.0057, 0.0301] | 2/5 |

**Corrected by finding 24:** of those three, only the two ChemBERTa gaps
survive multiple-testing correction. The GNN's 0.0179 lead over the
fingerprint baseline does not (Holm-adjusted p = 0.080).

**77 million molecules of pretraining did not beat a Morgan fingerprint on any
of the four tasks.** On the one task where the evidence resolves, it is
significantly the worst of the three.

Two caveats that belong next to that sentence. The MLM checkpoint was used
rather than MTR, which was additionally pretrained on ~200 computed
descriptors — MTR usually scores better, and it is one flag away
(`--checkpoint mtr`), but those descriptors are close kin to the Morgan
features the baseline already supplies, so it would blur the different-bias
claim. And the backbone trains at 3e-5 where the GNN trains at 1e-3, because
1e-3 destroys pretrained weights; that asymmetry is necessary but it is an
asymmetry.

The epoch budget was not the binding constraint: LD50 selected epoch 4 of 15
and the three classification tasks stopped early too. This model converges
fast and then overfits, which is what 3.3M parameters on 272 DILI molecules
should do.

**This is the project's headline, now on firmer ground.** With two families it
was arguable that the right third architecture would separate them. The third
architecture is in, it is the one the field would reach for, and the
comparison still does not resolve on three of four tasks. The question worth
asking is not which architecture wins.

## 22. A third bias helps disagreement and hurts confidence

Adding families to the cross-family ensemble, normalised AURC, lower better:

| signal | task | both-families (10) | all-families (20) |
|--------|------|--------------------|-------------------|
| **disagreement** | hERG | 0.614 | **0.536** |
| | DILI | 0.591 | **0.518** |
| | Ames | 0.537 | **0.523** |
| | LD50 | 0.902 | **0.889** |
| **confidence** | hERG | **0.482** | 0.571 |
| | DILI | **0.297** | 0.388 |
| | Ames | 0.378 | **0.372** |

Disagreement improves on all four tasks. Confidence gets **worse** on the two
small ones, and the mechanism is not mysterious: the ensemble's confidence is
the mean predicted probability, so averaging in a family whose probabilities
are worse ordered drags the ordering down. Disagreement reads the *spread*
between members, which a genuinely different model widens in exactly the
places where the answer is uncertain.

Set against finding 20's 15-member figures (hERG 0.516, DILI 0.464), adding
ChemBERTa on top of the multi-task members is roughly neutral for
disagreement — most of that gain was already there.

**Same caveat as finding 20, and finding 27 settles it.** These columns are
not a paired comparison, because each ensemble is graded on its own mistakes.
Under a valid paired test with the ruler fixed, **none of these improvements
resolves** — including the disagreement gains above. The directions are
consistent and the magnitudes are not confirmable.

What does survive is the *contrast* in direction: adding families consistently
helps disagreement and consistently hurts confidence, under both deployment
choices tested. The mechanism paragraph above stands; the numbers in the table
should be read as point estimates, not as established gaps.

## 23. The pretraining checkpoint matters more than the architecture

ChemBERTa-2 ships two checkpoints. `77M-MLM` is purely self-supervised;
`77M-MTR` was additionally pretrained by multi-task regression on ~200
computed molecular descriptors. **Identical architecture, identical
hyperparameters, identical training loop, identical data — only the starting
weights differ.**

| task | MLM | MTR | MTR − MLM |
|------|-----|-----|-----------|
| hERG | 0.795 | **0.870** | +0.082, CI [0.009, 0.165] |
| DILI | **0.884** | 0.791 | −0.064, CI [−0.127, −0.006] |
| Ames | 0.842 | 0.822 | −0.008, not significant |
| LD50 (MAE) | 0.668 | 0.673 | −0.011, not significant |

**Corrected by finding 24, and the correction matters.** Both of those
intervals exclude zero on their own, but neither survives Holm–Bonferroni even
within the four-test checkpoint family (adjusted p = 0.076 for hERG, 0.084 for
DILI). Taken alone, the MLM-vs-MTR difference is **not** established.

What *does* survive correction, under the strict 24-test joint family, is the
comparison of MTR against the other architectures: **MTR beats the GNN on hERG**
(adjusted p = 0.024) and **loses to the fingerprint baseline on DILI**
(adjusted p = 0.024). So the effect is real enough to move MTR past and behind
other models; it is the head-to-head against its own sibling checkpoint that
124 and 96 molecules cannot pin down.

The defensible version of this finding is therefore weaker than it first
looked, and still interesting: among the three *architectures*, not one
pairwise comparison resolves on any classification task even before
correction. The largest *uncorrected* effects on hERG and DILI both come from
swapping pretrained weights rather than swapping architectures. Where the
headroom is, is a question about pretraining.

MTR's hERG number is also the best in the whole project: **0.870**, against
the fingerprint baseline's 0.838, beating it in 5 of 5 seeds — though that
particular gap does not itself resolve (CI [−0.023, 0.113]), because 124
molecules cannot separate 0.03.

Two warnings against reading MTR as simply better:

- **It is the least stable model here.** Seed std on DILI is 0.054, more than
  twice ChemBERTa-MLM's 0.029 and nearly three times the GNN's 0.023. On a
  96-molecule test set that instability is most of what you are looking at.
- **Its advantage is not a free lunch.** MTR's pretraining signal is ~200
  computed molecular descriptors — close kin to the Morgan features the
  baseline already supplies. It wins where descriptor-like information helps
  and loses where it does not, which is a description of a prior, not of a
  better model.

For the poster: the useful claim is not "ChemBERTa-2 wins hERG", and after
correction it is not "the checkpoint matters more than the architecture"
either. It is that **the largest effects we saw came from pretraining, and the
benchmark is too small to confirm even those** — which is a statement about
what these four datasets can support, and is the same lesson as findings 1–7.

## 24. Holm–Bonferroni: what actually survives

Every `significant` flag up to here meant one 95% paired bootstrap interval
excluding zero. By now the project has run 24 model comparisons and 153
uncertainty-signal contests, so some of those flags are what noise produces on
its own. Holm–Bonferroni, applied within families fixed before looking:

| family | tests | significant | survives Holm |
|--------|-------|-------------|---------------|
| architecture: 3 families pairwise | 12 | 3 | **2** |
| checkpoint: MLM vs MTR | 4 | 2 | **0** |
| **joint: every model pair × task** | 24 | 10 | **6** |
| multi-task vs matched control | 4 | 2 | **2** |
| finding 10: disagreement vs confidence | 36 | 24 | **20** |
| finding 16: LD50 predicted noise | 2 | 2 | **2** |

The headline results hold. **Findings 10, 16, 18–20 survive unchanged.**
Finding 23 does not, and findings 21 and 23 are corrected above.

What survives the strict 24-test joint family, all six of them:

- ChemBERTa (either checkpoint) is worse than both the GNN and the baseline on
  LD50 — four separate tests
- MTR beats the GNN on hERG
- MTR loses to the fingerprint baseline on DILI

**Nothing separates any two architectures on hERG, Ames or DILI, before or
after correction.** The project's central negative result is not an artefact
of under-powered testing; it gets stronger when the testing is tightened.

### The trap this nearly fell into

Run naively, the correction reported **0 of 69** uncertainty results
surviving. That number was meaningless. A percentile bootstrap cannot report a
p-value below `2/n_boot`; at `n_boot = 1000` the floor was 0.002, while Holm's
first threshold across 153 contests is `0.05/153 = 0.000327`. **No test could
pass, whatever the effect size** — the arithmetic forbade it before the data
was consulted.

Raising to `n_boot = 10,000` moved the floor to 0.0002 and 51 of 70 then
survived the same strict family. The fix was resolution, not evidence.

`multiple_testing.py` now refuses to report such a family quietly: it computes
the floor, compares it to Holm's first threshold, and prints `UNTESTABLE AT
THIS RESOLUTION` instead of a zero. A correction that cannot reject anything
is not a strict result, it is a broken instrument, and the two look identical
in a summary table.

### One honest limitation

These p-values are bootstrap achieved significance levels, not exact p-values,
and the tests within a family are heavily dependent — they share test
molecules and share models. Holm is valid under arbitrary dependence, so the
family-wise error rate is controlled; but it is conservative here, and the
four hERG contests that dropped out of finding 10 may well be real effects
that 124 molecules cannot confirm.

## 25. Disagreement's failure is largely a calibration artefact — and it still loses

Finding 14 asked whether calibrating first would change how well a confidence
signal ranks mistakes. Most of that question is settled on paper.

**For a single model it cannot, provably.** Temperature scaling sends a logit
z to z/T with T > 0. On probabilities that is strictly increasing and fixes
p = 0.5, so |p − 0.5| is a strictly increasing function of itself and the
ordering of molecules is unchanged. Normalised AURC reads only that ordering.
Checked numerically across ten temperatures from 0.5 to 3.0: the spread is
**exactly 0.00e+00**, not merely small.

**For an ensemble it can**, because members are scaled and *then* averaged,
and a mean of monotone transforms is not a monotone transform of the mean.
So only the ensemble case needed an experiment, run as a sweep rather than a
fitted temperature — the stored runs have no validation predictions, and a
sweep wider than any fitted value answers the question more strongly anyway.

Normalised AURC range across the sweep:

| signal | largest movement |
|--------|------------------|
| ensemble confidence | 0.129 |
| **ensemble disagreement** | **1.337** |

Disagreement is ten times more temperature-sensitive than confidence, and
sharpening helps it enormously:

| task | family | disagreement at T=1 | sharpened | gain |
|------|--------|---------------------|-----------|------|
| DILI | Morgan+XGBoost | 1.676 | **0.461** | 1.215 |
| DILI | ChemBERTa | 1.168 | **0.599** | 0.568 |
| hERG | Morgan+XGBoost | 1.043 | **0.574** | 0.469 |
| Ames | Morgan+XGBoost | 0.934 | **0.536** | 0.398 |

**This substantially revises finding 10's explanation.** Disagreement was not
merely uninformative — on XGBoost it was *badly scaled*. Its members are
over-smoothed, so their spread barely varies between easy and hard molecules.
Sharpen them and the signal goes from far worse than chance (1.676, where 1.0
is chance) to comfortably better (0.461).

**Finding 10's conclusion survives anyway.** At the temperature most
favourable to disagreement, in all **9 of 9** task × family combinations,
plain confidence still ranks mistakes better. Calibration rescues disagreement
from being actively misleading; it does not make it competitive.

And at the ECE-minimising temperature, ensemble confidence nAURC moves by at
most 0.026 — in both directions, sometimes worse. **Calibrating first does not
buy a better confidence signal.** That is the answer finding 14 wanted.

### A numerical trap worth recording

The first sweep put every optimum on the grid boundary at T = 0.5, so the grid
was extended downward — and the invariance check immediately failed, reporting
a spread of 0.37 where the proof guarantees zero.

The proof was fine. Below T ≈ 0.5 the scaled logit overflows what float64 can
represent inside a sigmoid, so up to **68%** of predictions become exactly 0.0
or 1.0. Every one of those has confidence exactly 0, so they all tie, and ties
are broken at random — collapsing 124 molecules to as few as 23 distinct
values. The nAURC there is partly reporting the tiebreak.

Without that check, `disagreement reaches 0.456 at T = 0.1` would have gone on
the poster as the headline. The script now records the saturated fraction and
the distinct-value count on every row, tests the invariance only where float64
can represent the answer, and prints the boundary instead of crashing or, far
worse, continuing quietly.

## 26. Recalibrated error bars, and the part calibration cannot fix

Finding 17 left LD50's Gaussian head well ordered and over-confident: its 95%
intervals covered 76–94% of residuals instead of 95%. The fix is one number
per model, fitted on a held-out validation split — which required saving
validation predictions from the *same* trained model, since fitting a
correction on test is not calibration, and fitting it on a differently seeded
re-run silently mismatches the model being corrected.

| | before | after |
|---|---|---|
| 95% interval coverage | 82.5% | **91.3%** |
| mean \|z\| (ideal 0.798) | 1.191 | **0.844** |

The fitted scale is **1.412** — the head understated its own spread by 41%,
consistently across all five seeds (1.33 to 1.57).

**Finding 16 is untouched, and now verified rather than argued.** A positive
scale is monotone, so each member's nAURC must be identical before and after.
The script asserts it to 1e-12 and the assertion passes. The model's ranking
of which molecules to distrust is exactly as good as it was; only the stated
magnitude changed.

### Why it stops at 91%, which is the interesting part

The obvious explanation is heavy tails: the MLE scale matches the second
moment, and variance is dominated by the bulk while coverage is decided in the
tail. **That explanation is wrong here.** Fitting the scale by direct quantile
matching instead — distribution-free, targeting 95% coverage on validation —
gives 1.428 against the MLE's 1.412, a 1.01x difference. The residuals are
Gaussian.

The real cause shows up when the fitted split is checked:

| split | coverage after quantile-matched calibration |
|-------|---------------------------------------------|
| validation (fitted on) | 95.0% — by construction |
| **test** | **91.5%** |

A **3.5-point transfer gap**. The scale is not mis-fitted; it does not carry
over. The model is *more* over-confident on test molecules than on validation
molecules, because TDC's fixed test split sits further from the training
distribution than a random validation slice does.

This is the honest limit of calibration, and it lands squarely on the
project's own question. **A calibrated error bar is correct on data that looks
like the data it was calibrated on, and still optimistic on genuinely new
chemistry** — which is exactly the situation a chemist uses it in. Abstention
(finding 16) degrades gracefully here because it only needs the *ordering*,
which transfers; a stated interval needs the magnitude, which does not.

### The ensemble subtlety, checked

Each seed gets its own scale, so the ensemble's aleatoric term
`mean_m[sigma_m^2]` mixes members scaled by different factors and is **not** a
monotone transform of the uncalibrated version — the same structure that made
ensemble confidence temperature-sensitive in finding 25. The molecule ordering
did change. The effect was negligible: nAURC 0.5197 → 0.5192, because the five
scales span only 1.33–1.57. With more varied scales it need not be.

## 27. A valid test between ensembles, and most of it evaporates

Findings 20 and 22 both compared normalised AURCs across ensembles, and both
flagged the same defect: each ensemble is graded against *its own* per-molecule
errors, so the columns mix "orders mistakes better" with "makes different
mistakes" and no paired test applies.

The fix is to separate the two roles an ensemble plays. The **deployed model**
decides which molecules are wrong, fixing the risk vector. The **signal** only
proposes an ordering of those molecules. Nothing requires them to be the same
ensemble — so fix one deployed model and score every candidate signal against
its errors. All signals then face an identical risk vector on identical
molecules, which is the setting a paired bootstrap is valid in.

Because the deployed model is itself a choice, every test is run under two of
them (the 10-member and the 20-member ensemble), and a conclusion counts only
if it holds under both.

| task | disagreement from 20 members vs from 10 | resolves? |
|------|------------------------------------------|-----------|
| DILI | −0.244 / −0.129 | only under one of two deployments |
| hERG | −0.096 / −0.088 | no |
| Ames | −0.000 / −0.003 | no |
| LD50 | +0.007 / +0.005 | no |

**Nothing is robustly significant.** The single significant result — DILI,
−0.244, CI [−0.580, −0.005] — holds under one deployed model and straddles
zero under the other. Across 14 tests, it would not survive Holm–Bonferroni
either.

What does survive is weaker and still worth stating: **the sign is consistent
under both deployments in 6 of 7 comparisons.** More families help the
disagreement signal on three of four tasks and hurt the confidence signal on
all three classification tasks — the direction contrast finding 22 described.
The mechanism holds; the magnitudes do not.

This retires the caveat in findings 20 and 22 by resolving it *against* them.
Both are corrected above.

### Why this was worth doing rather than caveating forever

The caveat version — "these are not paired, read them carefully" — looks
honest and is not, because it leaves a table of numbers on the page that a
reader will compare anyway. Finding 20's headline gap of 0.591 → 0.464 reads
as a clear improvement. Under a valid test the same comparison does not
resolve on any task. The difference between those two conclusions is the whole
question of whether the multi-task model earned its place, and no amount of
careful prose around an invalid comparison would have revealed it.

## 28. Matched-budget tuning does not produce a winner

The one objection that would sink findings 1–7 and 21: *the architectures do
not separate because the deep models were not tuned.* This closes it.

Every family got a search space of **exactly 81 configurations** — four
hyperparameters, three values each — and **8 random trials** from it. The
equality is structural, not asserted: the script raises if any space is not
81 points. Selection used the seed-1 validation split only; the winners met a
test molecule for the first time in the evaluation phase.

**Tuning helped 6 of 12 task × family cells and hurt the other 6.** An exact
coin flip:

| task | Morgan+XGBoost | GNN | ChemBERTa |
|------|----------------|-----|-----------|
| hERG | +0.007 | −0.001 | +0.002 |
| Ames | **−0.023** | −0.010 | +0.003 |
| DILI | +0.013 | +0.006 | −0.001 |
| LD50 (MAE, − is better) | +0.009 | +0.018 | −0.011 |

**The deep models did not catch up.** On hERG, the largest gap in the project,
the baseline went 0.8251 → 0.8325 and the GNN went 0.7515 → 0.7504. The gap
*widened*. Whatever explains hERG, it is not an untuned GNN.

After Holm–Bonferroni over the 12 tuned comparisons, **2 survive** — both on
Ames, and both saying the *baseline* is now significantly **worse** than both
deep models. That is not deep learning winning. It is XGBoost losing, because
the search picked a configuration (`max_depth=6, lr=0.1, min_child_weight=20`)
that scored 0.8891 on validation and 0.8113 on test, against the untuned
0.8346.

### What the search actually measured

The spread of validation scores across the 8 trials is the tell:

| task | family | validation spread across the budget |
|------|--------|-------------------------------------|
| DILI | Morgan+XGBoost | **0.182** |
| DILI | GNN | 0.085 |
| hERG | Morgan+XGBoost | 0.056 |
| Ames | all three | ≤ 0.017 |

On DILI the choice of hyperparameters moves the validation score by 0.18 —
**larger than every architecture difference in the project combined.** That is
not sensitivity to hyperparameters; it is a 48-molecule validation split that
cannot rank configurations. `baseline_xgb.py` already warned that DILI's
validation positive rate runs at 0.20 against 0.52 in test.

So the honest reading is not "tuning doesn't matter". It is that **on these
datasets, single-split model selection is itself noise of the same magnitude
as the effects being selected on** — which is the project's central finding
arriving a third time, now in the hyperparameter dimension rather than the
architecture or uncertainty ones.

**For the report:** quoting the tuned numbers as the headline would be wrong,
because they are the result of selecting on a split too small to select with.
The untuned, identical-hyperparameter comparison remains the fair one, and it
is now defensible rather than merely convenient — the matched-budget search
exists, it was run, and it changes nothing.

## Next

1. ~~Gaussian-likelihood regression head for LD50~~ — **done 29/11**, finding 16.
2. ~~Multi-task GNN~~ — **done 01/12**, findings 18–20. Improved no task;
   earns its place only as a third family in the cross-family ensemble.
3. ~~Report error rate and retained class balance alongside selective AUROC~~
   — **done**: `selective_curves.csv` carries `error_rate` and `positive_rate`
   beside every `metric_value`, and the figure's third row plots both. Carries
   forward to the poster, which is where finding 12's trap actually bites.
4. ~~Recalibrate sigma on the validation split~~ — **done 02/12**, finding 26.
   Coverage 82.5% -> 91.3%; the residual 3.5-point gap is validation-to-test
   transfer, not a fitting failure.
5. ~~Temperature scaling~~ — **done 02/12**, finding 25. Single-model ranking
   is provably invariant; ensemble disagreement is hugely temperature-sensitive
   and still loses to confidence 9/9.
   Open: a *fitted* temperature still needs validation predictions for the
   classifiers. The plumbing now exists (`--head`/`split="valid"` saving), so
   this is one re-run of the three classification families away.
6. ~~ChemBERTa-2, both checkpoints~~ — **done 01/12**, findings 21–23.
   MLM beats nothing; MTR wins hERG and loses DILI, but neither checkpoint
   gap survives correction (finding 24).
7. k-fold CV inside `train_val` for DILI and hERG; report raw-132 hERG
   alongside cleaned.
8. ~~Hyperparameter search, matched budget per family~~ — **done 02/12**,
   finding 28. Helped 6 of 12 cells and hurt 6; the deep models did not catch
   up; DILI's validation split moves more than any architecture gap.
9. ~~Holm–Bonferroni across the comparisons~~ — **done 01/12**, finding 24.
   Findings 10, 16, 18–19 survive; finding 23 does not, and finding 20 was
   later corrected by finding 27.
10. ~~A paired test for ensemble-vs-ensemble nAURC~~ — **done 02/12**,
    finding 27. Solved by fixing the deployed model so both signals face one
    risk vector. Outcome: findings 20 and 22 corrected; nothing resolves.
