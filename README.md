# Predicting drug toxicity with graph and transformer models

Deep Learning course project (KU Leuven).

**What this is for.** Drug safety screening. Candidate molecules are tested
for unwanted effects — blocking the hERG cardiac ion channel, mutagenicity,
liver injury, acute toxicity — so that dangerous compounds are *discarded
before they reach a human*. Models like these stand in for animal and clinical
testing early in the pipeline, where the cost of a wrong answer is measured in
patients. The whole value of the work is in rejecting molecules, and that is
why most of this repository is about **when not to trust a prediction** rather
than about squeezing out accuracy. Every dataset here is a public benchmark
([Therapeutics Data Commons](https://tdcommons.ai/)) of published measurements
on known compounds; nothing here designs molecules or proposes new ones.

Compares a message-passing GNN, a pretrained SMILES transformer, and a
fingerprint baseline on four TDC ADMET toxicity tasks, then asks the question
that matters once no architecture wins: given a prediction, can the model tell
us whether to trust it?

## Start here

| If you want | Read |
|-------------|------|
| To learn the whole project from scratch | [`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md) — theory, then every step, then every file |
| Answers to the questions people ask | [`docs/POSTER_QA.md`](docs/POSTER_QA.md) |
| The short version of what we found | [`results/FINDINGS.md`](results/FINDINGS.md) |
| The written-up version | [`report/intermediate_report.pdf`](report/intermediate_report.pdf) |
| The main experiment | [`scripts/run_uncertainty.py`](scripts/run_uncertainty.py) — trains nothing, runs in a minute |
| The decisions that need defending | `src/toxdl/data/standardize.py`, `src/toxdl/eval/metrics.py`, `src/toxdl/eval/selective.py`, `src/toxdl/data/multitask.py` |
| Why a control run can reverse a result | [`results/FINDINGS.md`](results/FINDINGS.md) findings 18–19 |
| The result that turns the null into a finding | [`results/FINDINGS.md`](results/FINDINGS.md) findings 29–30 |
| To re-run everything | the commands under *Reproducing* below |

Headline, in two parts.

**The architecture comparison does not resolve on the benchmarks — and we
showed that this is a fact about the benchmarks, not about the models.** All
three families are in: fingerprint baseline, message-passing GNN, and
ChemBERTa-2 pretrained on 77 million molecules. On three of the four
benchmarks **not one of the three pairwise comparisons resolves**; every
confidence interval straddles zero. On hERG the entire published leaderboard
fits inside one model's interval.

That leaves an ambiguity no further statistics on those four tasks can settle:
are the families alike, or are 124 test molecules too few to see the
difference? So we re-ran the same endpoint on **`herg_karim`, 13,268 molecules
with a 2,654-molecule scaffold test split** — same code, same protocol, same
seeds, 21× the test set and a 95% interval 6.2× narrower. The answer is both:

- **Morgan fingerprints and the GNN are genuinely equivalent**, as 5-seed
  ensembles: +0.0002, 95% CI [−0.009, +0.009]. The interval *excludes* the
  0.052 gap the benchmark appeared to show. This is a measured tie, not a
  shrug — though single models do differ, so the claim is about the
  ensembles rather than the architectures in the abstract.
- **ChemBERTa-2 is genuinely worse**, by 0.036 — 5 of 5 seeds, p = 0.0006
  after Holm. A 3.4M-parameter pretrained transformer loses to Morgan
  fingerprints and gradient boosting, and is also the worst calibrated
  (ECE 0.116 against the baseline's 0.027).
- **Pooling all three families beats every single one of them** (AUROC
  0.8655 vs 0.8583), which is the project's one actionable recommendation.

**And it replicates on three standard benchmarks we already had access to.**
`admet_group` holds 22 tasks; this project picked four, including the two
smallest in the group. `cyp2d6_veith`, `cyp3a4_veith` and `cyp2c9_veith`
carry 2,413-2,620 test molecules each on canonical splits. Across those three
independent endpoints: fingerprints and the GNN tie **3 of 3 times**,
ChemBERTa-2 is resolvably worse in **5 of 6** contrasts, and the pooled
three-family ensemble beats the fingerprint baseline on **all three** (on two
of three under the stricter multiple-testing convention — both readings are
reported). The four-endpoint picture is in findings 29-32.

One trap worth knowing: **92 of the 124 benchmark hERG test molecules are
inside `herg_karim`.** 75 of them sit in its training pool, so training on the
larger set and scoring on the benchmark would leak 60% of that test set. The
two are reported as separate experiments and never pooled — which is also just
as well, since the two datasets disagree on the labels of 11 of those 92
shared molecules.

**And it survives tuning.** Every family got an identical search budget — 81
configurations, 8 random trials, selection on validation only. Tuning helped
6 of 12 task × family cells and hurt the other 6, and the deep models did not
close the hERG gap; it widened. "The GNN only lost because it was untuned" is
answered.

**And it survives multiple-testing correction.** Across all 24 model
comparisons under Holm–Bonferroni, six survive — and every one of them is
"ChemBERTa is worse on LD50" or a ChemBERTa-MTR result. *Nothing* separates
any two architectures on hERG, Ames or DILI, before or after correction. The
largest uncorrected effects came from swapping pretrained weights rather than
architectures, but on 96–124 molecules even those do not confirm.

**Abstention is worth more than architecture.** Letting the model decline the
half of the molecules it is least sure about cuts the error rate by 47–88% on
the three classification tasks. No architecture difference on those three
tasks resolves at all; abstention on LD50 is worth 0.051 MAE where the largest
surviving architecture effect on that task is ChemBERTa being 0.060 *worse*.

And a negative result against the proposal's own premise: **ensemble
disagreement is the worst of the three trust signals tested**, losing to the
plain predicted probability in 18 of 18 paired comparisons — 32 of 36 once
three more ensembles are added, with 20 of 24 significant contests surviving
Holm-Bonferroni. It only becomes informative when the members differ by more
than a random seed.

What does work is a model that states its own uncertainty. On LD50, giving the
GNN a Gaussian likelihood head cuts MAE by **29% at half coverage** where the
best previous signal managed 8% — for 129 extra parameters and no measurable
loss of accuracy.

And a limit worth stating as loudly as the result: calibrating that head's
error bars on a validation split lifts their coverage from 82.5% to 91.3%, but
**not to 95%** — on the split it was fitted on it reaches 95.0% exactly. The
3.5-point shortfall is transfer, not mis-fitting. The *ordering* of which
predictions to distrust carries over to new chemistry; the stated *magnitude*
does not.

## The one invariant

Every model family consumes the **same canonical molecule list**, produced once
by `toxdl.data.standardize`, and writes results in the **same long-format
table** via `toxdl.utils.results`. No downstream code knows which model
produced a row.

This is what makes the model comparison fair by construction. If you ever find
yourself writing per-model preprocessing, stop — that is the bug.

## Layout

```
src/toxdl/
  data/       tdc_loader.py     benchmark group wrapper, split handling
              standardize.py    canonicalisation, dedup, parse-failure report
              featurize.py      fingerprints / graphs / tokens (same input set)
              datasets.py       torch + PyG Dataset wrappers
              multitask.py      pooled four-task set + cross-task leakage guard
              tokens.py         SMILES -> token batches for the shared loop
              herg_karim.py     the 13,268-molecule scaling set + its fixed split
  models/     base.py           common interface all models implement
              baseline_xgb.py   Morgan + XGBoost
              gnn.py            message-passing network; optional Gaussian head
              chemberta.py      ChemBERTa-2 fine-tuning (MLM or MTR checkpoint)
              multitask.py      shared GNN encoder, four heads
              fusion.py         concatenated graph + transformer embeddings
  train/      loop.py           one training loop, model-agnostic
              multitask_loop.py masked four-task loss, combined-skill stopping
              seeding.py        reproducibility
              ensemble.py       N-member ensembles, member-level predictions
  eval/       metrics.py        AUROC / MAE + bootstrap CIs over the test set
              correction.py     Holm-Bonferroni + the bootstrap resolution floor
              uncertainty.py    epistemic vs aleatoric, distance-to-train baseline
              selective.py      risk-coverage curves, AURC, calibration, chance bar
  utils/      results.py        the single results store
configs/      tasks/*.yaml      one file per dataset
              models/*.yaml     one file per model family
scripts/      run_baseline.py   fingerprint baseline, all tasks x all seeds
              run_gnn.py        single-task GNN, all tasks x all seeds
                                --head gaussian   predicted-variance head
                                --leak-filtered   control for the multi-task run
              run_multitask.py  shared-encoder GNN, one model for four tasks
              run_chemberta.py  ChemBERTa-2, all tasks x all seeds
              compare_models.py paired bootstrap, seed ensembles, figure
              compare_multitask.py  multi-task vs single-task and vs the control
              compare_families.py   all three families, pairwise + figure
              multiple_testing.py   Holm-Bonferroni over every claim
              temperature_sensitivity.py  does calibration change the ranking?
              recalibrate_sigma.py  fit LD50's error bars on validation
              tune.py               matched-budget search, 81 configs per family
              run_tuned.py          evaluate the winners on test
              run_uncertainty.py selective prediction; reads preds/, trains nothing
              run_scaling.py    the three families on herg_karim (13,268 molecules)
                                one --families per process: 15 GB laptop
              compare_scaling.py    does a 21x larger test set resolve it?
              compare_highpower.py  does that replicate on the 3 CYP benchmarks?
              uncertainty_scaling.py  abstention at 2,654 test molecules
              fit_temperature.py    a temperature fitted on held-out data
              figure_scaling.py     the scaling figures, report + poster variants
              verify_findings.py    does FINDINGS.md still match results/?
              build_report.py   PDF built from results/*.csv
```

## Reproducing the current results

```bash
python scripts/run_baseline.py     # -> results/baseline_runs.csv  + preds/
python scripts/run_gnn.py          # -> results/gnn_runs.csv       + preds/
python scripts/run_gnn.py --head gaussian --tasks ld50   # predicted-variance head
python scripts/run_multitask.py    # -> results/multitask_runs.csv  + preds/
python scripts/run_gnn.py --leak-filtered   # the control findings 18-19 turn on
python scripts/run_chemberta.py    # -> results/chemberta_runs.csv   + preds/
python scripts/compare_models.py   # -> paired/ensemble tables + figure
python scripts/compare_families.py # -> three-family comparison + figure
python scripts/multiple_testing.py # -> which claims survive correction
python scripts/temperature_sensitivity.py  # -> calibration vs ranking quality
python scripts/recalibrate_sigma.py        # -> calibrated LD50 intervals
python scripts/tune.py                     # -> matched-budget search (~23 min)
python scripts/run_tuned.py                # -> tuned winners on test (~16 min)
python scripts/compare_multitask.py # -> multi-task contrasts, confounded and clean
python scripts/run_uncertainty.py  # -> uncertainty/selective tables + figure

# the scaling check -- one family per process, never all three at once
python -m toxdl.data.herg_karim                        # verify the split, trains nothing
python scripts/run_scaling.py --families morgan+xgboost  # ~6 min, CPU
python scripts/run_scaling.py --families gnn             # ~7 min, GPU
python scripts/run_scaling.py --families chemberta       # ~12 min, GPU
python scripts/compare_scaling.py        # -> the architecture verdict

# the replication, on three canonical tasks already in admet_group
python scripts/run_baseline.py  --tasks cyp2d6 cyp3a4 cyp2c9 --out cyp_baseline
python scripts/run_gnn.py       --tasks cyp2d6 cyp3a4 cyp2c9 --out cyp_gnn
python scripts/run_chemberta.py --tasks cyp2d6 cyp3a4 cyp2c9 --out cyp_chemberta
python scripts/compare_highpower.py      # -> does finding 29 replicate?
python scripts/uncertainty_scaling.py    # -> abstention at 2,654 molecules (~25 min)
python scripts/fit_temperature.py        # -> a real calibration, not a sweep
python scripts/figure_scaling.py         # -> the three scaling figures
python scripts/verify_findings.py        # -> 84 checks; exits 1 on any drift

python scripts/build_report.py     # -> report/intermediate_report.pdf
```

The first two need a GPU and about fifteen minutes. The rest read
`results/preds/` and run on any laptop in under a minute, so the whole
uncertainty analysis can be re-derived without retraining anything.

Per-molecule test predictions land in `results/preds/`, keyed on canonical
SMILES. Everything downstream — paired model comparison, ensembles,
calibration, risk-coverage curves — reads those files, so none of it requires
retraining.

## Milestones

| Date  | Deliverable |
|-------|-------------|
| 13/11 | Data pipeline, fingerprint baseline, single-task GNN on all four tasks — **done 15/11** |
| 18/11 | Intermediate discussion with coach |
| 28/11 | Uncertainty and abstention analysis on both families — **done** |
| 29/11 | Gaussian-likelihood head, giving regression an uncertainty — **done** |
| 01/12 | Multi-task GNN + matched control — **done**, and it is a negative result |
| 01/12 | ChemBERTa-2 fine-tuned on all four tasks — **done**; beats nothing |
| 02/12 | Multiple-testing correction, temperature sweep, sigma recalibration — **done** |
| 15/12 | Poster: all three families, ensembles, the trust analysis |
| 16/12 | Poster session — **write down every piece of feedback** |
| 04/01 | Report: trust analysis, fusion, poster feedback addressed |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
```
