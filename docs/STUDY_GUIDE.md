# Study guide — *Knowing when to trust a toxicity model*

Everything this project did, in the order it happened, with the reasoning
behind each step and the code that implements it.

Companion document: [`POSTER_QA.md`](POSTER_QA.md) — the questions people will
ask, and the answers.

Source of truth for every number quoted here: [`../results/FINDINGS.md`](../results/FINDINGS.md)
(32 findings) and the CSVs in `../results/`. `scripts/verify_findings.py`
mechanically checks that the prose and the CSVs still agree — 84 checks, all
passing.

---

## Contents

- **Part 0** — [The project in one page](#part-0--the-project-in-one-page)
- **Part 1** — [The theory you need first](#part-1--the-theory-you-need-first)
- **Part 2** — [The project, step by step](#part-2--the-project-step-by-step)
- **Part 3** — [The whole thing as one argument](#part-3--the-whole-thing-as-one-argument)
- **Part 4** — [Every file, one line each](#part-4--every-file-one-line-each)
- **Part 5** — [Numbers to have in your head](#part-5--numbers-to-have-in-your-head)
- **Part 6** — [Known soft spots](#part-6--known-soft-spots-be-the-first-to-say-them)

---

# Part 0 — The project in one page

## The question we started with

Can a graph neural network or a pretrained chemistry transformer predict drug
toxicity better than classical molecular fingerprints, and can an ensemble's
internal disagreement tell us when not to trust a prediction?

## The question we ended with

Both halves of that question turned out to be unanswerable *as asked* on the
standard benchmarks, and answering them properly became the project:

1. **No architecture wins on the four standard toxicity benchmarks** — and we
   proved this is a fact about the *benchmarks*, not about the models, by
   re-running the same endpoint with 21× more test molecules and watching two
   of three comparisons resolve immediately.
2. **Ensemble disagreement is the worst trust signal we tested.** The model's
   own predicted probability beats it, 18 of 18 times on the benchmarks and 8
   of 8 at scale. The cheapest signal wins.
3. **The decision of whether to answer matters more than the choice of model.**
   Declining the least-confident half of molecules cuts error by 40–76% on the
   benchmarks and 57% at scale. No architecture difference on those tasks
   comes close.

## The 90-second pitch

> We compared three model families — Morgan fingerprints + XGBoost, a
> message-passing GNN, and ChemBERTa-2 pretrained on 77 million molecules — on
> four TDC toxicity benchmarks. On three of four, not one pairwise comparison
> resolves. On hERG the entire published leaderboard fits inside one model's
> confidence interval, because the test set is 124 molecules.
>
> That leaves an ambiguity: are the architectures alike, or is the benchmark
> blind? We settled it by taking the same endpoint — hERG — on a dataset with
> 13,268 molecules and a 2,654-molecule scaffold test split. Same code, same
> protocol. Fingerprints and the GNN come out *genuinely equivalent*
> (+0.0002, 95% CI ±0.009, an interval that excludes the 0.052 gap the
> benchmark seemed to show). ChemBERTa-2 comes out *genuinely worse*, by 0.036,
> p = 0.0006 after correction. The benchmark's silence was a measurement
> failure, and we measured it. It then replicated on three more standard
> benchmarks with 2,413 to 2,620 test molecules each.
>
> So we spent the rest of the project on the question that still matters: given
> a prediction, can the model tell you whether to trust it? Our proposal
> assumed ensemble disagreement would be the signal. It is the worst of the
> three we tested — the model's own probability beats it everywhere. And
> abstention is worth far more than architecture: declining the least-confident
> half of the molecules cuts the error rate by 57% on the large test set.

---

# Part 1 — The theory you need first

If a step in Part 2 doesn't make sense, the explanation is almost certainly in
here.

## 1.1 What the tasks actually are

All data come from [Therapeutics Data Commons](https://tdcommons.ai/) (TDC),
specifically its `admet_group` benchmark collection. ADMET = Absorption,
Distribution, Metabolism, Excretion, Toxicity — the properties that decide
whether a drug candidate is safe and usable, as opposed to whether it works.

**The four main tasks:**

| task | what it measures | type | why it matters |
|---|---|---|---|
| **hERG** | blocks the hERG cardiac potassium channel | binary | hERG blockade causes fatal arrhythmia. Several drugs have been withdrawn for it. It is *the* classic cardiac safety screen. |
| **Ames** | mutagenicity in the Ames bacterial test | binary | A mutagen is a likely carcinogen. Standard early genotoxicity screen. |
| **DILI** | drug-induced liver injury | binary | The most common reason drugs are withdrawn after approval. |
| **LD50** | acute toxicity dose in rats | regression | The dose that kills half of a test population, in log(1/(mol/kg)). |

**The three replication tasks** (added late, findings 29–32):

| task | what it measures |
|---|---|
| **cyp2d6, cyp3a4, cyp2c9** | inhibition of three CYP450 liver enzymes |

CYP450 enzymes metabolise most drugs. Inhibiting one means another drug's
dose stops being safe — a **drug–drug interaction**, not toxicity in itself.
This matters for how we report them: they are a *generalisation check*, never
pooled into the four-task headline. That distinction is enforced in code —
`TASKS` versus `HIGH_POWER_TASKS` in
[`tdc_loader.py`](../src/toxdl/data/tdc_loader.py).

**The sizes are the whole story.** After cleaning:

| task | train | valid | test |
|---|---:|---:|---:|
| hERG | 453 | 64 | **124** |
| DILI | 324 | 54 | **96** |
| Ames | 5,076 | 726 | 1,453 |
| LD50 | 5,148 | 728 | 1,466 |
| cyp2d6 | 9,160 | 1,313 | 2,620 |
| cyp3a4 | 8,608 | 1,229 | 2,463 |
| cyp2c9 | 8,433 | 1,205 | 2,413 |
| herg_karim | 9,287 | 1,327 | **2,654** |

hERG and DILI are the **two smallest tasks in all of `admet_group`**. The
project picked them because they are the headline safety endpoints. Everything
in findings 1–7 follows from the two bolded numbers.

> **Ethics framing, which you should say out loud once.** Every dataset is a
> public benchmark of published measurements on known compounds. The value of
> the work is in *rejecting* molecules before they reach a human. Nothing here
> designs or proposes molecules. This is why so much of the repo is about
> knowing when not to trust a prediction, rather than about squeezing out
> accuracy.

## 1.2 How a molecule becomes a number

### SMILES

A molecule is written as a text string: `CCO` is ethanol, `c1ccccc1` is
benzene (lowercase = aromatic). This is the universal interchange format and
the input to everything here.

**The problem:** one molecule has many valid SMILES. `OCC` and `CCO` are both
ethanol. If you deduplicate on the raw string you miss duplicates; if you
check for train/test overlap on the raw string you miss leakage.

### Canonical SMILES

RDKit's `Chem.MolToSmiles` emits one deterministic string per molecule. After
canonicalisation, two spellings of the same molecule compare equal. This is the
single most consequential preprocessing step in the project — it is what found
two defects in TDC's own hERG benchmark (finding 4) and a little leakage in
TDC's own CYP splits (finding 32).

### Morgan fingerprints (ECFP)

For each atom, look at its circular neighbourhood out to radius *r* (we use
r = 2, i.e. two bonds), hash that substructure to an integer, and set a bit in
a 2048-long vector. The result says *which substructures are present*.

We use **count-based** fingerprints: the vector holds "how many times does this
substructure occur", not just "does it occur". Tree models can split on a
count, so counts carry strictly more usable information.

Plus **12 physicochemical descriptors** (molecular weight, logP, TPSA,
H-bond donors/acceptors, rotatable bonds, ring count, fraction sp³, heavy atom
count, aromatic rings, NHOH count, NO count). These capture size, greasiness,
polarity and flexibility — properties that drive a lot of ADMET behaviour and
that a bit-vector encodes only indirectly.

> **Why this matters for the argument.** The baseline is deliberately *strong*.
> If the headline might be "fingerprints beat deep learning", a weak baseline
> makes that claim worthless. A bare 1024-bit binary fingerprint would have
> been a straw man.

### Molecular graphs

Atoms are nodes, bonds are edges. Our atom features: element one-hot (11
elements + "other"), degree, formal charge, hydrogen count, hybridisation,
aromaticity, ring membership. Bond features: bond order, conjugation, ring
membership. Every one-hot has a trailing catch-all slot, so a test molecule
containing selenium does not crash featurisation.

**A known asymmetry we state rather than hide:** our graphs carry **no
stereochemistry**, while Morgan fingerprints and SMILES tokenisers both do.
Any task where stereochemistry drives the label handicaps the GNN. This is
written in [`graphs.py`](../src/toxdl/data/graphs.py) and in the report.

### SMILES tokens

ChemBERTa tokenises the SMILES string into sub-word pieces and feeds them to a
transformer. The model is told *only the string*, and must have learned
chemistry from predicting masked characters.

### Bemis–Murcko scaffolds

Strip a molecule down to its ring systems and the linkers joining them. That
skeleton is its **scaffold**. Two molecules with the same scaffold are
chemically close relatives.

A **scaffold split** puts whole scaffold groups on one side of the train/test
boundary, never splitting a group. This makes the test set a test of
generalisation *to new chemistry*, instead of generalisation to new copies of
chemistry already seen. A random split on molecular data is far too easy and
massively overstates performance. TDC's `admet_group` uses scaffold splits,
and so does our `herg_karim` split.

## 1.3 The split protocol, and the one fact everything rests on

TDC's `admet_group` **fixes the test set permanently**. The seed moves only
the train/valid boundary.

Three enormous consequences:

1. **A 5-seed standard deviation measures model stability, not sampling
   uncertainty.** It tells you how much the score moves if you retrain. It
   tells you nothing about how much it would move if you had drawn a different
   124 molecules. Those are different questions and the second is the one that
   decides whether a gap means anything.
2. **The 5 seeds are already a legitimate 5-member ensemble**, because they
   are five models scored on identical molecules. Averaging them costs nothing
   extra and is not a trick.
3. **"Distance to the training set" is well defined for the ensemble**, since
   train+valid is the same molecule set at every seed.

We do not assert this — `verify_test_split_is_fixed()` in
[`tdc_loader.py`](../src/toxdl/data/tdc_loader.py) proves it empirically, and
`run_uncertainty.py` re-checks the pooled training set is stable on every run.

## 1.4 The three inductive biases

The whole architecture comparison is a comparison of **what each model is
told**:

| family | what it is told | parameters |
|---|---|---|
| Morgan + XGBoost | which substructures occur, and how often | (trees) |
| Message-passing GNN | the molecular graph; it learns its own substructures | 239,105 |
| ChemBERTa-2 | only the SMILES string; chemistry comes from pretraining on 77M molecules | 3,329,009 (3,279,600 pretrained) |

ChemBERTa is **14× the GNN's size**. Keeping these three and only these three
is deliberate: they are three genuinely different priors, not three tunings of
one idea.

### Why GINE and not GCN

GIN (Graph Isomorphism Network) aggregates neighbour messages by **sum**. GCN
aggregates by **mean**. A mean-aggregating network provably cannot distinguish
a molecule from one with the same neighbourhood *proportions* — it cannot count.

Our baseline is a *count-based* fingerprint. Using GCN would hand the baseline
an advantage it did not earn and then report the result as a finding about
deep learning. GINE is GIN plus edge features, so bond order and conjugation
are chemistry the model does not have to rediscover from connectivity.

**This is a question people ask, and "we picked GIN because it can count, and
our baseline counts" is the answer.**

## 1.5 Metrics

**AUROC** (area under the ROC curve). The probability that a randomly chosen
positive is ranked above a randomly chosen negative. 0.5 = chance, 1.0 =
perfect. Rank-based, so it is **insensitive to calibration** — you can
multiply every probability by 0.3 and AUROC does not move. The official TDC
metric for hERG, Ames, DILI and the three CYPs.

**MAE** (mean absolute error) for LD50. **Lower is better** — the single most
dangerous fact in the codebase, because model selection with the sign flipped
would silently pick your *worst* checkpoint and nothing would crash. It is
written down exactly once, in `TaskSpec.higher_is_better`, and every consumer
reads it from there.

**Brier score** = mean squared error of the probability. Unlike AUROC it
rewards being *right about how sure you are*, not just ordering correctly.
Decomposes into calibration + sharpness.

**ECE** (expected calibration error). Bin predictions by confidence
(`max(p, 1-p)`), and in each bin compare average confidence to actual accuracy.
ECE is the weighted mean absolute gap. "When I say 90%, am I right 90% of the
time?"

Two implementation details worth knowing because they get asked:
- We bin over `[0.5, 1.0]`, not `[0, 1]`. Confidence *lives* in [0.5, 1.0];
  binning the full range leaves half the bins structurally empty and makes ECE
  look artificially small.
- On 96 DILI molecules, 10 bins hold ~10 molecules each, so a bin's accuracy
  moves in steps of 0.1. **ECE is a noisy statistic at this sample size**, and
  the bootstrap applies to it just as it does to AUROC.

## 1.6 Error bars — the methodological core of the project

### The bootstrap

Resample the test set *with replacement*, recompute the metric, repeat
thousands of times. The spread of those values approximates what would happen
if you had drawn a different test set of the same size. The 2.5th and 97.5th
percentiles give a 95% confidence interval.

One guard: with 96 molecules a resample can occasionally contain a single
class, where AUROC is undefined. Those draws are **skipped**, not scored as
0.5, which would bias the interval downward.

### Why the paired bootstrap is the right test

The wrong test — and the one most papers use implicitly — is "do the two
models' confidence intervals overlap?". That is far too conservative, because
both models are scored on the **same molecules**, so their errors are
correlated: a molecule that is hard for one is usually hard for the other.

The paired bootstrap resamples the test set **once** and scores both models on
that same resample. The shared difficulty of the molecules cancels out. You
get a confidence interval on the *difference*, which is the quantity you
actually care about.

This matters concretely: on hERG the whole published leaderboard fits inside
one model's marginal interval (finding 1), so marginal-overlap testing can
never resolve anything there. The paired test still can't resolve hERG, but it
*can* resolve LD50 — and that difference is the point.

### Two spreads, both reported, always

| quantity | what it measures | what it does not |
|---|---|---|
| seed standard deviation (5 runs) | how stable the model is on one fixed test set | anything about a different draw of molecules |
| bootstrap 95% width | what a different draw of test molecules would do | anything about retraining variance |

Reporting only one of them is the single most common way small-benchmark
results get overstated. On hERG the bootstrap width is 2.6× the seed spread;
on DILI it is 0.6× (the seed spread is *larger*, because one bad validation
split destroys one seed).

### Getting a p-value out of a bootstrap

A percentile bootstrap gives an **achieved significance level**, not an exact
p-value. If a fraction *f* of resamples favour model A, the two-sided p is
`2 × min(f, 1-f)`.

**The resolution floor, and the trap it sets.** That expression cannot go
below `2 / n_boot`. With 1,000 resamples the smallest reportable p is 0.002.
This nearly destroyed finding 24 — see §2.11.

## 1.7 Multiple testing

Run 20 independent tests at α = 0.05 and you expect one false positive. The
project ran 24 model comparisons and 153 uncertainty-signal contests. Printing
those uncorrected claims more than was measured.

**Holm–Bonferroni** (step-down): sort the p-values ascending, compare the
smallest to α/m, the next to α/(m−1), and so on, stopping at the first
failure. It controls the family-wise error rate (probability of *any* false
positive) and is uniformly more powerful than plain Bonferroni at the same
guarantee.

Crucially for us: **Holm needs no independence assumption.** Our tests share
test molecules and share models, so their errors are heavily correlated, and
anything assuming independence would be wrong in an unknown direction.

Our implementation returns **adjusted p-values** via a running maximum of
`(m − i) × p_(i)`. The running max is required for coherence — without it, a
later and larger raw p could receive a *smaller* adjusted p.

**The family problem.** Correction only means something against a family fixed
*before looking at the data*. We define families by **the question they
answer** (architecture pairs; cross-family ensemble contrasts; per-seed pairs),
and we **also** report the stricter pooled reading where everything is one
family. See §2.17 — exactly one conclusion in the project depends on which
convention you pick, and we say which.

### TOST (equivalence testing)

An absence of significance is not evidence of equivalence. **Two one-sided
tests** inverts the logic: you declare an equivalence margin ±δ beforehand and
test whether the whole confidence interval sits inside it. Our hERG-scale
baseline-vs-GNN result is equivalent at ±0.052 and ±0.010 but *not* at ±0.005;
the smallest supportable margin is 0.0095 at 95%. That is why finding 29 says
"equivalent to within ±0.009" rather than just "no significant difference".

## 1.8 Uncertainty: where it comes from and how it splits

### Deep ensembles

Train the same architecture N times with different random seeds and average
the predictions. It reliably improves accuracy, and the **spread** between
members is a candidate uncertainty estimate. We get it free, because the
protocol already prescribes 5 seeds on a fixed test set.

### The variance decomposition — exact, not approximate

For an ensemble of Bernoulli predictors with member probabilities `p_m` and
mean `p̄`:

```
total      = p̄ (1 - p̄)                 variance of the averaged model
aleatoric  = mean_m[ p_m (1 - p_m) ]    noise each member expects
epistemic  = Var_m[ p_m ]               how much the members disagree
```

and `total = aleatoric + epistemic` holds as an **algebraic identity**, because
`p̄(1−p̄) − E[p(1−p)] = E[p²] − p̄² = Var(p)`. The code `assert`s it, so a bug
in member handling fails loudly instead of producing a plausible column.

**Why the distinction matters practically.** High epistemic uncertainty means
the members disagree, which more data or a better model could fix. High
aleatoric uncertainty means the members agree the answer is near a coin flip,
which more data cannot fix. **Only the first is a reason to go and measure the
molecule.**

For regression, the law of total variance gives the same split — but only if
the members state their own noise:
```
epistemic = Var_m[μ_m]        aleatoric = mean_m[σ_m²]
```
A point-prediction head carries no opinion about noise, so we return
`aleatoric = NaN` rather than inventing a number. Fixing that is finding 16.

### Mutual information (BALD)

The entropy twin of `Var_m[p_m]`: `MI = H(p̄) − mean_m H(p_m)`. It is the more
commonly cited epistemic measure in the Bayesian deep learning literature, so
we report both. They usually rank molecules almost identically; where they
differ it is because entropy weights disagreement near p = 0.5 differently from
variance. Reporting both costs nothing and pre-empts the question.

### Confidence

`0.5 − |p − 0.5|`. How close the prediction sits to the decision boundary.
**One model, no ensemble, zero extra cost.** If the ensemble cannot beat
"distrust predictions near the boundary", the ensemble has not earned its
five-fold training cost.

Note: total predictive variance `p(1−p)` is a strictly decreasing function of
`|p − 0.5|`, so as a *ranking* it is identical to confidence. We therefore do
not report it as a separate signal — it would be the same column under another
name.

### Distance to the training set

`1 − Tanimoto similarity to the nearest training molecule`, on binary Morgan
fingerprints. The classical **applicability domain** signal. It needs no model
at all.

This is the baseline the ensemble has to beat. Any claim that disagreement is
informative has to survive "isn't that just telling you the molecule looks
unfamiliar?". We use binary (not count) fingerprints here specifically because
every published applicability-domain number uses binary ECFP.

## 1.9 Selective prediction — the project's main instrument

### Risk–coverage curves

Sort molecules by an uncertainty signal, keep the most confident fraction
(**coverage**), and recompute the error (**risk**) on what is kept. A good
signal makes risk fall fast as coverage drops.

This answers the question a chemist actually asks. Not "what is your AUROC"
but "if I let you decline the cases you are least sure about, how much better
are you on the ones you keep, and how many do I lose?".

### AURC and normalised AURC

Raw area under the risk–coverage curve is **meaningless on its own**: a task
where the model is simply accurate gets a low area no matter how badly the
uncertainty is ordered.

So we normalise between two reference points:
- **Oracle** (0): sort by the *true* error. The best any signal could do.
- **Random** (1): a random ordering, whose expected curve is flat at the
  overall mean risk.

```
nAURC = (observed − oracle) / (chance − oracle)
```

0 = oracle, 1 = useless, **above 1 = actively anti-correlated with error**
(worse than useless). We do not clip above 1, because that fact is worth
knowing — and it happened, to XGBoost's disagreement signal on three tasks.

### The chance bar

nAURC puts a random signal at 1.0 *in expectation*. But **one** random ordering
of 96 molecules lands anywhere from about 0.7 to 1.3. So "this signal scores
0.9, better than chance" is not a claim you can make from a point estimate.

The **chance bar** is the 5th percentile of 1,000 random orderings, computed
per panel from that panel's own risk vector. A signal has to beat the bar, not
1.0.

This is the project's own metric being held to the project's own standard —
which is the point. We spent the first half documenting other people's
over-claiming; the chance bar is how we caught ourselves (finding 13: **39 of
232 signal scores cannot be distinguished from noise**).

### Three design decisions in the curve code

1. **Ties are broken randomly with a fixed seed.** Nearest-neighbour distances
   produce exact ties, and a stable argsort would order those by position in
   the file. TDC's test sets are not shuffled, so a tied signal could score
   better than chance for no reason at all. Seeded random tiebreak removes the
   free lunch and stays reproducible.
2. **Coverage has a floor (`MIN_RETAINED = 10`).** At 2% coverage on DILI you
   are averaging two molecules.
3. **Both risk definitions are reported** — see below.

### Brier risk vs error01 risk, and why there must be two

`brier` risk is `(p − y)²`. But the confidence signal is also a function of
`p`. **The two are structurally coupled**: a prediction at p = 0.99 has Brier
risk of at most 0.0001 when correct, so no confident prediction can score badly
unless it is actually wrong. Grading confidence against Brier hands it part of
its own answer.

Under `error01` — did the thresholded decision get it wrong, yes or no — a
confident mistake costs exactly what an unconfident mistake costs. That breaks
the coupling and makes "confidence versus disagreement" a fair contest.

**Both are reported; where they disagree, believe `error01`.** This is the
first thing a sharp reviewer will probe, and the answer is that we anticipated
it and built the uncoupled variant.

### Selective AUROC, and the trap in it

A risk–coverage curve needs a risk that decomposes per molecule, so that "the
risk of what we kept" is the mean of individual risks. AUROC is a ranking
statistic over a *set* and has no per-molecule value. So we also recompute
AUROC on each retained subset, which answers the same practical question in the
official metric.

They can disagree, and on hERG they do, violently — see finding 12 (§2.6) and
its correction in finding 30 (§2.16).

## 1.10 Calibration

### Temperature scaling

Divide the logit by a scalar T fitted on held-out data. T > 1 softens (less
confident), T < 1 sharpens.

**For a single model it provably cannot change the confidence ranking.**
`z ↦ z/T` with T > 0 is strictly increasing on logits, so on probabilities it
is strictly increasing and fixes p = 0.5. Therefore `|p − 0.5|` is a strictly
increasing function of itself, the ordering of molecules is identical, and
nAURC — which reads *only* that ordering — cannot move. We verified this at
exactly `0.000e+00`.

**For an ensemble it can**, because members are scaled and *then* averaged, and
a mean of monotone transforms is not a monotone transform of the mean. This is
the subtlety behind findings 25, 26 and 31.

We fit T by minimising validation **NLL**, not ECE: NLL is a proper scoring
rule and smooth in T, while ECE is binned and jumpy, so a 1-D optimiser will
sit anywhere inside a flat region.

### Sigma recalibration

For a regression head that predicts its own σ, fit one multiplicative scale on
validation:
```
s = sqrt( mean[ ((y − μ)/σ)² ] )
```
the MLE scale under the model's own Gaussian, which forces the mean squared
z-score to 1. Monotone, so each member's nAURC cannot move — asserted to 1e-12
in the code.

### The heteroscedastic Gaussian head

Instead of one number, the head emits `(mean, log variance)` and trains against

```
0.5 · ( log σ² + (y − μ)² / σ² )
```

The first term penalises claiming uncertainty; the second penalises being
wrong while claiming confidence. Together they force σ to mean something
rather than drift anywhere.

Two engineering decisions you will be asked about:
- **log σ² is clamped to [−7, 7]**, because `exp(log_var)` underflows to zero
  below about −745 and the NLL's division then returns a non-finite gradient
  that destroys the run.
- **The first 20 epochs train the mean under the point loss** before the
  likelihood switches on. A heteroscedastic network can otherwise reduce its
  loss by declaring a molecule hopeless and inflating its variance, which lets
  the mean stop fitting it. That failure mode is easiest to fall into early,
  when everything looks hopeless, and hard to climb out of.

---

# Part 2 — The project, step by step

Each step: **what** was done, **why**, **how**, which **code** implements it,
what **came out**, and what it **connects to**.

---

## 2.1 Step 1 — The data pipeline

> **Findings produced:** 4 (hERG defects), 5 (DILI validation split).
> **Code:** [`tdc_loader.py`](../src/toxdl/data/tdc_loader.py),
> [`standardize.py`](../src/toxdl/data/standardize.py)

### What

One door into the data, one cleaning function, and a recorded report of
exactly what cleaning removed.

### Why

**This is the step that makes the whole comparison valid.** If XGBoost sees
7,278 molecules and the GNN sees 7,251 because RDKit quietly rejected a few,
the comparison at the heart of the project is meaningless — and nothing would
crash to tell you.

So: standardise once, record what was removed and why, and let the report print
those numbers.

### How — `tdc_loader.py`

`TaskSpec` is a **frozen** dataclass holding key, TDC name, kind, metric and
`higher_is_better`. Frozen on purpose: this is configuration, not state. If
later code could mutate a TaskSpec, a bug in the training loop could quietly
change what "the hERG task" means halfway through a sweep.

Three details that are each a trap avoided:
- `ld50` → TDC's name is `ld50_zhu`, not `ld50`. The author's name is part of
  the identifier.
- `higher_is_better=False` for MAE lives here and **only** here, so the
  inversion is written once, not re-derived in the training loop, the
  ensembler and the risk–coverage curves.
- `get_group()` calls `os.makedirs(path, exist_ok=True)` first. This is not
  defensive padding: PyTDC's downloader calls `os.mkdir(path)`, which creates
  exactly one directory level, so asking for `data/tdc` when `data/` does not
  exist raises `FileNotFoundError` from deep inside the library. `data/` is
  gitignored, so **every fresh clone hits that** — including a teammate's.

`load_task` deliberately **does not** standardise. Loading and cleaning stay
separate so the cleaning report can state exactly what cleaning removed —
a number that goes on the poster. Mixing the two makes "how many molecules did
RDKit reject?" unanswerable.

`verify_test_split_is_fixed` proves rather than asserts §1.3, returning a dict
so the numbers can go in the write-up.

### How — `standardize.py`

Four decisions, all contestable, all written down in the module docstring:

1. **Mixtures and salts → keep the largest organic fragment**, don't drop the
   row. A sodium counter-ion is not what the model should learn from, and
   dropping would throw away real molecules from already-tiny datasets.
   "Largest" is measured in heavy atoms — a choice, not a law.
2. **Stereochemistry → kept.** Noted in the report rather than hidden by
   stripping stereo everywhere (which would handicap fingerprints and tokens
   to match the GNN's blindness).
3. **Duplicates, classification** → same molecule, same label is one
   measurement recorded twice, so collapse it. Same molecule, **opposite**
   labels cannot be adjudicated, so drop the whole group.
4. **Duplicates, regression** → average the replicates.

`CleaningReport` records n_input, parse failures, fragment reductions,
consistent duplicates, conflicting duplicates and n_output per split. Written
to `results/data_summary.csv`.

`standardize_splits()` exists so that "same settings everywhere" is
**structural** rather than something you must remember at each call site.
Passing different kwargs to train and test is the silent bug it prevents.

`assert_no_leakage()` returns how many canonical molecules appear in both
train and test. Should be zero under a scaffold split; if not, every score in
the project is inflated. Cheap to check, so check.

### Results — finding 4

Canonicalisation found **two defects in the official hERG benchmark**:
- **3 test molecules carry contradictory labels** — same canonical structure,
  opposite toxicity labels.
- **1 molecule appears in both train and test at every seed.** Two SMILES
  spellings of one structure landed on opposite sides of TDC's scaffold split.

Cleaning takes hERG test from **132 → 124**.

**Open tension we state rather than resolve:** cleaning makes the internal
comparison fair but breaks exact leaderboard comparability (the leaderboard
scores on 132). Report both, labelled.

### Results — finding 5

DILI's validation split is unusable at some seeds. Seed 1: validation positive
rate **0.20** against 0.54 train / 0.52 test — about 11 positives in 54
molecules. At seed 5, XGBoost's early stopping fired at **iteration 3** and
test AUROC collapsed to 0.809 against 0.900–0.928 elsewhere. That one seed
drives essentially all of DILI's 0.049 seed spread.

This was only diagnosable because `fit_predict` returns `best_iteration`. It
is the reason `TrainHistory` in the GNN loop records the same thing.

### Connects to

Everything. Finding 4's canonicalisation habit is what later finds the CYP
leakage (finding 32) and the herg_karim contamination (finding 29). Finding
5's "small split can't select" is the same lesson that returns in finding 28
in the hyperparameter dimension.

---

## 2.2 Step 2 — Featurisation

> **Code:** [`featurize.py`](../src/toxdl/data/featurize.py),
> [`graphs.py`](../src/toxdl/data/graphs.py),
> [`tokens.py`](../src/toxdl/data/tokens.py)

### What

Three featurisers, all reading the **same** `smiles_canonical` column.

### Why

This is the project's one invariant: *every model family consumes the same
canonical molecule list*. If you ever find yourself writing per-model
preprocessing, that is the bug.

### How

**`featurize.py`** — `fingerprint_features()` = count-based Morgan (r=2, 2048
bits) `hstack` 12 descriptors. Descriptors can produce `inf` (logP on
degenerate structures); trees tolerate NaN but not inf, so it is clamped once
here rather than debugged inside a training loop later.

**`graphs.py`** — `mol_to_graph()` returns a PyG `Data`. Edges are stored in
**both directions**, since message passing is not directional here and PyG's
convolutions expect an explicit reverse edge. A single-atom molecule has no
bonds, so empty tensors *of the right shape* keep the batching code uniform
instead of needing a special case.

`frame_to_graphs()` returns `(graphs, n_failed)`. `n_failed` should be zero
because standardisation already dropped unparseable molecules — it is returned
anyway so a non-zero value shows up in the run log rather than silently
shrinking the GNN's training set relative to the baseline's, which would break
the fair-comparison invariant **in exactly the way that is hardest to notice**.

**`tokens.py`** — the clever bit. The shared training loop reads exactly three
things off a batch: `.to(device)`, `.y` and `.num_graphs`. So `TextBatch`
provides those three and nothing else has to change — the transformer trains
through the *same loop* as the GNN rather than a forked copy.

- Padding is **per batch**, not to a global maximum. Median SMILES tokenise to
  27–45 tokens and the longest in any of the four datasets is 176, so padding
  everything to 192 would spend ~4× the compute on attention over pad tokens
  for no change in result.
- `MAX_LENGTH = 192` **truncates zero molecules on the four tasks**, stated as
  a measured fact. Silent truncation would hand the GNN whole substructures
  the transformer never saw, breaking the invariant invisibly.
  (On the three CYP tasks, exactly one molecule per task exceeds it — reported
  in finding 32 rather than discovered later.)
- `frame_to_tokens` returns `n_truncated` for the same reason `frame_to_graphs`
  returns `n_failed`.

---

## 2.3 Step 3 — The fingerprint baseline

> **Code:** [`baseline_xgb.py`](../src/toxdl/models/baseline_xgb.py),
> [`run_baseline.py`](../scripts/run_baseline.py)

### What

Morgan + descriptors → XGBoost, 1000 trees, lr 0.05, max_depth 6, subsample
0.8, colsample 0.8, early stopping on validation with 50 rounds patience.
Identical hyperparameters across all tasks.

### Why

Not deep learning, and that is the point. This is the reference the other two
have to beat. Published work on small ADMET datasets repeatedly finds that a
well-tuned fingerprint + GBM model is competitive with or better than graph
networks. **A weak baseline makes a "deep learning wins" result meaningless
and a "deep learning loses" result unpublishable.**

### How

`fit_predict` trains on train, early-stops on valid, predicts on test, and
returns `(predictions, best_iteration)`. For classification it returns
`P(y=1)`, not a hard label: AUROC needs a score, and the uncertainty work
later needs a probability that can be calibrated.

The `**overrides` kwarg exists for the matched-budget search promised in the
docstring (finding 28). Defaults are unchanged, so every result produced
before the search existed is reproduced bit for bit by calling with no
overrides.

### One guard worth knowing

`run_baseline.py` validates `--tasks` **immediately after `parse_args()`**,
before any training, and refuses to write to the default `baseline_runs.csv`
if `--tasks` is a subset:

```
--tasks is a subset ... Pass --out to keep this run in its own file.
```

Without this, `python scripts/run_baseline.py --tasks cyp2d6` would overwrite
`baseline_runs.csv` and `data_summary.csv` with a one-task table and silently
destroy findings 1–7's source data.

---

## 2.4 Step 4 — The GNN and the shared training loop

> **Code:** [`gnn.py`](../src/toxdl/models/gnn.py),
> [`loop.py`](../src/toxdl/train/loop.py),
> [`seeding.py`](../src/toxdl/train/seeding.py),
> [`run_gnn.py`](../scripts/run_gnn.py)

### What

3 GINE layers, hidden 128, dropout 0.2, batch norm, residual connections,
mean⊕max pooling, two-layer head. **239,105 parameters.**

### Why each piece

- **GINE over GCN** — see §1.4. Sum aggregation can count; our baseline counts.
- **Edge features** — bond order and conjugation are chemistry the model
  should not have to rediscover.
- **Residual connections** — `h = h + h_new` keeps 3+ layers trainable on 450
  molecules.
- **mean⊕max pooling** — concatenating both gives the head "what is the average
  atom environment" and "is there any atom environment like X", which a single
  pooling cannot say at once.
- **Encoder and head as separate classes** — so the multi-task model shares
  *this exact encoder* rather than a copy. That matters more than it looks: if
  the two models had separate encoders, any gap between single-task and
  multi-task results would be unattributable. It could be multi-task learning,
  or it could be a typo in the copy, and **no experiment in this project could
  tell those apart.**

> **A detail that will impress anyone who asks.** Construction order in
> `GraphEncoder.__init__` is load-bearing. Parameters are drawn from the RNG in
> the order their modules are built, so reordering the loop — or building a
> head before the convolutions — changes every initial weight, and with it
> every number in `results/`, for no reason a reader could see.

### How — `loop.py`, one loop for everything

Everything task-specific is passed in: the loss, the metric, and the metric's
direction. The alternative — a loop per task — is how two models end up
trained under subtly different conditions, which would invalidate the whole
comparison.

**Early stopping is on the validation *metric*, not the validation loss.**
These are not the same thing: a model can keep reducing cross-entropy while
its ranking of molecules gets worse, and AUROC is what the benchmark scores.

Other decisions in the loop:
- **Best weights are restored before returning**, so the caller always holds
  the selected model rather than whatever the last epoch produced.
- **`drop_last` when the training set exceeds the batch size** — BatchNorm
  cannot normalise a batch of one. With 450 molecules this costs at most one
  batch of gradient signal per epoch.
- **Gradient clipping at norm 5.0** — small graphs plus sum aggregation can
  produce large gradients on a highly connected molecule; clipping keeps one
  outlier from destroying a converging run.
- **Target standardisation from train only.** LD50 is in log(1/(mol/kg)) with
  mean ≈ 2.5; regressing raw values wastes the first epochs shifting the output
  bias. Using valid or test statistics would be leakage.
- **`param_groups`** — a model may ask for per-group learning rates. A
  pretrained backbone must not be updated at the rate a fresh head needs: 1e-3
  would destroy in one epoch what 77M molecules of pretraining produced. The
  GNN defines no `param_groups` and is unaffected.
- **`loader_factory`** — a pluggable batch assembler, which is what lets
  ChemBERTa train through this loop instead of a copy of it.
- **`TrainHistory`** records train loss, validation metric, best epoch, and
  whether it stopped early — so the report can show *why* a run stopped where
  it did. This exists because of finding 5.
- A validation split with one class present gives undefined AUROC; the loop
  catches `ValueError` and scores it as the worst possible value rather than
  crashing.

### How — `seeding.py`

Seeds Python, NumPy, torch CPU and CUDA, plus `PYTHONHASHSEED`. Five seeds is
the TDC protocol, and **the whole uncertainty story depends on seed-to-seed
variation being real variation** rather than an artefact of some library's
unseeded global RNG.

`deterministic=True` additionally forces deterministic cuDNN kernels. Off by
default because it costs 10–20% throughput and run-to-run jitter from
non-deterministic kernels is small next to the seed spread we are deliberately
measuring.

---

## 2.5 Step 5 — The honest comparison

> **Findings produced:** 1, 2, 3, 6, 7.
> **Code:** [`metrics.py`](../src/toxdl/eval/metrics.py),
> [`compare_models.py`](../scripts/compare_models.py),
> [`results.py`](../src/toxdl/utils/results.py)

### What

Paired bootstrap between the two families per task and per seed, 5-seed
ensembles, and a test of whether ensembling helps at all.

### Why

See §1.6. Marginal CI overlap is the wrong test, and on these sample sizes it
is uselessly conservative.

### How — `results.py`, the single results store

Every model family writes rows with the same columns, and **nothing downstream
knows which model produced a row**. Two reasons:

1. The comparison table, plots and statistics are written once, not once per
   model. Divergent reporting code is how two models get compared under two
   different metrics without anyone noticing.
2. The paired statistics need per-molecule predictions from two models aligned
   on the same molecule. Storing predictions keyed on canonical SMILES makes
   that alignment a **join** rather than an assumption about row order.

`load_member_predictions()` does that join. "Two runs of the same pipeline do
produce the same order today, but that assumption breaking would silently
corrupt every paired statistic and every ensemble downstream, with nothing
raising."

It lives in the package, not in a script, because the paired comparison and the
uncertainty analysis both need it — and two copies of a join is how two
analyses end up disagreeing about what "the test set" is.

### The headline numbers

| task | metric | baseline (mean ± seed sd) | GNN (mean ± seed sd) | bootstrap 95% CI width | n_test |
|------|--------|---------------------------|----------------------|------------------------|--------|
| hERG | AUROC  | 0.825 ± 0.018 | 0.751 ± 0.042 | **0.181 / 0.205** | 124 |
| Ames | AUROC  | 0.835 ± 0.014 | 0.830 ± 0.006 | 0.041 / 0.042 | 1453 |
| DILI | AUROC  | 0.895 ± 0.049 | 0.864 ± 0.022 | **0.123 / 0.145** | 96 |
| LD50 | MAE    | 0.635 ± 0.008 | 0.629 ± 0.026 | 0.065 / 0.068 | 1466 |

### Finding 1 — the leaderboard spread is smaller than the noise

The proposal cited a plain GCN at 0.738 and the best leaderboard entry at
0.880 — a spread of **0.142**. The 95% bootstrap CI on a single model's hERG
score is **0.181** wide.

**The entire published leaderboard fits inside one model's error bar on 124
test molecules.** The proposal's target — "beat the plain-GNN baselines
clearly" — is not achievable as a statistical claim on hERG, by us or by
anyone.

*This single sentence reframed the whole project.*

### Finding 2 — one resolvable difference out of four tasks

Paired bootstrap on the 5-seed ensembles:

| task | GNN − baseline | 95% CI of difference | resolvable? |
|------|----------------|----------------------|-------------|
| hERG | −0.0516 | [−0.1290, +0.0259] | no |
| Ames | −0.0002 | [−0.0143, +0.0134] | no |
| DILI | −0.0409 | [−0.1062, +0.0202] | no |
| LD50 | **+0.0179** | [+0.0057, +0.0301] | **yes, GNN better** |

The only resolvable architecture difference is on the regression task — the one
with the most training molecules and a continuous target. On Ames the two
families are indistinguishable to four decimal places.

### Finding 3 — single seeds contradict each other

On LD50, **seed 1 says the GNN is significantly better** (+0.0376, CI
[+0.0205, +0.0535]) and **seed 4 says it is significantly worse** (−0.0249, CI
[−0.0388, −0.0104]). Same protocol, same molecules, same test — opposite
significant conclusions. Ames shows the same contradiction.

**Never claim anything from one seed.** This is the cheapest and most
transferable lesson in the project.

### Finding 6 — the two spreads measure different things

| task | seed sd × 2 × 1.96 | bootstrap 95% width | ratio |
|------|--------------------|---------------------|-------|
| hERG | 0.071 | 0.181 | 2.6× |
| LD50 | 0.031 | 0.065 | 2.1× |
| Ames | 0.055 | 0.041 | 0.8× |
| DILI | 0.192 | 0.123 | 0.6× |

DILI is the only task where seed spread exceeds the bootstrap width — because
of finding 5's broken validation split.

### Finding 7 — seed ensembling is free and it works

It improves on the member mean in **8 of 8** task–model combinations, most for
the GNN (the higher-variance family). Per-molecule predictions are stored in
`results/preds/`, so risk–coverage curves, calibration and the abstention
analysis need no retraining.

### Connects to

Finding 7 is the bridge: it establishes the 5-seed ensemble as a legitimate
object, which is what makes every uncertainty finding possible. Finding 2's
hERG number (−0.0516, unresolvable) is the one that finding 29 eventually
shows to be noise.

---

## 2.6 Step 6 — Uncertainty and abstention

> **Findings produced:** 8, 9, 10, 11, 12, 13, 14, 15.
> **Code:** [`uncertainty.py`](../src/toxdl/eval/uncertainty.py),
> [`selective.py`](../src/toxdl/eval/selective.py),
> [`run_uncertainty.py`](../scripts/run_uncertainty.py)

### What

The project's main experiment. **It trains nothing.** Every number comes from
the per-molecule prediction files already in `results/preds/`, which is why it
runs in under a minute on a laptop with no GPU.

### Why

The architecture comparison concluded "cannot tell" on three of four tasks.
What is still open, and still useful to a chemist, is the other question:
*given a prediction, can the model tell us whether to trust it?*

### How — three things the script is careful about

1. **It separates signal quality from prediction quality.** Within one task,
   every signal is scored against the **same** risk vector — the ensemble's own
   per-molecule error. So a signal that scores well is better at *ordering* the
   same mistakes, not better at making fewer of them. Whether ensembling
   improves the predictions themselves is a different question, already
   answered by finding 7.
2. **It compares against two baselines that need no ensemble** — a single
   model's own probability, and distance-to-train, which needs no model at all.
   An ensemble that cannot beat both has not earned its five-fold cost, and
   saying so is a result.
3. **It verifies rather than assumes** that the pooled training set is stable
   across seeds, because if it weren't, "distance to training data" would mean
   something different for every member and the whole baseline would be
   ill-defined.

`N_BOOT = 10,000` — raised from 1,000 for the reason in §2.11.

### Finding 8 — abstention buys more than architecture ever could

Letting the model decline the least-confident half of molecules:

| task | error rate, 100% → 50% coverage | relative |
|------|-------------------------------|----------|
| DILI | 0.177 → 0.042 | **−76%** |
| Ames | 0.217 → 0.114 | **−47%** |
| hERG | 0.161 → 0.097 | **−40%** |
| LD50 | MAE 0.609 → 0.401 (predicted noise) | **−34%** |

**An honesty note that is itself worth saying at the poster:** an earlier
version of this table took the *minimum across signals* per task, which
silently mixed `confidence_single` (hERG, DILI) with `confidence_ensemble`
(Ames) — three tasks, two different signals, presented as one row each. The
table above uses **one signal throughout**: the 5-seed ensemble's own
confidence, which is the signal attached to the model whose accuracy is quoted
everywhere else.

Picking the best signal per task gives better numbers still (DILI −88%, hERG
−50%). We do not report those as the headline, because **choosing the signal
after seeing the result is how a selective-prediction paper overstates
itself**.

For comparison: no architecture difference on the three classification tasks
resolves at all, and the LD50 architecture gap that does resolve is ChemBERTa
being 0.060 **worse**.

> **The decision of whether to answer matters more than the choice of model.**
> That is the project's headline, and it is the opposite of what the proposal
> expected to find.

### Finding 9 — ensemble disagreement is the *worst* of the three signals

The proposal's premise was that ensemble disagreement identifies predictions
that should not be trusted. It does not.

**18 of 18 contests favour confidence. 12 are significant. None favour
disagreement.** Extended later to six ensembles and 10,000 resamples: **32 of
36 for confidence**, and **20 of the 24 significant contests survive
Holm–Bonferroni**. The four exceptions are all on hERG, the smallest
classification task; the two where disagreement edges ahead are not
significant.

And this is not an artefact of the risk definition — every result is also
computed under `error01`, where a confident mistake costs the same as an
unconfident one. The verdict is unchanged.

### Finding 10 — *why* disagreement fails

Median epistemic as a share of total predictive variance:

| task | Morgan+XGBoost | GNN |
|------|----------------|-----|
| Ames | 2.0% | 4.0% |
| hERG | 4.7% | 9.3% |
| DILI | 14.3% | 28.3% |

Five XGBoost models trained on the same molecules with a reshuffled
train/valid boundary **barely disagree**, so their variance is mostly numerical
noise. The GNN — the higher-variance family — has roughly double the epistemic
share and a correspondingly better signal every time.

Worse than weak: for Morgan+XGBoost the signal **fails the chance bar** on
hERG (1.06), DILI (1.60) and LD50 (1.05). Above 1.0 means **anti-correlated
with error** — actively misleading. On DILI it is significantly *worse* than
distance-to-train (+0.99, CI [+0.67, +1.31]).

### Finding 11 — diversity beyond the random seed is what makes disagreement work

Disagreement-signal nAURC, by what the members differ in:

| task | XGBoost only | GNN only | both families (10 members) |
|------|--------------|----------|----------------------------|
| Ames | 0.887 | 0.559 | **0.537** |
| DILI | 1.599 | 0.534 | 0.591 |
| hERG | 1.062 | 0.639 | **0.614** |
| LD50 | 1.047 | 0.816 | 0.902 |

Members that differ only by a random seed disagree about nothing useful.
Members drawn from two different inductive biases disagree informatively.
**This was predicted before the run and it held on all four tasks.**

It also gives the two families a job: they could not be separated on accuracy,
but they are worth more together than either alone — a better reason to have
built both than a horse race would have been.

### Finding 12 — AUROC cannot see that abstention worked

On hERG, abstaining by confidence takes AUROC **down** from 0.838 to 0.726
while the error rate on the very same predictions goes **down** from 0.161 to
0.081. The two metrics give opposite verdicts.

| coverage | n | positives | AUROC | error rate |
|----------|---|-----------|-------|------------|
| 100% | 124 | 74% | 0.838 | 0.161 |
| 80% | 99 | 85% | 0.716 | 0.121 |
| 70% | 87 | 87% | 0.677 | 0.126 |
| 50% | 62 | 90% | 0.738 | 0.097 |

The cause is **class balance**. hERG is 74% positive; abstention removes the
uncertain molecules, which are disproportionately the negatives, and the
retained set reaches 90% positive at 50% coverage — six negatives left. AUROC
is a ranking statistic over a set, and a set with six negatives is not the task
AUROC was measuring at full coverage.

`retained_composition()` exists precisely so this is visible: "without these
two columns the AUROC curve looks like a failure of abstention. With them it is
visibly a failure of the metric."

**⚠ This lesson was later narrowed by finding 30 — see §2.16.** We
over-generalised from one pathological test set, and we found that ourselves.

### Finding 13 — the new metric needed its own error bars

The chance bar (5th percentile of 1,000 random orderings), per task:

| task | n_test | chance bar (range over ensembles × risk variants) |
|------|--------|-----------|
| DILI | 96 | 0.668 – 0.777 |
| hERG | 124 | 0.707 – 0.761 |
| LD50 | 1466 | 0.930 – 0.933 |
| Ames | 1453 | 0.909 – 0.937 |

**The bar is a range, not a number** — it is recomputed per panel from that
panel's own risk vector, and on the two small tasks it moves by about 0.1
depending on which ensemble and risk variant it is measured against.

Against that bar:
- **distance-to-train fails on hERG for 9 of its 12 panels** — scores 0.614 to
  0.908 against bars 0.707 to 0.761. The three that clear it are the GNN on
  both variants and ChemBERTa on `error01`.
- Across the project, **39 of 232 signal scores cannot be distinguished from
  noise.**

Without this the write-up would have claimed information where there was none
— the same mistake the project spent its first half documenting in other
people's leaderboards, now caught in its own new metric.

### Finding 14 — ensembling improves sharpness reliably, calibration only sometimes

Averaging the five members improves Brier in **9 of 9** task-ensemble
combinations but ECE in only **5 of 9**. "Ensembles are better calibrated" is
too strong; they are more accurate and sharper, and their reliability can get
*worse*. On DILI, Morgan+XGBoost ECE degrades from 0.099 to 0.127.

### Finding 15 — the one task where only the no-model baseline worked

LD50 was the only task where distance-to-train beat disagreement significantly
(+0.18, CI [+0.08, +0.28]) and the only signal that improved MAE at all (0.626
→ 0.575 at 50% coverage). It was also the task with **no confidence signal
available**, because the regression head emitted a point estimate and carried
no opinion about its own noise.

Finding 16 is what happened when that was fixed. **This is the cleanest
example in the project of a negative result generating the next experiment.**

---

## 2.7 Step 7 — A regression head that states its own uncertainty

> **Findings produced:** 16, 17.
> **Code:** `MoleculeGNN(heteroscedastic=True)`, `gaussian_nll` in
> [`loop.py`](../src/toxdl/train/loop.py)

### What

The head emits `(mean, log variance)` and trains against a Gaussian
likelihood. Run on LD50, five seeds, `--head gaussian`.

### Why

Finding 15 identified the gap: regression had no confidence signal because the
head produced no opinion about its own noise. This is the direct fix. The
theory is in §1.10.

### How

See §1.10 for the loss, the clamp and the warm-up. Two guards:
- `build_model(..., heteroscedastic=True)` **raises** if `kind != "regression"`.
  A Gaussian likelihood over a binary label is not a model of anything;
  classification already expresses its uncertainty through the probability.
- Early stopping still selects on the **task metric**, not the NLL, so the mean
  predictions stay comparable with the point head. That means the chosen epoch
  is not necessarily the best one for the variance — so `TrainHistory` records
  `valid_nll` too, keeping the tension visible instead of assumed away.

### Finding 16 — the predicted variance is the signal LD50 was missing

| signal on LD50 | nAURC | beats chance (bar 0.930)? |
|----------------|-------|---------------------------|
| **predicted noise (Gaussian head)** | **0.520** | **yes** |
| distance to train | 0.850 | barely |
| ensemble disagreement | 1.073 | **no — worse than chance** |

Paired bootstrap: predicted variance beats distance-to-train by **−0.331, CI
[−0.405, −0.257]**, and beats disagreement by **−0.554, CI [−0.647, −0.457]**.
Both resolve and both survive Holm.

What it buys: MAE 0.609 → 0.453 at 70% coverage → **0.401 at 50% (−34%)**. The
best LD50 could manage before was −8%.

**And it is free.** The variance head costs **129 parameters out of 239,105**,
and the accuracy difference against the point head is −0.0012 MAE with CI
[−0.0069, +0.0046] — not resolvable. *The project's own standard of evidence
says there is no measurable accuracy price for a model that states how sure it
is.*

It also completes the uncertainty decomposition for regression: with predicted
variances the law of total variance applies and the split is exact, as it
already was for classification.

### Finding 17 — well *ordered*, but over-confident

Fraction of test residuals inside the model's own 95% interval (should be 95%):

| seed | coverage | mean \|z\| (ideal 0.80) |
|------|----------|------------------------|
| 1 | 86.0% | 1.06 |
| 2 | 80.5% | 1.28 |
| 3 | 84.6% | 1.11 |
| 4 | **80.3%** | 1.27 |
| 5 | 81.0% | 1.24 |

**All five seeds understate their uncertainty.**

> Stated plainly: **the model is reliable about *which* predictions to
> distrust and unreliable about *how much* to distrust them.** For abstention,
> only the first matters. For an error bar shown to a chemist, both do.

And this does **not** affect finding 16, because nAURC depends only on the
ordering, and a single multiplicative rescaling of σ is monotone.

---

## 2.8 Step 8 — Recalibrating the error bars

> **Finding produced:** 26.
> **Code:** [`recalibrate_sigma.py`](../scripts/recalibrate_sigma.py)

### What

One scale per model, fitted on the validation split, applied to test.

### Why

Finding 17 left the intervals over-confident. Fitting the correction on test
would be grading the correction with the answer sheet — and fitting it on a
differently seeded re-run would silently mismatch the model being corrected.
This required **saving validation predictions from the same trained model**,
which is why `save_predictions` gained a `split` argument.

### Results

| | before | after |
|---|---|---|
| 95% interval coverage | 82.5% | **91.3%** |
| mean \|z\| (ideal 0.798) | 1.191 | **0.844** |

The fitted scale is **1.412** — the head understated its own spread by 41%,
consistently across all five seeds (1.33 to 1.57).

Finding 16 is untouched and now **verified rather than argued**: a positive
scale is monotone, so each member's nAURC must be identical. The script asserts
it to 1e-12 and the assertion passes.

### Why it stops at 91% — the interesting part

The obvious explanation is heavy tails (the MLE scale matches the second
moment; variance is dominated by the bulk while coverage is decided in the
tail). **That explanation is wrong here.** Fitting by direct quantile matching
instead — distribution-free, targeting 95% coverage on validation — gives 1.428
against the MLE's 1.412, a 1.01× difference. The residuals are Gaussian.

The real cause shows up when you check the split it was fitted on:

| split | coverage after quantile-matched calibration |
|-------|---------------------------------------------|
| validation (fitted on) | 95.0% — by construction |
| **test** | **91.5%** |

A **3.5-point transfer gap**. The scale is not mis-fitted; *it does not carry
over*. The model is more over-confident on test molecules than on validation
molecules, because TDC's fixed scaffold test split sits further from the
training distribution than a random validation slice does.

> **This is the honest limit of calibration, and it lands squarely on the
> project's own question. A calibrated error bar is correct on data that looks
> like the data it was calibrated on, and still optimistic on genuinely new
> chemistry — which is exactly the situation a chemist uses it in.**

Abstention degrades gracefully here because it needs only the *ordering*,
which transfers; a stated interval needs the *magnitude*, which does not.

### The ensemble subtlety, checked

Each seed gets its own scale, so the ensemble's aleatoric term
`mean_m[σ_m²]` mixes members scaled by different factors and is **not** a
monotone transform of the uncalibrated version. The ordering did change. The
effect was negligible — nAURC 0.5197 → 0.5192 — because the five scales span
only 1.33–1.57. With more varied scales it need not be.

---

## 2.9 Step 9 — Multi-task learning, and the control that killed it

> **Findings produced:** 18, 19, 20.
> **Code:** [`models/multitask.py`](../src/toxdl/models/multitask.py),
> [`data/multitask.py`](../src/toxdl/data/multitask.py),
> [`multitask_loop.py`](../src/toxdl/train/multitask_loop.py),
> [`run_multitask.py`](../scripts/run_multitask.py),
> [`compare_multitask.py`](../scripts/compare_multitask.py)

### What

One shared GINE encoder, four task heads. **338,180 parameters against
956,420** for four separate GNNs.

### Why

Not because toxicity labels are correlated — for the two small tasks they
barely co-occur (hERG shares **19 molecules** with DILI). The hypothesis is
about the **encoder**: that a shared representation trained on the pooled set
(11,281 molecules before the leakage guard below, **9,641** after it)
generalises better than one trained on hERG's 453.

### How — the architecture

`GraphEncoder` and `task_head` are **imported**, not re-implemented, so a
reader checking "is this really the same architecture?" checks an import rather
than comparing two code blocks that could have drifted. The extracted encoder
was verified bit-identical (same 239,105 parameters, same initial weight sum to
eight decimals).

Separate two-layer heads rather than one 4-output linear layer: a single
4-output layer forces every task to read the same final hidden representation,
which is a much stronger assumption about task relatedness than this project
has evidence for. Only 21 molecules carry three or more labels, so the sharing
has to earn its keep *in the encoder* — the heads stay free to disagree.

### How — the leakage guard, which is the real content of this step

**TDC fixes each task's test set independently**, so a molecule can sit in
LD50's *training* split and Ames's *test* split at the same time. There are
**296** such molecules; LD50's pool alone holds **117 Ames test molecules**.

A shared encoder trained on the naive union would have seen a tenth of Ames's
test set, and Ames's multi-task score would be inflated by an amount nobody
could estimate after the fact.

So **every molecule appearing in any task's test set is removed from the whole
pool.** This costs the multi-task model training data the single-task models
were entitled to use — which biases the comparison *against* the new model.
That is the right direction for a bias to run, and the exact count removed per
task is reported rather than absorbed.

### How — the training loop

A separate file from `loop.py`, which that file's own docstring warns against
— so the reason has to be good. It is this: a multi-task step differs in three
ways that cannot be expressed as arguments without turning the single-task loop
into a maze of branches.

1. The loss is a **masked sum over tasks**, not one loss.
2. Early stopping needs **one scalar built from four metrics** that do not
   share a scale or even a direction (three AUROCs and an MAE).
3. A batch is drawn from a pool where any molecule may be labelled for any
   subset of tasks.

The **mask** is what makes a partially labelled pool trainable: a molecule
measured for Ames but not DILI contributes to Ames's loss term and is invisible
to DILI's. Without it, an unlabelled task would have to be filled with a
sentinel, and the model would be trained to predict the sentinel.

The **combined skill score** is `2·AUROC − 1` for classification and
`1 − MAE/MAE_null` for regression, so both put chance at 0 and perfect at 1 and
can be averaged.

What is **not** duplicated: optimiser, learning rate, weight decay, patience,
minimum epochs and gradient clipping all come from the same `TrainConfig`, and
the target standardisation and metric functions are imported.

### Finding 18 — it looked like the textbook result

| task | single-task GNN | multi-task | multi-task better in |
|------|-----------------|------------|----------------------|
| hERG (AUROC) | 0.7515 | **0.7726** | **5/5 seeds**, +0.0211 |
| DILI (AUROC) | 0.8637 | **0.8839** | **4/5 seeds**, +0.0202 |
| Ames (AUROC) | **0.8299** | 0.7987 | 0/5 seeds, −0.0312 |
| LD50 (MAE) | **0.6286** | 0.6915 | 0/5 seeds, −0.0629 |

Small tasks gain, large tasks lose — exactly what sample starvation predicts.

**It is also wrong.**

### Finding 19 — the comparison was confounded by its own leakage guard

The guard's cost is not evenly spread:

| task | training molecules lost to the guard |
|------|--------------------------------------|
| DILI | 45 of 324 (**16%**) |
| LD50 | 113 |
| Ames | 106 |
| hERG | 13 |

So finding 18 compares two models trained on **different data**. Running the
single-task GNN again on the *identical filtered data* — same architecture,
same hyperparameters, the shared encoder as the only remaining difference —
gives the comparison that actually answers the question:

| task | vs single-task (confounded) | vs matched control (clean) |
|------|------------------------------|-----------------------------|
| hERG | +0.0211, **5/5 seeds** | **−0.0165, 1/5 seeds**, CI [−0.035, +0.043] |
| DILI | +0.0202, 4/5 seeds | **−0.0003, 2/5 seeds**, CI [−0.017, +0.061] |
| Ames | −0.0312, 0/5 | −0.0294, 0/5, CI [−0.024, −0.004] **significant** |
| LD50 | −0.0629, 0/5 | −0.0627, 0/5, CI [−0.079, −0.053] **significant** |

**The entire small-task gain was the data difference.** hERG goes from winning
5 of 5 seeds to winning 1 of 5. DILI's advantage becomes −0.0003.

> **Honest conclusion: multi-task learning did not improve any of the four
> tasks.** Two are indistinguishable and two are measurably worse. Without the
> control run this project would have reported the opposite, with 5/5 seed
> agreement behind it — and 5/5 would have looked like strong evidence.

Two secondary costs, measured rather than argued:
- **One stopping decision for four tasks.** The chosen epoch averaged 44; each
  task's own best epoch averaged 26 (hERG), 38 (DILI), 53 (Ames), 67 (LD50).
  **No task trained for as long as it wanted.**
- **Batch size.** hERG and DILI train at batch 32 alone and 128 here, because
  a pooled loader has one batch size. Unavoidable, and recorded.

**Why it plausibly failed:** only **21 molecules** carry three or more labels
and **8,571 carry exactly one**. There is almost no multi-label structure to
exploit, so the sharing had to pay off purely through the encoder — and a
shared encoder is also a *constraint*, which on the two tasks with enough data
of their own is a cost with no matching benefit.

### Finding 20 — the failed model is still useful, as a third opinion

Finding 11 showed disagreement needs members that differ for the right reasons.
The multi-task GNN is a genuinely different inductive bias: its encoder saw
9,641 molecules instead of one task's few hundred.

Disagreement nAURC (lower better):

| task | XGBoost (5) | GNN (5) | both-families (10) | **all-families (15)** | chance bar |
|------|-------------|---------|--------------------|------------------------|------------|
| hERG | 1.062 | 0.639 | 0.614 | **0.516** | 0.735 |
| DILI | 1.599 | 0.534 | 0.591 | **0.464** | 0.759 |
| Ames | 0.887 | 0.559 | 0.537 | **0.534** | 0.931 |
| LD50 | 1.047 | 0.816 | 0.902 | 0.919 | 0.932 |

The `both-families` column is **unchanged from finding 11 — verified
byte-identical** after the rerun, because redefining a name while leaving it in
place would have silently invalidated those numbers.

**Caveat, and it is a real one:** each ensemble's nAURC is computed against
*its own* per-molecule errors, so these columns are not a paired comparison.
A model that makes different mistakes is being graded on ordering *different*
mistakes. **Resolved by finding 27 — and not in this finding's favour.**

---

## 2.10 Step 10 — ChemBERTa-2, the third inductive bias

> **Findings produced:** 21, 22, 23.
> **Code:** [`chemberta.py`](../src/toxdl/models/chemberta.py),
> [`run_chemberta.py`](../scripts/run_chemberta.py),
> [`compare_families.py`](../scripts/compare_families.py)

### What

ChemBERTa-2 fine-tuned on all four tasks, five seeds. **3,329,009 parameters,
of which 3,279,600 are a backbone pretrained on 77 million molecules** — 14×
the GNN.

### Why

With two families it was arguable that the right third architecture would
separate them. So put in the third architecture the field would actually reach
for.

### How — two decisions that need defending

**Mean pooling over tokens, not the `[CLS]` token.** ChemBERTa is a RoBERTa,
and RoBERTa's pretraining is masked language modelling *only* — there is no
next-sentence objective, so `[CLS]` receives no sequence-level training signal
and arrives at fine-tuning as an ordinary token. Fine-tuning can teach it to
summarise, but on 272 DILI molecules that is a lot to ask of one position.
Mean pooling also matches the GNN's mean pooling, removing one more difference
between the families. `pooling="cls"` runs the conventional alternative for
comparison.

The mean is **masked**: padding must not enter the average, or a short
molecule's representation would depend on which molecules were batched with it,
and training would be irreproducible for a reason no seed captures.

**The MLM checkpoint, not MTR.** `77M-MLM` is purely self-supervised;
`77M-MTR` was additionally pretrained by multi-task regression on ~200 computed
molecular descriptors. MTR usually scores better downstream — *and those
descriptors are close kin to the Morgan features the baseline already
supplies*, so using MTR would blur the "genuinely different inductive bias"
claim this model is here to test. MLM is the default and MTR is one flag away,
so the comparison is reported both ways rather than argued.

**Two further details:**
- `add_pooling_layer=False`: the checkpoint has no trained pooler, so loading
  one would silently add ~147k randomly initialised parameters that never
  receive a gradient and inflate every parameter count.
- The head is `task_head` — **the same function the GNN and the multi-task
  model call**. So across all three families the head is identical by
  construction and only the encoder differs, which is what makes the comparison
  a comparison of encoders.

**Zero molecules were truncated**: the longest SMILES in any of the four
datasets is 176 tokens against a 192 limit, so the transformer saw every
molecule whole, exactly as the GNN did.

### Finding 21 — three families now, and it still does not resolve

| task | Morgan+XGBoost | GNN | ChemBERTa-2 |
|------|----------------|-----|-------------|
| hERG | **0.838** | 0.786 | 0.795 |
| Ames | **0.846** | **0.846** | 0.842 |
| DILI | **0.925** | 0.884 | 0.884 |
| LD50 (MAE) | 0.626 | **0.608** | 0.668 |

**On hERG, Ames and DILI not one of the three pairwise comparisons resolves** —
every CI straddles zero, including Morgan+XGBoost's 0.052 lead over the GNN on
hERG, which it wins in 5 of 5 seeds and still cannot separate on 124 molecules.

Where it does resolve, the transformer loses:

| LD50, paired | diff | CI | seeds |
|--------------|------|-----|-------|
| GNN better than ChemBERTa | 0.0603 | [0.0469, 0.0750] | **5/5** |
| XGBoost better than ChemBERTa | 0.0424 | [0.0264, 0.0574] | **5/5** |
| GNN better than XGBoost | 0.0179 | [0.0057, 0.0301] | 2/5 |

Of those three, only the two ChemBERTa gaps survive correction; the GNN's
0.0179 lead over the baseline does not (Holm p = 0.080).

> **77 million molecules of pretraining did not beat a Morgan fingerprint on
> any of the four tasks.** On the one task where the evidence resolves, it is
> significantly the worst of the three.

Two caveats that belong next to that sentence: the MLM-not-MTR choice above,
and the fact that the backbone trains at 3e-5 where the GNN trains at 1e-3,
because 1e-3 destroys pretrained weights. **That asymmetry is necessary, and it
is an asymmetry** — we list it as a known difference rather than defending it
as fair.

The epoch budget was not the binding constraint: LD50 selected epoch 4 of 15
and the three classification tasks stopped early too. **This model converges
fast and then overfits**, which is what 3.3M parameters on 272 DILI molecules
should do.

### Finding 22 — a third bias helps disagreement and hurts confidence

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
the *mean* predicted probability, so averaging in a family whose probabilities
are worse ordered drags the ordering down. Disagreement reads the *spread*
between members, which a genuinely different model widens exactly where the
answer is uncertain.

**Same caveat as finding 20, and finding 27 settles it:** under a valid paired
test, none of these improvements resolves. The *direction contrast* survives;
the magnitudes do not.

### Finding 23 — the pretraining checkpoint matters more than the architecture

Identical architecture, hyperparameters, loop and data — **only the starting
weights differ**:

| task | MLM | MTR | MTR − MLM |
|------|-----|-----|-----------|
| hERG | 0.795 | **0.870** | +0.082, CI [0.009, 0.165] |
| DILI | **0.884** | 0.791 | −0.064, CI [−0.127, −0.006] |
| Ames | 0.842 | 0.822 | −0.008, not significant |
| LD50 (MAE) | 0.668 | 0.673 | −0.011, not significant |

**Corrected by finding 24, and the correction matters.** Both intervals exclude
zero on their own, but **neither survives Holm even within the four-test
checkpoint family** (adjusted p = 0.076 hERG, 0.084 DILI). Taken alone, the
MLM-vs-MTR difference is *not* established.

What *does* survive the strict 24-test joint family is MTR against the other
architectures: **MTR beats the GNN on hERG** (p = 0.024) and **loses to the
fingerprint baseline on DILI** (p = 0.024). So the effect is real enough to
move MTR past and behind other models; it is the head-to-head against its own
sibling checkpoint that 124 and 96 molecules cannot pin down.

MTR's hERG number is the best in the whole project — **0.870** against the
baseline's 0.838, beating it in 5 of 5 seeds — though that gap does not itself
resolve (CI [−0.023, 0.113]).

Two warnings against reading MTR as simply better:
- **It is the least stable model here.** Seed std on DILI is 0.054, more than
  twice MLM's 0.029 and nearly three times the GNN's 0.023. On 96 test
  molecules that instability is most of what you are looking at.
- **Its advantage is not a free lunch.** MTR's pretraining signal is ~200
  computed descriptors — close kin to the Morgan features. It wins where
  descriptor-like information helps and loses where it does not, **which is a
  description of a prior, not of a better model.**

### A note on `compare_families.py`

It generalises `compare_models.py` from two families to three. The older script
is left untouched because its output is quoted in findings 1–7 — and this one
reproduces its GNN-vs-baseline numbers as a subset and **asserts** that it
does, so the generalisation cannot silently disagree with what was already
written up.

It also deliberately **excludes** the multi-task GNN: that is the same
architecture trained differently, so it belongs in findings 18–20, not in a
comparison of inductive biases.

---

## 2.11 Step 11 — Multiple-testing correction

> **Finding produced:** 24.
> **Code:** [`correction.py`](../src/toxdl/eval/correction.py),
> [`multiple_testing.py`](../scripts/multiple_testing.py)

### What

Holm–Bonferroni over every claim the project makes, in families fixed before
looking.

### Why

By this point the project had run 24 model comparisons and 153
uncertainty-signal contests. Some of those `significant` flags are what noise
produces on its own. **A poster that prints them uncorrected is claiming more
than it measured.**

### Results

| family | tests | significant | survives Holm |
|--------|-------|-------------|---------------|
| architecture: 3 families pairwise | 12 | 3 | **2** |
| checkpoint: MLM vs MTR | 4 | 2 | **0** |
| **joint: every model pair × task** | 24 | 10 | **6** |
| multi-task vs matched control | 4 | 2 | **2** |
| finding 9: disagreement vs confidence | 36 | 24 | **20** |
| finding 16: LD50 predicted noise | 2 | 2 | **2** |

**The headline results hold.** Findings 9, 16, 18–20 survive unchanged.
Finding 23 does not.

What survives the strict 24-test joint family, all six:
- ChemBERTa (either checkpoint) is worse than both the GNN and the baseline on
  LD50 — four separate tests
- MTR beats the GNN on hERG
- MTR loses to the fingerprint baseline on DILI

> **Nothing separates any two architectures on hERG, Ames or DILI, before or
> after correction. The project's central negative result is not an artefact of
> under-powered testing; it gets *stronger* when the testing is tightened.**

### ⚠ The trap this nearly fell into — the most instructive bug in the project

Run naively, the correction reported **0 of 69** uncertainty results surviving.

**That number was meaningless.** A percentile bootstrap cannot report a p-value
below `2 / n_boot`. At `n_boot = 1000` the floor was 0.002, while Holm's first
threshold across 153 contests is `0.05 / 153 = 0.000327`.

**No test could pass, whatever the effect size.** The arithmetic forbade it
before the data was consulted.

Raising to `n_boot = 10,000` moved the floor to 0.0002 and **52 of 71** then
survived the same strict family. *The fix was resolution, not evidence.*

`resolution_floor()` now computes the floor, compares it to Holm's first
threshold, and `multiple_testing.py` prints `UNTESTABLE AT THIS RESOLUTION`
instead of a zero. **A correction that cannot reject anything is not a strict
result, it is a broken instrument — and the two look identical in a summary
table.**

### A second, smaller lesson recorded in the same finding

The committed `multiple_testing.csv` had been generated against an earlier
`uncertainty_paired.csv` and then committed alongside the newer source file
without being re-run, so two effect sizes and one survivor count were stale
(it read "51 of 70"). Re-running reproduced every other number exactly.

> **A derived file committed next to a regenerated source is a silent
> inconsistency, and only re-deriving it catches that.** This is why
> `verify_findings.py` exists.

### One honest limitation

These are bootstrap achieved significance levels, not exact p-values, and the
tests within a family are heavily dependent — they share test molecules and
models. Holm is valid under arbitrary dependence, so the family-wise error rate
*is* controlled; but it is conservative here, and the four hERG contests that
dropped out of finding 9 may well be real effects that 124 molecules cannot
confirm.

---

## 2.12 Step 12 — Does calibration change the ranking?

> **Finding produced:** 25.
> **Code:** [`temperature_sensitivity.py`](../scripts/temperature_sensitivity.py)

### What

Sweep temperature from 0.1 to 3.0 and watch what happens to each signal's
nAURC.

### Why

Finding 14 left open whether calibrating first would improve the confidence
signal. Most of that question is settled **on paper** (§1.10), and the paper
part is worth stating because it saves an experiment: for a single model the
ranking provably cannot change; for an ensemble it can.

So the open question is only about ensembles — answered as a **sensitivity
analysis** rather than a point estimate, because the stored benchmark runs have
no validation predictions. Sweeping T across a range wider than any fitted
value is a stronger answer anyway: *if the ranking barely moves anywhere in the
range, no fitted T can move it either.*

**The ruler is held fixed.** Signals are recomputed at each T but the risk
vector stays the one from T = 1, so the measurement is of the signal changing,
not of the ruler changing underneath it.

### Results

| signal | largest movement across the sweep |
|--------|------------------|
| ensemble confidence | 0.129 |
| **ensemble disagreement** | **1.337** |

Disagreement is **ten times more temperature-sensitive** than confidence, and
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
Sharpen them and the signal goes from far worse than chance (1.676) to
comfortably better (0.461).

**Finding 9's conclusion survives anyway.** At the temperature most favourable
to disagreement, in **all 9 of 9** task × family combinations, plain confidence
still ranks mistakes better. *Calibration rescues disagreement from being
actively misleading; it does not make it competitive.*

And at the ECE-minimising temperature, ensemble confidence nAURC moves by at
most 0.026, in both directions. **Calibrating first does not buy a better
confidence signal.** That is the answer finding 14 wanted.

### ⚠ A numerical trap worth recording

The first sweep put every optimum on the grid boundary at T = 0.5, so the grid
was extended downward — and the invariance check immediately **failed**,
reporting a spread of 0.37 where the proof guarantees zero.

**The proof was fine.** Below T ≈ 0.5 the scaled logit overflows what float64
can represent inside a sigmoid, so up to **68%** of predictions become exactly
0.0 or 1.0. Every one of those has confidence exactly 0, so they all tie, and
ties are broken at random — collapsing 124 molecules to as few as **23 distinct
values**. The nAURC there is partly reporting the tiebreak.

Without that check, *"disagreement reaches 0.456 at T = 0.1"* would have gone
on the poster as the headline. The script now records the saturated fraction
and the distinct-value count on every row, tests invariance only where float64
can represent the answer, and prints the boundary instead of continuing
quietly.

---

## 2.13 Step 13 — A valid test between ensembles

> **Finding produced:** 27.
> **Code:** [`compare_ensemble_signals.py`](../scripts/compare_ensemble_signals.py)

### What

Findings 20 and 22 both compared nAURCs across ensembles, and both carried the
same caveat: each ensemble is graded against *its own* per-molecule errors, so
the columns mix "orders mistakes better" with "makes different mistakes", and
no paired test applies.

### Why this needed fixing rather than caveating forever

> The caveat version — *"these are not paired, read them carefully"* — looks
> honest and is not, because it leaves a table of numbers on the page that a
> reader will compare anyway.

Finding 20's headline gap of 0.591 → 0.464 reads as a clear improvement. Under
a valid test the same comparison does not resolve on any task. The difference
between those two conclusions is the whole question of whether the multi-task
model earned its place, and **no amount of careful prose around an invalid
comparison would have revealed it.**

### How — the idea

Separate the two roles an ensemble plays:
- **The deployed model** decides which molecules are wrong. That fixes the risk
  vector — the thing being ordered.
- **The signal** only proposes an ordering of those molecules.

Nothing requires them to be the same ensemble. So **fix one deployed model and
score every candidate signal against its errors.** All signals then face an
identical risk vector on identical molecules, which is exactly the setting a
paired bootstrap is valid in.

Because the deployed model is itself a choice, every test is run under **two**
of them (the 10-member and the 20-member ensemble), and a conclusion counts
only if it holds under both. *A result that depends on which model you deploy is
a result about that choice, not about the signals.*

### Results

| task | disagreement from 20 members vs from 10 | resolves? |
|------|------------------------------------------|-----------|
| DILI | −0.244 / −0.129 | only under one of two deployments |
| hERG | −0.096 / −0.088 | no |
| Ames | −0.000 / −0.003 | no |
| LD50 | +0.007 / +0.005 | no |

**Nothing is robustly significant.** The single significant result — DILI,
−0.244, CI [−0.580, −0.005] — holds under one deployed model and straddles zero
under the other. Across 14 tests it would not survive Holm either.

What *does* survive is weaker and still worth stating: **the sign is consistent
under both deployments in 6 of 7 comparisons.** More families help disagreement
on three of four tasks and hurt confidence on all three classification tasks —
the direction contrast finding 22 described. **The mechanism holds; the
magnitudes do not.**

This retires the caveat in findings 20 and 22 by resolving it **against** them.
Both were corrected in place.

---

## 2.14 Step 14 — Matched-budget tuning

> **Finding produced:** 28.
> **Code:** [`tune.py`](../scripts/tune.py), [`run_tuned.py`](../scripts/run_tuned.py)

### What

Every family gets a search space of **exactly 81 configurations** — four
hyperparameters, three values each — and **8 random trials** from it.

### Why

The one objection that would sink findings 1–7 and 21: *the architectures do
not separate because the deep models were not tuned.* This closes it.

### How — equality that is structural, not asserted

The script **raises** if any search space is not 81 points. No family can be
advantaged by a larger space or more trials without that being visible in these
constants.

Selection used the **seed-1 validation split only**; the winners met a test
molecule for the first time in the evaluation phase. Searching on one seed is
itself part of the budget, and it means the winner is selected under exactly
the noise a practitioner would face.

### Results — an exact coin flip

**Tuning helped 6 of 12 task × family cells and hurt the other 6.**

| task | Morgan+XGBoost | GNN | ChemBERTa |
|------|----------------|-----|-----------|
| hERG | +0.007 | −0.001 | +0.002 |
| Ames | **−0.023** | −0.010 | +0.003 |
| DILI | +0.013 | +0.006 | −0.001 |
| LD50 (MAE, − is better) | +0.009 | +0.018 | −0.011 |

**The deep models did not catch up.** On hERG, the largest gap in the project,
the baseline went 0.8251 → 0.8325 and the GNN went 0.7515 → 0.7504. **The gap
widened.** Whatever explains hERG, it is not an untuned GNN.

After Holm over the 12 tuned comparisons, **2 survive** — both on Ames, and
both saying the *baseline* is now significantly **worse** than both deep
models. That is not deep learning winning. It is XGBoost losing, because the
search picked a configuration (`max_depth=6, lr=0.1, min_child_weight=20`) that
scored 0.8891 on validation and 0.8113 on test, against the untuned 0.8346.

### What the search actually measured

| task | family | validation spread across the budget |
|------|--------|-------------------------------------|
| DILI | Morgan+XGBoost | **0.182** |
| DILI | GNN | 0.085 |
| hERG | Morgan+XGBoost | 0.056 |
| Ames | all three | ≤ 0.017 |

On DILI the choice of hyperparameters moves the validation score by 0.18 —
**larger than every architecture difference in the project combined.** That is
not sensitivity to hyperparameters; it is a 48-molecule validation split that
cannot rank configurations. (`baseline_xgb.py` already warned DILI's validation
positive rate runs at 0.20 against 0.52 in test — finding 5, again.)

> So the honest reading is not "tuning doesn't matter". It is that **on these
> datasets, single-split model selection is itself noise of the same magnitude
> as the effects being selected on** — the project's central finding arriving a
> third time, now in the hyperparameter dimension rather than the architecture
> or uncertainty ones.

**For the report:** quoting the tuned numbers as the headline would be wrong,
because they result from selecting on a split too small to select with. The
untuned, identical-hyperparameter comparison remains the fair one, and it is
now *defensible* rather than merely convenient — the matched-budget search
exists, it was run, and it changes nothing.

---

## 2.15 Step 15 — The scaling check (the turning point)

> **Finding produced:** 29.
> **Code:** [`herg_karim.py`](../src/toxdl/data/herg_karim.py),
> [`run_scaling.py`](../scripts/run_scaling.py),
> [`compare_scaling.py`](../scripts/compare_scaling.py)

### What

The same endpoint — hERG blockade — on `herg_karim`: **13,268 molecules after
standardising** against the benchmark's 641, with a fixed scaffold test split
of **2,654**.

### Why — the ambiguity no further analysis could settle

Every architecture comparison in findings 1–28 returned "cannot tell", and that
reading was ambiguous between two very different conclusions:

- these families genuinely perform alike, **or**
- **124 test molecules cannot resolve a difference that is really there.**

No further analysis of the benchmark could separate those, **because the limit
was the test set, not the statistics.**

### How — what is held identical

Identical model constructors, `TrainConfig`, batch-size rule, early stopping,
metric, bootstrap, five seeds, and the rule that the test split is fixed once
with only the train/valid boundary following the seed.

**What necessarily differs, and is reported rather than defended:** the
batch-size rule (`32 if n_train < 1000 else 128`) resolves to **128** here and
32 on benchmark hERG, because this training set crosses the threshold. Applying
the rule consistently is the point, but the two hERG experiments are not
identical in batch size. ChemBERTa keeps its 40-epoch budget, unchanged and
un-retuned, so dataset size is not confounded with training budget.

**Each family is run by a separate invocation.** Three model families in memory
at once is how a 15 GB laptop dies, and separate invocations mean a crash in
one family does not cost the other two their results. The runs CSV is appended
to, not overwritten.

### How — the split, and what it costs

The test set is filled **smallest-scaffold-group-first**, so all 2,654 test
molecules are *singleton* scaffolds while 1,173 other singletons stay in the
training pool.

This guarantees zero scaffold leakage, but it is **not** the same construction
as `admet_group`'s scaffold split, and the test set is deliberately the most
chemically isolated fifth of the data — **a hard split, not a representative
one**. One consequence is load-bearing: the 8.7-point class-balance gap (51.8%
positive in dev, 43.1% in test) is a **deterministic artefact of this selection
rule**, not a property of the dataset, whose overall rate is 50.1%.

(The 17 acyclic molecules have no Murcko scaffold, all share the empty-string
key, and therefore form one group rather than 17 singletons — so they land in
training.)

### ⚠ The safety constraint that shapes the whole experiment

**92 of the 124 benchmark hERG test molecules (74%) are inside `herg_karim`**,
and 362 of its 517 train+valid molecules. **75 of those 92 fall in
`herg_karim`'s own train+valid pool**, so a model trained here and scored on
the benchmark test set would have seen **60% of that test set during training**
and would post a spectacular, meaningless number.

So the two hERG results are **two separate experiments and are never pooled**,
and nothing trained here is ever scored there. *This is the single easiest way
to fabricate a state-of-the-art result on this endpoint by accident.*

The two datasets also **disagree** on the molecules they share: of the 92
overlapping molecules, only **81 carry the same label**. That 12% disagreement
is a second reason not to pool them, and a caveat on reading the two AUROCs as
measurements of exactly the same quantity.

### The measurement finally has resolution

| | benchmark hERG | herg_karim |
|---|---|---|
| test molecules | 124 | **2,654** (21.4×) |
| best ensemble 95% CI width | 0.1725 | **0.0280** (6.2× narrower) |
| min. detectable gap | — | 0.0287 |

Both entries are the **best ensemble's** interval on its own dataset, so the
ratio compares like with like.

> **We got this wrong once and caught it ourselves.** An earlier version paired
> benchmark hERG's *single-model* interval (0.181, finding 2) against
> herg_karim's *ensemble* interval and reported 6.5×. That overstated the
> narrowing. `compare_scaling.py` now reads both numbers from
> `family_scores.csv` and `scaling_scores.csv` rather than hard-coding either.

### Two findings, in opposite directions

| family | single AUROC | seed std | 5-seed ensemble |
|--------|--------------|----------|-----------------|
| Morgan + XGBoost | 0.8533 | 0.0015 | **0.8583** |
| Message-passing GNN | 0.8402 | 0.0066 | **0.8581** |
| ChemBERTa-2 (MLM) | 0.8153 | 0.0044 | 0.8220 |

Paired bootstrap on the ensembles, 10,000 resamples:

| pair | difference | 95% CI | p_holm | strict p_holm | verdict |
|------|-----------|--------|--------|---------------|---------|
| baseline − GNN | +0.0002 | [−0.0091, +0.0095] | 0.950 | 0.950 | **tied** |
| baseline − ChemBERTa | +0.0362 | [+0.0246, +0.0479] | **0.0006** | 0.0012 | baseline better |
| GNN − ChemBERTa | +0.0361 | [+0.0244, +0.0478] | **0.0006** | 0.0012 | GNN better |

**2 of the 3 architecture pairs separate**, and 5 of all 6 ensemble tests do.
Every verdict is the same under both multiple-testing conventions, so nothing
here depends on where the family boundary was drawn.

**1. Fingerprints and the GNN are genuinely equivalent — a positive result, not
an absence of one.** The difference is 0.0002 with an interval of width 0.019.
That interval **excludes the benchmark's apparent 0.052 gap entirely**. So
finding 2's hERG number was noise, and the correct conclusion is *equivalence,
established rather than assumed*. **This is the strongest claim the project
makes about architectures.**

**2. ChemBERTa-2 is genuinely worse, by about 0.036.** It loses to both other
families in 5 of 5 seeds for both contrasts, 13 of 15 per-seed tests survive
Holm, and the ensemble contrast lands at p_holm = 0.0006. On the benchmark this
gap existed but could not be resolved (finding 24: 0 of 4 checkpoint tests
survived). At 2,654 molecules it is unambiguous. **A 3.4M-parameter transformer
pretrained on 77M molecules is beaten by Morgan fingerprints and gradient
boosting on 9,287 training examples.**

### The ensembling asymmetry, which is new

Ensembling five seeds moves the GNN **+0.0179** (0.8402 → 0.8581) and the
baseline only **+0.0050** (0.8533 → 0.8583). **That is the whole gap.** The
single GNN loses to the baseline in 3 of 5 seeds after correction; the
*ensembled* GNN ties it exactly. The GNN's seed std is 4.4× the baseline's, so
it has far more variance for ensembling to remove — the variance decomposition
of findings 9–11 showing up as a *performance* effect rather than an
uncertainty one.

> **Reporting a single-seed GNN here would have produced the wrong conclusion**,
> and the 5-seed protocol is what prevents it.

### Why this changes the report's conclusion

The project's thesis was "these benchmarks cannot resolve what they are used to
claim" — true, well-evidenced, and purely negative. This finding converts it
into something sharper:

> **When you give the same endpoint enough test molecules, two of the three
> families separate decisively and the third comparison resolves to a genuine
> tie. The benchmark's silence was a measurement failure, and here is the
> measurement that proves it — on the same endpoint, with the same code,
> changing only the number of molecules.**

---

## 2.16 Step 16 — Abstention at scale

> **Finding produced:** 30.
> **Code:** [`uncertainty_scaling.py`](../scripts/uncertainty_scaling.py)

### What

The same treatment for the uncertainty half of the project, which needed it
more — nAURC was the project's own invented metric and its null distribution
was embarrassingly wide.

### The chance bar collapses, exactly as it should

| | benchmark (96 molecules) | herg_karim (2,654) |
|---|---|---|
| random-ordering nAURC, 5th–95th pct | 0.70 – 1.30 | **0.934 – 1.066** |

The range is the envelope over all 8 panels (4 ensembles × 2 risk variants):
the 5th percentile runs 0.9341–0.9453 and the 95th runs 1.0520–1.0659.

A **27.6× larger test set narrows the null by about 4.6×**, against the 5.3×
that 1/√n predicts. **The metric is now usable at face value.**

### Confidence beats disagreement again, and now decisively

Across 4 ensembles × 2 risk variants, **plain confidence is the single best
signal in 8 of 8 panels.** Over 80 pre-specified pairwise contests, 66 are
significant uncorrected and **57 survive Holm**. Confidence versus ensemble
disagreement specifically: **8 of 8**, 5 surviving correction.

| contest (error01, baseline ensemble) | nAURC difference | 95% CI | survives Holm |
|---|---|---|---|
| confidence − disagreement | **−0.084** | [−0.112, −0.056] | yes |
| confidence − mutual information | **−0.196** | [−0.244, −0.145] | yes |
| confidence − distance to train | **−0.420** | [−0.505, −0.337] | yes |
| confidence − aleatoric | −0.001 | [−0.004, +0.002] | no |

> The proposal expected member disagreement to be the useful signal. On 124
> molecules that expectation merely *failed to be confirmed*; here it is
> **refuted**.

**Confidence and aleatoric are statistically indistinguishable, and that is
arithmetic, not coincidence.** For a Bernoulli ensemble the aleatoric term is
`mean_m[p_m(1−p_m)]` and confidence is a function of `|p̄ − 0.5|`. For a single
model these are exactly monotone-equivalent, so they **must** give the same
ranking; across an ensemble they differ only by member spread. The gap between
them *is* the epistemic part, and it is ≤0.03 nAURC. Reporting them as two
independent findings would be double-counting one quantity.

**`distance_to_train` finally resolves as a real but weak signal** — 0.811
against a 0.936 bar. On the benchmark it could not be distinguished from noise.
It is genuinely informative *and* beaten by the model's own probability by a
wide margin, which is the useful statement: **you do not need a
domain-applicability model, the classifier already knows.**

### Abstention delivers, and more than the benchmark suggested

Morgan + XGBoost ensemble, ordering by confidence:

| | full coverage | 50% coverage |
|---|---|---|
| error rate | 0.2272 | **0.0980** (−57%) |
| AUROC | 0.8583 | **0.9365** |
| positive rate of retained set | 0.4307 | 0.4506 |

### ⚠ The correction: finding 12's trap does not generalise

Finding 12 reported that selective AUROC *falls* under abstention while the
error rate improves, and the project turned that into a lesson — *report the
error rate, not the AUROC*. **That lesson was over-generalised from one
pathological test set.**

- On **benchmark hERG** — 74% positive, 124 molecules — abstention strips out
  the negatives: the retained set goes to 100% positive and AUROC is
  **undefined below 34% coverage**, bouncing between 0.64 and 0.81 above it.
- On **herg_karim** — 43% positive, 2,654 molecules — the retained positive
  rate moves only 0.431 → 0.451 and AUROC **rises monotonically** to 0.937.

So the honest statement is narrower and more useful:

> **Selective AUROC is unreliable when abstention distorts class balance, which
> happens when the test set is small and imbalanced.** Reporting error rate and
> retained composition alongside it remains right; "AUROC is the wrong metric
> for abstention" is not.

### Cross-family ensembling is the one thing that beats every single family

| ensemble | members | AUROC | Brier | ECE |
|---|---|---|---|---|
| **all three families** | **15** | **0.8655** | **0.1479** | **0.0243** |
| Morgan + XGBoost | 5 | 0.8583 | 0.1537 | 0.0269 |
| message-passing GNN | 5 | 0.8581 | 0.1544 | 0.0635 |
| ChemBERTa-2 | 5 | 0.8220 | 0.1892 | 0.1155 |

Pooling three inductive biases beats the best single family on all three
measures at once. **Tested, not asserted** — a 0.007 margin is a quarter of the
marginal detection floor, so only a paired bootstrap can speak to it:

| contrast | difference | 95% CI | p_holm | strict p_holm |
|---|---|---|---|---|
| all-families − Morgan+XGBoost | +0.0073 | [+0.0011, +0.0136] | **0.0312** | 0.0468 |
| all-families − GNN | +0.0074 | [+0.0013, +0.0135] | **0.0312** | 0.0468 |
| all-families − ChemBERTa-2 | +0.0435 | [+0.0362, +0.0509] | 0.0006 | 0.0012 |

All three survive under both conventions, but **the two that matter do so only
just**: p_holm 0.031 rising to 0.047 against a 0.05 threshold, with lower
bounds of 0.001. The honest statement is *a small, real, and marginally
resolvable gain*, not a comfortable one. It should be reported with the
interval attached rather than as "ensembling wins".

With that caveat, this replicates finding 11's cross-family rescue on a test
set that can actually see it, and it is **the project's one *actionable*
recommendation**: if you want a better hERG model, the evidence favours
averaging three families over picking one. Note that this is also the **only**
contrast in the entire project where adding ChemBERTa-2 helps, despite it being
the worst family on its own.

**ChemBERTa-2 is also by far the worst calibrated** — ECE 0.1155, 4.3× the
baseline's 0.0269. It loses on accuracy *and* on knowing when it is wrong,
which strengthens finding 29 rather than merely restating it.

---

## 2.17 Step 17 — A temperature actually fitted

> **Finding produced:** 31.
> **Code:** [`fit_temperature.py`](../scripts/fit_temperature.py)

### What

T fitted per model by minimising validation NLL on each seed's own
~1,327-molecule validation split.

### Why

`herg_karim` stores validation predictions for all three families, so the last
standing objection to findings 9, 25 and 30 — *"your confidence numbers come
from uncalibrated models"* — can be answered with a real calibration instead of
an argument.

### Results

| family | fitted T | test ECE before → after | test NLL | verdict |
|---|---|---|---|---|
| ChemBERTa-2 | 1.83 | 0.1338 → **0.0565** | −0.148 | much better |
| message-passing GNN | 1.80 | 0.1195 → **0.0604** | −0.182 | much better |
| Morgan + XGBoost | 0.87 | 0.0381 → **0.0582** | +0.013 | **worse** |

No fit hit a search boundary, and no prediction saturated.

**Both neural families are badly over-confident and temperature fixes most of
it.** T ≈ 1.8 means their logits need softening by nearly half; ECE more than
halves. The conventional result.

**The gradient-boosted baseline is the interesting case: calibration makes it
worse.** It starts the best calibrated of the three (ECE 0.038), the fit returns
T = 0.87 — *sharpening* — and test ECE degrades to 0.058. The cause is the same
validation-to-test transfer gap finding 26 measured for σ: **there is nothing
left to correct, so the fit chases validation-split noise and exports it to the
test set.** It is also mildly optimistic by construction, since XGBoost used
that split for early stopping.

> **A calibration step is not free, and applying it reflexively to an
> already-calibrated model costs accuracy of belief.**

### The invariance proof holds exactly — and the first check was wrong

Measured across all 15 fits: **max |ΔnAURC| = 0.000e+00. PASS.**

The first run reported a failure of 9.8e-03, **and the failure was in the
check.** `to_logit` clips probabilities at 1e-6, and **clipping is not
order-preserving** — it collapses everything below the floor onto one value.
The test compared raw probabilities (2,647 distinct for the GNN) against
round-tripped ones (2,603 distinct), so the extra ties were broken at random and
the ordering appeared to move. The GNN puts **6.1%** of its predictions at the
clip in the worst seed; XGBoost puts **0%** — and XGBoost was the family that
passed. Comparing like with like gives exact zeros everywhere.

> **A numerical guard applied asymmetrically will manufacture an effect of the
> same size as the effects this project is trying to measure.** It is the
> fourth time in this project a result turned out to be an artefact of the
> measurement rather than the model.

### What this check does and does not establish

It is **close to tautological by construction**: with the risk vector held
fixed, a strictly monotone transform produces an identical argsort, so nAURC
*cannot* move unless float arithmetic collapses distinct values into ties. The
only failure mode it can detect is exactly that — which is a real one, and the
one it caught — so it is not vacuous, but it is not independent evidence either.

Two scope limits follow. The risk variant is irrelevant (brier passes
identically, because the invariance comes from the *ordering*). And the brier
result depends on the **frozen ruler** — risk measured from the *uncalibrated*
ensemble:

| ruler | error01 | brier |
|---|---|---|
| frozen (as reported) | 0.000e+00 | 0.000e+00 |
| recomputed from the calibrated probability | 0.000e+00 | **4.395e-02** |

So the honest statement is narrower than "scaling changes nothing" and still
real: **under temperature scaling the ranking is untouched, and `error01`
selective performance is untouched even when the ruler moves**, because a
monotone transform about 0.5 cannot flip a thresholded decision. Brier-based
selective risk *does* move, by about the size of the effects this project
measures elsewhere — which is what a user of a calibrated model would actually
see.

### Confidence still wins after a real calibration

| family | risk | nAURC(confidence) − nAURC(disagreement) | 95% CI | survives Holm |
|---|---|---|---|---|
| Morgan+XGBoost | error01 | −0.0616 | [−0.0857, −0.0377] | yes |
| GNN | error01 | −0.0756 | [−0.1046, −0.0472] | yes |
| ChemBERTa-2 | error01 | −0.0685 | [−0.1004, −0.0370] | yes |

**6 of 6 contests, all 6 surviving correction.** And the direction of the
calibration effect is itself informative: calibrating **hurts** disagreement on
the neural families (epistemic_var +0.04 to +0.06 nAURC, mutual information
+0.09 to +0.14) while barely moving confidence (+0.001 to +0.003). **Softening
over-confident members pulls them together, which destroys exactly the
member-spread signal disagreement depends on.** Confidence is near-invariant for
an ensemble too, not just provably invariant for a single model.

---

## 2.18 Step 18 — The replication

> **Finding produced:** 32.
> **Code:** [`compare_highpower.py`](../scripts/compare_highpower.py),
> `HIGH_POWER_TASKS` in [`tdc_loader.py`](../src/toxdl/data/tdc_loader.py)

### What

The same comparison on `cyp2d6_veith`, `cyp3a4_veith` and `cyp2c9_veith`.

### Why

The strongest objection to finding 29 is that it rests on **one endpoint and
one dataset we went and fetched ourselves**: *you found a dataset where your
story works.* This closes it, and the answer was sitting inside the benchmark
group the project has used since day one.

`admet_group` has 22 tasks. This project picked four, including the **two
smallest in the entire group**. Three tasks in the same group carry 2,413–2,620
test molecules each, on canonical splits with published leaderboards, requiring
nothing to be imported and nothing to be guarded against.

| task | test | baseline | GNN | ChemBERTa-2 | **all three pooled** |
|------|-----:|---------:|----:|------------:|---------------------:|
| cyp3a4 | 2,463 | 0.8994 | 0.9050 | 0.8747 | **0.9069** |
| cyp2c9 | 2,413 | 0.8938 | 0.8917 | 0.8786 | **0.8999** |
| cyp2d6 | 2,620 | 0.8765 | 0.8872 | 0.8609 | **0.8958** |

**These are CYP450 inhibition — a drug–drug-interaction safety endpoint, not
toxicity.** That is a real difference, it is why they live in
`HIGH_POWER_TASKS`, and they are never pooled into the four-task headline. It
also makes the replication *harder*: three different proteins, a different kind
of assay. **A result that survives that is about molecular property prediction,
not about one target.**

### The verdict (paired bootstrap, 10,000 resamples, Holm over 9 tests)

**1. Fingerprints and the GNN tie on 3 of 3 tasks.** Not one contrast resolves:
cyp2d6 −0.0107 [−0.0221, +0.0011], cyp3a4 −0.0056 [−0.0126, +0.0014], cyp2c9
+0.0021 [−0.0057, +0.0101]. Three independent endpoints, each with the power to
detect a 0.03 gap, all saying what finding 29 said. **The GNN is nominally
ahead on two of them, so this is not the baseline quietly winning — it is a
genuine tie.**

**2. ChemBERTa-2 is resolvably worse in 5 of 6 contrasts.** It loses to the GNN
on all three tasks and to the baseline on two. The single exception is cyp2d6
baseline-vs-ChemBERTa (+0.0155, CI [−0.0004, +0.0317]) — the interval grazes
zero, and on that task the baseline is itself the weaker of the two
non-transformer families, so the comparison it fails is the easier one.

**3. Cross-family ensembling is no longer marginal.** On `herg_karim` it
cleared at p_holm = 0.031 (0.047 pooled). Here it beats the fingerprint baseline
on **all three** tasks (p_holm 0.0018, 0.0104, 0.0372) and 7 of 9 contrasts
overall.

### What this does to the project's claims

| claim | evidence before | evidence now |
|---|---|---|
| fingerprints ≈ GNN | 1 endpoint, imported dataset | **4 endpoints, 3 canonical** |
| ChemBERTa-2 is worse | 2 contrasts | **7 of 8 contrasts** |
| pool families, don't pick one | marginal, p = 0.031 | **4 endpoints, 10 of 12 contrasts** |

> The four-task null result is now **bracketed on both sides**: it is not that
> these architectures cannot be told apart, it is that 96–132 molecules cannot
> tell them apart. Given enough test molecules the ordering is stable,
> repeatable across unrelated endpoints, and the same every time.

### Three qualifications, so that table is not read as stronger than it is

1. **Only `herg_karim` supports a positive equivalence claim.** Its
   baseline-vs-GNN interval is narrow enough to exclude a meaningful gap; the
   three CYP ties are ordinary non-significant results (p_holm 0.229, 0.251,
   0.597) with intervals of width 0.014–0.023, so they are *consistent with*
   equivalence rather than *evidence for* it.
2. **The equivalence is between the 5-seed ensembles, not between the
   architectures.** Single models disagree — the baseline beats the GNN in 5 of
   5 seeds, by 0.0036 to 0.0192, and 3 of those 5 per-seed tests survive Holm —
   and the paired bootstrap resamples *molecules* while conditioning on those
   five trained models, so its margin (0.0095) is narrower than the GNN's own
   seed-to-seed spread (std 0.0066, single-seed AUROC 0.833–0.849). **Training
   randomness is not inside the interval.**
3. **One of the 12 pooling contrasts is convention-dependent.** cyp2c9
   all-families vs baseline survives at p_holm 0.0372 under split-by-question
   families and fails at 0.0868 with all 18 tests pooled. Under the stricter
   reading the count is 9 of 12. **Both readings are in
   `highpower_paired.csv`.**

### Two caveats, neither load-bearing

**Canonicalisation reveals a little leakage in TDC's own splits.** Measured
against the pooled train+valid set: cyp2c9 3 molecules (0.12% of test), cyp2d6
2 (0.08%), cyp3a4 1 (0.04%). Benchmark hERG has the same problem and is
proportionally the worst of all of them at **0.81%**. These are molecules whose
raw SMILES differ but canonicalise to the same structure. The protocol was left
unchanged rather than silently tightened for the new tasks only, since every
family sees the identical contaminated molecules and the paired comparison is
unaffected in direction.

**One test molecule per task exceeds ChemBERTa's 192-token limit** and is
truncated, against zero on all four original tasks. At 1 in ~2,500 this cannot
move an AUROC, but it means the identical-input-set invariant is violated by one
molecule per task — **worth stating rather than discovering later**.

---

## 2.19 Step 19 — Making the write-up checkable

> **Code:** [`verify_findings.py`](../scripts/verify_findings.py),
> [`audit_poster.py`](../scripts/audit_poster.py),
> [`build_poster.py`](../scripts/build_poster.py)

### Why this exists

Over the project, a recurring class of error appeared: **a number typed into
prose or a table that disagrees with the CSV that produced it.** Examples
caught: a stale `p_holm` from when a family had 3 tests instead of 6; "74% of
that test set" where the right figure was 60%; "9 of 11 contrasts" where it was
10 of 12; a chance-bar range that paired the minimum 5th percentile with the
minimum 95th from a *different* panel; "21 of 75 signal scores" where no subset
of the data has 75 rows at all.

Prose does not fail loudly. So the fix is not care, it is **machinery**.

### `verify_findings.py` — 84 checks

Reads `results/*.csv` and asserts that every quoted number in `FINDINGS.md` and
`README.md` still matches. It also reads the **prose**, asserting that live
p-values appear and retired numbers do *not* (e.g. `"9 of 11 contrasts"`,
`"0.934 – 1.05 |"`, `"74% of that test set"`, `"6.5× narrower"`). Exits 1 on any
drift.

Current status: **84 of 84 checks pass.**

### `audit_poster.py` — 59 numbers, all traced

Pulls **every numeric token** out of the built poster and requires each to match
either a CSV-derived value or an entry in a `CONSTANTS` table with a stated
source. **Silence is a failure** — an unaccounted number exits non-zero.

Current status: **59 numbers accounted for**, all traced to the data or a named
source.

### `build_poster.py`

Generates `results/poster_a1.pptx` from the faculty template, keeping the slide
master and rebuilding the body. A few things worth knowing if asked:

- **A1 portrait** = 594 × 841 mm = 23.3854 × 33.1094 inches.
- **Columns are deliberately uneven** (7.60" / 13.20"), because a figure's
  printed label size is set by its placed width: at 13.2" the `_a1` figures give
  ~15 pt axis labels; at 10.4" only 11 pt.
- Card heights are computed from **real glyph advances** measured with PIL
  against the actual font file, and a line box is **1.125 em** for Arial (ascent
  + descent), not 1.0. An earlier estimator assumed 0.50 em average character
  width and a 1.0 em line box, and rendered the word "time" outside its own
  background.
- Arial ↔ Liberation Sans are metric-compatible, which is what makes a
  LibreOffice render a trustworthy visual check. Calibri is not substituted
  metric-compatibly, which is why the poster uses Arial.
- The left column raises `SystemExit` if it passes the page bottom, rather than
  silently overflowing.

---

# Part 3 — The whole thing as one argument

## The spine

```
124 test molecules
      ↓
finding 1: the leaderboard fits inside one error bar
      ↓
findings 2-7, 21, 24, 28: nothing resolves, and it is not
     under-powered testing, not tuning, not a missing third architecture
      ↓
  ╔═══ the ambiguity ═══════════════════════════════════════════╗
  ║ are they alike, or is the benchmark blind?                  ║
  ╚═════════════════════════════════════════════════════════════╝
      ↓                                            ↓
 2,654 molecules (finding 29)              3 CYP tasks (finding 32)
      ↓                                            ↓
 fingerprints ≈ GNN (±0.009)                tie 3 of 3
 ChemBERTa worse by 0.036                   worse in 5 of 6
      ↓
  THE BENCHMARK WAS BLIND. Demonstrated, not argued.
```

```
"no architecture wins" → so what is worth doing?
      ↓
abstention (finding 8): −40% to −76% error at half coverage
      ↓
which signal? the proposal said disagreement
      ↓
finding 9: confidence wins 18/18 → 32/36 → 8/8 at scale → 6/6 after calibration
finding 10: because epistemic is only 2-28% of total variance
finding 11: because seeds disagree about nothing; families disagree informatively
finding 25: and disagreement was also badly *scaled* — fixing that still loses
finding 30: at scale, confidence ≈ aleatoric (arithmetically), and both beat
            disagreement, mutual information and distance-to-train
      ↓
  THE CHEAPEST SIGNAL WINS. One model's own probability.
```

## Five things that reversed under a control

This is the project's real methodological contribution, and it is worth
presenting as such:

| finding | what it looked like | what it was |
|---|---|---|
| 18 → 19 | multi-task wins hERG 5/5 seeds | the *data difference* from the leakage guard; 1/5 under a matched control |
| 20, 22 → 27 | cross-family ensembling improves the disagreement signal | right in sign, unresolvable under a valid paired test |
| 12 → 30 | AUROC is the wrong metric for abstention | only when the test set is small and imbalanced |
| 24 (naive) | 0 of 69 uncertainty results survive correction | the bootstrap resolution floor; 52 of 71 at 10× resamples |
| 25, 31 (first runs) | temperature changes the ranking | float saturation and an asymmetric clip, both in the *check* |

**Four of the five were artefacts of the measurement, not the model.** That is
the sentence to have ready.

## What we claim, and what we do not

**We claim:**
- The four-task benchmark comparison cannot resolve architecture differences,
  and this is a property of the test sets, demonstrated by scaling.
- Morgan fingerprints and a message-passing GNN are equivalent as 5-seed
  ensembles on hERG to within ±0.009, and tie on three CYP endpoints.
- ChemBERTa-2 (MLM) is resolvably worse on 7 of 8 contrasts across four
  high-resolution endpoints, and is the worst calibrated.
- Pooling the three families beats each one, on 4 endpoints and 10 of 12
  contrasts (9 of 12 under the stricter convention).
- A model's own predicted probability is a better trust signal than ensemble
  disagreement, mutual information, or distance-to-train.
- Abstention is worth more than architecture choice on these tasks.
- A Gaussian likelihood head gives regression a working trust signal for 129
  parameters and no measurable accuracy cost.
- Calibration fixes the *ordering*-irrelevant part and does not transfer its
  *magnitude* to genuinely new chemistry.

**We do not claim:**
- That architectures are equivalent *in general* — only these three, as
  ensembles, on these endpoints.
- That single models are equivalent. They are not; the ensemble is.
- That ChemBERTa-2 is a bad model — MTR has the project's single best hERG
  score, and we report it.
- That multi-task learning does not work — that it did not work *here*, with
  21 multiply-labelled molecules.
- That tuning is pointless — that single-split selection on 48 validation
  molecules is noise.
- That our hERG numbers are comparable to the TDC leaderboard (we score 124,
  it scores 132).
- That `herg_karim` and benchmark hERG measure exactly the same thing (they
  disagree on 11 of 92 shared molecules).

---

# Part 4 — Every file, one line each

## `src/toxdl/data/`

| file | what it does | the one thing to remember |
|---|---|---|
| `tdc_loader.py` | the single door into TDC data; `TaskSpec`, `TASKS`, `HIGH_POWER_TASKS` | `higher_is_better` lives here and only here |
| `standardize.py` | canonicalise, de-salt, deduplicate, report | found 2 defects in the official hERG benchmark |
| `featurize.py` | count Morgan (r=2, 2048) + 12 descriptors | the baseline is deliberately strong |
| `graphs.py` | SMILES → PyG `Data` | no stereochemistry — a stated handicap |
| `tokens.py` | SMILES → padded token batches that quack like graph batches | lets ChemBERTa use the *same* training loop |
| `multitask.py` | pooled four-task set + the cross-task leakage guard | 296 molecules sit in one task's train and another's test |
| `herg_karim.py` | the 13,268-molecule scaling set and its fixed scaffold split | 92 of 124 benchmark test molecules live in here |

## `src/toxdl/models/`

| file | what it does | the one thing to remember |
|---|---|---|
| `baseline_xgb.py` | Morgan + XGBoost | returns `best_iteration`, which is how finding 5 was found |
| `gnn.py` | `GraphEncoder` + `task_head` + `MoleculeGNN` | GINE because sum-aggregation can count |
| `chemberta.py` | ChemBERTa-2 fine-tuning | masked mean pooling, not `[CLS]`; MLM not MTR |
| `multitask.py` | shared encoder, four heads | *imports* `GraphEncoder`, so the architecture cannot drift |

## `src/toxdl/train/`

| file | what it does | the one thing to remember |
|---|---|---|
| `loop.py` | one model-agnostic training loop + `gaussian_nll` | early stopping on the validation **metric**, not the loss |
| `multitask_loop.py` | masked four-task loss, combined-skill stopping | one stopping decision for four tasks is itself a cost |
| `seeding.py` | reproducibility across Python, NumPy, torch | 5 seeds is the TDC protocol and the ensemble |

## `src/toxdl/eval/`

| file | what it does | the one thing to remember |
|---|---|---|
| `metrics.py` | AUROC/MAE, bootstrap CI, paired bootstrap, min detectable gap | the paired bootstrap is the whole statistical argument |
| `correction.py` | `two_sided_p`, `holm`, `resolution_floor` | `2/n_boot` is a floor, and ignoring it fabricates a null result |
| `uncertainty.py` | variance decomposition, MI, confidence, Tanimoto distance | `total = aleatoric + epistemic` is asserted, not assumed |
| `selective.py` | risk–coverage, AURC, nAURC, ECE, chance bar, paired AURC bootstrap | nAURC is meaningless without the oracle and the chance bar |

## `src/toxdl/utils/`

| file | what it does |
|---|---|
| `results.py` | the single results store; per-molecule predictions keyed on canonical SMILES, joined not assumed |

## `scripts/` — the 25 entry points

**Training runs**
- `run_baseline.py` — fingerprint baseline, all tasks × all seeds
- `run_gnn.py` — single-task GNN; `--head gaussian`, `--leak-filtered`
- `run_multitask.py` — shared-encoder GNN
- `run_chemberta.py` — ChemBERTa-2; `--checkpoint mtr`
- `run_scaling.py` — the three families on `herg_karim`, one `--families` per process
- `tune.py` / `run_tuned.py` — matched-budget search and its winners on test

**Analysis (train nothing, read `results/preds/`)**
- `compare_models.py` — two families, paired + ensembles + figure
- `compare_families.py` — three families; asserts it reproduces the two-family numbers
- `compare_multitask.py` — multi-task vs single-task and vs the matched control
- `compare_ensemble_signals.py` — the valid ensemble-vs-ensemble test (finding 27)
- `compare_scaling.py` — the architecture verdict at 2,654 molecules
- `compare_highpower.py` — does it replicate on the three CYP tasks
- `run_uncertainty.py` — **the main experiment**; selective prediction on all four tasks
- `uncertainty_scaling.py` — abstention at 2,654 molecules
- `multiple_testing.py` — Holm over every claim
- `temperature_sensitivity.py` — the T sweep
- `fit_temperature.py` — a real fitted T on held-out data
- `recalibrate_sigma.py` — LD50's error bars, fitted on validation
- `explore_data.py` — first-look dataset statistics

**Output and verification**
- `figure_scaling.py` — the scaling figures, report and poster variants (`--font-scale`, `--suffix`)
- `build_report.py` — the PDF
- `build_poster.py` — the A1 poster from the faculty template
- `verify_findings.py` — **84 checks**; exits 1 on any drift
- `audit_poster.py` — every number on the poster must trace to a source

---

# Part 5 — Numbers to have in your head

**If you remember ten numbers, remember these:**

| number | what it is |
|---|---|
| **124 / 96** | hERG / DILI test-set sizes — the two smallest in `admet_group` |
| **0.181 vs 0.142** | one model's hERG CI width vs the entire published leaderboard spread |
| **2,654** | herg_karim test molecules — 21.4× the benchmark |
| **0.1725 → 0.0280** | best-ensemble CI width, benchmark → scale (6.2× narrower) |
| **+0.0002, ±0.009** | fingerprints − GNN at scale: a measured tie |
| **0.036, p = 0.0006** | ChemBERTa-2's deficit at scale |
| **18 of 18 → 8 of 8** | confidence beats disagreement, benchmark → at scale |
| **−57%** | error reduction at 50% coverage on 2,654 molecules |
| **0.8655 vs 0.8583** | three families pooled vs the best single family |
| **129 / 239,105** | the Gaussian head's parameter cost |

**Model sizes:** GNN 239,105 · multi-task 338,180 (vs 4 × 239,105 = 956,420) ·
ChemBERTa-2 3,329,009 of which 3,279,600 pretrained (14× the GNN).

**Dataset sizes after cleaning:** hERG 453/64/124 · DILI 324/54/96 ·
Ames 5,076/726/1,453 · LD50 5,148/728/1,466 · herg_karim 9,287/1,327/2,654 ·
cyp2d6 2,620 test · cyp3a4 2,463 test · cyp2c9 2,413 test.

**Protocol:** 5 seeds · paired bootstrap 10,000 resamples (2,000 for the model
comparisons) · Holm–Bonferroni · α = 0.05.

---

# Part 6 — Known soft spots (be the first to say them)

Anything a reviewer could raise, we would rather raise first. In rough order of
how likely you are to be asked:

1. **`herg_karim` is a dataset we fetched ourselves, and its split is our own.**
   Mitigated by finding 32 (three canonical benchmark tasks replicate it), and
   the split rule and its class-balance artefact are both documented. But the
   split is *harder than representative* — singleton scaffolds only — and we say
   so.
2. **The equivalence claim is about 5-seed ensembles, not architectures.**
   Single models differ (baseline beats GNN 5/5 seeds at scale). The paired
   bootstrap conditions on the five trained models, so training randomness is
   not inside the interval.
3. **One pooling conclusion flips with the multiple-testing convention**
   (cyp2c9, 0.0372 → 0.0868). Both readings are in the CSV, and we name it.
4. **The learning-rate asymmetry.** ChemBERTa's backbone trains at 3e-5 and the
   GNN at 1e-3. Necessary (1e-3 destroys pretrained weights), and still an
   asymmetry.
5. **Batch size differs between the two hERG experiments** (32 vs 128), because
   the rule's threshold sits between them. The rule was applied consistently;
   the experiments are not identical.
6. **The GNN sees no stereochemistry** while fingerprints and tokens do.
7. **Our hERG scores are on 124 molecules, the leaderboard's on 132.** Not
   directly comparable, and we report both labelled.
8. **TDC's own splits carry a little canonicalisation leakage** (0.04–0.81% of
   test). Left unchanged rather than silently tightened, because every family
   sees the identical contaminated molecules.
9. **Holm is conservative under heavy dependence.** Some of the hERG contests
   that dropped out of finding 9 may be real effects 124 molecules cannot
   confirm.
10. **The invariance check is near-tautological.** It can only detect float/clip
    asymmetry — which is a real failure mode and the one it caught, but it is
    not independent evidence.
11. **ECE on 96 molecules is noisy** — 10 bins of ~10 molecules each, so a bin's
    accuracy moves in steps of 0.1.
12. **`fusion.py` (graph + text joint model) was in the milestone plan and does
    not exist.** Given findings 21–23 and 29, fusing the *worst* family with the
    GNN is unlikely to help — it is reported as a **reasoned omission**, not
    quietly dropped.
13. **k-fold CV inside `train_val` for DILI and hERG is still open**, and
    finding 28 raised the stakes on it (DILI's validation score moves 0.182
    across configurations on a 48-molecule split). Lower priority now, because
    finding 29 answers the underlying question directly.
14. **Fitted temperature on the four benchmark tasks is still open** — it needs
    one re-run of the three classification families with `split="valid"` saving
    switched on.
15. **A cosmetic inconsistency:** the comment in `tdc_loader.py` quotes the CYP
    test sizes as 2,419–2,626 (raw TDC counts) while the README and FINDINGS
    quote 2,413–2,620 (after standardisation). Same thing, two stages; worth
    harmonising.
