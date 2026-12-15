# Q&A — *Knowing when to trust a toxicity model*

Questions people will ask at the poster session, and answers you can say out
loud. Companion to [`STUDY_GUIDE.md`](STUDY_GUIDE.md).

**How to use this.** Each answer has a **short version** (one or two sentences —
say this first) and then the backing. Most visitors want the short version. The
backing is for the ones who push.

**Three rules for the session itself:**

1. If you do not know, say "I don't know, let me check" and write the question
   down. The poster is 60% of the grade and the rebuttal is part of it —
   recorded questions are worth more than improvised answers.
2. Never defend a number you have not checked. Point at the CSV.
3. If someone finds a real problem, say so plainly and thank them. Several of
   this project's best findings came from exactly that.

---

## Contents

- [A. Basic questions — nobody should feel bad asking](#a-basic-questions--nobody-should-feel-bad-asking)
- [B. Chemistry and data](#b-chemistry-and-data)
- [C. Models and architecture](#c-models-and-architecture)
- [D. Statistics — the hard ones](#d-statistics--the-hard-ones)
- [E. Uncertainty and abstention](#e-uncertainty-and-abstention)
- [F. Hostile and sceptical questions](#f-hostile-and-sceptical-questions)
- [G. "Why didn't you just…"](#g-why-didnt-you-just)
- [H. What's next / limitations](#h-whats-next--limitations)
- [I. Questions you should ask yourself first](#i-questions-you-should-ask-yourself-first)
- [J. If you only memorise one page](#j-if-you-only-memorise-one-page)

---

# A. Basic questions — nobody should feel bad asking

### A1. What is toxicity prediction for?

**Short:** Drug safety screening. You have thousands of candidate molecules and
you want to throw away the dangerous ones *before* they reach a human, an
animal test, or an expensive trial.

**More:** The four endpoints are hERG (blocks a cardiac ion channel → fatal
arrhythmia), Ames (mutagenicity → likely carcinogen), DILI (drug-induced liver
injury → the most common reason approved drugs get withdrawn), and LD50 (acute
toxicity dose). The whole value of the work is in *rejecting* molecules. That
is why most of the project is about when **not** to trust a prediction rather
than about squeezing out accuracy.

### A2. What is a SMILES string?

**Short:** A molecule written as text. `CCO` is ethanol, `c1ccccc1` is benzene.
It is the standard interchange format and the input to all three of our models.

**The catch:** one molecule has many valid SMILES — `OCC` and `CCO` are both
ethanol. So we **canonicalise** every molecule with RDKit, which emits one
deterministic string per structure. That single step found two defects in TDC's
official hERG benchmark.

### A3. What is a molecular fingerprint?

**Short:** For every atom, look at its neighbourhood out to two bonds, hash that
substructure to a number, and set an entry in a 2048-long vector. The vector
says which substructures are present and how many times.

Ours are **count-based** (how many), not binary (whether), because tree models
can split on a count and counts carry strictly more information.

### A4. What is a graph neural network, in one sentence?

**Short:** Atoms are nodes, bonds are edges; each atom repeatedly updates its
own vector by mixing in messages from its bonded neighbours, and after a few
rounds you pool all the atom vectors into one vector for the molecule.

Ours does 3 rounds, so each atom "knows about" chemistry up to 3 bonds away.

### A5. What is AUROC and why 0.5?

**Short:** The probability that a randomly chosen toxic molecule is scored
higher than a randomly chosen safe one. Random guessing gives 0.5; perfect
ordering gives 1.0.

It is **rank-based**, so it is completely insensitive to calibration — multiply
every probability by 0.3 and AUROC does not move. That is exactly why we also
report Brier and ECE.

### A6. Why five seeds?

**Short:** It is TDC's prescribed protocol, and because TDC fixes the test set,
the five runs are five models scored on *identical* molecules — so averaging
them is a legitimate 5-member ensemble at zero extra cost.

That ensemble is the object every uncertainty finding is about.

### A7. What is an ensemble and why does it help?

**Short:** Train the same model five times with different random seeds and
average the predictions. The errors are partly independent, so averaging
cancels some of them. It improved accuracy in 8 of 8 task-model combinations.

The **spread** between members is also a candidate uncertainty estimate — which
is what our proposal bet on, and what turned out to be the worst of the signals
we tested.

### A8. What does "the model abstains" mean?

**Short:** The model is allowed to say "I don't know" on the molecules it is
least sure about. You sort by confidence, keep the most confident 50%, and
measure the error only on those.

That is **selective prediction**, and it answers the question a chemist actually
asks: *if I let you decline the hard cases, how much better are you on the ones
you keep, and how many do I lose?*

### A9. So… did deep learning win?

**Short:** No, and more interestingly, on the standard benchmarks you *cannot
tell*. We then built a test set big enough to tell, and the answer is that
fingerprints and the GNN are genuinely equivalent while the pretrained
transformer is genuinely worse.

### A10. What is your single most important result?

**Short:** That the standard benchmarks cannot resolve the comparison they are
used to make — and we proved it rather than asserted it, by running the same
endpoint with 21× the test molecules and watching two of three comparisons
resolve immediately.

The second most important: the decision of **whether to answer** matters more
than the choice of model.

### A11. What's a p-value, here?

**Short:** The fraction of bootstrap resamples in which the result goes the
*other* way, doubled. If model A beats model B in 9,900 of 10,000 resampled
test sets, p = 2 × 0.01 = 0.02.

**Important limitation we state:** it cannot go below `2/n_boot`. At 10,000
resamples the smallest reportable p is 0.0002. Ignoring that floor once gave us
a completely fake null result — see D6.

### A12. Why does the poster have a section called "What nearly went wrong"?

**Short:** Because four of the five times a result reversed in this project, it
was an artefact of the *measurement*, not the model — and those are the most
transferable things we learned.

---

# B. Chemistry and data

### B1. Why these four tasks?

They are the headline safety endpoints, and they span both task types
(3 classification + 1 regression). hERG and DILI happen to be **the two
smallest tasks in all of `admet_group`**, which is what made findings 1–7
happen — not a design choice we made on purpose, but the one that defined the
project.

### B2. What is a scaffold split and why not a random split?

**Short:** Strip a molecule to its ring systems and linkers — that skeleton is
its scaffold. A scaffold split puts whole scaffold families on one side of the
train/test boundary.

**Why:** a random split lets a near-identical analogue of a test molecule sit in
training, so you measure generalisation to *new copies of known chemistry*
instead of to new chemistry. Random splits massively overstate performance on
molecular data. TDC uses scaffold splits; so does our `herg_karim` split.

### B3. You found errors in the official benchmark?

**Short:** Yes — two, both visible only after canonicalisation, which the raw
benchmark does not do.

1. **3 hERG test molecules carry contradictory labels** — the same canonical
   structure with opposite toxicity labels. We dropped them, because there is no
   principled way to adjudicate.
2. **1 molecule appears in both train and test at every seed** — two SMILES
   spellings of one structure landed on opposite sides of TDC's scaffold split.

Cleaning takes hERG test from 132 → 124. We report both and label them, because
cleaning makes our internal comparison fair but breaks exact leaderboard
comparability.

### B4. Does your cleaning change the conclusions?

No. Everything is a *paired* comparison on identical molecules, so removing the
same 8 molecules from every model's test set cannot change which model is
better. The leakage one is a one-molecule effect on a 124-molecule set.

### B5. Why is `herg_karim` a different dataset if it's the same endpoint?

Same endpoint (hERG blockade), different collection: 13,268 molecules after
standardising against the benchmark's 641. They also **disagree**: of the 92
molecules they share, only 81 carry the same label. That 12% disagreement is one
reason we never pool them, and a caveat on reading the two AUROCs as
measurements of exactly the same quantity.

### B6. Isn't there massive leakage between `herg_karim` and the benchmark?

**Short:** There would be, which is exactly why we never cross them.

**Numbers:** 92 of the 124 benchmark hERG test molecules (74%) are inside
`herg_karim`, and 75 of those 92 sit in its train+valid pool. So training on
`herg_karim` and scoring on the benchmark test set would mean the model had seen
**60% of that test set during training** — and would post a spectacular,
meaningless number.

The two hERG results are two separate experiments and are never pooled. Nothing
trained on `herg_karim` is ever scored on the benchmark. **This is the single
easiest way to fabricate a state-of-the-art result on this endpoint by
accident**, and we flag it as such.

### B7. Your `herg_karim` test set is 43% positive but the dataset is 50%. Why?

**Short:** Because our split rule fills the test set **smallest-scaffold-group
first**, so all 2,654 test molecules are *singleton* scaffolds. The 8.7-point
class-balance gap is a deterministic artefact of that rule, not a property of
the dataset.

**And we say so.** The consequence is that this test set is deliberately the
*most chemically isolated* fifth of the data — a hard split, not a
representative one. It guarantees zero scaffold leakage, but it is not the same
construction as `admet_group`'s scaffold split. This is documented in the module
and in finding 29.

### B8. Why are the CYP tasks not in the headline?

**Short:** Because they are not toxicity. CYP450 inhibition is a drug–drug
interaction endpoint — inhibit one of those liver enzymes and another drug's
dose stops being safe.

That distinction is enforced in code (`TASKS` vs `HIGH_POWER_TASKS`), and the
three tasks are only ever reported as a **generalisation check**. It actually
makes the replication *harder*: three different proteins, a different kind of
assay. A result that survives that is about molecular property prediction, not
about one target.

### B9. Is there leakage in TDC's own CYP splits?

**Short:** A little, and we measured it: 3 molecules in cyp2c9 (0.12% of test),
2 in cyp2d6 (0.08%), 1 in cyp3a4 (0.04%). Molecules whose raw SMILES differ but
canonicalise to the same structure.

Benchmark hERG is proportionally the worst of all of them at 0.81%. We left the
protocol unchanged rather than silently tightening it for the new tasks only,
since every family sees the identical contaminated molecules and the paired
comparison is unaffected in direction.

### B10. Why keep stereochemistry if the GNN can't see it?

Because stripping stereo everywhere would **handicap the fingerprints and the
tokeniser to match the GNN's blindness** — which is worse than an honest
asymmetry. We keep it, state that our graphs carry no stereochemistry, and note
that any task where stereochemistry drives the label handicaps the GNN.

### B11. Why keep salts' largest fragment instead of dropping the row?

A sodium counter-ion is not what the model should learn from, and on a
453-molecule training set dropping those rows throws away real molecules. So we
keep the largest fragment, measured in heavy atoms — a choice, not a law, and it
is recorded in the cleaning report (hERG train had 8 such records at seed 1).

---

# C. Models and architecture

### C1. Why GINE and not GCN / GAT?

**Short:** Because GIN's sum aggregation can represent *counts*, and our
baseline is a count-based fingerprint.

**More:** A mean-aggregating network like GCN provably cannot distinguish a
molecule from one with the same neighbourhood *proportions*. Using GCN would
hand the fingerprint baseline an advantage it did not earn, and then we would
report that as a finding about deep learning — which would be wrong. GINE is GIN
plus edge features, so bond order and conjugation are chemistry the model does
not have to rediscover from connectivity alone.

### C2. Is your baseline strong enough to be a fair comparison?

**Short:** Deliberately yes — that is the whole point. Count-based Morgan
fingerprints (r=2, 2048 bits) plus 12 physicochemical descriptors into XGBoost
with early stopping.

A bare 1024-bit binary fingerprint would have been a straw man. If the headline
might be "fingerprints beat deep learning", a weak baseline makes that claim
worthless.

### C3. Why mean pooling in ChemBERTa and not `[CLS]`?

**Short:** ChemBERTa is a RoBERTa, and RoBERTa's pretraining is masked language
modelling *only* — there is no next-sentence objective, so `[CLS]` receives no
sequence-level training signal and arrives at fine-tuning as an ordinary token.

Fine-tuning can teach it to summarise, but on 272 DILI molecules that is a lot
to ask of one position. Mean pooling also matches the GNN's mean pooling, which
removes one more difference between the families. `pooling="cls"` runs the
conventional alternative for comparison.

### C4. Why the MLM checkpoint and not MTR?

**Short:** Because MTR was additionally pretrained on ~200 **computed molecular
descriptors**, which are close kin to the Morgan features the baseline already
supplies. Using MTR would blur the "genuinely different inductive bias" claim
the model is there to test.

But we ran MTR too — it is one flag away — and reported it (finding 23). MTR has
the project's single best hERG score, 0.870.

### C5. ChemBERTa has 14× the GNN's parameters. Isn't that unfair?

**Short:** It is, in ChemBERTa's *favour* — and it still loses. That is the
point.

3,329,009 parameters, of which 3,279,600 are pretrained on 77 million molecules,
against the GNN's 239,105 trained from scratch. On the four benchmark tasks it
beat nothing; at 2,654 test molecules it is resolvably the worst of the three.

### C6. Isn't the learning-rate difference a confound?

**Short:** It is an asymmetry, it is necessary, and we list it as a known
difference rather than defending it as fair.

The backbone trains at 3e-5 and everything else at 1e-3, because 1e-3 would
destroy in one epoch what 77M molecules of pretraining produced. Transformer
fine-tuning conventionally sits near 1e-5 to 5e-5. The head trains at the full
rate.

### C7. Did you give ChemBERTa enough epochs?

**Short:** The budget was not the binding constraint. LD50 selected epoch 4 of
15, and all three classification tasks stopped early too.

The model converges fast and then overfits, which is what 3.3M parameters on 272
DILI molecules should do.

### C8. How do you know the three families are actually comparable?

Four structural guarantees, not assertions:

1. **One standardisation module.** Every family consumes the same
   `smiles_canonical` column, produced once.
2. **One task head.** `task_head()` is called by the GNN, the multi-task model
   *and* ChemBERTa, so only the encoder differs.
3. **One training loop.** The loop takes a pluggable batch assembler, so
   ChemBERTa trains through the *same* loop — same optimiser, early stopping
   rule, gradient clipping, best-weight restore, batch-size rule.
4. **One results store.** Nothing downstream knows which model produced a row.

Plus: `frame_to_graphs` returns `n_failed` and `frame_to_tokens` returns
`n_truncated`, so any family silently seeing fewer molecules shows up in the run
log. Both are zero on the four tasks.

### C9. Why is the multi-task encoder shared by import rather than copied?

Because if the two models had separate encoder implementations, any gap between
single-task and multi-task results would be **unattributable**. It could be
multi-task learning, or it could be a typo in the copy, and no experiment in
this project could tell those apart. We also verified the extracted encoder
bit-identical: same 239,105 parameters, same initial weight sum to eight
decimals.

### C10. What is the Gaussian head and why does regression need it?

**Short:** Instead of one number, the head emits `(mean, log variance)` and
trains against a Gaussian likelihood. The first loss term penalises claiming
uncertainty, the second penalises being wrong while claiming confidence — so σ
has to mean something.

**Why:** LD50 was the only task with *no* confidence signal, because a point
head carries no opinion about its own noise (we returned `aleatoric = NaN`
rather than invent one). Adding the head gave LD50 the best trust signal in the
project — nAURC 0.520 against a 0.930 chance bar — for **129 parameters out of
239,105** and no measurable accuracy cost.

### C11. Why clamp log-variance, and why the 20-epoch warm-up?

- **Clamp to [−7, 7]:** `exp(log_var)` underflows to zero below about −745 and
  the NLL's division then returns a non-finite gradient that destroys the run.
- **Warm-up:** a heteroscedastic network can reduce its loss by declaring a
  molecule hopeless and inflating its variance, which lets the mean stop fitting
  it. That failure mode is easiest to fall into early, when everything looks
  hopeless, and hard to climb out of. So we fit the mean under the point loss
  for 20 epochs first.

### C12. Why not a graph + transformer fusion model?

**Short:** It was in the plan, it does not exist, and we report it as a
**reasoned omission** rather than quietly dropping it.

The reason: ChemBERTa-2 is the *worst* family on the only dataset that can
measure it (findings 29, 32). Fusing the worst family with the GNN is unlikely
to help, and we would rather say that than present a missing experiment as an
oversight.

---

# D. Statistics — the hard ones

### D1. Why a paired bootstrap instead of checking whether the CIs overlap?

**Short:** Because both models are scored on the *same* molecules, so their
errors are correlated — a molecule that is hard for one is usually hard for the
other. Resampling once and scoring both on that same resample cancels the shared
difficulty out.

Checking marginal-interval overlap is the wrong test and is conservative to the
point of being useless here: on hERG the entire published leaderboard fits
inside one model's marginal interval. The paired test still cannot resolve hERG,
but it *can* resolve LD50 — and that difference is the point.

### D2. Why report both seed standard deviation and bootstrap width?

They answer different questions:

- **seed sd** — how stable is the model if I retrain it? (TDC fixes the test
  set, so this is purely training variance.)
- **bootstrap width** — how much would the score move if I had drawn a
  different 124 molecules?

Only the second decides whether a gap between two models means anything.
Reporting one of them alone is the single most common way small-benchmark
results get overstated. On hERG the bootstrap width is 2.6× the seed spread; on
DILI the seed spread is *larger*, because one bad validation split destroys one
seed.

### D3. "No significant difference" isn't evidence of equivalence. How do you
justify "genuinely equivalent"?

**Short:** Correct, and that is why we did a proper equivalence test rather than
reading a null result as a tie.

Two things support it:

1. **The interval excludes the effect in question.** The baseline − GNN
   difference at scale is +0.0002 with a 95% interval of width 0.019. That
   interval *excludes* the 0.052 gap the benchmark appeared to show. So we are
   not saying "we found nothing", we are saying "whatever is there is smaller
   than ±0.009".
2. **TOST** (two one-sided tests) confirms equivalence at ±0.052 and ±0.010 but
   **not** at ±0.005. The smallest supportable margin is 0.0095.

And we are explicit about scope: only `herg_karim` supports a *positive*
equivalence claim. The three CYP ties are ordinary non-significant results
(p_holm 0.229, 0.251, 0.597) with intervals of width 0.014–0.023, so they are
*consistent with* equivalence rather than *evidence for* it.

### D4. Equivalence between what, exactly?

**Short:** Between the **5-seed ensembles**, not between the architectures in
the abstract. We say this explicitly.

Single models do differ: at scale the baseline beats the GNN in 5 of 5 seeds, by
0.0036 to 0.0192, and 3 of those 5 per-seed tests survive Holm. The paired
bootstrap resamples *molecules* while conditioning on those five trained models,
so its margin (0.0095) is narrower than the GNN's own seed-to-seed spread
(std 0.0066, single-seed AUROC 0.833–0.849). **Training randomness is not
inside the interval.**

### D5. How did you choose your multiple-testing families? Isn't that arbitrary?

**Short:** Families are defined by **the question they answer**, fixed before
looking — and because that boundary is a judgement call rather than a fact, we
compute and report the **stricter pooled reading alongside it**.

Exactly one conclusion in the whole project depends on which convention you pick
(cyp2c9 all-families vs baseline: p_holm 0.0372 split, 0.0868 pooled). We name
it, give both numbers, and put both in the CSV.

We also caught ourselves here: two of our scripts had *opposite* family rules on
an identical design, each convention favouring its own script. We fixed both to
split by question **and** report the pooled reading.

### D6. ⚠ The resolution floor — the best story in the project

**The question:** "You said 0 of 69 results survived correction, then later 52
of 71. What changed?"

**Short:** The number of bootstrap resamples. The first answer was arithmetically
impossible, not empirically negative.

**The full story:** a percentile bootstrap cannot report a p-value below
`2 / n_boot`. At `n_boot = 1000` the floor was 0.002, while Holm's first
threshold across 153 contests is `0.05 / 153 = 0.000327`. **No test could pass,
whatever the effect size — the arithmetic forbade it before the data was
consulted.** Raising to 10,000 moved the floor to 0.0002 and 52 of 71 survived
the same strict family.

`multiple_testing.py` now computes the floor, compares it to Holm's first
threshold, and prints `UNTESTABLE AT THIS RESOLUTION` instead of a zero.

> **A correction that cannot reject anything is not a strict result, it is a
> broken instrument — and the two look identical in a summary table.**

### D7. Aren't your tests heavily dependent? Does Holm still work?

**Short:** Yes they are, and yes it does. Holm controls the family-wise error
rate under **arbitrary dependence**, which is exactly why we chose it over
anything assuming independence — our tests share test molecules and share
models, so their errors are correlated in an unknown direction.

The honest cost: Holm is **conservative** here. The four hERG contests that
dropped out of finding 9 may well be real effects that 124 molecules cannot
confirm. We say that.

### D8. Your p-values are bootstrap achieved significance levels, not exact
p-values. Does that matter?

It matters enough that we say it. They are not exact p-values; the floor in D6
is one consequence. We report them as bounds where they hit the floor, and we do
not quote a p below `2/n_boot` as if it were measured.

### D9. Why 10,000 resamples for the signal contests and 2,000 for the model
comparisons?

Because the signal contests face a much larger correction family (153 contests)
and therefore a much lower first threshold, which needs the resolution. The
model comparisons face families of 4–24 tests, where 2,000 resamples is ample.
Both are stated with the result.

### D10. Why is the nAURC chance bar a *range* rather than one number?

Because it is recomputed per panel from that panel's own risk vector. On the two
small tasks it moves by about 0.1 depending on which ensemble and risk variant
it is measured against. An earlier version of our table quoted one value per
task, which **hid exactly the variability the finding is about**. We fixed it.

### D11. How do you know your test set is really fixed across seeds?

We don't assume it — `verify_test_split_is_fixed()` loads two seeds and compares
the sorted `Drug_ID` lists, asserting test identical and train *not* identical.
`run_uncertainty.py` additionally re-checks that the pooled train+valid molecule
set is stable at every seed, because if it weren't, "distance to training data"
would mean something different for every ensemble member.

### D12. Why does your error-rate comparison use `error01` and not Brier?

**Short:** Because Brier risk is a function of the predicted probability, and so
is the confidence signal — so grading confidence against Brier hands it part of
its own answer.

A prediction at p = 0.99 has Brier risk of at most 0.0001 when correct, so no
confident prediction can score badly unless it is actually wrong. Under
`error01` a confident mistake costs exactly what an unconfident mistake costs,
which breaks the coupling and makes the contest fair. **Both are reported; where
they disagree, believe `error01`.**

### D13. Did you do a power calculation?

Yes, and it is why `herg_karim`'s test set is the size it is: ~1,300 molecules
is what is needed to resolve the apparent 0.052 baseline-vs-GNN gap, and the
split gives 2,654 — about twice that. The realised minimum detectable gap at
that size is 0.0287.

---

# E. Uncertainty and abstention

### E1. What exactly is epistemic vs aleatoric uncertainty?

**Short:** Epistemic = the members disagree, which more data could fix.
Aleatoric = the members agree the answer is near a coin flip, which more data
cannot fix. **Only the first is a reason to go and measure the molecule.**

For a Bernoulli ensemble the split is an exact algebraic identity:
```
total      = p̄(1 − p̄)
aleatoric  = mean_m[ p_m(1 − p_m) ]
epistemic  = Var_m[ p_m ]
```
and `total = aleatoric + epistemic` because
`p̄(1−p̄) − E[p(1−p)] = E[p²] − p̄² = Var(p)`. The code `assert`s it, so a bug in
member handling fails loudly instead of producing a plausible-looking column.

### E2. Why did ensemble disagreement fail?

**Short:** Three reasons, in order of discovery.

1. **It is a tiny slice of total uncertainty.** Median epistemic share: Ames
   2.0% (XGB) / 4.0% (GNN), hERG 4.7% / 9.3%, DILI 14.3% / 28.3%. Five XGBoost
   models trained on the same molecules with a reshuffled train/valid boundary
   barely disagree, so their variance is mostly numerical noise.
2. **Seeds disagree about nothing useful.** Members that differ only by a random
   seed produce an uninformative spread; members from two different inductive
   biases produce an informative one (finding 11, which was *predicted before
   the run*).
3. **It was also badly scaled.** Finding 25 found that sharpening XGBoost's
   over-smoothed probabilities takes DILI disagreement from 1.676 (far worse
   than chance) to 0.461 (comfortably better). So it was not merely
   uninformative — it was mis-calibrated. **And confidence still beats it 9 of 9
   at the temperature most favourable to disagreement.**

### E3. Isn't "confidence" a trivial baseline? Why is it interesting that it
wins?

**Short:** Because it is *free* and the literature's preferred signal is not.
Deep ensembles cost five training runs, and the whole Bayesian-deep-learning
framing says the disagreement is where the information lives.

Our result is that the model's own probability — one model, zero extra cost —
beats ensemble disagreement, mutual information, *and* distance-to-train by wide
margins. 18 of 18 on the benchmarks, 8 of 8 panels at scale, 6 of 6 after a real
calibration. The practical statement is: **you do not need a
domain-applicability model, the classifier already knows.**

### E4. Confidence and aleatoric come out nearly identical. Isn't that
suspicious?

**Short:** No — it is arithmetic, and we say so rather than reporting them as
two independent findings.

For a *single* model, aleatoric `p(1−p)` is a strictly decreasing function of
`|p − 0.5|`, so it is exactly monotone-equivalent to confidence and **must** give
the same ranking. Across an ensemble they differ only by member spread, and the
gap between them *is* the epistemic part — which is ≤0.03 nAURC. Reporting them
separately would be double-counting one quantity.

This is also why we do **not** report total predictive variance as a separate
signal: `p(1−p)` is the same column as confidence under another name.

### E5. What is nAURC and why not just report AURC?

**Short:** Raw AURC is meaningless on its own — a task where the model is simply
accurate gets a low area no matter how badly the uncertainty is ordered.

nAURC places a signal between an **oracle** that sorts by the true error (0) and
a **random** ordering (1). Lower is better; above 1 means anti-correlated with
error, i.e. actively misleading — which happened to XGBoost's disagreement
signal on three tasks, and we did not clip it away.

### E6. Isn't nAURC a metric you invented? How do we know it's sound?

**Short:** Normalising AURC against oracle and chance is a standard construction
in the selective-prediction literature; what we added is holding it to the same
standard we held everyone else's leaderboards to.

A random signal scores 1.0 *in expectation*, but **one** random ordering of 96
molecules lands anywhere from 0.7 to 1.3. So we built a **chance bar** — the 5th
percentile of 1,000 random orderings, computed per panel — and tested against
that rather than against 1.0.

The result: **39 of 232 signal scores in this project cannot be distinguished
from noise.** Without that check we would have claimed information where there
was none — the same mistake we spent the first half of the project documenting
in other people's work.

### E7. Why does AUROC go *down* when abstention clearly helps?

**Short:** Class balance. On benchmark hERG (74% positive) abstention strips out
the negatives; the retained set reaches 90% positive at 50% coverage — six
negatives left. AUROC is a ranking statistic over a *set*, and a set with six
negatives is not the task AUROC was measuring at full coverage.

**And we corrected our own lesson here.** We originally turned this into
"report the error rate, not the AUROC". At 2,654 molecules with 43% positives,
the retained positive rate moves only 0.431 → 0.451 and AUROC **rises
monotonically** to 0.937. So the honest statement is narrower:

> *Selective AUROC is unreliable when abstention distorts class balance, which
> happens when the test set is small and imbalanced.*

Reporting error rate and retained composition alongside it remains right;
"AUROC is the wrong metric for abstention" was over-generalised from one
pathological test set.

### E8. Where do the abstention numbers come from? 50% is arbitrary.

It is a reporting convention, not a tuned choice — we compute the whole
risk–coverage curve from a floor of 10 retained molecules upward and publish it
(`selective_curves.csv`). 50% is quoted because it is the easiest point to
reason about. We also report `coverage_for_risk_reduction`, which answers the
inverse question: *to halve the error, how many molecules must the model
decline?*

### E9. Did you pick the best signal per task?

**Short:** No, deliberately — and this is worth saying unprompted.

Picking the best signal per task gives better numbers (DILI −88%, hERG −50%)
than the ones we report (−76%, −40%). We report **one signal throughout**: the
5-seed ensemble's own confidence, which is the signal attached to the model whose
accuracy is quoted everywhere else and the one a deployment would actually have.

**Choosing the signal after seeing the result is how a selective-prediction
paper overstates itself.** An earlier version of our own table did exactly that
— it took the minimum across signals, silently mixing `confidence_single` on
hERG and DILI with `confidence_ensemble` on Ames. We caught it and fixed it.

### E10. Does calibration change which predictions you distrust?

**Short:** For a single model, provably not. For an ensemble, barely.

`z ↦ z/T` with T > 0 is strictly increasing and fixes p = 0.5, so `|p − 0.5|` is
a strictly increasing function of itself and the ordering is identical. nAURC
reads only that ordering. We measured **max |ΔnAURC| = 0.000e+00** across all 15
fits.

For an ensemble it *can* change, because members are scaled and *then* averaged,
and a mean of monotone transforms is not a monotone transform of the mean. We
measured it: ensemble confidence moves by at most 0.129 across a sweep from 0.1
to 3.0, while ensemble *disagreement* moves by 1.337.

### E11. You fit a temperature — did calibration help?

Both neural families, yes, a lot. The gradient-boosted baseline, **no**:

| family | fitted T | test ECE before → after |
|---|---|---|
| ChemBERTa-2 | 1.83 | 0.1338 → 0.0565 |
| GNN | 1.80 | 0.1195 → 0.0604 |
| Morgan + XGBoost | 0.87 | 0.0381 → **0.0582 (worse)** |

The baseline starts the best calibrated of the three, the fit returns T = 0.87
(*sharpening*), and test ECE degrades. The cause is the same validation-to-test
transfer gap we measured for σ: **there is nothing left to correct, so the fit
chases validation-split noise and exports it to the test set.**

> A calibration step is not free, and applying it reflexively to an
> already-calibrated model costs accuracy of belief.

### E12. Your error bars only cover 91%, not 95%. Isn't the calibration broken?

**Short:** No — and we checked the obvious explanation and it was wrong.

Heavy tails would be the usual suspect (the MLE scale matches the second moment;
variance is dominated by the bulk while coverage is decided in the tail). But
fitting by direct quantile matching instead — distribution-free, targeting 95%
on validation — gives 1.428 against the MLE's 1.412, a 1.01× difference. **The
residuals are Gaussian.**

The real cause: validation coverage after quantile-matched calibration is 95.0%
*by construction*, and test coverage is 91.5%. A **3.5-point transfer gap**. The
scale is not mis-fitted; it does not carry over, because TDC's fixed scaffold
test split sits further from the training distribution than a random validation
slice does.

> **A calibrated error bar is correct on data that looks like the data it was
> calibrated on, and still optimistic on genuinely new chemistry — which is
> exactly the situation a chemist uses it in.**

Abstention degrades gracefully here because it needs only the *ordering*, which
transfers; a stated interval needs the *magnitude*, which does not.

### E13. You compare nAURCs across different ensembles. Isn't that invalid?

**Short:** It was, we flagged it ourselves, and then we fixed it properly — and
the fix went *against* our earlier result.

The problem: each ensemble's nAURC is computed against *its own* per-molecule
errors, so a column mixes "orders mistakes better" with "makes different
mistakes", and no paired test applies.

The fix: separate the two roles an ensemble plays. **The deployed model** decides
which molecules are wrong, fixing the risk vector. **The signal** only proposes
an ordering. Nothing requires them to be the same ensemble — so fix one deployed
model and score every candidate signal against its errors. All signals then face
an identical risk vector on identical molecules, which is the setting a paired
bootstrap is valid in. We ran it under two deployed models and only counted
conclusions that hold under both.

**Result: nothing is robustly significant.** Finding 20's headline gap of 0.591
→ 0.464 does not resolve on any task. What survives is that the *sign* is
consistent under both deployments in 6 of 7 comparisons. The mechanism holds;
the magnitudes do not.

> We did this rather than caveating forever, because *"these are not paired,
> read them carefully"* looks honest and is not — it leaves a table of numbers
> on the page that a reader will compare anyway.

---

# F. Hostile and sceptical questions

### F1. "This is all negative results. What did you actually contribute?"

**Short:** The negative result *is* the contribution, and we converted it from
negative to positive.

Three things:
1. **We showed that the standard benchmarks cannot resolve the comparison they
   are routinely used to make**, and we proved it by measurement rather than
   argument — same endpoint, same code, 21× the test molecules, and two of three
   comparisons resolve immediately. It then replicated on three canonical
   benchmark tasks.
2. **We refuted our own proposal's premise.** Ensemble disagreement is the worst
   trust signal we tested; the cheapest one wins.
3. **One actionable recommendation**: pool three families rather than picking
   one. Four endpoints, 10 of 12 contrasts, reported with the interval attached.

### F2. "You just found a dataset where your story works."

**Short:** That is exactly the objection finding 32 exists to close, and the
answer was sitting inside the benchmark group we had been using since day one.

`admet_group` has 22 tasks; we picked four, including the two smallest. Three
tasks in the *same group* carry 2,413–2,620 test molecules each, on canonical
splits with published leaderboards, nothing imported and nothing to guard
against. On all three: fingerprints and the GNN tie 3 of 3, ChemBERTa is
resolvably worse in 5 of 6 contrasts, and the pooled ensemble beats the baseline
on all three. **Different proteins, a different assay type — and the same
ordering.**

### F3. "Your GNN is just undertuned."

**Short:** We ran a matched-budget search specifically to close that, and it
changed nothing.

Every family got **exactly 81 configurations** (the script raises if a space is
not 81 points) and **8 random trials**, selected on seed-1 validation only.
Tuning helped 6 of 12 task × family cells and hurt the other 6 — an exact coin
flip. On hERG, the largest gap in the project, the baseline went 0.8251 → 0.8325
and the GNN went 0.7515 → 0.7504. **The gap widened.**

Two comparisons survive Holm, and both say the *baseline* became significantly
worse — because the search picked a configuration that scored 0.8891 on
validation and 0.8113 on test.

**The deeper point:** on DILI, hyperparameter choice moves the validation score
by 0.182 — larger than every architecture difference in the project combined.
That is not hyperparameter sensitivity; it is a 48-molecule validation split that
cannot rank configurations. Single-split model selection here is itself noise of
the same magnitude as the effects being selected on.

### F4. "Fingerprints beating deep learning is a known result. So what?"

**Short:** Agreed, and that is part of why we did not stop there. The
contribution is not "fingerprints win" — it is that **on the standard benchmarks
you cannot establish either claim**, and we show what it takes to establish one.

At 2,654 molecules fingerprints do **not** beat the GNN; they tie, within
±0.009. The published appearance of a 0.052 gap was noise. So the known result
is, on this endpoint, also wrong — and only a properly powered test can say so.

### F5. "Why should I believe your 2,654-molecule split over TDC's?"

**Short:** You shouldn't believe it *instead* — you should read it as a second,
independent measurement, and then read finding 32 as a third on TDC's own
splits.

We are explicit about what our split is and is not: scaffold-based, fixed once,
zero leakage, **and deliberately harder than representative** (singleton
scaffolds only, which is also the cause of the 8.7-point class-balance gap, and
we document it). That is why the replication on three canonical TDC splits
matters more than the `herg_karim` result on its own.

### F6. "You changed your conclusions several times. Why trust the current ones?"

**Short:** Because each change came from a control we ran on ourselves, and
because the write-up is now mechanically checked.

Five results reversed: multi-task (fixed by a matched-data control),
cross-family signals (fixed by a valid paired test), the AUROC lesson (narrowed
by a larger test set), the correction result (fixed by raising bootstrap
resolution), and two invariance checks (both of which were bugs in the *check*,
not the model). **Four of those five were artefacts of the measurement, not the
model** — which is itself one of our findings.

And the write-up is not trusted either: `verify_findings.py` runs **84 checks**
that every quoted number still matches the CSVs, including prose checks that
retired numbers do *not* appear. `audit_poster.py` requires **every numeric token
on the poster** to trace to a CSV value or a named source — silence is a
failure. Both pass.

### F7. "Your p = 0.0006 is suspiciously round."

**Short:** Good catch — it is the **floor**, not a measurement. At 10,000
resamples the smallest reportable p is `2/10000 = 0.0002`, and after Holm
correction over 3 tests that becomes 0.0006. It means "p ≤ 0.0006", not
"p = 0.0006".

We report it as a bound and flag the floor explicitly, because ignoring it is
precisely what produced a fake "0 of 69" null result earlier in the project.

### F8. "Isn't 'the ensemble beats each family by 0.007' just noise?"

**Short:** It is small enough that it needed a paired test to say anything at
all, and we present it with that caveat attached rather than as "ensembling
wins".

A 0.007 margin is a quarter of the marginal detection floor. The paired
bootstrap gives p_holm 0.031, rising to 0.047 under the stricter convention,
with a lower interval bound of 0.001. **The honest statement is a small, real,
and marginally resolvable gain, not a comfortable one** — it would not survive a
stricter correction again.

What makes us believe it is the replication: on three CYP tasks it beats the
baseline at p_holm 0.0018, 0.0104 and 0.0372, which is four endpoints and 10 of
12 contrasts (9 of 12 under the stricter reading).

### F9. "You removed 8 of 132 hERG test molecules. Isn't that cherry-picking?"

The removals are **label-blind and model-blind**: 3 molecules with
*contradictory* labels (same structure, both labels present — there is no
principled way to keep either) and the group containing 1 train/test duplicate.
We publish the cleaning report, we report both 132 and 124 labelled, and every
comparison is paired on identical molecules, so removing the same molecules from
every model's test set cannot change which model is better.

### F10. "Your multi-task result contradicts the literature."

**Short:** It contradicts the *naive* version of our own result too — and the
control is what separated them.

Against the single-task GNN, multi-task won hERG 5 of 5 seeds (+0.0211) and DILI
4 of 5. Then we noticed the comparison was confounded by our own leakage guard:
the multi-task pool cannot hold any task's test molecule, so it trained on less
data — 16% less for DILI. Re-running the single-task GNN on the *identical
filtered data* turns hERG from 5/5 into 1/5 and DILI's advantage into −0.0003.

So we are not claiming multi-task learning does not work. We are claiming it did
not work **here**, where only 21 molecules carry three or more labels and 8,571
carry exactly one. There is almost no multi-label structure to exploit.

**And: without the control we would have reported the opposite, with 5/5 seed
agreement behind it.**

### F11. "What if your abstention result is just the model refusing all the
hard-to-predict classes?"

That is exactly what happens on benchmark hERG, and we found it and reported it
as finding 12 — the retained set goes from 74% to 90% positive at 50% coverage.
That is why we report **retained class composition alongside every abstention
number**.

At scale it does not happen: on 2,654 molecules at 43% positive, the retained
positive rate moves only 0.431 → 0.451 while the error rate falls 57%. So the
abstention gain there is not a composition artefact.

### F12. "This has no clinical validation."

Correct, and we are explicit about it. These are benchmarks of published
measurements on known compounds. The project makes no claim about deployment
performance, and the calibration transfer gap (E12) is precisely the finding
that argues against trusting a stated error bar on genuinely new chemistry.

---

# G. "Why didn't you just…"

### G1. "…use a bigger / pretrained GNN?"

Parameter count is not the bottleneck here — ChemBERTa has 14× the GNN's
parameters and 77M molecules of pretraining, and it loses. A bigger GNN on 453
hERG training molecules would overfit harder, which is exactly what we observed
with 3.3M parameters on 272 DILI molecules.

### G2. "…use cross-validation instead of a single validation split?"

**We should, and it is our top open item.** Finding 28 raised the stakes on it:
DILI's validation score moves 0.182 across hyperparameter configurations on a
48-molecule split, so single-split selection there is demonstrably noise.

The reason it is lower priority now: finding 29 answers the underlying question
(*is the null real?*) directly, rather than by improving the benchmark's
statistics. We would rather have the right measurement than a better-estimated
wrong one.

### G3. "…just report the leaderboard numbers?"

We can't, cleanly: the leaderboard scores on 132 hERG molecules and we score on
124 after removing contradictory labels and a train/test duplicate. We report
both, labelled, and flag the tension rather than quietly picking one.

### G4. "…use a Bayesian neural network / MC dropout / conformal prediction?"

Reasonable and out of scope for the time we had. But note the direction our
results point: the *expensive* epistemic machinery (a 5-member deep ensemble) is
beaten by the single model's own probability by a wide margin on every task.
That is weak evidence that more elaborate epistemic estimators would also
struggle to beat it here — though it is not a test of them, and we would not
claim it is.

Conformal prediction is the natural next step for the *interval* problem in
E12, because it would give coverage guarantees without assuming the magnitude
transfers.

### G5. "…just train on all the hERG data you have?"

That is the 60%-leakage trap in B6. Training on `herg_karim` and scoring on the
benchmark would be the single easiest way to fabricate a state-of-the-art result
on this endpoint by accident.

### G6. "…average the four tasks into one headline number?"

They have different metrics (3 AUROCs, 1 MAE), different directions, and
different sample sizes spanning 96 to 1,466. Averaging them would be meaningless.
Where we *do* need one scalar — the multi-task model's early stopping — we build
it explicitly as a skill score (`2·AUROC − 1`, `1 − MAE/MAE_null`) so both put
chance at 0 and perfect at 1, and we report its cost: the chosen epoch averaged
44 while each task's own best averaged 26 to 67, so **no task trained for as long
as it wanted**.

### G7. "…report confidence intervals on everything?"

We do, on every score (`ci_lo`, `ci_hi`, `ci_width` in every runs table) and on
every difference (the paired bootstrap). We also report the **minimum detectable
gap** per task, which is the "how big must a gap be before I believe it?"
number.

---

# H. What's next / limitations

### H1. What would you do with another month?

In priority order:

1. **k-fold CV inside `train_val` for DILI and hERG**, plus raw-132 hERG
   alongside cleaned-124. Finding 28 showed single-split selection on 48
   validation molecules is noise.
2. **Fitted temperature on the four benchmark tasks** — the plumbing exists
   (`split="valid"` saving), so it is one re-run of the three classification
   families away.
3. **Conformal prediction** for the interval problem, since it gives coverage
   guarantees without assuming the magnitude transfers (E12).
4. **More high-resolution endpoints.** The replication logic of finding 32
   generalises — `admet_group` has 22 tasks and we have used seven.

### H2. What is the biggest weakness of the project?

Two candidates, and you should pick one and own it:

- **The equivalence claim is about ensembles, not architectures** (D4). Single
  models differ, and training randomness is not inside our interval.
- **`herg_karim`'s split is ours, and it is harder than representative** (F5).
  Mitigated by finding 32, but it is our construction.

### H3. What surprised you most?

That **four of the five times a result reversed, the problem was in the
measurement rather than the model** — a leakage guard that confounded its own
comparison, a bootstrap resolution floor that forbade significance
arithmetically, float saturation inside a sigmoid, and a numerical clip applied
to one side of a comparison but not the other.

The last one is the sharpest: *a numerical guard applied asymmetrically will
manufacture an effect of the same size as the effects this project is trying to
measure.*

### H4. What would you tell someone starting a project like this?

1. **Never claim anything from one seed.** On LD50, seed 1 says the GNN is
   significantly better and seed 4 says it is significantly worse — same
   protocol, same molecules.
2. **Compute your benchmark's confidence interval before you choose your
   research question.** If the published leaderboard fits inside one model's
   error bar, no amount of modelling will produce a defensible claim.
3. **Build the control run before you believe the result**, not after someone
   asks for it.
4. **Make your write-up mechanically checkable.** Prose does not fail loudly.

---

# I. Questions you should ask yourself first

Run through these before the session. If you cannot answer one in two
sentences, go back to the relevant section of the study guide.

- Why is 124 molecules the whole story? → [§2.5](STUDY_GUIDE.md#25-step-5--the-honest-comparison)
- Why GINE and not GCN? → [§1.4](STUDY_GUIDE.md#14-the-three-inductive-biases)
- Why is a paired bootstrap more sensitive than overlapping CIs? → [§1.6](STUDY_GUIDE.md#16-error-bars--the-methodological-core-of-the-project)
- What does nAURC = 1.6 mean? → [§1.9](STUDY_GUIDE.md#19-selective-prediction--the-projects-main-instrument)
- Why are there two risk variants? → [§1.9](STUDY_GUIDE.md#19-selective-prediction--the-projects-main-instrument)
- What is the resolution floor and why did it matter? → [§2.11](STUDY_GUIDE.md#211-step-11--multiple-testing-correction)
- What is the leakage guard and what did it confound? → [§2.9](STUDY_GUIDE.md#29-step-9--multi-task-learning-and-the-control-that-killed-it)
- Why can't you train on `herg_karim` and score on the benchmark? → [§2.15](STUDY_GUIDE.md#215-step-15--the-scaling-check-the-turning-point)
- Why does calibration make XGBoost *worse*? → [§2.17](STUDY_GUIDE.md#217-step-17--a-temperature-actually-fitted)
- Why does the calibration stop at 91%? → [§2.8](STUDY_GUIDE.md#28-step-8--recalibrating-the-error-bars)
- Which single conclusion depends on the multiple-testing convention? → [§2.18](STUDY_GUIDE.md#218-step-18--the-replication)
- Why is `fusion.py` missing? → [C12](#c12-why-not-a-graph--transformer-fusion-model)

---

# J. If you only memorise one page

**The frame:**
> "We set out to compare three architectures and found we couldn't — the
> benchmark's error bar is wider than the whole published leaderboard. So we
> built a measurement that could, and then spent the rest of the project on the
> question that still matters: can the model tell you when not to trust it?"

**The three results:**
1. 124 test molecules cannot resolve an architecture difference. 2,654 can. At
   2,654: fingerprints ≈ GNN (±0.009), ChemBERTa-2 worse by 0.036. Replicated
   on three canonical CYP benchmarks.
2. Ensemble disagreement is the worst trust signal. The model's own probability
   wins 18/18, then 8/8 at scale, then 6/6 after a real calibration.
3. Abstention beats architecture. Declining the least-confident half cuts error
   40–76% on the benchmarks and 57% at scale.

**The one recommendation:** pool the three families rather than picking one —
AUROC 0.8655 vs 0.8583, four endpoints, 10 of 12 contrasts, interval attached.

**The one caveat to volunteer:** the equivalence is between 5-seed *ensembles*,
not between architectures; single models do differ.

**The methodological line that ties it together:**
> "Four of the five times a result reversed in this project, the problem was in
> the measurement, not the model."

**If challenged on anything numeric:** "Every number on the poster traces to a
CSV — `audit_poster.py` enforces that, and `verify_findings.py` runs 84 checks
that the write-up still matches the data. Let me pull it up."
