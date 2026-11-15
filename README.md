# Predicting drug toxicity with graph and transformer models

Deep Learning course project (KU Leuven). Compares a message-passing GNN, a
pretrained SMILES transformer, and a fingerprint baseline on four TDC ADMET
toxicity tasks, and asks whether ensemble disagreement identifies predictions
that should not be trusted.

## Start here

| If you want | Read |
|-------------|------|
| The short version of what we found | [`results/FINDINGS.md`](results/FINDINGS.md) |
| The written-up version | [`report/intermediate_report.pdf`](report/intermediate_report.pdf) |
| The decisions that need defending | `src/toxdl/data/standardize.py` and `src/toxdl/eval/metrics.py` |
| To re-run everything | the four commands under *Reproducing* below |

Headline: on three of the four benchmarks a paired bootstrap cannot resolve any
difference between a graph network and a fingerprint baseline, and on hERG the
entire published leaderboard fits inside one model's confidence interval. The
project's weight therefore sits on the uncertainty and abstention analysis
rather than on the architecture comparison.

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
  models/     base.py           common interface all models implement
              baseline_xgb.py   Morgan + XGBoost
              gnn.py            message-passing network (single-task)
              multitask.py      shared GNN encoder, four heads
              chemberta.py      ChemBERTa-2 fine-tuning
              fusion.py         concatenated graph + transformer embeddings
  train/      loop.py           one training loop, model-agnostic
              seeding.py        reproducibility
              ensemble.py       N-member ensembles, member-level predictions
  eval/       metrics.py        AUROC / MAE + bootstrap CIs over the test set
              uncertainty.py    epistemic vs aleatoric, distance-to-train baseline
              selective.py      risk-coverage curves, AURC, calibration
  utils/      results.py        the single results store
configs/      tasks/*.yaml      one file per dataset
              models/*.yaml     one file per model family
scripts/      run_baseline.py   fingerprint baseline, all tasks x all seeds
              run_gnn.py        single-task GNN, all tasks x all seeds
              compare_models.py paired bootstrap, seed ensembles, figure
              build_report.py   PDF built from results/*.csv
slurm/        sweep.slurm       VSC array job over the full grid
```

## Reproducing the current results

```bash
python scripts/run_baseline.py     # -> results/baseline_runs.csv  + preds/
python scripts/run_gnn.py          # -> results/gnn_runs.csv       + preds/
python scripts/compare_models.py   # -> paired/ensemble tables + figure
python scripts/build_report.py     # -> report/intermediate_report.pdf
```

Per-molecule test predictions land in `results/preds/`, keyed on canonical
SMILES. Everything downstream — paired model comparison, ensembles,
calibration, risk-coverage curves — reads those files, so none of it requires
retraining.

## Milestones

| Date  | Deliverable |
|-------|-------------|
| 13/11 | Data pipeline, fingerprint baseline, single-task GNN on all four tasks — **done 15/11** |
| 18/11 | Intermediate discussion with coach |
| 15/12 | Poster: ChemBERTa, multi-task GNN, ensembles of both |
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
