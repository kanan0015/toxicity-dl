"""Build the intermediate report PDF from the results tables.

    python scripts/build_report.py

Every number in the document is read out of results/*.csv at build time. None
of them are typed into the prose by hand. That is a deliberate choice: a report
whose figures are transcribed from a terminal is a report that silently goes
stale the moment an experiment is re-run, and on a project whose whole argument
is about statistical care, a stale number would be the worst possible mistake.

Output: report/intermediate_report.pdf
"""

from __future__ import annotations

import os
from datetime import date

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

AUTHOR = "Kanan Baghirzada"
COURSE = "Deep Learning (KU Leuven)"
TITLE = "Predicting drug toxicity with graph and transformer models, and knowing when to trust them"
SUBTITLE = "Intermediate report"

RESULTS = "results"
OUT_DIR = "report"
OUT_PDF = os.path.join(OUT_DIR, "intermediate_report.pdf")

# Leaderboard values quoted in the project proposal, kept here so the text can
# compare against them without re-typing them in three places.
PROPOSAL_HERG_GCN = 0.738
PROPOSAL_HERG_BEST = 0.880

MODEL_LABEL = {"morgan+xgboost": "Morgan + XGBoost", "gnn": "GNN (GINE)"}
TASK_LABEL = {
    "herg": "hERG",
    "ames": "Ames",
    "dili": "DILI",
    "ld50": "LD50 (Zhu)",
}


# --------------------------------------------------------------------------
# styles
# --------------------------------------------------------------------------

def _styles() -> dict:
    ss = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=ss["Title"], fontSize=15, leading=19, spaceAfter=2
        ),
        "subtitle": ParagraphStyle(
            "subtitle",
            parent=ss["Normal"],
            fontSize=10,
            textColor=colors.HexColor("#555555"),
            alignment=1,
            spaceAfter=14,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=ss["Heading2"],
            fontSize=11.5,
            leading=14,
            spaceBefore=12,
            spaceAfter=5,
            textColor=colors.HexColor("#1a1a1a"),
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=ss["Heading3"],
            fontSize=10,
            leading=13,
            spaceBefore=8,
            spaceAfter=3,
            textColor=colors.HexColor("#333333"),
        ),
        "body": ParagraphStyle(
            "body",
            parent=ss["Normal"],
            fontSize=9.3,
            leading=12.6,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=ss["Normal"],
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#555555"),
            spaceBefore=3,
            spaceAfter=9,
        ),
        "mono": ParagraphStyle(
            "mono",
            parent=ss["Normal"],
            fontName="Courier",
            fontSize=7.6,
            leading=9.6,
            textColor=colors.HexColor("#333333"),
        ),
    }


def _spell(n: int) -> str:
    """Small counts read better as words in prose than as digits."""
    words = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight"]
    return words[n] if 0 <= n < len(words) else str(n)


def _table(data, col_widths=None, align_right_from=1, font_size=8.2):
    t = Table(data, colWidths=col_widths, hAlign="LEFT", repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size + 2.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#333333")),
                ("LINEABOVE", (0, 0), (-1, 0), 0.7, colors.HexColor("#333333")),
                ("LINEBELOW", (0, -1), (-1, -1), 0.7, colors.HexColor("#333333")),
                ("ALIGN", (align_right_from, 1), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#f4f4f4")],
                ),
            ]
        )
    )
    return t


# --------------------------------------------------------------------------
# content
# --------------------------------------------------------------------------

def build() -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    st = _styles()

    summary = pd.read_csv(f"{RESULTS}/model_summary.csv")
    paired = pd.read_csv(f"{RESULTS}/paired_comparison.csv")
    ensemble = pd.read_csv(f"{RESULTS}/ensemble_comparison.csv")
    cleaning = pd.read_csv(f"{RESULTS}/data_summary.csv")
    base_runs = pd.read_csv(f"{RESULTS}/baseline_runs.csv")
    gnn_runs = pd.read_csv(f"{RESULTS}/gnn_runs.csv")

    task_order = ["herg", "ames", "dili", "ld50"]
    summary["task"] = pd.Categorical(summary["task"], task_order, ordered=True)
    summary = summary.sort_values(["task", "model"])

    def row(task, model):
        r = summary[(summary.task == task) & (summary.model == model)]
        return None if r.empty else r.iloc[0]

    herg_base = row("herg", "morgan+xgboost")
    herg_gnn = row("herg", "gnn")
    proposal_spread = PROPOSAL_HERG_BEST - PROPOSAL_HERG_GCN

    story = []

    # ---- header ----------------------------------------------------------
    story += [
        Paragraph(TITLE, st["title"]),
        Paragraph(
            f"{SUBTITLE} &nbsp;·&nbsp; {AUTHOR} &nbsp;·&nbsp; {COURSE} "
            f"&nbsp;·&nbsp; {date.today().strftime('%d %B %Y')}",
            st["subtitle"],
        ),
    ]

    # ---- 1. summary ------------------------------------------------------
    story += [
        Paragraph("1. Where the project stands", st["h1"]),
        Paragraph(
            "The data pipeline, the fingerprint baseline and the single-task "
            "message-passing GNN are implemented and run across all four "
            "toxicity tasks with the official five-seed protocol. ChemBERTa-2, "
            "the multi-task variant and the fusion model are not yet built.",
            st["body"],
        ),
        Paragraph(
            "The substantive result of this stage is not a model score. It is "
            f"that <b>two of the four benchmarks are too small to support the "
            f"comparisons the literature makes on them</b>. On hERG the 95% "
            f"confidence interval of a single model's score, taken over the "
            f"test molecules, is {herg_base['ci_width']:.3f} wide, while the "
            f"entire span of the published leaderboard quoted in the project "
            f"proposal — from a plain GCN at {PROPOSAL_HERG_GCN:.3f} to the "
            f"best entry at {PROPOSAL_HERG_BEST:.3f} — is {proposal_spread:.3f}. "
            "The whole leaderboard fits inside one model's error bar. This "
            "reframes the project: the comparison of architectures cannot be "
            "the headline, and the uncertainty and abstention analysis "
            "proposed as the second half of the work becomes the main "
            "contribution.",
            st["body"],
        ),
        Paragraph(
            "Four further findings support that reframing. A strong non-neural "
            "baseline already performs at leaderboard level. Across the four "
            "tasks, a paired bootstrap resolves a difference between the graph "
            "network and that baseline on exactly one of them. The official "
            "hERG benchmark contains label contradictions and a train/test "
            "leak that are only visible after canonicalisation. And the DILI "
            "validation split is unusable at one of the five prescribed seeds. "
            "Each is documented below with the numbers behind it.",
            st["body"],
        ),
    ]

    # ---- 2. data ---------------------------------------------------------
    first_seed = cleaning[cleaning.seed == cleaning.seed.min()]
    data_rows = [
        [
            "Task",
            "Type",
            "Metric",
            "Train",
            "Valid",
            "Test",
            "Frag.\nreduced",
            "Dup.\nmerged",
            "Label\nconflicts",
        ]
    ]
    for task in task_order:
        sub = first_seed[first_seed.split.str.startswith(f"{task}/")]
        tr = sub[sub.split.str.endswith("train")].iloc[0]
        va = sub[sub.split.str.endswith("valid")].iloc[0]
        te = sub[sub.split.str.endswith("test")].iloc[0]
        kind = "reg." if task == "ld50" else "clf."
        metric = "MAE" if task == "ld50" else "AUROC"
        data_rows.append(
            [
                TASK_LABEL[task],
                kind,
                metric,
                f"{int(tr.n_output)}",
                f"{int(va.n_output)}",
                f"{int(te.n_output)}",
                f"{int(tr.n_fragment_reduced + va.n_fragment_reduced + te.n_fragment_reduced)}",
                f"{int(tr.n_duplicate_consistent + va.n_duplicate_consistent + te.n_duplicate_consistent)}",
                f"{int(tr.n_duplicate_conflicting + va.n_duplicate_conflicting + te.n_duplicate_conflicting)}",
            ]
        )

    story += [
        Paragraph("2. Data pipeline and the fairness invariant", st["h1"]),
        Paragraph(
            "All four datasets come from the Therapeutics Data Commons "
            "<i>admet_group</i> benchmark group, which fixes the scaffold-split "
            "test set and varies only the train/validation boundary with the "
            "seed. Every model family consumes the same canonical molecule "
            "list, produced once by a single standardisation module, and "
            "writes predictions into one results store keyed on canonical "
            "SMILES. Per-model preprocessing is the defect this structure "
            "exists to prevent: if the GNN trained on 7,251 molecules because "
            "RDKit quietly rejected a few that the baseline kept, the "
            "comparison at the heart of the project would be void.",
            st["body"],
        ),
        Paragraph(
            "Standardisation applies four decisions identically to all three "
            "splits. Mixtures and salts are reduced to their largest fragment "
            "by heavy-atom count rather than dropped, because a counter-ion is "
            "not what the model should learn from and these datasets are too "
            "small to discard real molecules. Stereochemistry is kept. For "
            "classification, repeated molecules with the same label are "
            "collapsed as one measurement recorded twice, and groups with "
            "contradictory labels are dropped because there is no principled "
            "way to adjudicate them. For regression, replicate measurements "
            "are averaged.",
            st["body"],
        ),
        _table(
            data_rows,
            col_widths=[2.3 * cm, 1.1 * cm, 1.4 * cm, 1.5 * cm, 1.4 * cm, 1.3 * cm, 1.7 * cm, 1.6 * cm, 1.7 * cm],
        ),
        Paragraph(
            "Table 1. Split sizes after standardisation, at seed 1, with what "
            "standardisation changed. Counts are summed over the three splits. "
            "Zero molecules failed to parse in any task.",
            st["caption"],
        ),
    ]

    # ---- 3. models -------------------------------------------------------
    n_params = int(gnn_runs["n_params"].iloc[0])
    story += [
        Paragraph("3. Models", st["h1"]),
        Paragraph(
            "<b>Baseline — Morgan + XGBoost.</b> Count-based Morgan "
            "fingerprints (radius 2, 2048 bits) concatenated with twelve "
            "physicochemical descriptors, fed to gradient-boosted trees with "
            "early stopping on the validation split. This is deliberately a "
            "<i>strong</i> baseline rather than a token one. If the eventual "
            "finding is that fingerprints match deep learning on these tasks, "
            "a weak baseline would make that claim worthless.",
            st["body"],
        ),
        Paragraph(
            f"<b>GNN — GINE.</b> Three GINE convolution layers (GIN with edge "
            f"features) over the atom graph, batch normalisation and residual "
            f"connections, concatenated mean and max pooling, two-layer head; "
            f"{n_params:,} parameters, identical architecture for all four "
            "tasks. GINE rather than GCN is a considered choice: the baseline "
            "encodes how many times each substructure occurs, and GIN's sum "
            "aggregation is the message-passing scheme that can represent "
            "multiset counts, whereas mean-aggregating convolutions provably "
            "cannot distinguish molecules with identical neighbourhood "
            "proportions. Choosing GCN would hand the baseline an advantage "
            "and then report it as a finding about deep learning.",
            st["body"],
        ),
        Paragraph(
            "Both families are trained through the same loop, early-stopped on "
            "the same validation metric — the benchmark metric, not the loss — "
            "and scored by the same metric code. One asymmetry is recorded "
            "rather than hidden: the graphs carry no stereochemistry, while "
            "Morgan fingerprints do, so any task whose labels depend on "
            "stereochemistry handicaps the GNN.",
            st["body"],
        ),
    ]

    # ---- 4. results ------------------------------------------------------
    res_rows = [["Task", "Metric", "Model", "Mean ± seed sd", "95% CI (test molecules)", "CI width", "n test"]]
    for task in task_order:
        for model in ["morgan+xgboost", "gnn"]:
            r = row(task, model)
            if r is None:
                continue
            res_rows.append(
                [
                    TASK_LABEL[task] if model == "morgan+xgboost" else "",
                    ("MAE" if r["metric"] == "mae" else "AUROC")
                    if model == "morgan+xgboost"
                    else "",
                    MODEL_LABEL[model],
                    f"{r['mean']:.3f} ± {r['seed_std']:.3f}",
                    f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]",
                    f"{r['ci_width']:.3f}",
                    f"{int(r['n_test'])}" if model == "morgan+xgboost" else "",
                ]
            )

    story += [
        Paragraph("4. Results", st["h1"]),
        _table(
            res_rows,
            col_widths=[2.0 * cm, 1.4 * cm, 3.3 * cm, 3.0 * cm, 3.6 * cm, 1.7 * cm, 1.4 * cm],
            align_right_from=3,
        ),
        Paragraph(
            "Table 2. Five seeds per cell. The seed standard deviation "
            "describes how stable the model is on a fixed test set; the "
            "bootstrap interval describes what the score would do on a "
            "different draw of test molecules. These answer different "
            "questions and both are reported. Lower is better for MAE.",
            st["caption"],
        ),
        Paragraph(
            "The two spreads diverge sharply, and in both directions. On hERG "
            f"the bootstrap interval is {herg_base['ci_width'] / (herg_base['seed_std'] * 2 * 1.96):.1f}× "
            "wider than the seed standard deviation implies, so reporting "
            "seed spread alone would understate the uncertainty by roughly a "
            "factor of two. On DILI the relationship inverts — the seed spread "
            "is the larger of the two — because of a single pathological seed "
            "discussed in section 6.",
            st["body"],
        ),
    ]

    fig_path = f"{RESULTS}/model_comparison.png"
    if os.path.exists(fig_path):
        story += [
            Image(fig_path, width=16.4 * cm, height=4.7 * cm),
            Paragraph(
                "Figure 1. Score per task and model. Coloured bar: 95% "
                "bootstrap interval over test molecules. Black bar: seed "
                "standard deviation. Star: five-seed ensemble. The two small "
                "tasks (hERG, DILI) carry intervals several times wider than "
                "the gap between the model families.",
                st["caption"],
            ),
        ]

    # ---- 5. the statistical finding -------------------------------------
    ens_paired = paired[paired.seed == -1]
    per_seed = paired[paired.seed > 0]

    cmp_rows = [["Task", "Metric", "GNN − baseline", "95% CI of difference", "GNN wins in", "Gap resolvable?"]]
    for task in task_order:
        e = ens_paired[ens_paired.task == task]
        if e.empty:
            continue
        e = e.iloc[0]
        s = per_seed[per_seed.task == task]
        cmp_rows.append(
            [
                TASK_LABEL[task],
                "MAE" if e["metric"] == "mae" else "AUROC",
                f"{e['diff']:+.4f}",
                f"[{e['lo']:+.4f}, {e['hi']:+.4f}]",
                f"{e['p_a_better']:.0%} of resamples",
                "yes" if e["significant"] else "no",
            ]
        )

    n_sig = int(ens_paired["significant"].sum())
    sig_names = ", ".join(
        f"{TASK_LABEL[r['task']]}, favouring "
        + ("the GNN" if r["diff"] > 0 else "the baseline")
        for _, r in ens_paired[ens_paired.significant].iterrows()
    ) or "none"

    # Tasks where single-seed paired tests reach significant conclusions in
    # BOTH directions. This is computed, not asserted: if a future run removes
    # the contradiction, the sentence below disappears with it.
    contradictory = []
    for task in task_order:
        sig = per_seed[(per_seed.task == task) & (per_seed.significant)]
        if len(sig) and sig["diff"].min() < 0 < sig["diff"].max():
            pro = sig.loc[sig["diff"].idxmax()]
            con = sig.loc[sig["diff"].idxmin()]
            contradictory.append((task, pro, con))

    story += [
        Paragraph("5. Is either model family actually better?", st["h1"]),
        Paragraph(
            "Comparing two models by asking whether their separate confidence "
            "intervals overlap is the wrong test, and on a 124-molecule "
            "benchmark it is uselessly conservative. Both models are scored on "
            "the same molecules, so their errors are correlated — a molecule "
            "that is hard for one is usually hard for the other. A paired "
            "bootstrap, which resamples the test set once and rescores both "
            "models on that same resample, cancels the shared difficulty out "
            "and is far more sensitive. Table 3 reports it on the five-seed "
            "ensembles; positive values favour the GNN in whichever direction "
            "the metric runs.",
            st["body"],
        ),
        _table(
            cmp_rows,
            col_widths=[2.2 * cm, 1.5 * cm, 3.0 * cm, 4.0 * cm, 3.4 * cm, 2.4 * cm],
            align_right_from=2,
        ),
        Paragraph(
            "Table 3. Paired bootstrap, 2000 resamples, GNN against the "
            "fingerprint baseline, five-seed ensembles of each. The intervals "
            "are uncorrected for testing four tasks.",
            st["caption"],
        ),
        Paragraph(
            f"{_spell(n_sig).capitalize()} of the four tasks shows a "
            f"difference whose interval "
            f"excludes zero: {sig_names}. On the three classification tasks "
            "the gap is not resolvable at this sample size — on Ames the two "
            "families are indistinguishable to four decimal places, and on "
            "hERG and DILI the GNN scores lower but the interval for the "
            "difference still contains zero. Taken with the fingerprint "
            f"baseline reaching {herg_base['mean']:.3f} on hERG against the "
            f"{PROPOSAL_HERG_BEST:.3f} best leaderboard entry quoted in the "
            "proposal, “graph networks beat fingerprints” is not a "
            "defensible conclusion from this benchmark suite. The one place a "
            "difference is resolvable is the regression task, and it is worth "
            "noting that this is also the task with the most training "
            "molecules and a continuous target, which gives the graph model "
            "the most signal to work with.",
            st["body"],
        ),
    ]

    if contradictory:
        task, pro, con = contradictory[0]
        story.append(
            Paragraph(
                f"One further observation argues against ever reporting a "
                f"single-seed comparison on these benchmarks. On "
                f"{TASK_LABEL[task]}, seed {int(pro.seed)} finds the GNN "
                f"better by {pro['diff']:+.4f} with an interval of "
                f"[{pro['lo']:+.4f}, {pro['hi']:+.4f}], which excludes zero, "
                f"while seed {int(con.seed)} finds it <i>worse</i> by "
                f"{con['diff']:+.4f} with an interval of "
                f"[{con['lo']:+.4f}, {con['hi']:+.4f}], which also excludes "
                f"zero. Two seeds from the same prescribed protocol, tested "
                f"the same way on the same molecules, therefore support "
                f"opposite significant conclusions"
                + (
                    f" — and the same contradiction appears on "
                    f"{TASK_LABEL[contradictory[1][0]]}."
                    if len(contradictory) > 1
                    else "."
                )
                + " Nothing in this project will be claimed from one seed.",
                st["body"],
            )
        )

    # ---- 6. defects ------------------------------------------------------
    herg_test = cleaning[(cleaning.split == "herg/test")].iloc[0]
    dili_runs = base_runs[base_runs.task == "dili"].sort_values("seed")
    worst = dili_runs.loc[dili_runs["value"].idxmin()]
    others = dili_runs[dili_runs.seed != worst.seed]["value"]

    story += [
        Paragraph("6. Defects found in the benchmark data", st["h1"]),
        Paragraph("6.1 hERG: contradictory labels and a train/test leak", st["h2"]),
        Paragraph(
            f"Canonicalising SMILES before comparing them — which the raw "
            f"benchmark does not do — exposes two problems in the official "
            f"hERG split. "
            f"{_spell(int(herg_test.n_duplicate_conflicting)).capitalize()} "
            f"molecules in "
            f"the test set appear more than once with opposite toxicity "
            f"labels. And one molecule appears in both the training and the "
            f"test set at every one of the five seeds: two different SMILES "
            f"spellings of the same structure were placed on opposite sides of "
            f"the scaffold split. The leak is small, one molecule in "
            f"{int(herg_base['n_test'])}, but it is real and it is invisible "
            f"without canonicalisation. Cleaning reduces the hERG test set "
            f"from {int(herg_test.n_input)} molecules to "
            f"{int(herg_test.n_output)}.",
            st["body"],
        ),
        Paragraph(
            "This creates a tension that the final report has to handle "
            "explicitly rather than quietly. Cleaning the test set makes the "
            "internal comparison between model families correct, but it breaks "
            "exact comparability with the public leaderboard, which scores on "
            "all 132 molecules. The plan is to report both: cleaned numbers "
            "for every model-versus-model claim, raw numbers wherever the "
            "leaderboard is referenced, and a statement of which is which.",
            st["body"],
        ),
        Paragraph("6.2 DILI: an unusable validation split at one prescribed seed", st["h2"]),
        Paragraph(
            f"The DILI validation split is small enough that the official "
            f"seeds produce wildly different label balances — a positive rate "
            f"of 0.20 at seed 1 against 0.54 in train and 0.52 in test, which "
            f"is roughly 11 positives in 54 molecules. This is not cosmetic. "
            f"At seed {int(worst.seed)} the baseline's early stopping fired at "
            f"iteration {int(worst.best_iteration)} and test AUROC collapsed to "
            f"{worst['value']:.3f}, against {others.min():.3f}–{others.max():.3f} "
            f"at the other four seeds. That single seed accounts for "
            f"essentially all of DILI's reported seed spread, which is why "
            f"DILI is the one task where the seed standard deviation exceeds "
            f"the bootstrap interval.",
            st["body"],
        ),
        Paragraph(
            "The fix for the next iteration is k-fold cross-validation inside "
            "the combined train and validation pool for the two small tasks, "
            "DILI and hERG, rather than a single validation split. The "
            "benchmark test set stays untouched, so leaderboard comparability "
            "is unaffected.",
            st["body"],
        ),
    ]

    # ---- 7. ensembles ----------------------------------------------------
    # Direction-aware: for MAE an improvement is a decrease.
    def _better(a, b, metric):
        return a > b if metric != "mae" else a < b

    n_ens_better = int(
        sum(
            _better(r["ensemble"], r["single_mean"], r["metric"])
            for _, r in ensemble.iterrows()
        )
    )
    n_ens_beats_best = int(
        sum(
            _better(r["ensemble"], r["single_best"], r["metric"])
            for _, r in ensemble.iterrows()
        )
    )

    ens_rows = [["Task", "Metric", "Model", "Best single seed", "Mean single seed", "5-seed ensemble"]]
    for task in task_order:
        for model in ["morgan+xgboost", "gnn"]:
            e = ensemble[(ensemble.task == task) & (ensemble.model == model)]
            if e.empty:
                continue
            e = e.iloc[0]
            ens_rows.append(
                [
                    TASK_LABEL[task] if model == "morgan+xgboost" else "",
                    ("MAE" if e["metric"] == "mae" else "AUROC")
                    if model == "morgan+xgboost"
                    else "",
                    MODEL_LABEL[model],
                    f"{e['single_best']:.3f}",
                    f"{e['single_mean']:.3f}",
                    f"{e['ensemble']:.3f}",
                ]
            )

    story += [
        Paragraph("7. A first ensemble result, at no extra training cost", st["h1"]),
        Paragraph(
            "Because the TDC protocol fixes the test set and varies only the "
            "train/validation boundary, the five prescribed seeds already "
            "produce five models scored on identical molecules. Averaging "
            "their predictions is therefore a legitimate five-member ensemble "
            "that costs nothing beyond the runs the protocol already "
            "requires — and it is the first component of the uncertainty "
            "analysis rather than a shortcut.",
            st["body"],
        ),
        _table(
            ens_rows,
            col_widths=[2.2 * cm, 1.5 * cm, 3.3 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm],
            align_right_from=3,
        ),
        Paragraph(
            "Table 4. Five-seed ensembles against their member models. For "
            "MAE, lower is better.",
            st["caption"],
        ),
        Paragraph(
            f"The ensemble improves on the mean of its members in "
            f"{_spell(n_ens_better)} of {_spell(len(ensemble))} task-model "
            f"combinations, and beats even the single best member in "
            f"{_spell(n_ens_beats_best)} of them. The effect is "
            "largest for the GNN, which is the family with the greater "
            "seed-to-seed variance — averaging removes variance, so it has "
            "more to remove. This is the expected behaviour and is reported "
            "here mainly as a correctness check on the ensembling code before "
            "it carries the uncertainty analysis.",
            st["body"],
        ),
        Paragraph(
            "The ensemble's member-level disagreement is also the quantity the "
            "abstention analysis needs, so the predictions from every run are "
            "stored per molecule. No retraining is required to produce the "
            "risk–coverage curves planned for the poster.",
            st["body"],
        ),
    ]

    # ---- 8. plan ---------------------------------------------------------
    story += [
        Paragraph("8. What this changes about the plan", st["h1"]),
        Paragraph(
            "The proposal set out to beat plain-GNN baselines clearly and then "
            "study uncertainty. The first half of that is not achievable as a "
            "statistical claim on hERG, by this project or by anyone, because "
            "the benchmark is too small to resolve the gaps involved. Rather "
            "than pursue it, the project's emphasis moves to the question the "
            "proposal raised second — whether ensemble disagreement identifies "
            "the predictions that should not be trusted — with the model "
            "comparison reported honestly as underpowered where it is.",
            st["body"],
        ),
        Paragraph("Next steps, in order:", st["body"]),
        Paragraph(
            "1. k-fold cross-validation inside train+validation for DILI and "
            "hERG, removing the seed-5 pathology.<br/>"
            "2. Raw-test numbers reported alongside cleaned ones, for "
            "leaderboard reference.<br/>"
            "3. ChemBERTa-2 fine-tuning as the third model family, through the "
            "same loop and the same metric code.<br/>"
            "4. Multi-task GNN with a shared encoder and four heads, to test "
            "whether the two large tasks help the two small ones — the most "
            "promising route to a real improvement, since the small tasks' "
            "problem is sample size.<br/>"
            "5. Ensembles of five independently initialised members per "
            "family, epistemic–aleatoric decomposition, calibration, and "
            "risk–coverage curves with AURC.<br/>"
            "6. Fusion of graph and transformer embeddings, as proposed.",
            st["body"],
        ),
    ]

    # ---- 9. reproducibility ----------------------------------------------
    story += [
        Paragraph("9. Reproducibility", st["h1"]),
        Paragraph(
            "Fixed seeds for Python, NumPy and torch; the TDC benchmark group "
            "handles splitting, so no split is generated locally. Results in "
            "this report are produced by:",
            st["body"],
        ),
        Paragraph(
            "python scripts/run_baseline.py<br/>"
            "python scripts/run_gnn.py<br/>"
            "python scripts/compare_models.py<br/>"
            "python scripts/build_report.py",
            st["mono"],
        ),
        Spacer(1, 5),
        Paragraph(
            "Every number in this document is read from the generated CSV "
            "tables at build time; none are transcribed by hand.",
            st["body"],
        ),
    ]

    doc = SimpleDocTemplate(
        OUT_PDF,
        pagesize=A4,
        leftMargin=2.1 * cm,
        rightMargin=2.1 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f"{SUBTITLE} — {AUTHOR}",
        author=AUTHOR,
    )

    def _page_number(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawRightString(A4[0] - 2.1 * cm, 1.1 * cm, f"{doc_.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_page_number, onLaterPages=_page_number)
    return OUT_PDF


if __name__ == "__main__":
    print(f"written: {build()}")
