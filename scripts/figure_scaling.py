"""The two figures the scaling check earns.

    python scripts/figure_scaling.py

**scaling_resolution.png** -- the project's headline, and the one figure that
makes its whole argument visible at a glance. Two panels, same hERG endpoint,
same code, same protocol; only the number of test molecules differs. On the
left the three families' confidence intervals overlap so heavily that nothing
can be concluded. On the right they do not. The reader sees the measurement
improve rather than being asked to trust a p-value.

**scaling_abstention.png** -- the uncertainty half: error rate against
coverage, with the chance band drawn rather than described, so "this signal
beats chance" is something the reader can check by eye.

Two figures and not one combined panel-row, deliberately. The first encodes
*model family* in colour; the second encodes *uncertainty signal*. Putting
them in one figure would make the same three hues mean two different things
side by side, which is the kind of error that survives review precisely
because each panel looks fine on its own.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from toxdl.utils.results import RESULTS_DIR

# Slots 1-3 of the project's validated categorical palette -- the three that
# clear the colourblind separation floors on the all-pairs test that small
# multiples require. Colour follows the entity, not its rank, so a family
# keeps its hue in every figure and every later version of it.
FAMILY_COLORS = {
    "morgan+xgboost": "#257de0",
    "gnn": "#f47230",
    "chemberta": "#00b894",
}
FAMILY_LABELS = {
    "morgan+xgboost": "Morgan + XGBoost",
    "gnn": "Message-passing GNN",
    "chemberta": "ChemBERTa-2",
}
# Same three slots, a separate figure, a separate meaning. Safe because the
# two figures are never read side by side with one shared legend.
SIGNAL_COLORS = {
    "confidence_ensemble": "#257de0",
    "epistemic_var": "#f47230",
    "distance_to_train": "#00b894",
}
SIGNAL_LABELS = {
    "confidence_ensemble": "Confidence",
    "epistemic_var": "Ensemble disagreement",
    "distance_to_train": "Distance to training set",
}
# The bar chart shows all six signals, including three the curve panel leaves
# out. Spelling them out there matters more: "epistemic mi" and "aleatoric"
# are the raw column names, and a reader cannot be expected to expand them --
# nor to see that variance and mutual information are two measures of the
# same thing. Every label is capitalised, so the grey/colour distinction
# carries emphasis and nothing else.
BAR_LABELS = {
    "confidence_ensemble": "Confidence (ensemble)",
    "confidence_single": "Confidence (single model)",
    "aleatoric": "Aleatoric (data noise)",
    "epistemic_var": "Disagreement (variance)",
    "epistemic_mi": "Disagreement (mutual information)",
    "distance_to_train": "Distance to training set",
}

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#cccccc"

FAMILIES = ["morgan+xgboost", "gnn", "chemberta"]

# Every fontsize in this file is written as its on-screen value times FS, so
# one number rescales all of them together. This exists for the A1 poster: a
# figure drawn 11 inches wide and then printed 10.4 inches wide reproduces its
# point sizes almost exactly, so the 8pt tick labels that read fine in a PDF
# print at 8pt on a poster read from two metres away. Scaling the type up
# before export is the only fix that keeps the line weights and layout the
# figure was composed with. FS = 1.0 reproduces the committed figures byte for
# byte; the poster build passes ~2 and writes to suffixed filenames.
FS = 1.0
SUFFIX = ""


def _out(name: str) -> str:
    """Output path for ``name``, with the run's suffix before the extension."""
    stem, _, ext = name.rpartition(".")
    return f"{RESULTS_DIR}/{stem}{SUFFIX}.{ext}"


def _spines(ax, left: bool = False) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(left)
    if left:
        ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, labelsize=8 * FS, colors=TEXT_SECONDARY)
    ax.set_axisbelow(True)


def resolution_figure(poster: bool = False) -> None:
    """Benchmark hERG beside herg_karim, on one shared x-axis.

    ``poster`` emits a flatter variant with no figure title and no caption.
    Not a cosmetic preference: on the poster the surrounding panel already
    carries the heading and the explanation, so repeating them costs ~170px
    of vertical space on a fixed-height A3 canvas that is already full --
    and a figure captioned twice reads as a mistake. The report version
    keeps both, because there it travels alone.
    """
    bench = pd.read_csv(f"{RESULTS_DIR}/family_scores.csv")
    bench = bench[bench.task == "herg"]
    scale = pd.read_csv(f"{RESULTS_DIR}/scaling_scores.csv")

    panels = [
        ("Benchmark hERG", bench, int(bench["n_test"].iloc[0])),
        ("herg_karim (same endpoint)", scale, int(scale["n_test"].iloc[0])),
    ]

    # One shared x range across both panels. This is the entire point of the
    # figure: an interval that looks wide on the left and narrow on the right
    # must be measured against the same ruler, or the comparison is theatre.
    lo = min(p[1]["ens_ci_lo"].min() for p in panels)
    hi = max(p[1]["ens_ci_hi"].max() for p in panels)
    # 16%, not 4%: at 4% the widest interval's right end sat 0.009 from the
    # frame and the two narrowest started flush against the left one, so all
    # three read as clipped rather than as measured. The ticks are then
    # placed to bracket the data, so no bar ends past the last one.
    pad = 0.16 * (hi - lo)
    x_lo, x_hi = lo - pad, hi + pad
    ticks = np.arange(np.floor(x_lo * 20) / 20,
                      np.ceil(x_hi * 20) / 20 + 1e-9, 0.05)
    ticks = ticks[(ticks >= x_lo) & (ticks <= x_hi)]

    # At FS > 1 the canvas has to grow with the type or the layout breaks:
    # the two panel titles run into each other and the rightmost "±" label is
    # clipped. Type scales but tick labels, titles and the legend keep their
    # *physical* band heights only if the figure gets taller and wider to
    # match, so poster mode trades panel area for label room.
    figsize = (12.0, 2.9) if poster else (11, 3.4)
    if poster and FS > 1.2:
        figsize = (12.0 + 3.4 * (FS - 1.0), 2.9 + 1.5 * (FS - 1.0))
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True)

    for ax, (title, df, n_test) in zip(axes, panels):
        for i, fam in enumerate(FAMILIES):
            row = df[df.model == fam]
            if row.empty:
                continue
            r = row.iloc[0]
            y = len(FAMILIES) - 1 - i
            color = FAMILY_COLORS[fam]

            # Thick: bootstrap CI over test molecules -- the quantity that
            # decides whether any gap means anything.
            ax.plot([r["ens_ci_lo"], r["ens_ci_hi"]], [y, y],
                    color=color, linewidth=2.0, solid_capstyle="round", zorder=2)
            # Thin, offset: seed-to-seed spread of single models. A different
            # question, drawn differently on purpose.
            ax.plot([r["single_mean"] - r["single_std"],
                     r["single_mean"] + r["single_std"]],
                    [y + 0.2, y + 0.2],
                    color=color, linewidth=1.0, alpha=0.55, zorder=2)
            # 2px surface ring, so overlapping marks stay separable.
            ax.scatter([r["ensemble"]], [y], s=70, color=color, zorder=4,
                       edgecolors="white", linewidths=1.2)
            ax.scatter([r["single_mean"]], [y + 0.2], s=22, facecolors="white",
                       edgecolors=color, linewidths=1.4, zorder=3)
            ax.annotate(f"{r['ensemble']:.3f}", (r["ensemble"], y),
                        textcoords="offset points", xytext=(0, -14 * FS),
                        ha="center", fontsize=8 * FS, color=TEXT_PRIMARY)
            ax.annotate(f"±{r['ens_ci_width'] / 2:.3f}",
                        (r["ens_ci_hi"], y), textcoords="offset points",
                        xytext=(6 * FS, -3 * FS), ha="left", fontsize=7.5 * FS,
                        color=TEXT_SECONDARY)

        ax.set_yticks(range(len(FAMILIES)))
        ax.set_yticklabels(
            [FAMILY_LABELS[f] for f in reversed(FAMILIES)]
            if title.startswith("Benchmark") else ["" for _ in FAMILIES],
            fontsize=8.5 * FS, color=TEXT_PRIMARY,
        )
        ax.set_ylim(-0.6, len(FAMILIES) - 0.3)
        ax.set_xlim(x_lo, x_hi)
        ax.set_xticks(ticks)
        ax.set_title(f"{title}   n = {n_test:,}", fontsize=10 * FS,
                     color=TEXT_PRIMARY, pad=8)
        ax.set_xlabel("AUROC   (higher is better →)", fontsize=8 * FS,
                      color=TEXT_SECONDARY)
        ax.grid(axis="x", alpha=0.25, linewidth=0.6)
        _spines(ax)

    if not poster:
        fig.suptitle(
            "Same endpoint, same models, same code — only the test set "
            "size differs",
            fontsize=11.5 * FS, color=TEXT_PRIMARY, y=1.06,
        )
    # Legend below the panels rather than above them. Above, it has to share a
    # band with the suptitle and both panel titles, and matplotlib will not
    # reflow them around each other -- the three collide at any figure width.
    if poster:
        # On the poster the y axis already names all three families, so a
        # legend repeating them explains nothing. What is genuinely
        # unexplained there is why every row carries two marks -- which the
        # report variant answers in a caption the poster drops. Spend the
        # band on that instead.
        key = [
            plt.Line2D([], [], color=TEXT_SECONDARY, marker="o",
                       linewidth=2.0, markersize=6,
                       markerfacecolor=TEXT_SECONDARY,
                       markeredgecolor="white", markeredgewidth=1.0,
                       label="5-seed ensemble, bar = 95% bootstrap CI "
                             "over test molecules"),
            plt.Line2D([], [], color=TEXT_SECONDARY, marker="o",
                       linewidth=1.0, alpha=0.55, markersize=4.5,
                       markerfacecolor="white",
                       markeredgecolor=TEXT_SECONDARY, markeredgewidth=1.4,
                       label="single models, bar = mean \u00b1 SD across "
                             "the 5 seeds"),
        ]
        fig.legend(handles=key, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.13), fontsize=8.5 * FS,
                   labelcolor=TEXT_SECONDARY, columnspacing=2.0,
                   handletextpad=0.6)
    else:
        handles = [
            plt.Line2D([], [], color=FAMILY_COLORS[f], marker="o",
                       linewidth=2.0, markersize=6, markeredgecolor="white",
                       markeredgewidth=1.0, label=FAMILY_LABELS[f])
            for f in FAMILIES
        ]
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
                   bbox_to_anchor=(0.5, 0.04), fontsize=9 * FS,
                   labelcolor=TEXT_PRIMARY, columnspacing=2.4,
                   handletextpad=0.6)

    # The encoding belongs in a caption, not a second legend: a legend
    # explaining thick-versus-thin would compete with the one carrying identity.
    if not poster:
        fig.text(
            0.5, -0.17,
            "Dot = 5-seed ensemble, thick bar = 95% bootstrap CI over test "
            "molecules, hollow dot and thin bar = mean ± SD across seeds.\n"
            "Both panels share one AUROC axis, so interval widths are "
            "directly comparable; the two datasets differ, so the scores "
            "themselves are not.",
            ha="center", fontsize=8 * FS, color=TEXT_SECONDARY,
        )
    if poster and FS > 1.2:
        # Wider gutter so the left panel's "±0.086" cannot reach the right
        # panel's y axis, and room on the left for the family names at
        # poster type.
        fig.subplots_adjust(bottom=0.26, top=0.88, left=0.17, right=0.985,
                            wspace=0.16)
    else:
        fig.subplots_adjust(bottom=0.30 if poster else 0.26,
                            top=0.90 if poster else 0.82, wspace=0.08)

    path = _out("poster_scaling_resolution.png" if poster
                else "scaling_resolution.png")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def abstention_figure(poster: bool = False) -> None:
    """Error rate against coverage, with the chance band drawn.

    ``poster`` drops the two-line footnote, for the same reason
    ``resolution_figure`` does: the surrounding panel carries it. Here it is
    not only duplication. The footnote is one very long line, and
    ``bbox_inches="tight"`` sizes the exported canvas around the widest
    element, so at poster type scale the caption alone stretched the image
    from 2.6:1 to 3.8:1 -- which, at a fixed placed width, shrank every label
    in the figure back below legibility. The caption was making the figure
    unreadable in order to explain it.
    """
    curves = pd.read_csv(f"{RESULTS_DIR}/scaling_curves.csv")
    signals = pd.read_csv(f"{RESULTS_DIR}/scaling_signals.csv")

    # The deployed-model choice: the best single family, on the uncoupled risk.
    # error01 rather than brier because Brier risk is a function of the
    # predicted probability and so is the confidence signal, which hands
    # confidence part of its own answer (see uncertainty.per_molecule_risk).
    ensemble = "morgan+xgboost"
    variant = "error01"
    sub = curves[(curves.ensemble == ensemble) & (curves.risk_variant == variant)]
    if sub.empty:
        print("no curve rows for the chosen ensemble; skipping abstention figure")
        return

    # As in resolution_figure: the canvas grows with the type, or the two
    # panel titles and the two x-axis labels collide across the gutter.
    figsize = (11, 3.6)
    if poster and FS > 1.2:
        figsize = (11 + 4.0 * (FS - 1.0), 3.6 + 2.2 * (FS - 1.0))
    fig, axes = plt.subplots(1, 2, figsize=figsize,
                             layout="constrained" if poster and FS > 1.2
                             else None)

    # ---- left: risk against coverage ----------------------------------
    ax = axes[0]
    full = sub[sub.signal == "confidence_ensemble"].sort_values("coverage")
    base_risk = float(full[np.isclose(full.coverage, 1.0)]["risk"].iloc[0])

    # Chance band: keeping a random subset leaves the error rate unchanged, so
    # the honest null is a flat line at the full-coverage error rate. Drawn,
    # not described, so "better than chance" is checkable by eye.
    ax.axhline(base_risk, color=GRID, linewidth=1.0, linestyle="--", zorder=1)
    ax.annotate("abstain at random (no improvement)", (0.03, base_risk),
                textcoords="offset points", xytext=(0, 5 * FS), fontsize=7.5 * FS,
                color=TEXT_SECONDARY)

    # Direct labels at the low-coverage end, where the curves are furthest
    # apart, so identity never rests on colour alone. The vertical offsets are
    # explicit because confidence and disagreement converge to within 0.02 of
    # each other there and their labels would otherwise overlap.
    # Confidence and disagreement start within 0.02 of each other, so these
    # offsets have to do all the separating. At +10/-11 the two labels sat one
    # directly above the other and both lay over the curves; pushed apart and
    # further right, each one clears the other and the lines it names.
    label_dy = {
        "distance_to_train": 10,
        "epistemic_var": 22,
        "confidence_ensemble": -13,
    }
    label_dx = {
        "distance_to_train": 6,
        "epistemic_var": 16,
        "confidence_ensemble": 10,
    }
    for sig, color in SIGNAL_COLORS.items():
        s = sub[sub.signal == sig].sort_values("coverage")
        if s.empty:
            continue
        ax.plot(s.coverage, s.risk, color=color, linewidth=2.0, zorder=3)
        head = s.iloc[0]
        ax.annotate(SIGNAL_LABELS[sig], (head.coverage, head.risk),
                    textcoords="offset points",
                    xytext=(label_dx[sig] * FS, label_dy[sig] * FS),
                    ha="left", va="center", fontsize=8.5 * FS, color=color,
                    )

    ax.set_xlabel("coverage (fraction of molecules the model answers on)",
                  fontsize=8 * FS, color=TEXT_SECONDARY)
    ax.set_ylabel("error rate among answered   (lower is better ↓)"
                  if not poster else "error rate among answered  ↓",
                  fontsize=8 * FS, color=TEXT_SECONDARY)
    # The full title runs back far enough at poster type to touch the rotated
    # y-label, which constrained_layout will not resolve because the two
    # belong to different artists.
    ax.set_title(f"Abstention works: {FAMILY_LABELS[ensemble]}, "
                 f"n = {int(signals['n_test'].iloc[0]):,}"
                 if not poster
                 else f"Abstention works  (n = "
                      f"{int(signals['n_test'].iloc[0]):,})",
                 fontsize=10 * FS, color=TEXT_PRIMARY, pad=8)
    ax.set_xlim(-0.02, 1.15)
    ax.grid(alpha=0.25, linewidth=0.6)
    _spines(ax, left=True)

    # ---- right: nAURC against the chance bar --------------------------
    ax = axes[1]
    s = signals[(signals.ensemble == ensemble) & (signals.risk_variant == variant)]
    s = s.sort_values("naurc", ascending=False)
    bar = float(s["null_p5"].iloc[0])

    for i, (_, r) in enumerate(s.iterrows()):
        color = SIGNAL_COLORS.get(r["signal"], "#999999")
        # 4px rounded data-end anchored to the baseline at 0 (the oracle).
        ax.barh(i, r["naurc"], height=0.55, color=color, zorder=3)
        ax.annotate(f"{r['naurc']:.3f}", (r["naurc"], i),
                    textcoords="offset points", xytext=(5 * FS, 0), va="center",
                    fontsize=8 * FS, color=TEXT_PRIMARY)

    ax.axvline(bar, color="#d14343", linewidth=1.4, zorder=4)
    # Anchored inside the axes, below the top bar. Anchoring it to len(s) put
    # it above the last row and bbox_inches="tight" clipped it away.
    # "chance bar 0.94" beside an axis reading "1 = chance" is a flat
    # contradiction to anyone who has not read the caption. Say which one is
    # measured and where it comes from.
    ax.annotate(f"measured chance: {bar:.2f}   "
                f"(5th pct of 1,000 random orderings)",
                (bar, len(s) - 1 + 0.45),
                textcoords="offset points", xytext=(0, 2 * FS), ha="right",
                va="bottom", fontsize=7.5 * FS, color="#d14343")
    ax.axvline(0.0, color=GRID, linewidth=1.0)

    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(
        [BAR_LABELS.get(v, SIGNAL_LABELS.get(v, v.replace("_", " ")))
         for v in s["signal"]],
        fontsize=8.5 * FS, color=TEXT_PRIMARY,
    )
    ax.set_xlabel("normalised AURC   (0 = perfect ordering;  lower is better ←)",
                  fontsize=8 * FS, color=TEXT_SECONDARY)
    ax.set_title("Every signal now resolvably beats chance",
                 fontsize=10 * FS, color=TEXT_PRIMARY, pad=8)
    ax.set_xlim(0, max(1.05, float(s["naurc"].max()) * 1.18))
    # A clear band above the top bar for the chance-bar note. Anchored to the
    # top row it sat straight on top of that bar’s own value label.
    ax.set_ylim(-0.7, len(s) - 1 + 1.05)
    ax.grid(axis="x", alpha=0.25, linewidth=0.6)
    _spines(ax)

    if not poster:
        fig.text(
            0.5, -0.1,
            "Risk is the 0/1 error rate, not Brier: Brier risk is a function of the "
            "predicted probability and so is the confidence signal, which would hand "
            "confidence part of its own answer.\nThe chance bar is the 5th percentile "
            "of 1,000 random orderings — on the 124-molecule benchmark that bar sat "
            "anywhere from 0.70 to 1.30, which is why this comparison needed a larger "
            "test set.",
            ha="center", fontsize=7.5 * FS, color=TEXT_SECONDARY,
        )

    path = _out("poster_abstention_signals.png" if poster
                else "scaling_abstention.png")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    global FS, SUFFIX

    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--font-scale", type=float, default=1.0,
        help="multiply every font size by this. 1.0 reproduces the committed "
             "figures; the A1 poster uses ~2 so labels survive printing",
    )
    ap.add_argument(
        "--suffix", default="",
        help="appended to every output filename before the extension, so a "
             "rescaled run cannot overwrite the figures FINDINGS.md cites",
    )
    ap.add_argument(
        "--only", nargs="*", default=None,
        choices=["resolution", "poster-resolution", "abstention",
                 "poster-abstention", "trap"],
        help="render a subset; default renders all four",
    )
    args = ap.parse_args()

    if args.font_scale != 1.0 and not args.suffix:
        raise SystemExit(
            "--font-scale without --suffix would overwrite the figures "
            "FINDINGS.md and the report cite with rescaled copies. Pass a "
            "suffix such as --suffix _a1."
        )
    FS = args.font_scale
    SUFFIX = args.suffix

    wanted = args.only or ["resolution", "poster-resolution", "abstention",
                           "trap"]
    if "resolution" in wanted:
        resolution_figure()
    if "poster-resolution" in wanted:
        resolution_figure(poster=True)
    if "abstention" in wanted:
        abstention_figure()
    if "poster-abstention" in wanted:
        abstention_figure(poster=True)
    if "trap" in wanted:
        auroc_trap_figure()




# --- appended: the AUROC trap, and why it was a small-sample artefact -------

TRAP_COLORS = {"herg_karim": "#257de0", "herg": "#b45309"}
TRAP_LABELS = {"herg_karim": "herg_karim  (n = 2,654)",
               "herg": "Benchmark hERG  (n = 124)"}


def _nearest(df: pd.DataFrame, col: str, value: float):
    """The row whose ``col`` is closest to ``value``. Used to anchor labels."""
    return df.iloc[int((df[col] - value).abs().to_numpy().argmin())]


def auroc_trap_figure() -> None:
    """Finding 12's trap, and the evidence that it does not generalise.

    On benchmark hERG, abstaining on the least confident molecules makes the
    selective AUROC *fall* while the error rate improves. The project reported
    that as a lesson -- report the error rate, not the AUROC. This figure
    tests whether the lesson is about abstention or about that test set.

    It is about the test set. hERG is 74% positive with 124 molecules, so
    discarding the unconfident molecules strips the negatives out and leaves
    AUROC with almost no class balance to measure; below 34% coverage there
    are no negatives at all and the metric is undefined. On herg_karim, which
    is 43% positive with 2,654 molecules, the retained balance barely moves
    and the selective AUROC *rises* from 0.858 to 0.937.

    Two panels sharing a coverage axis: the metric, then the composition that
    explains it. The second panel is the one that turns "AUROC fell" from a
    mystery into an artefact.
    """
    scale = pd.read_csv(f"{RESULTS_DIR}/scaling_curves.csv")
    bench = pd.read_csv(f"{RESULTS_DIR}/selective_curves.csv")

    s = scale[(scale.ensemble == "morgan+xgboost")
              & (scale.risk_variant == "error01")
              & (scale.signal == "confidence_ensemble")].sort_values("coverage")
    b = bench[(bench.task == "herg")
              & (bench.ensemble == "morgan+xgboost")
              & (bench.risk_variant == "brier")
              & (bench.signal == "confidence_ensemble")].sort_values("coverage")
    if s.empty or b.empty:
        print("missing curves for the trap figure; skipping")
        return

    series = [("herg_karim", s), ("herg", b)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))

    # ---- left: the official metric under abstention --------------------
    ax = axes[0]
    for key, df in series:
        d = df.dropna(subset=["metric_value"])
        ax.plot(d.coverage, d.metric_value, color=TRAP_COLORS[key],
                linewidth=2.0, zorder=3)
        # Anchored mid-curve, not at an end: at coverage 0 the two series
        # start on top of each other and at coverage 1 they converge again,
        # so both ends collide. They are furthest apart in the middle.
        anchor = _nearest(d, "coverage", 0.62)
        ax.annotate(TRAP_LABELS[key], (anchor.coverage, anchor.metric_value),
                    textcoords="offset points",
                    xytext=(0, (11 if key == "herg_karim" else -13) * FS),
                    ha="center", va="center", fontsize=8.5 * FS,
                    color=TRAP_COLORS[key])
    ax.set_title("Selective AUROC: rises, or collapses",
                 fontsize=10 * FS, color=TEXT_PRIMARY, pad=8)
    ax.set_xlabel("coverage", fontsize=8 * FS, color=TEXT_SECONDARY)
    ax.set_ylabel("AUROC on the retained molecules", fontsize=8 * FS,
                  color=TEXT_SECONDARY)
    ax.set_xlim(-0.02, 1.02)
    ax.grid(alpha=0.25, linewidth=0.6)
    _spines(ax, left=True)

    # ---- right: the composition that explains it -----------------------
    ax = axes[1]
    for key, df in series:
        ax.plot(df.coverage, df.positive_rate, color=TRAP_COLORS[key],
                linewidth=2.0, zorder=3)
        anchor = _nearest(df, "coverage", 0.62)
        ax.annotate(TRAP_LABELS[key], (anchor.coverage, anchor.positive_rate),
                    textcoords="offset points",
                    xytext=(0, (11 if key == "herg" else -13) * FS),
                    ha="center", va="center", fontsize=8.5 * FS,
                    color=TRAP_COLORS[key])
    # A balanced retained set is what AUROC needs to stay meaningful.
    ax.axhline(0.5, color=GRID, linewidth=1.0, linestyle="--", zorder=1)
    ax.annotate("balanced", (0.98, 0.5), textcoords="offset points",
                xytext=(0, 5 * FS), ha="right", fontsize=7.5 * FS, color=TEXT_SECONDARY)
    ax.set_title("Why: what abstention leaves behind",
                 fontsize=10 * FS, color=TEXT_PRIMARY, pad=8)
    ax.set_xlabel("coverage", fontsize=8 * FS, color=TEXT_SECONDARY)
    ax.set_ylabel("positive rate of the retained set", fontsize=8 * FS,
                  color=TEXT_SECONDARY)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.3, 1.05)
    ax.grid(alpha=0.25, linewidth=0.6)
    _spines(ax, left=True)

    fig.text(
        0.5, -0.1,
        "Both panels: Morgan + XGBoost 5-seed ensemble, molecules ordered by "
        "the ensemble's own confidence. Benchmark hERG is 74% positive on 124 "
        "molecules, so abstention removes its negatives and AUROC is undefined "
        "below 34% coverage;\nherg_karim is 43% positive on 2,654, keeps its "
        "balance, and AUROC rises. The trap is a property of the test set, not "
        "of abstention.",
        ha="center", fontsize=7.5 * FS, color=TEXT_SECONDARY,
    )
    fig.subplots_adjust(bottom=0.2, wspace=0.28)

    path = _out("scaling_auroc_trap.png")
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")

if __name__ == "__main__":
    main()
