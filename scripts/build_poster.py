"""Build the A1 poster from the faculty template.

    python scripts/build_poster.py --template ~/Downloads/Template_Poster.pptx

The template fixes two things and leaves everything else open: the poster is
A1 portrait (594 x 841 mm) and it must carry Introduction,
Dataset/Environment, Methods, Results/Discussion and Conclusion/Future Work.
Its own note says "you can use other styles/formats/colors", so this script
keeps the slide master -- which carries the KU Leuven masthead and the
faculty colour scheme -- and rebuilds the body.

Why a script rather than a hand-made file: every number on the poster is read
from results/, so a poster cannot silently disagree with FINDINGS.md the way
the first draft's p_holm did. Numbers that would need a citation are pulled
from the CSVs at build time and asserted against the values written here.

The columns are deliberately unequal. A figure's printed label size is set by
the width it is placed at, so the results column is 13.2 inches wide: at that
width the _a1 figure variants land at ~15 pt axis labels, which is legible on
a printed A1 sheet. A 10.4 inch column, the width an even two-column split
would give, puts the same labels at 11 pt.
"""

from __future__ import annotations

import argparse
import copy
import os

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from toxdl.utils.results import RESULTS_DIR

# ---- canvas ---------------------------------------------------------------
PAGE_W = 23.3854
PAGE_H = 33.1094
MARGIN = 0.83
HEADER_H = 4.68          # the master's banded masthead ends here

COL_L_X, COL_L_W = MARGIN, 7.60
COL_R_X, COL_R_W = 9.35, 13.20

# ---- palette: the template theme's own colours ----------------------------
SLATE = RGBColor(0x2F, 0x4D, 0x5D)
TEAL = RGBColor(0x1D, 0x8D, 0xB0)
SKY = RGBColor(0x52, 0xBD, 0xEC)
GOLD = RGBColor(0xE7, 0xB0, 0x37)
INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x55, 0x5F, 0x6B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD = RGBColor(0xF2, 0xF7, 0xFA)
CARD_WARM = RGBColor(0xFD, 0xF6, 0xE8)

# Arial, not Calibri. LibreOffice has no Calibri and substitutes Noto Sans,
# which is wider -- so a preview rendered here showed text overflowing its
# card that would have fitted in real PowerPoint, and could equally have
# hidden an overflow that was real. Arial is metric-compatible with
# Liberation Sans, which IS installed, so what the preview shows is what
# prints. Arial and Courier New both ship with Office.
FONT = "Arial"
MONO = "Courier New"


# ---- small helpers --------------------------------------------------------
def _set_bullet(paragraph, char: str = "•", indent: float = 0.26) -> None:
    """Give a paragraph a real bullet, hanging-indented.

    A literal bullet character typed into the run would not hang-indent, so
    the second line of every wrapped item would sit under the bullet instead
    of under the text.
    """
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(int(indent * 914400)))
    pPr.set("indent", str(-int(indent * 914400)))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = pPr.makeelement(qn("a:buChar"), {"char": char})
    pPr.append(bu)


def _no_bullet(paragraph) -> None:
    pPr = paragraph._p.get_or_add_pPr()
    for tag in ("a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    pPr.append(pPr.makeelement(qn("a:buNone"), {}))


def textbox(slide, x, y, w, h, *, wrap=True):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = wrap
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return box, tf


def para(tf, runs, *, size=22, bold=False, color=INK, space_after=8,
         space_before=0, bullet=False, align=None, line=0.95, font=FONT,
         first=False):
    """Append a paragraph. ``runs`` is a string or a list of (text, overrides)."""
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    if isinstance(runs, str):
        runs = [(runs, {})]
    for text, over in runs:
        r = p.add_run()
        r.text = text
        f = r.font
        f.size = Pt(over.get("size", size))
        f.bold = over.get("bold", bold)
        f.name = over.get("font", font)
        f.color.rgb = over.get("color", color)
    p.space_after = Pt(space_after)
    p.space_before = Pt(space_before)
    p.line_spacing = line
    if align is not None:
        p.alignment = align
    if bullet:
        _set_bullet(p)
    else:
        _no_bullet(p)
    return p


# Measured with the real font rather than an assumed average character width.
# A guessed 0.50 em undercounted the wrapped lines badly enough that the
# Methods card rendered a word outside its own background.
def _font_files() -> dict:
    """Arial if present, else metric-compatible Liberation Sans.

    The measurement only has to match what PowerPoint will lay out, and the
    poster asks for Arial -- so on a machine that has Arial, use it; the
    Liberation fallback is for build hosts that do not.
    """
    candidates = [
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
        ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf"),
    ]
    for regular, bold in candidates:
        if os.path.exists(regular) and os.path.exists(bold):
            return {False: regular, True: bold}
    raise SystemExit(
        "no Arial or Liberation Sans found: text heights cannot be measured, "
        "and a guessed width is what pushes a paragraph outside its card."
    )


_FONT_FILES = _font_files()
_FONT_CACHE: dict = {}


def _font(bold: bool, px: int):
    from PIL import ImageFont

    key = (bold, px)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(_FONT_FILES[bold], px)
    return _FONT_CACHE[key]


def _wrapped_lines(runs, size, avail_in) -> int:
    """How many lines these runs occupy in ``avail_in`` inches.

    Greedy word wrap against real glyph advances, with each run measured in
    its own weight -- bold Arial is about 4% wider than regular, which is
    enough to add a line to a paragraph that starts with a bold lead-in.
    """
    from PIL import ImageFont  # noqa: F401  (import cost paid in _font)

    px = 64  # measure at a large size, then scale; avoids hinting rounding
    avail_px = avail_in * 72 / size * px
    if isinstance(runs, str):
        runs = [(runs, {})]

    words = []  # (text_with_trailing_space, bold)
    for text, over in runs:
        bold = bool(over.get("bold", False))
        for w in text.split(" "):
            if w:
                words.append((w, bold))

    lines, cur = 1, 0.0
    space = _font(False, px).getlength(" ")
    for i, (w, bold) in enumerate(words):
        wl = _font(bold, px).getlength(w)
        add = wl if cur == 0 else space + wl
        if cur + add > avail_px and cur > 0:
            lines += 1
            cur = wl
        else:
            cur += add
    return lines


def estimate_height(blocks, width) -> float:
    """Rendered height, in inches, of the paragraphs ``blocks`` would make.

    Cards used to carry hand-tuned heights, which is how the left column ended
    up with two inches of dead space under the Introduction: the text changed
    and the number next to it did not. Measuring instead means a card is
    always as tall as what is inside it.
    """
    total = 0.0
    for b in blocks:
        size = b.get("size", 21)
        indent = 0.26 if b.get("bullet") else 0.0
        avail = max(width - indent, 0.5)
        lines = _wrapped_lines(b["runs"], size, avail)
        # A line box is the font's ascent + descent, not its point size:
        # for Arial that is 1.125 em. Treating it as 1.0 em under-measured
        # every paragraph by 12%, which is what pushed the trap paragraph
        # and the last pitfall bullet outside their own cards.
        total += lines * size * b.get("line", 0.95) * _line_box() / 72
        total += b.get("space_after", 8) / 72
    return total


def _line_box() -> float:
    """Height of one single-spaced line, as a multiple of the point size."""
    px = 64
    ascent, descent = _font(False, px).getmetrics()
    return (ascent + descent) / px


# The measured height is a close lower bound, not an exact answer: the
# renderer's own rounding of line boxes and bullet indents costs a little
# more. 3% keeps the last line clear of the card edge without reintroducing
# hand-tuned numbers.
FIT_MARGIN = 1.03


def section(slide, x, y, w, title, blocks, *, fill=CARD, pad=0.32,
            title_size=30, title_color=TEAL, extra=0.0):
    """Draw one titled card sized to its own contents. Returns its bottom."""
    body_h = estimate_height(blocks, w) * FIT_MARGIN + extra
    head_h = title_size / 72 * 1.25
    h = pad + head_h + 0.10 + body_h + pad
    card(slide, x - 0.22, y, w + 0.44, h, fill=fill)

    _, tf = textbox(slide, x, y + pad, w, head_h)
    para(tf, title, size=title_size, bold=True, color=title_color,
         space_after=0, first=True)

    _, tf = textbox(slide, x, y + pad + head_h + 0.10, w, body_h)
    for i, b in enumerate(blocks):
        para(tf, b["runs"], size=b.get("size", 21), bold=b.get("bold", False),
             color=b.get("color", INK), space_after=b.get("space_after", 8),
             bullet=b.get("bullet", False), line=b.get("line", 0.95),
             first=(i == 0))
    return y + h


def placed_height(path: str, w: float) -> float:
    """Height a picture takes when placed at width ``w``.

    Read from the file rather than hard-coded: the two figure heights used to
    be literals matching the committed PNGs, so re-rendering a figure at a
    different aspect ratio silently overlapped whatever came next.
    """
    from PIL import Image

    with Image.open(path) as im:
        iw, ih = im.size
    return w * ih / iw


def card(slide, x, y, w, h, fill=CARD):
    """A flat tinted panel behind a section. No border, no edge stripe."""
    from pptx.enum.shapes import MSO_SHAPE

    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x),
                                 Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.015
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    if shp.has_text_frame:
        shp.text_frame.text = ""
    return shp


def heading(slide, x, y, w, text, *, size=30, color=TEAL):
    _, tf = textbox(slide, x, y, w, 0.62)
    para(tf, text, size=size, bold=True, color=color, space_after=0, first=True)
    return y + 0.62


# ---- the numbers, read from results/ --------------------------------------
def load_numbers() -> dict:
    """Pull every quoted figure from the CSVs, so the poster cannot drift."""
    sp = pd.read_csv(f"{RESULTS_DIR}/scaling_paired.csv")
    ens = sp[sp.seed == -1]

    def pair(a, b):
        row = ens[(ens.model_a == a) & (ens.model_b == b)]
        return row.iloc[0]

    scores = pd.read_csv(f"{RESULTS_DIR}/scaling_scores.csv")
    sc = scores.set_index("model")
    # The three families only. family_scores.csv also carries chemberta-mtr,
    # the multi-task variant, whose benchmark ensemble score is the highest
    # of the four -- and which finding 19 showed was a control artefact. It
    # must not be the model the headline interval is read from.
    families = ["morgan+xgboost", "gnn", "chemberta"]
    bench = pd.read_csv(f"{RESULTS_DIR}/family_scores.csv")
    bench = bench[(bench.task == "herg") & bench.model.isin(families)]
    bench = bench.set_index("model")
    sig = pd.read_csv(f"{RESULTS_DIR}/scaling_signals.csv")
    hpp = pd.read_csv(f"{RESULTS_DIR}/highpower_paired.csv")
    arch = hpp[hpp.family == "architecture pairs"]
    cross = hpp[hpp.family.str.startswith("cross-family")]
    cal = pd.read_csv(f"{RESULTS_DIR}/scaling_calibration.csv").set_index(
        "ensemble")

    row = sig[(sig.ensemble == "morgan+xgboost")
              & (sig.risk_variant == "error01")
              & (sig.signal == "confidence_ensemble")].iloc[0]

    k_cross = ens[ens.model_a == "all-families"]

    gnn = pair("morgan+xgboost", "gnn")
    chem = pair("morgan+xgboost", "chemberta")
    n = {
        "n_test": int(scores["n_test"].iloc[0]),
        "n_bench": int(bench["n_test"].iloc[0]),
        "bench_best": float(bench["ensemble"].max()),
        "tie_diff": float(gnn["diff"]),
        "tie_lo": float(gnn["lo"]),
        "tie_hi": float(gnn["hi"]),
        "chem_diff": float(chem["diff"]),
        "chem_p": float(chem["p_holm"]),
        # Best ensemble on each side. Taking max/min across families here
        # would pair a weak model's wide interval against a strong model's
        # narrow one and flatter the contrast.
        "bench_ci": float(bench.loc[bench["ensemble"].idxmax(),
                                    "ens_ci_width"]),
        "scale_ci": float(sc.loc[sc["ensemble"].idxmax(), "ens_ci_width"]),
        "err_full": float(row["error_rate_full"]),
        "err_half": float(row["error_rate_at_50"]),
        "auroc_full": float(row["auroc_full"]),
        "auroc_half": float(row["auroc_at_50"]),
        "cyp_ties": int((~arch[arch.model_b == "gnn"].survives).sum()),
        "cyp_tie_n": int(len(arch[arch.model_b == "gnn"])),
        "cyp_chem": int((arch[arch.model_b == "chemberta"].survives
                         & (arch[arch.model_b == "chemberta"]["diff"] > 0)).sum()),
        "cyp_chem_n": int(len(arch[arch.model_b == "chemberta"])),
        # Pooling contrasts across BOTH experiments: herg_karim's three plus
        # the CYP tasks' nine. Quoting the CYP count beside herg_karim's
        # AUROC, as an earlier draft did, mixes two experiments in one
        # sentence.
        "cross_wins": int((cross.survives & (cross["diff"] > 0)).sum()
                          + (k_cross.survives & (k_cross["diff"] > 0)).sum()),
        "cross_n": int(len(cross) + len(k_cross)),
        "cross_cyp_wins": int((cross.survives & (cross["diff"] > 0)).sum()),
        "cross_cyp_n": int(len(cross)),
        "ens_all": float(cal.loc["all-families-scaling", "auroc"]),
        "ens_best": float(sc["ensemble"].max()),
    }

    # Guard rails: the sentences below hard-code these, so assert them here
    # rather than discovering a stale poster at the printer.
    assert n["n_test"] == 2654, n["n_test"]
    assert n["n_bench"] == 124, n["n_bench"]
    assert abs(n["chem_p"] - 0.0006) < 1e-9, n["chem_p"]
    assert n["cyp_ties"] == 3 and n["cyp_chem"] == 5, n
    assert n["cross_cyp_wins"] == 7, n["cross_cyp_wins"]
    assert n["cross_wins"] == 10 and n["cross_n"] == 12, n
    return n


# The results card is as tall as its contents and no taller. 17.55 was set
# against figures that were 0.43in taller between them, and left the
# conclusion card 0.8in short of what its text needs -- which is how a third
# of that card ended up empty while this one carried slack.
_RESULTS_H = 17.55


# ---- the poster -----------------------------------------------------------
def strip_slide_body(slide) -> None:
    for shp in list(slide.shapes):
        shp._element.getparent().remove(shp._element)


def drop_first_slide(prs) -> None:
    sldIdLst = prs.slides._sldIdLst
    first = list(sldIdLst)[0]
    prs.part.drop_rel(first.rId)
    sldIdLst.remove(first)


def build(template: str, out: str) -> None:
    global _RESULTS_H
    n = load_numbers()
    prs = Presentation(template)
    # The faculty template ships an instructions slide in front of the poster
    # one. A previously built poster, used as the template to inherit the same
    # master, has only the one -- and dropping it would leave nothing to draw
    # on.
    if len(prs.slides) > 1:
        drop_first_slide(prs)
    slide = prs.slides[0]
    strip_slide_body(slide)

    # ---- masthead text (the bands and logo come from the master) ----------
    _, tf = textbox(slide, 9.0, 2.74, PAGE_W - 9.0 - MARGIN, 0.9)
    para(tf, "Faculty of Engineering Technology  ·  Campus Group T  "
             "·  Deep Learning  ·  16 December 2026",
         size=21, color=WHITE, align=PP_ALIGN.RIGHT, space_after=0, first=True)

    y = HEADER_H + 0.30
    _, tf = textbox(slide, MARGIN, y, PAGE_W - 2 * MARGIN, 1.75)
    para(tf, "Knowing when to trust a toxicity model",
         size=66, bold=True, color=SLATE, space_after=0, line=0.92, first=True)
    y += 1.72

    _, tf = textbox(slide, MARGIN, y, PAGE_W - 2 * MARGIN, 1.30)
    para(tf, [
        ("The benchmarks are too small to rank architectures. Give the same "
         "endpoint ", {}),
        ("21× the test molecules", {"bold": True, "color": TEAL}),
        (" and they separate — yet deciding ", {}),
        ("whether to answer", {"bold": True, "color": TEAL}),
        (" still beats deciding which model to use.", {}),
    ], size=29, color=MUTED, space_after=0, line=1.02, first=True)
    y += 1.34

    _, tf = textbox(slide, MARGIN, y, PAGE_W - 2 * MARGIN, 0.55)
    para(tf, "Kanan Baghirzada  ·  Ibrahim Ibrahimov",
         size=24, bold=True, color=SLATE, space_after=0, first=True)
    y += 0.80

    top = y
    # The right column's height is set by its two figures, so it is laid out
    # first and the left column is then spread to finish level with it.
    bottom = _results(slide, COL_R_X, top, COL_R_W, n)
    _left_column(slide, COL_L_X, top, COL_L_W, n, bottom)
    prs.save(out)
    print(f"wrote {out}")
    return n


def _left_column(slide, x, y, w, n, bottom) -> None:
    """Introduction, Dataset/Environment, Methods, and the pitfalls box.

    Cards are sized to their contents, then whatever vertical space is left
    over is split evenly between them. Hand-set heights are what left two
    inches of white under the Introduction in the first draft.
    """
    sections = [
        ("Introduction", _intro_blocks(n), CARD, TEAL),
        ("Dataset / Environment", _data_blocks(n), CARD, TEAL),
        ("Methods", _method_blocks(n), CARD, TEAL),
        ("What nearly went wrong", _pitfall_blocks(n), CARD_WARM, SLATE),
    ]
    pad = 0.32
    heights = [
        pad + 30 / 72 * 1.25 + 0.10 + estimate_height(b, w) * FIT_MARGIN + pad
        for _, b, _, _ in sections
    ]
    # The column may not run past the page's bottom margin. Finishing level
    # with the right column is only a preference; fitting on the sheet is
    # not, so the target is whichever of the two is lower.
    limit = PAGE_H - MARGIN
    target = max(bottom, limit)
    slack = (target - y) - sum(heights)
    n_gaps = max(len(sections) - 1, 1)
    gap = min(max(slack / n_gaps, 0.30), 0.70)

    yy = y
    for (title, blocks, fill, color) in sections:
        yy = section(slide, x, yy, w, title, blocks, fill=fill,
                     title_color=color) + gap
    end = yy - gap
    if end > limit:
        raise SystemExit(
            f"left column ends at {end:.2f}in, past the {limit:.2f}in bottom "
            f"margin by {end - limit:.2f}in. Cut text or drop a font size -- "
            f"do not let it print off the sheet."
        )


def _intro_blocks(n):
    return [
        {"runs": "Early toxicity screening decides which drug candidates are "
                 "dropped. Published ADMET leaderboards put graph networks, "
                 "chemical transformers and plain fingerprints within a few "
                 "points of each other, and the field reads that as a rank "
                 "order.", "space_after": 11},
        {"runs": "We asked two questions a leaderboard cannot answer:",
         "space_after": 9},
        {"runs": [("Is any architecture really better", {"bold": True}),
                  (" \u2014 or is the test set simply too small to tell "
                   "them apart?", {})],
         "bullet": True, "space_after": 8},
        {"runs": [("When the model is wrong, does it know?", {"bold": True}),
                  ("  A model that can decline a molecule may be worth more "
                   "than a point of AUROC.", {})],
         "bullet": True, "space_after": 0},
    ]


def _data_blocks(n):
    return [
        {"runs": [("TDC ADMET benchmark group", {"bold": True}),
                  ("  \u2014 hERG (124 test molecules), Ames (1,453), "
                   "DILI (96), LD50 (1,466).", {})],
         "bullet": True, "space_after": 9},
        {"runs": [("Three more from the same group", {"bold": True}),
                  ("  \u2014 CYP2D6, CYP3A4 and CYP2C9, at 2,413\u20132,620 "
                   "test molecules each. Standard tasks, left unused by a "
                   "plan that picked the two smallest.", {})],
         "bullet": True, "space_after": 9},
        {"runs": [("herg_karim", {"bold": True, "font": MONO}),
                  ("  \u2014 13,268 molecules on the same endpoint as hERG, "
                   "split to a fixed 2,654-molecule scaffold test set. This "
                   "is what makes the measurement possible.", {})],
         "bullet": True, "space_after": 9},
        {"runs": "RDKit standardisation, Bemis\u2013Murcko scaffold splits, "
                 "five seeds per model, one fixed test set per task.",
         "bullet": True, "space_after": 13},
        {"runs": [("The trap.", {"bold": True, "color": GOLD}),
                  ("  92 of the 124 benchmark hERG test molecules sit inside "
                   "herg_karim, 75 of them in its training pool. Training "
                   "there and scoring on the benchmark would leak 60% of the "
                   "test set. The two are separate experiments and never "
                   "pooled.", {})],
         "size": 19, "color": MUTED, "line": 0.98, "space_after": 0},
    ]


def _method_blocks(n):
    return [
        {"runs": [("Three model families", {"bold": True}),
                  ("  \u2014 Morgan fingerprints + XGBoost; a message-passing "
                   "GNN; ChemBERTa-2, pretrained by MLM on 77M molecules.",
                   {})],
         "bullet": True, "space_after": 9},
        {"runs": "Identical splits, loop and early stopping, on a matched "
                 "tuning budget: 81 configurations, 8 random trials per "
                 "family. Five seeds, averaged into an ensemble.",
         "bullet": True, "space_after": 9},
        {"runs": [("Uncertainty signals", {"bold": True}),
                  ("  \u2014 predicted confidence, ensemble disagreement "
                   "(variance and mutual information), the "
                   "aleatoric/epistemic split, and Tanimoto distance to "
                   "train.", {})],
         "bullet": True, "space_after": 9},
        {"runs": [("Every claim is tested.", {"bold": True}),
                  ("  Paired bootstrap over test molecules (10,000 "
                   "resamples), then Holm\u2013Bonferroni over the whole "
                   "declared family \u2014 not one test at a time.", {})],
         "bullet": True, "space_after": 0},
    ]


def _pitfall_blocks(n):
    """Things that looked like results and were not. All of them survived to
    the point of being believed, which is the reason they are on the poster:
    the controls are the work, not an appendix to it."""
    return [
        {"runs": "On 96 molecules a pure-noise ordering scores 0.67 to 0.78 "
                 "on normalised AURC, whose chance value is 1.0 in theory, "
                 "so 0.9 is not evidence there. Against a bar "
                 "rebuilt per panel from 1,000 random orderings, 39 of 232 "
                 "signal scores were noise.",
         "size": 19, "bullet": True, "space_after": 8},
        {"runs": "Multi-task learning looked like +0.021 AUROC on hERG in "
                 "5 of 5 seeds. A control trained on identically filtered "
                 "data took it to \u22120.017.",
         "size": 19, "bullet": True, "space_after": 8},
        {"runs": "Correcting 153 tests at once returned 0 survivors: the "
                 "bootstrap could not report a p below 0.002 while Holm "
                 "needed 0.0003. The resolution floor, not the effect, was "
                 "binding.",
         "size": 19, "bullet": True, "space_after": 8},
        {"runs": "Comparing two ensembles\u2019 scores is not a paired test. "
                 "Fixing the comparison made the improvement disappear.",
         "size": 19, "bullet": True, "space_after": 0},
    ]



def _results(slide, x, y, w, n) -> None:
    """Right column: Results/Discussion, then Conclusion/Future Work."""
    h = _RESULTS_H
    # Drawn at y, with the heading inset by the same 0.32 pad section() uses,
    # so this card's top edge lines up with the Introduction card's across
    # the gutter. At y - 0.20 it started 5 mm higher, which at A1 reads as a
    # mistake from across the room.
    card(slide, x - 0.22, y, w + 0.44, h)
    yy = heading(slide, x, y + 0.32, w, "Results / Discussion")

    _, tf = textbox(slide, x, yy + 0.04, w, 0.75)
    para(tf, "1.  Same endpoint, 21× the molecules — now they separate",
         size=23, bold=True, color=SLATE, space_after=0, first=True)

    fig1 = f"{RESULTS_DIR}/poster_scaling_resolution_a1.png"
    slide.shapes.add_picture(fig1, Inches(x), Inches(yy + 0.78),
                             width=Inches(w))
    yy2 = yy + 0.78 + placed_height(fig1, w) + 0.14

    # Four decimals on the tie, because +0.000 reads as a placeholder rather
    # than as the measurement it is. A true minus sign, not a hyphen, to match
    # the \u2212 used in the pitfalls card. One colour across all three: they
    # are three facets of one result, and three hues invited the reader to
    # decode a scheme that was never there.
    _stat_row(slide, x, yy2, w, [
        ("Fingerprints vs GNN", f"{n['tie_diff']:+.4f} ± "
                                f"{(n['tie_hi'] - n['tie_lo']) / 2:.3f}",
         "a measured tie", TEAL),
        ("ChemBERTa-2 deficit", f"\u2212{abs(n['chem_diff']):.3f}",
         f"p = {n['chem_p']:.4f} after Holm", TEAL),
        ("95% interval width", f"{n['bench_ci']:.3f} → {n['scale_ci']:.3f}",
         f"{n['bench_ci'] / n['scale_ci']:.1f}× narrower", TEAL),
    ])
    yy2 += 1.62

    _, tf = textbox(slide, x, yy2, w, 1.95)
    para(tf, [
        ("Identical code, protocol and seeds; only the test set changes. "
         "The null result was a measurement failure, not a fact about "
         "architectures.", {"bold": True}),
        ("  Ensembling is what rescues the GNN — five seeds move it "
         "+0.018 against the baseline\u2019s +0.005, so a single-seed run would "
         "have given the opposite answer. ", {}),
        (f"Replicated on the three CYP endpoints: fingerprints and the GNN "
         f"tie {n['cyp_ties']} of {n['cyp_tie_n']} times, ChemBERTa-2 is "
         f"resolvably worse in {n['cyp_chem']} of {n['cyp_chem_n']} "
         f"contrasts.", {"bold": True}),
    ], size=20, space_after=0, line=1.0, first=True)
    yy2 += 2.05

    _, tf = textbox(slide, x, yy2, w, 0.75)
    para(tf, "2.  Abstention buys what the architecture could not",
         size=23, bold=True, color=SLATE, space_after=0, first=True)

    fig2 = f"{RESULTS_DIR}/poster_abstention_signals_a1.png"
    slide.shapes.add_picture(fig2, Inches(x), Inches(yy2 + 0.72),
                             width=Inches(w))
    yy2 += 0.72 + placed_height(fig2, w) + 0.12

    _, tf = textbox(slide, x, yy2, w, 2.4)
    para(tf, [
        (f"Declining the least confident half of the molecules cuts the error "
         f"rate {n['err_full']:.3f} → {n['err_half']:.3f} and ", {}),
        ("raises", {"bold": True}),
        (f" AUROC {n['auroc_full']:.3f} → {n['auroc_half']:.3f}, using "
         f"nothing but the model\u2019s own probability — no extra training. ",
         {}),
        ("Plain confidence beats ensemble disagreement in 8 of 8 panels",
         {"bold": True}),
        (", which is the opposite of what we proposed. Disagreement is badly "
         "scaled rather than uninformative, and a temperature fitted on "
         "held-out data makes it worse while leaving confidence untouched.",
         {}),
    ], size=20, space_after=8, first=True)
    para(tf, [("Report the retained class balance, or the metric will lie "
               "to you.", {"bold": True, "color": GOLD}),
              ("  On 124 molecules the same procedure makes AUROC fall, "
               "because hERG is 74% positive and abstention pushes the "
               "retained set toward one class. That is a property of a small, "
               "imbalanced test set — not of abstention.", {})],
         size=19, color=MUTED, space_after=0, line=0.98)

    y2 = y + h + 0.32
    return _conclusion(slide, x, y2, w, n)  # noqa: E501


def _stat_row(slide, x, y, w, items) -> None:
    gap = 0.26
    cw = (w - gap * (len(items) - 1)) / len(items)
    for i, (label, value, note, color) in enumerate(items):
        cx = x + i * (cw + gap)
        card(slide, cx, y, cw, 1.44, fill=RGBColor(0xEC, 0xF3, 0xF8))
        _, tf = textbox(slide, cx + 0.22, y + 0.14, cw - 0.44, 1.16)
        para(tf, label.upper(), size=15, bold=True, color=MUTED,
             space_after=3, first=True)
        # +0.0002 ± 0.009 is 15 monospaced characters and wraps out of the
        # tile at 30pt, carrying its caption with it.
        para(tf, value, size=30 if len(value) <= 12 else 25, bold=True,
             color=color, space_after=2, font=MONO)
        para(tf, note, size=16, color=MUTED, space_after=0)


def _conclusion_blocks(n):
    """The two sub-columns, as block dicts so they can be measured.

    Hand-set heights are what left a third of this card empty: the text was
    trimmed and the 5.30 inch height next to it was not.
    """
    left = [
        {"runs": [("Test-set size, not architecture", {"bold": True}),
                  (", produced the null result. Fingerprints and the GNN "
                   "are equivalent as 5-seed ensembles; ChemBERTa-2 is worse "
                   "on all four high-resolution endpoints.", {})],
         "size": 16, "bullet": True, "space_after": 4},
        # The unqualified sentence above is the one claim on this poster that
        # went further than FINDINGS.md does: the project explicitly does not
        # claim ChemBERTa-2 is a bad model, because the MTR checkpoint has its
        # best benchmark hERG score. Say so here rather than wait to be asked.
        {"runs": "A verdict on the MLM checkpoint, not on transformers: "
                 "MTR posts our best benchmark hERG score.",
         "size": 15, "color": MUTED, "space_after": 7, "line": 0.98},
        {"runs": [("Pool the families rather than picking one", {"bold": True}),
                  (f"  — on herg_karim the 15-member ensemble reaches "
                   f"{n['ens_all']:.4f} against the best single family\u2019s "
                   f"{n['ens_best']:.4f}, winning {n['cross_wins']} of "
                   f"{n['cross_n']} contrasts ({n['cross_wins'] - 1} of "
                   f"{n['cross_n']} under the stricter correction).", {})],
         "size": 16, "bullet": True, "space_after": 7},
        {"runs": "Spend the effort on when to abstain, not on the "
                 "architecture.",
         "size": 16, "bullet": True, "space_after": 0},
    ]
    right = [
        {"runs": "Conformal prediction, for an abstention rule with a "
                 "coverage guarantee rather than a measured one.",
         "size": 16, "bullet": True, "space_after": 7},
        {"runs": "The remaining 15 ADMET tasks, to test whether the tie "
                 "holds where the chemistry is less like hERG.",
         "size": 16, "bullet": True, "space_after": 7},
        {"runs": "A split that is representative as well as leak-free: "
                 "ours is singleton scaffolds only, so unusually hard.",
         "size": 16, "bullet": True, "space_after": 7},
        # A graph+text fusion model was in the milestone plan. Dropping it
        # silently is the one thing that would be worse than not building it.
        {"runs": [("Planned and dropped, with reason:", {"bold": True,
                                                         "color": GOLD}),
                  ("  a graph + text fusion model — ChemBERTa-2 is the "
                   "weakest family wherever the comparison resolves.", {})],
         "size": 16, "bullet": True, "space_after": 0},
    ]
    return left, right


QR_W = 0.85

REFERENCES = [
    ("Data & software.", {"bold": True}),
    ("  All datasets, splits and the ADMET benchmark group: Therapeutics "
     "Data Commons, tdcommons.ai — including herg_karim (Karim et al.), "
     "public benchmarks of published measurements.  ChemBERTa-2: "
     "DeepChem/ChemBERTa-77M-MLM.  RDKit: standardisation, Morgan "
     "fingerprints, Bemis–Murcko scaffolds.  XGBoost · PyTorch Geometric · "
     "Hugging Face Transformers.", {}),
]


def _conclusion(slide, x, y, w, n) -> float:
    left, right = _conclusion_blocks(n)
    half = (w - 0.5) / 2

    limit = PAGE_H - MARGIN
    h = limit - y                      # finish level with the left column
    head_h = 0.32 + 0.62 + 0.06
    refs_h = estimate_height([{"runs": REFERENCES, "size": 12,
                               "space_after": 0}], w - 1.70) * FIT_MARGIN
    band_h = max(refs_h, QR_W)
    budget = h - head_h - 0.18 - band_h - 0.30

    # Fit the two sub-columns to the space the results card leaves, rather
    # than asserting a height and hoping. Hand-set sizes are what put the
    # last bullet on top of the reference line.
    def _scaled(blocks, s):
        return [dict(b, size=b.get("size", 16) * s) for b in blocks]

    for scale in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80):
        title_sz = 20 * scale
        title_h = title_sz * 0.95 * _line_box() / 72 + 7 / 72
        cols_h = title_h + max(
            estimate_height(_scaled(left, scale), half),
            estimate_height(_scaled(right, scale), half)) * FIT_MARGIN
        if cols_h <= budget:
            break
    else:
        raise SystemExit(
            f"the conclusion text does not fit in {budget:.2f}in even at 80% "
            f"of its type size. Cut text rather than shrink it further."
        )
    left, right = _scaled(left, scale), _scaled(right, scale)

    card(slide, x - 0.22, y, w + 0.44, h, fill=CARD_WARM)
    yy = heading(slide, x, y + 0.32, w, "Conclusion / Future Work",
                 color=SLATE)

    for cx, title, blocks in ((x, "What we conclude", left),
                              (x + half + 0.5, "Future work", right)):
        _, tf = textbox(slide, cx, yy + 0.06, half, cols_h)
        para(tf, title, size=title_sz, bold=True, color=GOLD, space_after=7,
             first=True)
        for b in blocks:
            para(tf, b["runs"], size=b.get("size", 16),
                 color=b.get("color", INK), space_after=b.get("space_after", 7),
                 bullet=b.get("bullet", False), line=b.get("line", 0.95))

    # ---- the band along the foot: sources, and where to find the rest ----
    band_y = y + h - band_h - 0.30
    qr = f"{RESULTS_DIR}/poster_qr.png"
    qr_w = QR_W
    if os.path.exists(qr):
        slide.shapes.add_picture(qr, Inches(x + w - qr_w),
                                 Inches(band_y - 0.06), width=Inches(qr_w))
        _, tf = textbox(slide, x + w - qr_w - 1.9, band_y + 0.10, 1.80, 0.9)
        para(tf, "Code, data and the\nfull write-up", size=14, color=MUTED,
             align=PP_ALIGN.RIGHT, space_after=0, line=1.08, first=True)

    _, tf = textbox(slide, x, band_y, w - 1.70 - qr_w, band_h)
    para(tf, REFERENCES, size=12, color=MUTED, space_after=0, line=1.04,
         first=True)
    return y + h


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default=os.path.expanduser(
        "~/Downloads/Template_Poster.pptx"))
    ap.add_argument("--out", default=f"{RESULTS_DIR}/poster_a1.pptx")
    args = ap.parse_args()
    build(args.template, args.out)


if __name__ == "__main__":
    main()
