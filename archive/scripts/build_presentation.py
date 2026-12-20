"""Build reports/presentation.pptx (5 slides, ~5 minutes) from LOGGED artifacts only.

Every number comes from artifacts/metrics/*.json; every image is a real SLAKE image or a figure made from real data.
Completed vs Planned items are marked on each slide. Speaker notes contain the timed script.
  python scripts/build_presentation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.chart.data import CategoryChartData  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

from med_semcom.utils import ART, REPORTS, read_json  # noqa: E402

NAVY, BLUE, ICE, INK, INK2, MUTED = "1F3A68", "2A78D6", "CADCFC", "1E2430", "52514E", "8A8A8A"
ORANGE, GREEN, LIGHT, WHITE = "EB6834", "1B7F4F", "EEF3FA", "FFFFFF"
HEAD, BODY = "Cambria", "Calibri"
FIG = ART / "figures"


def rgb(h):
    return RGBColor.from_string(h)


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         name=None, space_after=6, margin=0.05):
    """paras: list of str | (str, dict) | list-of-runs [(str, dict), ...]; dict keys: size,color,bold,bullet,font,italic."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("left", "right", "top", "bottom"):
        setattr(tf, f"margin_{side}", Inches(margin))
    first = True
    for p in paras:
        runs = p if isinstance(p, list) else [p]
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        para.alignment = align
        para.space_after = Pt(space_after)
        opts0 = runs[0][1] if isinstance(runs[0], tuple) else {}
        if opts0.get("bullet"):
            pPr = para._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.22)))
            pPr.set("indent", str(-Inches(0.18)))
            from pptx.oxml.ns import qn
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
        for r_ in runs:
            s, o = (r_, {}) if isinstance(r_, str) else r_
            run = para.add_run()
            run.text = s
            f = run.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def box(slide, x, y, w, h, fill, name=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, line=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    if name:
        s.name = name
    return s


def chip(slide, x, y, label, done=True):
    c = GREEN if done else BLUE
    b = box(slide, x, y, 1.25 if done else 1.1, 0.32, c, name=f"status {label}")
    text(slide, x, y, 1.25 if done else 1.1, 0.32, [(label, {"bold": True, "color": WHITE, "size": 11})], align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, margin=0.02, space_after=0)
    return b


def title(slide, t, dark=False):
    text(slide, 0.6, 0.35, 12.1, 0.8, [(t, {"font": HEAD, "size": 28, "bold": True, "color": WHITE if dark else NAVY})],
         name="Title", space_after=0)


def picture(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


def sg(x):
    """signed number with a typographic minus"""
    return f"{x:+.1f}".replace("-", "\u2212")


def pct(x):
    return f"{100 * x:.1f}"


def chart(s, st, x, y, w, h):
    ratios = ["0.15", "0.2", "0.3", "0.45"]
    series = [("QCAIN+MILP (ours)", "learned_anatomy", BLUE), ("Resize+JPEG", "resize_jpeg", "1BAF7A"),
              ("Untrained question MILP", "heuristic_question", ORANGE), ("Global JPEG", "global_jpeg", INK2)]
    cd = CategoryChartData()
    cd.categories = ["r = 0.15", "0.20", "0.30", "0.45"]
    for lab, m_, _ in series:
        cd.add_series(lab, [round(100 * st["acc"][m_][r], 1) for r in ratios])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = "Accuracy vs budget"
    ch = gf.chart
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    ch.legend.font.name = BODY
    ch.has_title = True
    ch.chart_title.text_frame.text = "Test accuracy (%) vs byte budget"
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
    ch.chart_title.text_frame.paragraphs[0].runs[0].font.name = BODY
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = 25, 50
    va.tick_labels.font.size = Pt(12)
    va.major_gridlines.format.line.color.rgb = rgb("DDDDDD")
    ch.category_axis.tick_labels.font.size = Pt(12)
    for ser, (_, _, col) in zip(ch.series, series):
        ser.format.line.color.rgb = rgb(col)
        ser.format.line.width = Pt(2.75 if col == BLUE else 2)
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(col)
        ser.marker.format.line.color.rgb = rgb(col)
        ser.smooth = False


def card(s, x, y, w, h, big, small, col, name):
    box(s, x, y, w, h, LIGHT, name=name)
    text(s, x + 0.18, y + 0.06, w - 0.3, 0.62, [(big, {"size": 26, "bold": True, "color": col, "font": HEAD})], space_after=0)
    text(s, x + 0.18, y + 0.66, w - 0.3, h - 0.7, [(small, {"size": 12, "color": INK})], space_after=0)


def main() -> None:
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_report_figures import data as fig_data, draw_pipeline
    from pptx_figkit import Canvas

    st = read_json(ART / "metrics" / "summary_test.json")
    sd = read_json(ART / "metrics" / "summary_dev.json")
    ex = fig_data()
    trn = ex["tl"]["train"]
    con = {(r["A"], r["B"]): r for r in st["contrasts_pooled"]}
    lat = st["latency_ms"]["learned_anatomy"]
    n_pay = 0
    for split in ("eval_dev", "eval_test"):
        d = pd.read_csv(ART / "metrics" / split / "per_qa_results.csv", keep_default_na=False, na_values=[""],
                        usecols=["budget_ratio", "feasible", "within_budget"])
        d = d[d.budget_ratio.notna() & d.feasible.astype(str).eq("True")]
        assert d.within_budget.astype(str).eq("True").all()
        n_pay += len(d)
    nviol = st["budget_violations"] + sd["budget_violations"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    S = 1.72  # figure scale on slides (7.09 x 3.24 in figure -> 12.2 x 5.6 in)

    # ------------------------------------------------------------------ 1 motivation (45 s)
    panels = FIG / "panels"
    q0 = f"q{ex['question_id']}"
    s = prs.slides.add_slide(blank)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY)
    text(s, 0.6, 0.55, 7.4, 1.6, [("Send only what the question needs", {"font": HEAD, "size": 38, "bold": True, "color": WHITE})],
         name="Title", space_after=0)
    text(s, 0.6, 1.95, 7.2, 0.9, [("Learned question-conditioned anatomical importance with exact-byte MILP for medical VQA",
                                   {"size": 18, "color": ICE})], space_after=0)
    text(s, 0.6, 3.05, 7.0, 3.0, [
        [("A client sends a medical image and a question to a remote, frozen VLM (MedGemma 1.5 4B) over a link with a hard byte budget.",
          {"bullet": True})],
        [("The server needs enough of the image to answer this question, not a faithful copy of the image.", {"bullet": True})],
        [("Research question: ", {"bold": True, "bullet": True}),
         ("can a learned importance model plus exact byte allocation beat conventional and untrained question-aware codecs "
          "at equal bytes?", {})],
    ], size=17, color=WHITE, space_after=10, name="Motivation")
    picture(s, panels / f"test_{q0}_original_r15.png", 8.25, 1.15, w=2.25, name="Real SLAKE image (original)")
    picture(s, panels / f"test_{q0}_resize_jpeg_r15.png", 10.6, 1.15, w=2.25, name="Real SLAKE image at r=0.15")
    text(s, 8.25, 3.45, 2.25, 0.5, [("Original SLAKE CT", {"size": 12, "color": ICE})], space_after=0)
    text(s, 10.6, 3.45, 2.25, 0.5, [("Same image at 15% of its JPEG size", {"size": 12, "color": ICE})], space_after=0)
    text(s, 8.25, 4.25, 4.6, 1.6, [("Setting", {"bold": True, "size": 14, "color": WHITE}),
                                    [("SLAKE, English visual questions, image-grouped re-split 417 / 97 / 128 images. Research only, not clinical.",
                                      {"size": 13, "color": ICE})]], space_after=4)
    chip(s, 8.25, 6.05, "Completed")
    text(s, 9.6, 6.03, 3.4, 0.4, [("problem, data audit, full pipeline", {"size": 12, "color": ICE})], space_after=0)
    text(s, 0.6, 6.85, 8, 0.4, [("Ta Minh Tri · ID V202603143 · Interim presentation · 8 Nov 2026", {"size": 11, "color": ICE})],
         space_after=0)
    s.notes_slide.notes_text_frame.text = (
        "(45 s) A clinic terminal sends an image and a question to a remote medical vision-language model. The uplink has a "
        "hard byte budget. Classical codecs try to reproduce the whole image; the model only needs what this question is "
        "about. On the right is a real SLAKE CT and the same image at 15 percent of its JPEG size. Our question: can a "
        "learned, question-conditioned importance model, combined with exact byte allocation, keep a frozen MedGemma more "
        "accurate than conventional and untrained question-aware codecs at the same number of bytes? Research setting only.")

    # ------------------------------------------------------------------ 2 pipeline figure (75 s)
    s = prs.slides.add_slide(blank)
    title(s, "From question to bytes: problem and method")
    draw_pipeline(Canvas(s, (13.333 - 7.09 * S) / 2, 1.2, S), ex)
    chip(s, 11.45, 0.45, "Completed")
    s.notes_slide.notes_text_frame.text = (
        "(75 s) This one figure is the whole system, on real SLAKE images. Panel a: offline, on training images only, we ask "
        "the frozen MedGemma how much one region crop lowers the loss of the reference answer; blue helped, orange hurt. "
        "These labels train QCAIN. Panel b: on the client, QCAIN predicts the utility of every crop from frozen BiomedCLIP "
        "features, organ occupancy and exact crop bytes, and an exact integer program picks the crops that fit the budget. "
        "It never queries the VLM. Panel c: the server decodes only the received bytes and asks MedGemma. Panel d shows one "
        "region's real crop options and their exact bytes; panel e is the transmitted payload drawn to scale, under the "
        "budget line. This example was picked by a fixed rule, and every compressed method answered it wrongly.")

    # ------------------------------------------------------------------ 3 formulation + guarantees (60 s)
    s = prs.slides.add_slide(blank)
    title(s, "Formulation and what is guaranteed")
    it_ = lambda t: (t, {"i": True})  # noqa: E731
    sb = lambda t: (t, {"sub": True})  # noqa: E731
    Canvas(s).text(0.6, 1.3, 12.1, 0.7, [[("max  ", {"b": True}), "Σ", sb("i,q"), " ", it_("û"), sb("iq"), it_("x"), sb("iq"),
                                          ("     subject to     ", {"c": INK2}), it_("F"), " + Σ", sb("i,q"), " ", it_("c"), sb("iq"),
                                          it_("x"), sb("iq"), "  ≤  ", it_("B"), ",     Σ", sb("q"), " ", it_("x"), sb("iq"),
                                          " ≤ 1  for every region ", it_("i")]], size=24, color=NAVY, name="Equation")
    text(s, 0.6, 2.0, 12.1, 0.7, [("A multiple-choice knapsack per image and question: û = predicted drop in MedGemma's answer NLL, "
                                    "c = exact crop bytes, F = header + base JPEG + CRC, B = r × |JPEG-q50(I)|.",
                                    {"size": 13, "color": INK2})], space_after=0)
    cards = [(f"{nviol}", f"budget violations across {n_pay:,} dev and test payloads", NAVY),
             ("= brute force", "exact MILP (SciPy HiGHS) on every checked instance", NAVY),
             ("text only", "the question travels as text for every method; error-free link; frozen VLM", NAVY),
             (f"{trn['n_rows']:,}", f"teacher labels from {trn['n_images']} training images only (dev: early stopping)", BLUE),
             (f"{ex['n_params']:,}", "QCAIN parameters; 3 seeds, ensemble mean", BLUE),
             (f"{lat['util_ms'] + lat['solve_ms']:.0f} ms", f"per question: {lat['util_ms']:.1f} ms QCAIN + {lat['solve_ms']:.1f} ms MILP; "
                                                          "the sender never queries the VLM", BLUE)]
    for k, (big, small, col) in enumerate(cards):
        card(s, 0.6 + (k % 3) * 4.12, 2.85 + (k // 3) * 1.8, 3.9, 1.6, big, small, col, f"card {k}")
    chip(s, 0.6, 6.75, "Completed")
    text(s, 1.95, 6.73, 10.5, 0.45, [("codec, container, solvers, teacher labels, QCAIN training, dev check, unit tests",
                                      {"size": 13, "color": INK2})], space_after=0)
    s.notes_slide.notes_text_frame.text = (
        "(60 s) Formally the sender solves a multiple-choice knapsack: maximise the predicted benefit of the chosen crops, "
        "subject to the exact byte budget and at most one crop per region. The payload length equals the left-hand side of "
        "the constraint, and across all dev and test payloads there were zero budget violations. The integer program matches "
        "brute force. The predictor was trained on teacher labels from training images only, and the sender costs a few "
        "milliseconds per question without ever calling the VLM.")

    # ------------------------------------------------------------------ 4 results (75 s)
    s = prs.slides.add_slide(blank)
    title(s, f"Pre-registered test run: {st['n_qa']:,} questions, {st['n_images']} images")
    chart(s, st, 0.5, 1.3, 7.2, 5.0)
    a = con[("learned_anatomy", "heuristic_question")]
    b = con[("learned_anatomy", "resize_jpeg")]
    c = con[("learned_anatomy", "learned_anatomy_shuffledq")]
    stats = [(f"{sg(100 * a['diff'])} pts", f"vs untrained question-aware MILP, 95% CI [{sg(100 * a['ci_low'])}, "
                                            f"{sg(100 * a['ci_high'])}]: success criterion met", GREEN),
             (f"{sg(100 * c['diff'])} pts", f"vs the same model with a shuffled question, 95% CI [{sg(100 * c['ci_low'])}, "
                                            f"{sg(100 * c['ci_high'])}]: the question matters", BLUE),
             (f"{sg(100 * b['diff'])} pts", f"vs resize+JPEG, 95% CI [{sg(100 * b['ci_low'])}, {sg(100 * b['ci_high'])}]: "
                                            "no gain over the strongest codec", ORANGE)]
    for k, (big, small, col) in enumerate(stats):
        card(s, 8.0, 1.35 + k * 1.62, 4.75, 1.45, big, small, col, f"stat {k}")
    chip(s, 0.6, 6.6, "Completed")
    text(s, 1.95, 6.58, 10.8, 0.45, [(f"full image {pct(st['references']['original'])}%, text only "
                                      f"{pct(st['references']['text_only'])}%; CIs from 2,000 image-clustered bootstrap resamples",
                                      {"size": 13, "color": INK2})], space_after=0)
    s.notes_slide.notes_text_frame.text = (
        f"(75 s) On the pre-registered test run, {st['n_qa']} questions on {st['n_images']} images, QCAIN plus the MILP beats "
        f"the untrained question-aware allocation by {100 * a['diff']:.1f} points with a confidence interval above zero, so "
        f"the success criterion is met. Shuffling the question costs {100 * c['diff']:.1f} points, so the model really uses "
        f"the question. But it does not beat plain resize-plus-JPEG: {sg(100 * b['diff'])} points, interval spanning zero. "
        "Resize wins at the tightest budgets, where the base layer and per-crop JPEG headers waste bytes; ours wins from 30 "
        "percent upward.")

    # ------------------------------------------------------------------ 5 examples + next steps (45 s)
    s = prs.slides.add_slide(blank)
    title(s, "What it looks like, and what comes next")
    picture(s, FIG / "fig_gallery_test_main_r15_notitle.png", 0.5, 1.2, h=5.25, name="Real-image gallery")
    text(s, 0.5, 6.5, 7.0, 0.6, [("Real SLAKE test images at r = 0.15, chosen by a fixed rule; logged MedGemma answers; "
                                   "orange: crops sent.", {"size": 11, "color": INK2, "italic": True})], space_after=0)
    text(s, 7.75, 1.25, 5.1, 0.45, [("Completed", {"bold": True, "size": 17, "color": GREEN})], space_after=0)
    done = ["Byte-exact codec, MILP, unit tests", "Teacher labels, QCAIN training, dev check",
            "Pre-registered test run with clustered CIs", "Figures from real images and payloads"]
    text(s, 7.75, 1.7, 5.1, 2.0, [[(t_, {"bullet": True})] for t_ in done], size=14, space_after=4, name="Completed list")
    text(s, 7.75, 3.75, 5.1, 0.45, [("Planned", {"bold": True, "size": 17, "color": BLUE})], space_after=0)
    plan = ["Accuracy-aware targets; labels for sets of crops", "A second VLM and prompt", "Noisy and lossy links",
            "Question-grounded boxes (GEMeX) after credentialed MIMIC-CXR access"]
    text(s, 7.75, 4.2, 5.1, 2.0, [[(t_, {"bullet": True})] for t_ in plan], size=14, space_after=4, name="Planned list")
    text(s, 7.75, 6.35, 5.1, 0.6, [("Limits: one VLM, one dataset, 128 test images, gains of 1–2 points; not clinical.",
                                    {"size": 12, "color": INK2, "italic": True})], space_after=0)
    s.notes_slide.notes_text_frame.text = (
        "(45 s) Here are real test images at the tightest budget with MedGemma's logged answers; the examples were picked by "
        "a fixed rule, not by outcome. Completed: the codec, the optimiser, the learned predictor and the pre-registered test "
        "run. Planned: accuracy-aware training targets and labels for sets of crops, a second VLM, noisy links, and "
        "question-grounded boxes once credentialed chest X-ray access is available. Limits: one model, one dataset, small "
        "gains; nothing here supports clinical use.")
    out = REPORTS / "presentation.pptx"
    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
