"""Figure 1 of the report: one multi-panel NATIVE PowerPoint diagram with real SLAKE images and logged numbers.

  python scripts/build_report_figures.py
writes reports/report_figures.pptx (one figure-sized slide, editable in PowerPoint) and renders the same .pptx to
artifacts/figures/fig1_pipeline.{pdf,png} (vector PDF for LaTeX) with scripts/pptx_figkit.py.
Panels: (a) offline teacher labels, (b) sender, (c) server, (d) exact crop costs, (e) payload to scale.

Every image is a real SLAKE image or a real decoded payload; every number is read from artifacts/
(example.json from scripts/export_figure_assets.py, teacher-label and training summaries). The deployed example is
rule-selected (first CT test question that names an organ), not chosen by outcome; its logged answer is shown as is.
draw_pipeline takes a Canvas, so scripts/build_presentation.py reuses it at slide scale.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from med_semcom.utils import ART, REPORTS, read_json  # noqa: E402
from pptx_figkit import Canvas, blank, new_presentation, render  # noqa: E402

NAVY, BLUE, ICE, LIGHT, INK, INK2 = "1F3A68", "2A78D6", "CADCFC", "EEF3FA", "1E2430", "52514E"
MUTED, ORANGE, GRAY, WHITE = "8A8A8A", "EB6834", "C9CED6", "FFFFFF"
ASSETS = ART / "figures" / "assets"
SIZE = (7.09, 3.24)
NAME = "fig1_pipeline"


def n(v) -> str:
    return f"{int(v):,}"


def data() -> dict:
    ex = read_json(ASSETS / "example.json")
    import pandas as pd
    tl = pd.read_parquet(ART / "teacher_labels" / "teacher_labels.parquet", columns=["split", "image_id", "question_id"])
    g = tl.groupby("split")
    ex["tl"] = {s_: {"n_rows": int(len(d)), "n_images": int(d.image_id.nunique()), "n_qa": int(d.question_id.nunique())}
                for s_, d in g}
    it = read_json(ART / "metrics" / "importance_training.json")
    va = it["variants"]["anatomy"]
    ex["n_params"] = va[sorted(va)[0]]["n_params"]
    return ex


def image(cv: Canvas, ex: dict, file: str, x, y, s, H, W, regions=None, cells=None, boxes=None, grid=False,
          numbers=False, box_lw=1.1, name=None):
    """Real image + native overlays: cells = {i: (hex, alpha)}, boxes = {i: hex}."""
    cv.pic(ASSETS / file, x, y, s, s * H / W, name=name)
    k = s / W
    for i, (col, a) in (cells or {}).items():
        x0, y0, x1, y1 = regions[i]
        if a > 0.02:
            cv.box(x + x0 * k, y + y0 * k, (x1 - x0) * k, (y1 - y0) * k, fill=col, alpha=a)
    if grid:
        xs = sorted({r[0] for r in regions} | {r[2] for r in regions})
        ys = sorted({r[1] for r in regions} | {r[3] for r in regions})
        for gx in xs[1:-1]:
            cv.line(x + gx * k, y, x + gx * k, y + H * k, color=WHITE, lw=0.45)
        for gy in ys[1:-1]:
            cv.line(x, y + gy * k, x + W * k, y + gy * k, color=WHITE, lw=0.45)
    if numbers:
        for i, (x0, y0, x1, y1) in enumerate(regions):
            cv.text(x + x0 * k + 0.015, y + y0 * k + 0.01, 0.16, 0.1, str(i), size=4.6, color=WHITE)
    for i, col in (boxes or {}).items():
        x0, y0, x1, y1 = regions[int(i)]
        cv.box(x + x0 * k, y + y0 * k, (x1 - x0) * k, (y1 - y0) * k, line=col, lw=box_lw)


def util_cells(ex: dict) -> dict:
    u = np.maximum(np.array(ex["utility"])[:, 1:].max(1), 0)
    return {i: (BLUE, 0.75 * v / u.max()) for i, v in enumerate(u)} if u.max() > 0 else {}


def label(cv, x, y, w, letter, title):
    cv.text(x, y, w, 0.17, [[(letter + "  ", {"b": True, "c": ORANGE, "sz": 7.5}), (title, {"b": True, "c": NAVY})]], size=6.8)


def draw_pipeline(cv: Canvas, ex: dict) -> None:
    H, W, R = ex["H"], ex["W"], ex["regions"]
    lg, sel, tr = ex["logged"], ex["selection"], ex["train"]
    it = lambda t: (t, {"i": True})  # noqa: E731
    sub = lambda t: (t, {"sub": True})  # noqa: E731
    S = 0.86  # image size (in)
    Y = 0.36  # image top, row 1

    # ---------------- (a) offline teacher labels
    label(cv, 0.04, 0.03, 1.5, "a", "Offline labels")
    d = np.array(tr["delta_max_over_actions"])
    mx = np.nanmax(np.abs(d))
    image(cv, ex, tr["file"], 0.1, Y, S, tr["H"], tr["W"], regions=tr["regions"], grid=True,
          cells={i: ((BLUE if v > 0 else ORANGE), 0.7 * abs(v) / mx) for i, v in enumerate(d) if np.isfinite(v)})
    t = ex["tl"]["train"]
    cv.text(0.06, Y + S + 0.05, 1.36, 0.8, [
        [it("Δ"), sub("iq"), " = ", it("L"), sub("base"), " − ", it("L"), sub("iq"), ": drop in frozen MedGemma’s answer NLL when crop ",
         it("q"), " of region ", it("i"), " is added"],
        [("blue", {"b": True, "c": BLUE}), " helps, ", ("orange", {"b": True, "c": ORANGE}), " hurts"],
        [(n(t["n_rows"]), {"b": True}), f" labels, {t['n_images']} training images only"]], size=5.3, color=INK, space=1.2)
    cv.line(1.47, 0.06, 1.47, 1.98, color=GRAY, lw=0.6, dash=True)

    # ---------------- (b) sender
    label(cv, 1.55, 0.03, 2.5, "b", "Sender (client): never queries the VLM")
    x_img = 1.6
    image(cv, ex, ex["files"]["orig"], x_img, Y, S, H, W, name="test image")
    cv.text(x_img - 0.02, Y + S + 0.05, 0.98, 0.42, [[("Q: ", {"b": True}), f"“{ex['question']}”"]], size=5.4, color=INK)
    # QCAIN chip with its inputs written underneath (no box)
    xq = x_img + S + 0.14
    cv.arrow(x_img + S + 0.02, Y + S / 2, xq - 0.01, Y + S / 2)
    cv.box(xq, Y + 0.2, 0.62, 0.46, fill=BLUE, radius=0.05, margin=0.02, size=5.2, color=WHITE,
           text=[("QCAIN", {"b": True, "sz": 7}), f"{n(ex['n_params'])} params"])
    cv.text(xq - 0.05, Y + 0.7, 0.74, 0.62, ["inputs: question, region and global BiomedCLIP features (frozen), organ occupancy,"
                                             " exact crop bytes"], size=4.9, color=INK2, align="ctr")
    # training arrow from (a) into QCAIN
    cv.line(1.0, 0.27, xq + 0.31, 0.27, color=NAVY, lw=0.8, dash=True)
    cv.arrow(xq + 0.31, 0.27, xq + 0.31, Y + 0.2, color=NAVY, lw=0.8, dash=True)
    cv.text(1.03, 0.19, 0.6, 0.09, ["trains"], size=4.8, color=NAVY)
    # utility map + MILP selection
    xm = xq + 0.62 + 0.14
    cv.arrow(xq + 0.63, Y + S / 2, xm - 0.01, Y + S / 2)
    image(cv, ex, ex["files"]["orig"], xm, Y, S, H, W, regions=R, cells=util_cells(ex), boxes={i: ORANGE for i in sel}, grid=True)
    cv.text(xm - 0.02, Y + S + 0.05, 0.92, 0.42, [[("blue", {"b": True, "c": BLUE}), ": predicted utility"],
                                                   [("orange", {"b": True, "c": ORANGE}), f": {len(sel)} crops chosen"]],
            size=5.3, color=INK)
    # MILP as text, no box
    xe = xm + S + 0.1
    cv.text(xe, Y - 0.02, 0.95, 0.9, [
        [("Exact MILP", {"b": True, "c": NAVY, "sz": 6.2})],
        [("max ", {"b": True}), "Σ ", it("û"), sub("iq"), it("x"), sub("iq")],
        ["s.t. ", it("F"), " + Σ ", it("c"), sub("iq"), it("x"), sub("iq"), " ≤ ", it("B")],
        ["Σ", sub("q"), " ", it("x"), sub("iq"), " ≤ 1 per region"],
        [("solved by HiGHS", {"c": INK2})]], size=5.6, color=INK, space=1.0)

    # ---------------- link
    xl0, xl1 = xe + 0.9, xe + 1.32
    cv.arrow(xl0, Y + S / 2, xl1, Y + S / 2, color=NAVY, lw=1.6)
    cv.text(xl0 - 0.04, Y + S / 2 - 0.3, 0.5, 0.22, [[("≤ ", {}), it("B"), (" bytes", {})]], size=5.8, color=NAVY, align="ctr",
            anchor="b", bold=True)
    cv.text(xl0 - 0.04, Y + S / 2 + 0.07, 0.5, 0.36, ["error-free link;", "question sent", "as text"], size=4.6, color=INK2,
            align="ctr")
    cv.line(xl1 + 0.04, 0.06, xl1 + 0.04, 1.98, color=GRAY, lw=0.6, dash=True)

    # ---------------- (c) server
    xs = xl1 + 0.1
    label(cv, xs - 0.02, 0.03, 1.3, "c", "Server")
    image(cv, ex, ex["files"]["recon"], xs, Y, S, H, W, name="server reconstruction")
    cv.text(xs - 0.02, Y + S + 0.04, 1.3, 0.14, [f"decoded from {n(ex['payload_bytes'])} received bytes"], size=5.0, color=INK)
    xg = 7.09 - 0.05 - 0.0
    cv.box(xs, Y + S + 0.3, S, 0.26, fill=NAVY, radius=0.04, margin=0.01, size=5.2, color=WHITE,
           text=[[("MedGemma 1.5 4B", {"b": True}), " (frozen)"]])
    cv.arrow(xs + S / 2, Y + S + 0.19, xs + S / 2, Y + S + 0.3)
    ok = lg["learned_anatomy"]["correct"]
    cv.text(xs - 0.02, Y + S + 0.6, 1.3, 0.3, [[("answer ", {}), (f"“{lg['learned_anatomy']['pred']}”", {"b": True, "c": BLUE if ok else ORANGE}),
                                                  (" (gold: " + ex["gold"] + ")", {})],
                                                 [f"full image: “{lg['original']['pred']}”"]], size=5.2, color=INK)
    del xg

    # ---------------- row 2
    cv.line(0.06, 2.04, 7.03, 2.04, color=GRAY, lw=0.6, dash=True)
    i0 = str(ex["demo_region"])
    ra = ex["region_actions"]
    label(cv, 0.04, 2.1, 3.0, "d", f"Candidate crops of region {i0} and their exact bytes")
    lab = {"none": "none", "low": "low 2×, q50", "medium": "medium 1×, q50", "high": "high 1×, q85"}
    T = 0.6
    for k_, a in enumerate(("none", "low", "medium", "high")):
        cx = 0.1 + k_ * (T + 0.12)
        cv.pic(ASSETS / ra[a]["file"], cx, 2.33, T, T)
        chosen = ex["selection"].get(i0) == a
        if chosen:
            cv.box(cx, 2.33, T, T, line=ORANGE, lw=1.3)
        cv.text(cx - 0.05, 2.33 + T + 0.03, T + 0.1, 0.24, [lab[a], [(f"{n(ra[a]['bytes'])} B", {"b": True})]],
                size=5.0, color=ORANGE if chosen else INK, align="ctr")
    cv.line(2.98, 2.1, 2.98, 3.2, color=GRAY, lw=0.6, dash=True)
    # (e) payload to scale
    label(cv, 3.04, 2.1, 4.0, "e", "Payload = left-hand side of the byte constraint, to scale")
    B, x0, wbar, y0, hb = ex["budget"], 3.1, 3.45, 2.42, 0.3
    k = wbar / B
    segs = [(ex["header_bytes"], INK2, None), (ex["base_bytes"], BLUE, ["base 4×, q40" if ex["base_scale"] == 4 else f"base {ex['base_scale']}×",
                                                                       f"{n(ex['base_bytes'])} B"])]
    for i, a in sorted(sel.items(), key=lambda t_: int(t_[0])):
        segs.append((ex["crops"][i]["bytes"], ORANGE, [f"crop {i}", f"{n(ex['crops'][i]['bytes'])} B"]))
    segs.append((ex["crc_bytes"], INK2, None))
    cx = x0
    for v, col, lab_ in segs:
        w = max(v * k, 0.012)
        cv.box(cx, y0, w, hb, fill=col, line=WHITE if col == ORANGE else None, lw=0.5, margin=0.0, size=4.9, color=WHITE,
               text=lab_)
        cx += w
    cv.line(x0 + B * k, y0 - 0.07, x0 + B * k, y0 + hb + 0.07, color=NAVY, lw=1.0, dash=True)
    cv.text(x0 + B * k + 0.04, y0, 0.48, 0.3, [[it("B"), " ="], f"{n(B)} B"], size=5.3, color=NAVY, bold=True)
    cv.text(x0, y0 + hb + 0.07, 3.95, 0.38, [
        [("gray", {"b": True, "c": INK2}), ": 16-B header + 4-B CRC32; each crop carries a 6-B record (region, action, length). ",
         f"Total {n(ex['payload_bytes'])} B ≤ ", it("B"), f" = {ex['ratio']:.2f} × |JPEG", sub("q50"), "(", it("I"), ")| = ",
         f"{ex['ratio']:.2f} × {n(ex['ref_bytes'])} B."],
        ["The server checks the CRC and every length field."]], size=5.2, color=INK, space=1.0)


def main() -> None:
    ex = data()
    prs = new_presentation(*SIZE)
    draw_pipeline(Canvas(blank(prs)), ex)
    out = REPORTS / "report_figures.pptx"
    prs.save(out)
    probs = render(out, [ART / "figures" / NAME])
    print("OK" if not probs else "\n".join(probs))
    shutil.copy(ART / "figures" / f"{NAME}.pdf", REPORTS / f"{NAME}.pdf")
    print("wrote", out)


if __name__ == "__main__":
    main()
