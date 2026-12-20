"""Result figures of the final report, styled with cnsplots. CPU only.

  python scripts/make_final_figures.py [--only rate contrasts bytes allocation subgroups solver erasure examples]
Reads artifacts/metrics/final/ and reports/final/figures/data/. Writes reports/final/figures/fig_*.{pdf,svg,png}.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.mkdtemp(prefix="mpl"))

import matplotlib as mpl

mpl.use("Agg")
import cnsplots as cns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "artifacts" / "metrics" / "final"
OUT = ROOT / "reports" / "final" / "figures"
DATA = OUT / "data"
sys.path.insert(0, str(Path.home() / ".claude/skills/nature-figure/scripts"))
try:  # optional layout check, not needed to draw the figures
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment = None

RATIOS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.45]
PRIM, BASE, JPEG = "learned_anatomy_cf", "learned_anatomy", "resize_jpeg_c"
COL_W, TEXT_W = 3.49, 7.16  # IEEE column and text widths, inches
INK, GREY, LIGHT = "#2B2E34", "#8A919A", "#E6E8EC"
RED, SALMON, NAVY, TEAL, OLIVE, OCHRE, PLUM = "#C8372D", "#E59A8F", "#3C5488", "#1B9E8A", "#6B8F2E", "#C99A3B", "#8E7A9E"
NAME = {
    PRIM: "BRACE",
    BASE: "QCAIN baseline",
    JPEG: "Resize + compact JPEG",
    "resize_avif": "Resize + AVIF",
    "resize_webp": "Resize + WebP",
    "pgp_jpeg_c": "PGP + compact JPEG",
    "heuristic_question_cf": "BRACE-Heur",
    "original": "Full image",
}
STYLE = {  # color, marker, linestyle, width, marker size, z
    PRIM: (RED, "o", "-", 1.9, 4.0, 9),
    JPEG: (NAVY, "s", "-", 1.3, 3.1, 7),
    BASE: (SALMON, "o", "--", 1.2, 3.2, 6),
    "resize_avif": (TEAL, "^", "-", 1.0, 3.2, 5),
    "resize_webp": (OLIVE, "D", "-", 1.0, 2.6, 5),
    "pgp_jpeg_c": (OCHRE, "P", "-", 1.0, 3.2, 4),
    "heuristic_question_cf": (PLUM, "v", "-", 1.0, 3.0, 4),
}
RUNS = [("vqarad_medgemma", "VQA-RAD"), ("omni_medgemma", "OmniMedVQA"), ("slake_test_medgemma", "SLAKE test")]


for _f in sorted((ROOT / "assets/fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_f))


def new_fig(w: float, h: float):
    """cnsplots canvas of exact printed size, with the type sizes and bundled font of the report on top."""
    fig = cns.figure(width=w, height=h, unit="in")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "svg.hashsalt": "medvqa",
            "font.size": 7,
            "axes.labelsize": 7.2,
            "axes.titlesize": 7.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 5,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "legend.fontsize": 6.8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "axes.labelpad": 3,
            "savefig.bbox": None,
            "savefig.facecolor": "white",
            "savefig.transparent": False,
            "legend.markerscale": 1.0,
            "legend.title_fontsize": 6.8,
            "hatch.linewidth": 0.4,
            "axes.linewidth": 0.7,
        }
    )
    fig.set_facecolor("white")
    return fig


def save(fig, name: str, multi: bool = False, **layout) -> None:
    fig.canvas.draw()
    if multi and require_matplotlib_panel_alignment is not None:
        rep = Path(tempfile.gettempdir()) / f"{name}.alignment.json"
        require_matplotlib_panel_alignment(
            fig, json_out=str(rep), tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True, **layout
        )
    # exact canvas size and fixed metadata: the files keep their printed size and are identical on every run
    fig.savefig(OUT / f"{name}.pdf", bbox_inches=None, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / f"{name}.svg", bbox_inches=None, metadata={"Date": None})
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches=None)
    plt.close(fig)


def letter(ax, s: str, dx: float = -20, dy: float = 5) -> None:
    ax.annotate(
        s,
        (0, 1),
        xycoords="axes fraction",
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def hgrid(ax, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color=LIGHT, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def cap_axis(ax, label: str | None = "Byte cap $r$") -> None:
    ax.set_xscale("log")
    ax.set_xticks(RATIOS, [f"{r:g}" for r in RATIOS])
    ax.minorticks_off()
    ax.set_xlim(0.0445, 0.505)
    if label:
        ax.set_xlabel(label)


def line(ax, x, y, m, label=None):
    c, mk, ls, lw, ms, z = STYLE[m]
    if m == PRIM:
        ax.plot(x, y, color="white", lw=lw + 1.2, zorder=z - 0.5)
    return ax.plot(
        x,
        y,
        color=c,
        marker=mk,
        ls=ls,
        lw=lw,
        ms=ms,
        zorder=z,
        mfc="white" if m == BASE else c,
        mec="white" if m == PRIM else c,
        mew=0.5 if m == PRIM else 0.8 if m == BASE else 0.3,
        label=label,
    )[0]


def handle(m: str, **kw):
    c, mk, ls, lw, ms, _ = STYLE[m]
    return Line2D(
        [], [], color=c, marker=mk, ls=ls, lw=lw, ms=ms, mfc="white" if m == BASE else c, mec=c, mew=0.7, label=NAME[m], **kw
    )


def emphasize(leg) -> None:
    for t in leg.get_texts():
        if t.get_text() == "BRACE":
            t.set_fontweight("bold")
            t.set_color(RED)


@lru_cache(maxsize=None)
def load(run: str) -> pd.DataFrame:
    d = pd.read_csv(FINAL / run / "per_qa_results.csv", keep_default_na=False, na_values=[""], low_memory=False)
    d["correct"] = d.correct.astype(str).str.lower().eq("true").astype(float)
    return d


def paired_ci(d: pd.DataFrame, a: str, b: str, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean paired difference a-b in points with a 95% bootstrap interval over images."""
    p = d[d.method.isin([a, b])].pivot(index=["image_id", "question_id", "budget_ratio"], columns="method", values="correct")
    diff = (p[a] - p[b]).groupby("image_id").agg(["sum", "count"]).to_numpy()
    k = np.random.default_rng(seed).integers(0, len(diff), (n, len(diff)))
    bs = diff[k, 0].sum(1) / diff[k, 1].sum(1)
    return 100 * diff[:, 0].sum() / diff[:, 1].sum(), *(100 * np.percentile(bs, [2.5, 97.5]))


# accuracy against the cap
def fig_rate() -> None:
    fig = new_fig(TEXT_W, 3.95)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.45, 1], left=0.062, right=0.993, top=0.945, bottom=0.185, wspace=0.2, hspace=0.3)
    others = ["resize_jpeg", "resize_j2k", "resize_mbt", "pgp_jpeg_c", "heuristic_question_cf"]
    key = ["resize_avif", "resize_webp", BASE, JPEG, PRIM]
    lims = [(30.8, 40.2), (45, 65), (27.5, 48.5)]
    yticks = [range(32, 41, 2), range(45, 66, 5), range(30, 46, 5)]
    for k, (run, title) in enumerate(RUNS):
        d = load(run)
        ref = 100 * d[d.budget_ratio.isna()].groupby("method").correct.mean()
        c = d[d.budget_ratio.notna()]
        acc = 100 * c.pivot_table(index="budget_ratio", columns="method", values="correct")
        ax = fig.add_subplot(gs[0, k])
        hgrid(ax)
        ax.axhline(ref["original"], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=1)
        for m in others:
            ax.plot(RATIOS, acc[m], color="#BFC4CB", lw=0.9, zorder=2)
        for m in key:
            line(ax, RATIOS, acc[m], m)
        cap_axis(ax, None)
        ax.set_ylim(*lims[k])
        ax.set_yticks(yticks[k])
        ax.set_title(title)
        ax.text(
            0.985,
            0.04,
            f"Question only: {ref['text_only']:.1f}%",
            transform=ax.transAxes,
            ha="right",
            fontsize=6.6,
            color="#5B616A",
        )
        if k == 0:
            ax.set_ylabel("Accuracy (%)")
        letter(ax, "abc"[k])
        ax = fig.add_subplot(gs[1, k])
        hgrid(ax)
        ax.axhline(0, color=INK, lw=0.8, zorder=1)
        for m, off in ((BASE, 1.035), (JPEG, 1 / 1.035)):
            r = np.array([paired_ci(c[c.budget_ratio == q], PRIM, m) for q in RATIOS])
            col, mk = STYLE[m][:2]
            ax.errorbar(
                np.array(RATIOS) * off,
                r[:, 0],
                yerr=[r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]],
                fmt=mk,
                color=col,
                ms=3.6,
                lw=1.1,
                capsize=0,
                mfc="white" if m == BASE else col,
                mew=0.9,
                zorder=4,
            )
        cap_axis(ax, "Byte cap $r$ (fraction of the JPEG quality-50 size)" if k == 1 else None)
        ax.set_ylim(-11.5, 13.5)
        ax.set_yticks([-10, -5, 0, 5, 10])
        if k == 0:
            ax.set_ylabel("Paired difference (points)")
        letter(ax, "def"[k])
    hs = [handle(m) for m in (PRIM, JPEG, BASE, "resize_webp", "resize_avif")]
    hs += [
        Line2D([], [], color="#BFC4CB", lw=1.1, label="Other senders and codecs"),
        Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="Full image"),
        Line2D([], [], color=NAVY, marker="s", ms=3.6, lw=1.1, label="d to f: BRACE minus compact JPEG"),
        Line2D(
            [], [], color=SALMON, marker="o", ms=3.6, lw=1.1, mfc="white", mew=0.9, label="d to f: BRACE minus QCAIN baseline"
        ),
    ]
    emphasize(
        fig.legend(
            handles=hs,
            loc="lower center",
            ncol=4,
            bbox_to_anchor=(0.52, 0.0),
            handlelength=2.3,
            columnspacing=1.6,
            handletextpad=0.5,
            labelspacing=0.35,
        )
    )
    save(fig, "fig_rate", multi=True)


# pooled contrasts
def fig_contrasts() -> None:
    """Forest plot: one panel per dataset, shared rows; color gives the direction of intervals that exclude zero."""
    S = json.loads((FINAL / "summary.json").read_text())["runs"]
    blocks = [
        (
            "Pre-registered: BRACE vs",
            [
                ("P1  Resize + compact JPEG", PRIM, JPEG),
                ("P2  QCAIN baseline", PRIM, BASE),
                ("P3  BRACE-Heur", PRIM, "heuristic_question_cf"),
            ],
        ),
        (
            "Secondary: BRACE vs",
            [
                ("Resize + AVIF", PRIM, "resize_avif"),
                ("Resize + WebP", PRIM, "resize_webp"),
                ("Resize + JPEG 2000", PRIM, "resize_j2k"),
                ("Resize + mbt2018", PRIM, "resize_mbt"),
                ("PGP + compact JPEG", PRIM, "pgp_jpeg_c"),
            ],
        ),
        (
            "Effect of each component",
            [
                ("Compact container", "learned_anatomy_c", BASE),
                ("Base refinement", PRIM, "learned_anatomy_c"),
                ("Accuracy-aware target", "learned_acc_cf", PRIM),
            ],
        ),
    ]
    rows, heads, y = [], [], 0.0
    for head, items in blocks:
        heads.append((y, head))
        for item in items:
            y -= 1
            rows.append((y, *item))
        y -= 1.2
    lo, hi = rows[-1][0] - 0.6, 0.55
    fig = new_fig(TEXT_W, 2.5)
    gs = fig.add_gridspec(1, 3, left=0.212, right=0.883, bottom=0.185, top=0.92, wspace=0.85)  # the gaps hold the estimates
    for j, (run, name) in enumerate(RUNS):
        ax = fig.add_subplot(gs[j])
        ax.axhspan(rows[2][0] - 0.5, hi, color="#F3F4F6", lw=0, zorder=0)
        ax.axvline(0, color=INK, lw=0.8, zorder=2)
        ax.text(0.02, 1.02, name, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom")
        letter(ax, "abc"[j], dx=-9, dy=1)
        for yy, lab, a, b in rows:
            c = next(c for c in S[run]["primary"] + S[run]["secondary"] if (c["A"], c["B"]) == (a, b))
            d, l, h = (100 * c[k] for k in ("diff", "ci_low", "ci_high"))
            col = RED if l > 0 else NAVY if h < 0 else GREY
            ax.plot([l, h], [yy, yy], color=col, lw=1.3, zorder=3, solid_capstyle="butt")
            ax.plot(d, yy, "o", color=col, mfc="white" if col == GREY else col, ms=4.2, mew=1.0, zorder=4)
            t = f"{d:+.1f} [{l:+.1f}, {h:+.1f}]".replace("-", "\u2212") + (" \u2020" if j == 0 and lab.startswith("P2") else "")
            ax.annotate(
                t,
                (1, yy),
                xycoords=ax.get_yaxis_transform(),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=6.4,
                va="center",
                color=INK if col == GREY else col,
            )
            if j == 0:
                ax.annotate(
                    lab,
                    (0, yy),
                    xycoords=ax.get_yaxis_transform(),
                    xytext=(-100, 0),
                    textcoords="offset points",
                    fontsize=7,
                    va="center",
                )
        if j == 0:
            for yy, head in heads:
                ax.annotate(
                    head,
                    (0, yy),
                    xycoords=ax.get_yaxis_transform(),
                    xytext=(-107, 0),
                    textcoords="offset points",
                    fontsize=7,
                    fontweight="bold",
                    va="center",
                )
        ax.set_ylim(lo, hi)
        ax.set_xlim(-5.2, 6)
        ax.set_xticks([-4, -2, 0, 2, 4])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        if j == 1:
            ax.set_xlabel("Paired accuracy difference (points, 95% CI)")
    hs = [
        Line2D([], [], color=c, marker="o", ms=4.2, lw=1.3, mfc=f, mew=1.0, label=n)
        for c, f, n in (
            (NAVY, NAVY, "Comparator better"),
            (GREY, "white", "Interval includes zero"),
            (RED, RED, "BRACE or added component better"),
        )
    ]
    fig.legend(
        handles=hs,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.56, -0.012),
        handlelength=1.9,
        columnspacing=1.6,
        handletextpad=0.5,
    )
    save(fig, "fig_contrasts", multi=True)


# bytes, PSNR, accuracy
def fig_bytes() -> None:
    P = pd.read_csv(DATA / "payload_breakdown.csv").set_index(["method", "budget_ratio"])
    d = load("vqarad_medgemma")
    g = d[d.budget_ratio.notna()].groupby(["method", "budget_ratio"])
    acc, psnr = 100 * g.correct.mean(), g.psnr.mean()
    fig = new_fig(TEXT_W, 2.15)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.75, 1, 1], left=0.062, right=0.993, top=0.86, bottom=0.31, wspace=0.27)
    ax = fig.add_subplot(gs[0])
    parts = [
        ("base", "Base layer", "#7F95BD"),
        ("crops", "Crops", RED),
        ("headers", "Headers and tables", "#4A4F57"),
        ("unused", "Unused", "#E3E6EB"),
    ]
    pos, lab = [], []
    for i, (m, t) in enumerate([(BASE, "QCAIN baseline"), ("learned_anatomy_c", "+ container"), (PRIM, "BRACE")]):
        x = np.arange(6) + i * 6.9
        bot = np.zeros(6)
        for c, _, col in parts:
            v = 100 * P.loc[m][f"{c}_share"].reindex(RATIOS).to_numpy()
            ax.bar(x, v, 0.78, bottom=bot, color=col, ec="white", lw=0.5, zorder=3)
            bot += v
        ax.text(x.mean(), 103, t, ha="center", va="bottom", fontsize=7, fontweight="bold", color=RED if m == PRIM else INK)
        pos += list(x)
        lab += [f"{r:g}"[1:] for r in RATIOS]
    ax.set_xticks(pos, lab)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.6, pos[-1] + 0.6)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Share of the cap (%)")
    ax.set_xlabel("Byte cap $r$")
    letter(ax, "a")
    fig.legend(
        handles=[Patch(fc=c, label=n) for _, n, c in parts],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.245, 0.0),
        handlelength=1.2,
        handleheight=0.9,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    ms = ["resize_avif", "resize_webp", BASE, JPEG, PRIM]
    ax = fig.add_subplot(gs[1])
    hgrid(ax)
    for m in ms:
        line(ax, RATIOS, psnr[m].reindex(RATIOS), m)
    cap_axis(ax)
    ax.set_xticks(RATIOS, [f"{r:g}"[1:] for r in RATIOS])
    ax.set_ylabel("PSNR (dB)")
    letter(ax, "b")
    ax = fig.add_subplot(gs[2])
    hgrid(ax)
    for m in ms:
        line(ax, psnr[m].reindex(RATIOS), acc[m].reindex(RATIOS), m)
    ax.set_xlabel("PSNR (dB)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks([25, 30, 35])
    letter(ax, "c")
    emphasize(
        fig.legend(
            handles=[handle(m) for m in (PRIM, BASE, JPEG, "resize_webp", "resize_avif")],
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.742, 0.0),
            handlelength=1.8,
            columnspacing=0.8,
            handletextpad=0.4,
            labelspacing=0.3,
            fontsize=6.4,
        )
    )
    save(
        fig,
        "fig_bytes",
        multi=True,
        exemptions=[{"panels": ["a"], "checks": ["panel-width"], "reason": "18 bars need a wider panel"}],
    )


# where the crops go
def fig_allocation() -> None:
    d = load("vqarad_medgemma")
    d = d[d.method == PRIM]
    sel = d.selection.map(lambda s: ast.literal_eval(s) if isinstance(s, str) else {})
    M = np.zeros((len(d), 16), bool)
    for i, s in enumerate(sel):
        M[i, list(s)] = True
    ratio, img = d.budget_ratio.to_numpy(), d.image_id.to_numpy()
    fig = new_fig(TEXT_W, 1.95)
    outer = fig.add_gridspec(1, 3, width_ratios=[2.05, 1, 1], left=0.03, right=0.993, top=0.86, bottom=0.2, wspace=0.28)
    inner = outer[0].subgridspec(1, 3, wspace=0.08)
    vmax = 100 * M[ratio == 0.45].mean(0).max()
    for k, r in enumerate((0.10, 0.20, 0.45)):
        ax = fig.add_subplot(inner[k])
        f = 100 * M[ratio == r].mean(0).reshape(4, 4)
        ax.imshow(f, cmap="Reds", vmin=0, vmax=vmax, aspect="equal")
        for (a, b), v in np.ndenumerate(f):
            ax.text(b, a, f"{v:.0f}", ha="center", va="center", fontsize=6.6, color="white" if v > 0.6 * vmax else INK)
        ax.set_xticks(np.arange(-0.5, 4), [])
        ax.set_yticks(np.arange(-0.5, 4), [])
        ax.grid(True, color="white", lw=0.8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"$r$ = {r:g}", loc="center", fontweight="normal", fontsize=7.2)
        if k == 1:
            ax.set_xlabel("Questions for which the cell is sent as a crop (%)", labelpad=5)
    ax = fig.add_subplot(outer[1])
    fig.text(0.004, ax.get_position().y1 + 5 / 72 / fig.get_figheight(), "a", fontsize=8.5, fontweight="bold", va="bottom")
    hgrid(ax)
    lv = pd.DataFrame([{q: list(s.values()).count(q) for q in ("low", "medium", "high")} for s in sel]).groupby(ratio).mean()
    bot = np.zeros(6)
    for q, c in (("low", "#E9A69E"), ("medium", RED), ("high", "#6E1A14")):
        ax.bar(range(6), lv[q], 0.72, bottom=bot, color=c, zorder=3, label=q.capitalize())
        bot += lv[q].to_numpy()
    ax.set_xticks(range(6), [f"{r:g}" for r in RATIOS])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Byte cap $r$")
    ax.set_ylabel("Crops per question")
    ax.set_ylim(0, 12.6)
    ax.set_yticks(range(0, 11, 2))
    ax.legend(
        loc="upper left", ncol=3, handlelength=1.0, handleheight=0.9, borderaxespad=0.1, columnspacing=1.0, handletextpad=0.4
    )
    letter(ax, "b")
    ax = fig.add_subplot(outer[2])
    hgrid(ax)
    same, ci, diff = [], [], []
    rng = np.random.default_rng(0)
    for r in RATIOS:
        A, ids = M[ratio == r].astype(np.int32), img[ratio == r]
        inter = A @ A.T
        uni = A.sum(1)[:, None] + A.sum(1)[None] - inter
        i, j = np.triu_indices(len(A), 1)
        ok = uni[i, j] > 0  # two empty selections have no defined overlap
        i, j = i[ok], j[ok]
        J, s = inter[i, j] / uni[i, j], ids[i] == ids[j]
        diff.append(J[~s].mean())
        pi = pd.Series(J[s]).groupby(ids[i][s]).agg(["sum", "count"]).to_numpy()
        k = rng.integers(0, len(pi), (2000, len(pi)))
        b = pi[k, 0].sum(1) / pi[k, 1].sum(1)
        same.append(J[s].mean())
        ci.append(np.percentile(b, [2.5, 97.5]))
    same, ci, diff = np.array(same), np.array(ci), np.array(diff)
    print("overlap, same image:", same.round(3), "different images:", diff.round(3))
    ax.errorbar(
        RATIOS,
        same,
        yerr=[same - ci[:, 0], ci[:, 1] - same],
        color=RED,
        marker="o",
        ms=3.8,
        lw=1.5,
        elinewidth=1.0,
        label="Same image",
        zorder=4,
    )
    ax.plot(RATIOS, diff, color=GREY, marker="s", ms=3.0, lw=1.1, label="Different images", zorder=3)
    cap_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Overlap of crop sets (Jaccard)")
    ax.legend(
        loc="upper left",
        handlelength=1.8,
        borderaxespad=0.2,
        title="Two questions on",
        title_fontsize=6.8,
        labelspacing=0.3,
        alignment="left",
    )
    letter(ax, "c")
    save(fig, "fig_allocation")


# subgroups
def mean_ci(d: pd.DataFrame, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Accuracy in percent with a 95% bootstrap interval over images."""
    g = d.groupby("image_id").correct.agg(["sum", "count"]).to_numpy()
    k = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    bs = g[k, 0].sum(1) / g[k, 1].sum(1)
    return 100 * g[:, 0].sum() / g[:, 1].sum(), *(100 * np.percentile(bs, [2.5, 97.5]))


def fig_subgroups() -> None:
    O, V = load("omni_medgemma"), load("vqarad_medgemma")
    panels = [
        (
            "OmniMedVQA, by modality",
            [
                ("CT", O[O.modality.str.startswith("CT", na=False)]),
                ("MR", O[O.modality.str.startswith("MR", na=False)]),
                ("X-ray", O[O.modality.eq("X-Ray")]),
                ("Ultrasound", O[O.modality.eq("ultrasound")]),
            ],
        ),
        ("VQA-RAD, by type", [("Closed", V[V.answer_type.eq("CLOSED")]), ("Open", V[V.answer_type.eq("OPEN")])]),
    ]
    bars = [
        ("text_only", "Question only", "#D5D8DD"),
        (BASE, "QCAIN baseline", SALMON),
        (PRIM, NAME[PRIM], RED),
        (JPEG, NAME[JPEG], NAVY),
        ("original", "Full image", "#5B616A"),
    ]
    fig = new_fig(COL_W, 2.35)
    gs = fig.add_gridspec(1, 2, width_ratios=[2, 1], left=0.115, right=0.99, top=0.89, bottom=0.265, wspace=0.07)
    for k, (title, rows) in enumerate(panels):
        ax = fig.add_subplot(gs[k])
        hgrid(ax)
        for i, (n, d) in enumerate(rows):
            for j, (m, _, c) in enumerate(bars):
                e, lo, hi = mean_ci(d[d.method == m])
                ax.bar(i + (j - 2) * 0.17, e, 0.16, color=c, zorder=3)
                ax.plot([i + (j - 2) * 0.17] * 2, [lo, hi], color=INK, lw=0.6, zorder=4)
            c = d[d.budget_ratio.notna()]
            print(f"{n:11s}", {m: "%+.1f [%+.1f, %+.1f]" % paired_ci(c, PRIM, m) for m in (JPEG, BASE)})
        ax.set_xticks(range(len(rows)), [n for n, _ in rows])
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.52, len(rows) - 0.48)
        ax.set_ylim(0, 82)
        ax.set_yticks(range(0, 81, 20))
        ax.set_title(title, fontweight="normal", fontsize=7.2)
        if k == 0:
            ax.set_ylabel("Accuracy (%)")
        else:
            ax.tick_params(axis="y", labelleft=False)
        letter(ax, "ab"[k], dx=-9)
        ax.title.set_position((0.02, 1))
    emphasize(
        fig.legend(
            handles=[Patch(color=c, label=n) for _, n, c in bars],
            loc="lower center",
            ncol=3,
            bbox_to_anchor=(0.52, 0.0),
            handlelength=1.0,
            handleheight=0.9,
            columnspacing=1.0,
            handletextpad=0.5,
            labelspacing=0.35,
            fontsize=6.4,
        )
    )
    save(fig, "fig_subgroups", multi=True)


# solver and constraint checks
def fig_solver() -> None:
    v = pd.concat([pd.read_json(p, lines=True) for p in sorted((FINAL / "validation").glob("shard_*.jsonl"))])
    v["budget_ratio"] = v.budget_ratio.round(2)  # 0.3 is stored with float noise
    use = pd.concat(
        [
            load(p.name)[["bytes", "budget_bytes", "budget_ratio", "feasible"]]
            for p in sorted(FINAL.iterdir())
            if (p / "per_qa_results.csv").exists()
        ]
    )
    use = use[use.budget_ratio.notna() & use.feasible.astype(str).str.lower().eq("true")]
    fig = new_fig(TEXT_W, 1.75)
    gs = fig.add_gridspec(1, 3, left=0.062, right=0.993, top=0.87, bottom=0.225, wspace=0.27)
    ax = fig.add_subplot(gs[0])
    hgrid(ax)
    ax.boxplot(
        [v.solve_ms[v.budget_ratio == r] for r in RATIOS],
        whis=(1, 99),
        showfliers=False,
        widths=0.6,
        patch_artist=True,
        boxprops=dict(fc="#F3C9C4", ec=RED, lw=0.8),
        medianprops=dict(color=INK, lw=1.2),
        whiskerprops=dict(color=RED, lw=0.8),
        capprops=dict(color=RED, lw=0.8),
    )
    ax.set_yscale("log")
    ax.set_yticks([3, 10, 30, 100], ["3", "10", "30", "100"])
    ax.minorticks_off()
    ax.set_xticks(range(1, 7), [f"{r:g}" for r in RATIOS])
    ax.set_xlabel("Byte cap $r$")
    ax.set_ylabel("MILP solve time (ms)")
    letter(ax, "a")
    ax = fig.add_subplot(gs[1])
    hgrid(ax)
    print(
        f"gap > 1e-12 in {(v.gap > 1e-12).sum()} of {len(v)}; all below eps*B: {(v.gap <= 1e-9 * v.budget + 1e-12).all()}; max {v.gap.max():.2e}"
    )
    ax.plot([0, 12.8], [0, 12.8], color=INK, lw=0.8, zorder=2)
    ax.scatter(v.dp_obj, v.milp_obj, s=7, color=RED, alpha=0.35, lw=0, rasterized=True, zorder=3)
    ax.text(
        0.05,
        0.94,
        f"n = {len(v):,}\nLargest gap: $1.4\\times10^{{-6}}$",
        transform=ax.transAxes,
        fontsize=7.2,
        va="top",
        linespacing=1.35,
    )
    ax.set_xlim(-0.4, 12.9)
    ax.set_ylim(-0.4, 12.9)
    ax.set_xticks(range(0, 13, 4))
    ax.set_yticks(range(0, 13, 4))
    ax.set_xlabel("Optimal utility from the exact DP")
    ax.set_ylabel("Utility from the MILP")
    letter(ax, "b")
    ax = fig.add_subplot(gs[2])
    hgrid(ax)
    u = 100 * use.bytes.astype(float) / use.budget_bytes.astype(float)
    print(
        f"feasible payloads {len(u)}, below 40%: {(u < 40).sum()}, max share of cap {u.max():.3f}%, above 100%: {(u > 100).sum()}"
    )
    ax.hist(u, bins=np.arange(40, 101, 2), weights=np.full(len(u), 100 / len(u)), color="#7F95BD", ec="white", lw=0.3, zorder=3)
    ax.axvspan(100, 110, color="#FBEDEB", lw=0, zorder=1)
    ax.axvline(100, color=RED, lw=1.1, zorder=4)
    ax.annotate(
        "Cap",
        (100, 1),
        xycoords=("data", "axes fraction"),
        xytext=(0, 2),
        textcoords="offset points",
        color=RED,
        ha="center",
        fontsize=6.8,
    )
    ax.set_xlim(40, 110)
    ax.set_xlabel("Payload size (% of the cap)")
    ax.set_ylabel("Payloads (%)")
    letter(ax, "c")
    save(fig, "fig_solver", multi=True)


# packet erasures
def fig_erasure() -> None:
    E = json.loads((FINAL / "erasure_vqarad" / "summary.json").read_text())
    P, pooled = [0.0] + E["loss"], [0.1, 0.2, 0.3]
    num = lambda d: {float(k): 100 * x for k, x in d.items()}  # noqa: E731
    series = [
        (NAME["resize_avif"], "single", "resize_avif", "", TEAL, "^", "-", 1.0),
        ("AVIF, two half-cap copies", "single", "resize_avif", "_rep2", TEAL, "^", (0, (2, 1.2)), 1.0),
        (NAME[JPEG], "single", JPEG, "", NAVY, "s", "-", 1.2),
        ("Compact JPEG, two half-cap copies", "single", JPEG, "_rep2", NAVY, "s", (0, (2, 1.2)), 1.2),
        (NAME[PRIM], "roi", PRIM, "", RED, "o", "-", 1.9),
    ]
    fig = new_fig(COL_W, 2.45)
    gs = fig.add_gridspec(1, 2, left=0.115, right=0.985, top=0.91, bottom=0.375, wspace=0.16)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    for n, grp, m, suf, c, mk, ls, lw in series:
        T = {q: num(E[grp][m][f"{q}{suf}"]) for q in P}
        kw = dict(
            color=c,
            marker=mk,
            ls=ls,
            lw=lw,
            ms=3.8 if m == PRIM else 2.9,
            mfc="white" if suf else c,
            mec="white" if m == PRIM else c,
            mew=0.5 if m == PRIM else 0.8,
            zorder=6 if m == PRIM else 4,
        )
        a.plot(P, [np.mean([T[q][r] for r in pooled]) for q in P], label=n, **kw)
        rs = sorted(T[0.2])
        b.plot(rs, [T[0.2][r] for r in rs], **kw)
        print(n, "p=0.2 by cap:", {r: round(T[0.2][r], 1) for r in rs})
    for ax in (a, b):
        hgrid(ax)
        ax.set_ylim(21, 38.5)
        ax.set_yticks([25, 30, 35])
    a.set_xticks(P, ["0", "0.05", "0.1", "0.2"])
    a.set_xlabel("Packet-loss probability $p$")
    a.set_ylabel("Expected accuracy (%)")
    a.set_title("Caps 0.1 to 0.3", loc="right", fontweight="normal", fontsize=6.8)
    cap_axis(b)
    b.set_xticks(RATIOS, [f"{r:g}"[1:] for r in RATIOS])
    b.tick_params(axis="y", labelleft=False)
    b.set_title("$p$ = 0.2", loc="right", fontweight="normal", fontsize=6.8)
    letter(a, "a", dx=-4)
    letter(b, "b", dx=-4)
    h, l = a.get_legend_handles_labels()
    o = [4, 2, 3, 0, 1]
    h = [Line2D([], [], color=RED, marker="o", lw=1.9, ms=4) if i == 4 else h[i] for i in o]
    emphasize(
        fig.legend(
            h,
            [l[i] for i in o],
            loc="lower center",
            ncol=2,
            bbox_to_anchor=(0.5, 0.0),
            handlelength=2.2,
            columnspacing=1.0,
            handletextpad=0.4,
            labelspacing=0.3,
            fontsize=6.4,
        )
    )
    save(fig, "fig_erasure", multi=True)


# two example questions
def fig_examples() -> None:
    X = json.loads((DATA / "examples.json").read_text())
    title = {
        "original": "Full image",
        JPEG: "Resize + compact JPEG",
        "resize_avif": "Resize + AVIF",
        BASE: "QCAIN baseline",
        PRIM: "BRACE",
    }
    col_w, gap, left = 1.385, 0.05, 0.02
    hs = [col_w * r["size"][0] / r["size"][1] for r in X["rows"]]
    head, foot, rowgap = 0.34, 0.3, 0.1
    H = sum(hs) + 2 * (head + foot) + rowgap
    fig = new_fig(TEXT_W, H)
    y = H
    for k, (r, h) in enumerate(zip(X["rows"], hs)):
        y -= head
        fig.text(left / TEXT_W, (y + 0.2) / H, "ab"[k], fontsize=8.5, fontweight="bold", va="bottom")
        fig.text(
            (left + 0.13) / TEXT_W,
            (y + 0.2) / H,
            f"\u201c{r['question'][0].upper() + r['question'][1:]}\u201d   Reference: {r['gold']}.   Cap: {r['cap']:,} B",
            fontsize=7.4,
            va="bottom",
        )
        for j, p in enumerate(r["panels"]):
            x0 = left + j * (col_w + gap)
            ax = fig.add_axes([x0 / TEXT_W, (y - h) / H, col_w / TEXT_W, h / H])
            im = plt.imread(DATA / p["file"])
            ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="antialiased")
            ih, iw = im.shape[:2]
            for i in p.get("selection", {}):
                rr, cc = divmod(int(i), 4)
                ax.add_patch(
                    Rectangle((cc * iw / 4 + 2, rr * ih / 4 + 2), iw / 4 - 4, ih / 4 - 4, fill=False, ec="#FFB000", lw=1.1)
                )
            ax.set_xlim(-0.5, iw - 0.5)
            ax.set_ylim(ih - 0.5, -0.5)
            ax.axis("off")
            prim = p["method"] == PRIM
            fig.text(
                x0 / TEXT_W,
                (y + 0.045) / H,
                title[p["method"]],
                fontsize=6.9,
                fontweight="bold" if prim else "normal",
                color=RED if prim else INK,
                va="bottom",
            )
            ans = p["answer"] if len(p["answer"]) < 12 else "Full sentence"
            fig.text(
                x0 / TEXT_W,
                (y - h - 0.035) / H,
                f"{ans} {'(correct)' if p['correct'] else '(wrong)'}",
                fontsize=6.9,
                va="top",
                color="#1B7F4F" if p["correct"] else RED,
            )
            fig.text(
                x0 / TEXT_W,
                (y - h - 0.15) / H,
                f"{p['bytes']:,} B, {p['psnr']:.1f} dB" if "bytes" in p else "Uncompressed",
                fontsize=6.6,
                va="top",
                color="#5B616A",
            )
        y -= h + foot + (rowgap if k == 0 else 0)
    save(fig, "fig_examples")


FIGS = {
    "rate": fig_rate,
    "contrasts": fig_contrasts,
    "bytes": fig_bytes,
    "allocation": fig_allocation,
    "subgroups": fig_subgroups,
    "solver": fig_solver,
    "erasure": fig_erasure,
    "examples": fig_examples,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(FIGS), default=list(FIGS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for n in a.only:
        FIGS[n]()
        print("wrote", f"fig_{n}")


if __name__ == "__main__":
    main()
