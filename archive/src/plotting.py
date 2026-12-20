"""Figures and tables from logged artifacts only (no synthetic results).

Palette: reference dataviz instance, first three categorical slots (validated all-pairs, light mode):
blue #2a78d6 (proposed), orange #eb6834, aqua #1baf7a; further series use neutral inks with distinct
line styles/markers + direct labels (identity never by color alone).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import clustered_bootstrap_diff  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8d8c88", "#e6e5e1"
NAVY = "#1f3a68"

STYLE = {  # method -> (label, color, linestyle, marker)
    "learned_anatomy": ("Learned Q+anatomy (QCAIN) + MILP", BLUE, "-", "o"),
    "heuristic_question": ("Untrained question-aware MILP", ORANGE, "-", "s"),
    "resize_jpeg": ("Resize + JPEG", AQUA, "-", "^"),
    "global_jpeg": ("Global JPEG", INK2, "--", "v"),
    "learned_question": ("Learned question-only + MILP", NAVY, ":", "D"),
    "roi_fidelity": ("Fidelity-only ROI MILP", MUTED, "-.", "x"),
}


def setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 300,
        "lines.linewidth": 2.0, "lines.markersize": 5,
    })


def with_fallback(df: pd.DataFrame) -> pd.DataFrame:
    """Rows already carry the text-only fallback answer when infeasible (dec None)."""
    return df


def accuracy_table(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.budget_ratio.notna()]
    t = d.groupby(["method", "budget_ratio"]).agg(acc=("correct", "mean"), feasible=("feasible", "mean"),
                                                   kb=("bytes", lambda s: s[s > 0].mean() / 1024),
                                                   n_enh=("n_enhanced", "mean"), n=("correct", "size")).reset_index()
    return t


def contrasts(df: pd.DataFrame, pairs: list[list[str]], n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    d = df[df.budget_ratio.notna()]
    for a, b in pairs:
        for ratio in [None] + sorted(d.budget_ratio.unique()):
            x = d if ratio is None else d[d.budget_ratio == ratio]
            A = x[x.method == a].set_index(["question_id", "budget_ratio"]).sort_index()
            B = x[x.method == b].set_index(["question_id", "budget_ratio"]).sort_index()
            idx = A.index.intersection(B.index)
            if len(idx) == 0:
                continue
            r = clustered_bootstrap_diff(A.loc[idx, "correct"].values, B.loc[idx, "correct"].values,
                                         A.loc[idx, "image_id"].values, n_boot=n_boot)
            rows.append({"A": a, "B": b, "budget_ratio": "pooled" if ratio is None else ratio, **r})
    return pd.DataFrame(rows)


def fig_rate_accuracy(df: pd.DataFrame, path, title: str, styles: dict | None = None, band: str = "learned_anatomy",
                      figsize=(3.6, 2.6)) -> None:
    setup()
    t = accuracy_table(df)
    ref = df[df.method == "original"].correct.mean()
    txt = df[df.method == "text_only"].correct.mean()
    fig, ax = plt.subplots(figsize=figsize)
    ax.axhline(ref, color=INK2, lw=1, ls=(0, (1, 1)), label=f"full image, no budget ({100 * ref:.1f}%)")
    ax.axhline(txt, color=MUTED, lw=1, ls=(0, (1, 1)), label=f"text only ({100 * txt:.1f}%)")
    for meth, (lab, col, ls, mk) in (styles or STYLE).items():
        s = t[t.method == meth].sort_values("budget_ratio")
        if s.empty:
            continue
        # x = mean actually transmitted KB over feasible payloads (budget-matched across methods)
        d = df[(df.method == meth) & df.budget_ratio.notna()]
        ci = []
        for r in s.budget_ratio:
            v = d[d.budget_ratio == r]
            g = v.groupby("image_id").correct.agg(["sum", "count"])
            rng = np.random.default_rng(0)
            bs = [g.iloc[rng.integers(0, len(g), len(g))].pipe(lambda z: z["sum"].sum() / z["count"].sum()) for _ in range(500)]
            ci.append(np.percentile(bs, [2.5, 97.5]))
        ci = np.array(ci)
        ax.fill_between(s.budget_ratio, ci[:, 0], ci[:, 1], color=col, alpha=0.10 if meth == band else 0.0, lw=0)
        ax.plot(s.budget_ratio, s.acc, color=col, ls=ls, marker=mk, label=lab, ms=4)
    ax.set_xlabel("Budget ratio r  (bytes / bytes of the image's JPEG-q50)")
    ax.set_ylabel("VQA accuracy (frozen MedGemma)")
    ax.set_xticks(sorted(t.budget_ratio.unique()))
    ax.set_title(title, fontsize=8, loc="left")
    ax.legend(fontsize=5.8, loc="center right", bbox_to_anchor=(1.0, 0.40), handlelength=2.4)
    fig.savefig(path)
    fig.savefig(str(path).replace(".png", ".pdf"))
    plt.close(fig)


def fig_ablation(con: pd.DataFrame, path, title: str) -> None:
    setup()
    c = con[con.budget_ratio == "pooled"].copy()
    c["name"] = c.A + "  −  " + c.B
    c = c.iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.8, 0.28 * len(c) + 0.7))
    y = np.arange(len(c))
    col = [BLUE if a.startswith("learned") else (MUTED if a.startswith("oracle") else ORANGE) for a in c.A]
    ax.errorbar(100 * c["diff"], y, xerr=[100 * (c["diff"] - c.ci_low), 100 * (c.ci_high - c["diff"])], fmt="none",
                ecolor=INK2, elinewidth=1, capsize=2)
    ax.scatter(100 * c["diff"], y, c=col, s=22, zorder=3, edgecolor="white", linewidth=1)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(c.name, fontsize=6.5)
    ax.set_xlabel("Accuracy difference, percentage points (95% image-clustered bootstrap CI)")
    ax.set_title(title, fontsize=8, loc="left")
    fig.savefig(path)
    fig.savefig(str(path).replace(".png", ".pdf"))
    plt.close(fig)
