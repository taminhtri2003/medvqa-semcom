"""Summaries and statistics for the final study (all numbers in the final report come from here).

  python scripts/analyze_final.py
Writes artifacts/metrics/final/summary.json and summary_tables.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from med_semcom.utils import ART, load_yaml, write_json

FINAL = ART / "metrics" / "final"
N_BOOT = 2000


def load(run: str) -> pd.DataFrame | None:
    p = FINAL / run / "per_qa_results.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, keep_default_na=False, na_values=[""])


def boot(a: np.ndarray, b: np.ndarray, clusters: np.ndarray, seed: int = 0) -> dict:
    """Paired mean difference a-b, 95% percentile CI and two-sided p from image-clustered bootstrap."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(clusters, return_inverse=True)
    sa = np.bincount(inv, a.astype(float), len(uniq))
    sb = np.bincount(inv, b.astype(float), len(uniq))
    n = np.bincount(inv, None, len(uniq))
    d = np.empty(N_BOOT)
    for t in range(N_BOOT):
        s = rng.integers(0, len(uniq), len(uniq))
        d[t] = (sa[s].sum() - sb[s].sum()) / n[s].sum()
    diff = (a.sum() - b.sum()) / len(a)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    return {
        "diff": float(diff),
        "ci_low": float(np.percentile(d, 2.5)),
        "ci_high": float(np.percentile(d, 97.5)),
        "p_boot": float(max(p, 1 / N_BOOT)),
        "n_pairs": int(len(a)),
        "n_images": int(len(uniq)),
    }


def paired(df: pd.DataFrame, A: str, B: str, ratios=None) -> dict:
    x = df[df.method.isin([A, B]) & df.budget_ratio.notna()]
    if ratios is not None:
        x = x[x.budget_ratio.isin(ratios)]
    w = x.pivot_table(index=["question_id", "budget_ratio", "image_id"], columns="method", values="correct", aggfunc="first")
    w = w.dropna()
    if A not in w or B not in w or not len(w):
        return {}
    return boot(w[A].values.astype(bool), w[B].values.astype(bool), w.index.get_level_values("image_id").values)


def holm(ps: list[float], alpha: float = 0.05) -> list[bool]:
    order = np.argsort(ps)
    rej = [False] * len(ps)
    for k, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - k):
            rej[i] = True
        else:
            break
    return rej


def bd_rate(df: pd.DataFrame, A: str, R: str) -> float | None:
    """Mean log-rate difference of A vs R at equal accuracy (percent bytes saved if negative), Bjontegaard style,
    piecewise-linear on (log mean bytes, accuracy) after enforcing monotone accuracy; overlap range only."""

    def curve(m):
        g = df[(df.method == m) & df.budget_ratio.notna()].groupby("budget_ratio")
        r = np.log(np.maximum(g.bytes.mean().values, 1.0))  # mean bytes actually sent (text-only fallbacks count 0)
        a = np.maximum.accumulate(g.correct.mean().values)
        return r, a

    ra, aa = curve(A)
    rr, ar = curve(R)
    lo, hi = max(aa.min(), ar.min()), min(aa.max(), ar.max())
    if not np.isfinite(lo) or hi - lo < 0.005:
        return None
    grid = np.linspace(lo, hi, 101)
    inv = lambda r, a: np.interp(grid, a + np.arange(len(a)) * 1e-9, r)  # noqa: E731
    return float(100 * (np.exp(np.mean(inv(ra, aa) - inv(rr, ar))) - 1))


def method_table(df: pd.DataFrame) -> pd.DataFrame:
    x = df[df.budget_ratio.notna()].copy()
    x["used"] = np.where(x.feasible.astype(bool), x.bytes / x.budget_bytes, np.nan)
    t = x.groupby("method").agg(
        acc=("correct", "mean"), feasible=("feasible", "mean"), cap_used=("used", "mean"), psnr=("psnr", "mean")
    )
    per = x.pivot_table(index="method", columns="budget_ratio", values="correct", aggfunc="mean")
    per.columns = [f"r{c:g}" for c in per.columns]
    t = t.join(per)
    lo = x[x.budget_ratio <= 0.15].groupby("method").correct.mean().rename("acc_low")
    return t.join(lo).sort_values("acc", ascending=False)


def main() -> None:
    proto = load_yaml("configs/protocol_final.yaml")
    primary = proto.get("dev_selected_primary") or "learned_anatomy_cf"
    contr_p = [[primary if a == "PRIMARY" else a, b] for a, b in proto["primary_contrasts"]]
    contr_s = [[primary if a == "PRIMARY" else a, b] for a, b in proto["secondary_contrasts"]]
    out = {"primary_method": primary, "runs": {}}
    md = [f"# Final study summary (primary method: {primary})\n"]
    for run in sorted(p.name for p in FINAL.iterdir() if p.is_dir() and "_smoke" not in p.name):
        df = load(run)
        if df is None:
            continue
        df["correct"] = df.correct.astype(str).str.lower().eq("true") if df.correct.dtype == object else df.correct.astype(bool)
        ref = df[df.budget_ratio.isna()].groupby("method").correct.mean().to_dict()
        tab = method_table(df)
        R = {
            "n_qa": int(df.question_id.nunique()),
            "n_images": int(df.image_id.nunique()),
            "reference": ref,
            "methods": tab.reset_index().to_dict(orient="records"),
            "budget_violations": int((~df.within_budget.fillna(True).astype(bool)).sum()),
        }
        R["primary"], R["secondary"], R["low_rate"], R["bd_rate"] = [], [], [], {}
        pv = []
        for A, B in contr_p:
            c = paired(df, A, B)
            if c:
                R["primary"].append({"A": A, "B": B, **c})
                pv.append(c["p_boot"])
        for rec, rj in zip(R["primary"], holm(pv)):
            rec["holm_reject"] = bool(rj)
            rec["success"] = bool(rj and rec["diff"] > 0)
        for A, B in contr_s:
            c = paired(df, A, B)
            if c:
                R["secondary"].append({"A": A, "B": B, **c})
        for A, B in contr_p + contr_s[:6]:
            c = paired(df, A, B, ratios=[0.05, 0.10, 0.15])
            if c:
                R["low_rate"].append({"A": A, "B": B, **c})
        for m in tab.index:
            if m != "resize_jpeg_c":
                try:
                    R["bd_rate"][m] = bd_rate(df, m, "resize_jpeg_c")
                except Exception:
                    R["bd_rate"][m] = None
        if "answer_type" in df:
            sub = df[df.budget_ratio.notna()].groupby(["answer_type", "method"]).correct.mean().unstack(0)
            R["by_answer_type"] = sub.reset_index().to_dict(orient="records")
        if (df.dataset == "omni").any():
            sub = df[df.budget_ratio.notna()].groupby(["modality", "method"]).correct.mean().unstack(0)
            R["by_modality"] = sub.reset_index().to_dict(orient="records")
        out["runs"][run] = R
        md.append(f"\n## {run}  ({R['n_qa']} QA, {R['n_images']} images; budget violations {R['budget_violations']})\n")
        md.append("Reference: " + ", ".join(f"{k} {100 * v:.1f}" for k, v in ref.items()) + "\n")
        md.append(
            (100 * tab.drop(columns=["psnr", "cap_used", "feasible"]))
            .round(1)
            .assign(psnr=tab.psnr.round(2), cap_used=(100 * tab.cap_used).round(0), feasible=(100 * tab.feasible).round(0))
            .to_markdown()
        )
        for name in ("primary", "secondary", "low_rate"):
            md.append(f"\n{name} contrasts (points, 95% CI)\n")
            for c in R[name]:
                extra = f" holm={'reject' if c.get('holm_reject') else 'keep'}" if name == "primary" else ""
                md.append(
                    f"- {c['A']} - {c['B']}: {100 * c['diff']:+.1f} [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}] "
                    f"p={c['p_boot']:.4f}{extra}"
                )
        md.append(
            "\nBD-rate vs resize_jpeg_c (%): " + ", ".join(f"{k} {v:+.0f}" for k, v in R["bd_rate"].items() if v is not None)
        )
    write_json(FINAL / "summary.json", out)
    (FINAL / "summary_tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
