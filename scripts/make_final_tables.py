"""LaTeX tables and number macros for the final report, generated from artifacts/metrics/final/summary.json.

  python scripts/make_final_tables.py
Writes reports/final/tables/{main,contrasts,qwen}.tex and reports/final/numbers_final.tex.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "artifacts" / "metrics" / "final"
OUT = ROOT / "reports" / "final"
NAME = {
    "learned_anatomy_cf": "BRACE",
    "learned_acc_cf": "BRACE-Acc",
    "learned_anatomy_c": "BRACE w/o refinement",
    "learned_anatomy": "QCAIN baseline",
    "heuristic_question_cf": "BRACE-Heur",
    "heuristic_question": "Question-aware heuristic",
    "resize_jpeg_c": "Resize + compact JPEG",
    "resize_jpeg": "Resize + JPEG",
    "global_jpeg": "JPEG, full size",
    "resize_webp": "Resize + WebP",
    "resize_avif": "Resize + AVIF",
    "resize_j2k": "Resize + JPEG 2000",
    "resize_mbt": "Resize + mbt2018",
    "pgp_jpeg_c": "PGP + compact JPEG",
}
ORDER = [
    "learned_acc_cf",
    "learned_anatomy_cf",
    "learned_anatomy_c",
    "learned_anatomy",
    "heuristic_question_cf",
    "heuristic_question",
    "pgp_jpeg_c",
    "resize_mbt",
    "resize_avif",
    "resize_webp",
    "resize_j2k",
    "resize_jpeg_c",
    "resize_jpeg",
    "global_jpeg",
]


def pct(v, nd=1):
    return "--" if v is None or v != v else f"{100 * v:.{nd}f}"


def macro(name: str, val: str) -> str:
    return f"\\newcommand{{\\{name}}}{{{val}}}"


def main() -> None:
    S = json.loads((FINAL / "summary.json").read_text())
    prim = S["primary_method"]
    R = S["runs"]
    mt = {run: {m["method"]: m for m in R[run]["methods"]} for run in R}
    runs = [r for r in ("vqarad_medgemma", "omni_medgemma", "slake_test_medgemma") if r in R]
    (OUT / "tables").mkdir(exist_ok=True, parents=True)

    # main table
    best = {}
    for run in runs:
        for col in ("acc", "acc_low"):
            best[(run, col)] = max(mt[run][m][col] for m in ORDER if m in mt[run])
    lines = [
        r"\begin{tabularx}{\linewidth}{l RRRR RR R}",
        r"\toprule",
        r" & \multicolumn{4}{c}{VQA-RAD (primary)} & \multicolumn{2}{c}{OmniMedVQA} & SLAKE test\\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}",
        r"Method & all & $r{\le}0.15$ & cap used & BD-rate & all & $r{\le}0.15$ & all\\",
        r"\midrule",
    ]
    for m in ORDER:
        if m not in mt.get("vqarad_medgemma", {}):
            continue
        cells = []
        for run, cols in (
            ("vqarad_medgemma", ("acc", "acc_low", "cap_used", "bd")),
            ("omni_medgemma", ("acc", "acc_low")),
            ("slake_test_medgemma", ("acc",)),
        ):
            for col in cols:
                if run not in mt or m not in mt[run]:
                    cells.append("--")
                    continue
                if col == "cap_used":
                    cells.append(f"{100 * mt[run][m]['cap_used']:.0f}\\%")
                elif col == "bd":
                    v = R[run]["bd_rate"].get(m)
                    cells.append("ref." if m == "resize_jpeg_c" else ("--" if v is None else f"{v:+.0f}\\%"))
                else:
                    v = mt[run][m][col]
                    s = pct(v)
                    cells.append(f"\\textbf{{{s}}}" if abs(v - best[(run, col)]) < 1e-12 else s)
        nm = NAME[m] + (r"$^\star$" if m == prim else "")
        lines.append((r"\rowcolor{primrow}" if m == prim else "") + f"{nm} & " + " & ".join(cells) + r"\\")
        if m in ("heuristic_question",):
            lines.append(r"\midrule")
    lines.append(r"\midrule")
    for key, lab in (("original", "Full image"), ("text_only", "Question only")):
        cells = []
        for run, k in (("vqarad_medgemma", 4), ("omni_medgemma", 2), ("slake_test_medgemma", 1)):
            v = R.get(run, {}).get("reference", {}).get(key)
            cells += [pct(v)] + ["" for _ in range(k - 1)]
        lines.append(f"{lab} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabularx}"]
    (OUT / "tables" / "main.tex").write_text("\n".join(lines) + "\n")

    # contrasts table
    def fmt(c):
        return f"{100 * c['diff']:+.1f} & [{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}] & " + (
            r"$<$0.001" if c["p_boot"] < 0.001 else f"{c['p_boot']:.3f}"
        )

    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l l rrr rr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{VQA-RAD} & OmniMedVQA & SLAKE test\\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}",
        r" & Comparison & $\Delta$ (pts) & 95\% CI & $p$ & $\Delta$ (pts) & $\Delta$ (pts)\\",
        r"\midrule",
    ]

    def find(run, A, B):
        for c in R.get(run, {}).get("primary", []) + R.get(run, {}).get("secondary", []):
            if c["A"] == A and c["B"] == B:
                return c
        return None

    rows = [
        ("P1", prim, "resize_jpeg_c"),
        ("P2", prim, "learned_anatomy"),
        ("P3", prim, "heuristic_question_cf"),
        ("", prim, "resize_jpeg"),
        ("", prim, "resize_webp"),
        ("", prim, "resize_avif"),
        ("", prim, "resize_j2k"),
        ("", prim, "resize_mbt"),
        ("", prim, "pgp_jpeg_c"),
        ("", "learned_anatomy_c", "learned_anatomy"),
        ("", "learned_anatomy_cf", "learned_anatomy_c"),
        ("", "learned_acc_cf", "learned_anatomy_cf"),
        ("", "resize_jpeg_c", "resize_jpeg"),
        ("", "pgp_jpeg_c", "resize_jpeg_c"),
    ]
    for tag, A, B in rows:
        c = find("vqarad_medgemma", A, B)
        if c is None:
            continue
        o, s = find("omni_medgemma", A, B), find("slake_test_medgemma", A, B)
        star = ""
        if tag.startswith("P"):
            star = r"$^\dagger$" if c.get("holm_reject") else ""
        lab = f"{NAME[A]} vs {NAME[B]}"
        lines.append(
            f"{tag} & {lab} & {fmt(c)}{star} & "
            + (f"{100 * o['diff']:+.1f}" if o else "--")
            + " & "
            + (f"{100 * s['diff']:+.1f}" if s else "--")
            + r"\\"
        )
        if tag == "P3" or B == "pgp_jpeg_c":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    (OUT / "tables" / "contrasts.tex").write_text("\n".join(lines) + "\n")

    # Qwen transfer
    if "vqarad_qwen3vl8b" in R:
        q = R["vqarad_qwen3vl8b"]
        qm = {m["method"]: m for m in q["methods"]}
        lines = [r"\begin{tabularx}{\linewidth}{l RR}", r"\toprule", r"Method & all & $r{\le}0.15$\\", r"\midrule"]
        for m in ORDER:
            if m in qm:
                lines.append(
                    (r"\rowcolor{primrow}" if m == prim else "")
                    + f"{NAME[m]}"
                    + (r"$^\star$" if m == prim else "")
                    + f" & {pct(qm[m]['acc'])} & {pct(qm[m]['acc_low'])}"
                    + r"\\"
                )
        lines.append(r"\midrule")
        lines.append(f"Full image & {pct(q['reference'].get('original'))} & \\\\")
        lines.append(f"Question only & {pct(q['reference'].get('text_only'))} & \\\\")
        lines += [r"\bottomrule", r"\end{tabularx}"]
        (OUT / "tables" / "qwen.tex").write_text("\n".join(lines) + "\n")

    # macros
    mac = [macro("primaryname", NAME[prim])]
    for run, tag in (
        ("vqarad_medgemma", "Rad"),
        ("omni_medgemma", "Omni"),
        ("slake_test_medgemma", "Slk"),
        ("vqarad_qwen3vl8b", "Qwen"),
    ):
        if run not in R:
            continue
        mac.append(macro(f"nqa{tag}", f"{R[run]['n_qa']:,}"))
        mac.append(macro(f"nimg{tag}", f"{R[run]['n_images']:,}"))
        mac.append(macro(f"viol{tag}", str(R[run]["budget_violations"])))
        for k, v in R[run]["reference"].items():
            mac.append(macro(f"ref{tag}{k.replace('_', '')}", pct(v)))
        for m, d in {m["method"]: m for m in R[run]["methods"]}.items():
            key = "".join(ch for ch in m.title() if ch.isalpha())
            mac.append(macro(f"acc{tag}{key}", pct(d["acc"])))
            mac.append(macro(f"low{tag}{key}", pct(d["acc_low"])))
        for i, c in enumerate(R[run]["primary"]):
            P = "PQRS"[0] + "ABC"[i]
            mac.append(macro(f"d{tag}{P}", f"{100 * c['diff']:+.1f}"))
            mac.append(macro(f"ci{tag}{P}", f"[{100 * c['ci_low']:+.1f}, {100 * c['ci_high']:+.1f}]"))
            mac.append(macro(f"p{tag}{P}", f"{c['p_boot']:.3f}" if c["p_boot"] >= 0.001 else "<0.001"))
    (OUT / "numbers_final.tex").write_text("\n".join(mac) + "\n")
    print("\n".join(mac))


if __name__ == "__main__":
    main()
