"""Build reports/interim_report.pdf: numbers.tex is generated from logged artifacts only, then tectonic compiles
reports/interim_report.tex. Verifies main content <= 2 pages (references start on page 3)."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from med_semcom.utils import ART, REPORTS, read_json  # noqa: E402

TECTONIC = Path(sys.executable).parent / "tectonic"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def macros() -> dict[str, str]:
    m: dict[str, str] = {}
    a = read_json(ART / "metrics" / "dataset_audit.json")
    m["nImgTrain"], m["nImgDev"], m["nImgTest"] = (str(a["resplit"]["images"][s]) for s in ("train", "dev", "test"))
    m["nQATestVis"] = str(a["resplit"]["qa_en_visual"]["test"])
    m["nQATrainVis"] = str(a["resplit"]["qa_en_visual"]["train"])
    o = a["official_image_overlap"]
    m["ovTrVa"], m["ovTrTe"], m["ovVaTe"] = str(o["train&validation"]), str(o["train&test"]), str(o["validation&test"])
    c = read_json(ART / "metrics" / "codec_smoke_summary.json")
    m["codecViol"] = str(c["budget_violations"])
    m["codecPayloads"] = str(c["n_payloads"])
    mx = max(b["abs_diff"] for b in c["milp_vs_bruteforce"])
    m["bfMaxDiff"] = "0" if mx == 0 else f"{mx:.0e}"
    m["bfN"] = str(len(c["milp_vs_bruteforce"]))
    loc = read_json(ART / "metrics" / "localizer_4x4.json")
    m["locAUROC"] = f"{loc['dev_metrics']['macro_auroc']:.3f}"
    m["locDice"] = f"{loc['dev_metrics']['weighted_cell_dice']:.2f}"
    m["locLabels"] = str(loc["n_labels"])
    import pandas as pd

    cs = pd.read_csv(ART / "metrics" / "codec_smoke_summary.csv").set_index(["budget_frac", "method"])
    m["csGJfeas"] = str(int(cs.loc[(0.15, "global_jpeg"), "feasible"]))
    m["csN"] = str(int(cs.loc[(0.15, "global_jpeg"), "n"]))
    m["csRJpsnr"] = f"{cs.loc[(0.15, 'resize_jpeg'), 'mean_psnr']:.1f}"
    m["csROIpsnr"] = f"{cs.loc[(0.15, 'roi_distortion_milp'), 'mean_psnr']:.1f}"
    m["csROInEnhLow"] = f"{cs.loc[(0.15, 'roi_distortion_milp'), 'mean_n_enh']:.1f}"
    m["csROInEnhHigh"] = f"{cs.loc[(0.45, 'roi_distortion_milp'), 'mean_n_enh']:.1f}"
    m["csSolveMs"] = f"{cs.xs('roi_distortion_milp', level=1).mean_solve_ms.max():.0f}"
    v = read_json(ART / "metrics" / "vlm_smoke.json")
    m["vsN"], m["vsImg"] = str(v["n_qa"]), str(v["n_images"])
    m["vsOrig"], m["vsText"] = pct(v["summary"]["original"]["acc"]), pct(v["summary"]["text_only"]["acc"])
    m["vsMem"] = f"{v['resources']['max_mem_gb']:.1f}"
    snap = ART / "metrics" / "interim_snapshot.json"
    if snap.exists():
        s = read_json(snap)
        t = s["teacher"]
        m["snQA"], m["snImg"], m["snRows"] = str(t["qa_done"]), str(t["images"]), f"{t['rows']:,}".replace(",", "{,}")
        m["snPos"] = pct(t["frac_delta_positive"])
        m["snLfullEight"] = f"{t['mean_Lbase_minus_Lfull_by_base']['8']:+.2f}"
        m["snLfullFour"] = f"{t['mean_Lbase_minus_Lfull_by_base']['4']:+.3f}"
        p = s["pilot_training"]
        m["plTrQA"], m["plDvQA"] = str(p["n_train_qa"]), str(p["n_dev_qa"])
        m["plSpQ"] = f"{p['learned']['question']['spearman_mean']:.2f}"
        m["plSpA"] = f"{p['learned']['anatomy']['spearman_mean']:.2f}"
        m["plSpH"] = f"{p['heuristics']['HEURISTIC_QUESTION(sim x gain)']['spearman_mean']:.2f}"
        m["plSpF"] = f"{p['heuristics']['HEURISTIC_FIDELITY(gain)']['spearman_mean']:.2f}"
        m["plParams"] = f"{p['n_params']:,}".replace(",", "{,}")
    tl = ART / "teacher_labels" / "teacher_labels_summary.json"
    if tl.exists():
        t = read_json(tl)
        m["tlRows"], m["tlQA"], m["tlImg"] = f"{t['summary']['n_rows']:,}".replace(",", "{,}"), str(t["summary"]["n_qa"]), str(t["summary"]["n_images"])
        m["tlPos"] = pct(t["summary"]["frac_positive"])
        m["tlGPUh"] = f"{sum(w.get('gpu_time_s', 0) for w in t['workers']) / 3600:.1f}"
        m["tlCalls"] = str(sum(w.get("n_forward_images", 0) for w in t["workers"]))
    it = ART / "metrics" / "importance_training.json"
    if it.exists():
        t = read_json(it)
        va = t["variants"]["anatomy"]
        s0 = va[sorted(va)[0]]
        m["qcainParams"] = f"{s0['n_params']:,}".replace(",", "{,}")
        sp = [v["dev"]["spearman_mean"] for v in va.values()]
        m["qcainSpearman"] = f"{sum(sp) / len(sp):.3f}"
        pa = [v["dev"]["pairwise_acc"] for v in va.values()]
        m["qcainPairAcc"] = pct(sum(pa) / len(pa))
        h = t["heuristics_dev"]
        m["heurQSpearman"] = f"{h['HEURISTIC_QUESTION(sim x gain)']['spearman_mean']:.3f}"
        m["heurFSpearman"] = f"{h['HEURISTIC_FIDELITY(gain)']['spearman_mean']:.3f}"
    for split in ("dev", "test"):
        p = ART / "metrics" / f"summary_{split}.json"
        if not p.exists():
            continue
        s = read_json(p)
        S = split.capitalize()
        m[f"n{S}QA"], m[f"n{S}Img"] = str(s["n_qa"]), str(s["n_images"])
        m[f"acc{S}Orig"], m[f"acc{S}Text"] = pct(s["references"]["original"]), pct(s["references"]["text_only"])
        for meth, key in [("learned_anatomy", "LA"), ("learned_question", "LQ"), ("heuristic_question", "HQ"),
                          ("heuristic_anatomy", "HA"), ("resize_jpeg", "RJ"), ("global_jpeg", "GJ"), ("roi_fidelity", "RF"),
                          ("oracle_anatomy", "OA"), ("learned_anatomy_greedy", "LAG"), ("learned_anatomy_shuffledq", "LAS"),
                          ("random_roi_s0", "RR")]:
            if meth in s["acc"]:
                m[f"acc{S}{key}"] = pct(s["acc"][meth]["pooled"])
                m[f"acc{S}{key}Low"] = pct(s["acc"][meth]["0.15"])
                m[f"acc{S}{key}High"] = pct(s["acc"][meth]["0.45"])
        for r in s["contrasts_pooled"]:
            k = {("learned_anatomy", "heuristic_question"): "LAvsHQ", ("learned_anatomy", "resize_jpeg"): "LAvsRJ",
                 ("learned_anatomy", "global_jpeg"): "LAvsGJ", ("learned_anatomy", "learned_question"): "LAvsLQ",
                 ("learned_anatomy", "learned_anatomy_greedy"): "LAvsLAG",
                 ("learned_anatomy", "learned_anatomy_shuffledq"): "LAvsLAS"}.get((r["A"], r["B"]))
            if k:
                m[f"d{S}{k}"] = f"{100 * r['diff']:+.1f}"
                m[f"ci{S}{k}"] = f"[{100 * r['ci_low']:+.1f}, {100 * r['ci_high']:+.1f}]"
        m[f"viol{S}"] = str(s["budget_violations"])
    import pandas as pd
    for split, S in (("test", "Test"),):
        p = ART / "metrics" / f"eval_{split}" / "per_qa_results.csv"
        if p.exists():
            d = pd.read_csv(p, keep_default_na=False, na_values=[""])
            d = d[d.budget_ratio.notna() & d.feasible.astype(str).eq("True")]
            use = (d.bytes / d.budget_bytes).groupby(d.method).mean()
            for meth, key in (("learned_anatomy", "LA"), ("heuristic_question", "HQ"), ("resize_jpeg", "RJ")):
                if meth in use:
                    m[f"use{S}{key}"] = f"{100 * use[meth]:.0f}"
    n_payloads = 0
    for split in ("eval_dev", "eval_test"):
        p = ART / "metrics" / split / "per_qa_results.csv"
        if p.exists():
            d = pd.read_csv(p, keep_default_na=False, na_values=[""], usecols=["budget_ratio", "feasible", "within_budget"])
            d = d[d.budget_ratio.notna() & d.feasible.astype(str).eq("True")]
            n_payloads += len(d)
            assert d.within_budget.astype(str).eq("True").all()
    m["nPayloadsAll"] = f"{n_payloads:,}".replace(",", "{,}")
    lt = read_json(ART / "metrics" / "summary_test.json")["latency_ms"]["learned_anatomy"]
    m["latUtil"], m["latSolve"] = f"{lt['util_ms']:.1f}", f"{lt['solve_ms']:.1f}"
    tlp = pd.read_parquet(ART / "teacher_labels" / "teacher_labels.parquet", columns=["split", "image_id", "question_id"])
    for sp, S in (("train", "Train"), ("dev", "Dev")):
        d = tlp[tlp.split == sp]
        m[f"tl{S}Rows"] = f"{len(d):,}".replace(",", "{,}")
        m[f"tl{S}Img"], m[f"tl{S}QA"] = f"{d.image_id.nunique():,}", f"{d.question_id.nunique():,}".replace(",", "{,}")
    return m


def main() -> None:
    import os
    m = macros()
    used = set(re.findall(r"\\([A-Za-z]+)", (REPORTS / "interim_report.tex").read_text()))
    missing = sorted(k for k in used if re.match(r"(acc|use|d|ci|n|viol)(Test|Dev)[A-Z]", k))
    missing = [k for k in missing if k not in m]
    if missing:
        if os.environ.get("PREVIEW") != "1":
            raise SystemExit(f"undefined result macros (results not available yet): {missing}")
        m.update({k: "??" for k in missing})
    for k, v in m.items():  # typographic minus for signed results
        if re.match(r"(d|ci|i)[A-Z]", k) or k.startswith("iG"):
            m[k] = re.sub(r"(?<![0-9A-Za-z])-(?=[0-9])", r"\\textminus{}", v)
    lines = ["% AUTO-GENERATED by scripts/build_interim_report.py from artifacts/ -- do not edit"]
    for k, v in sorted(m.items()):
        assert re.fullmatch(r"[A-Za-z]+", k), k
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (REPORTS / "numbers.tex").write_text("\n".join(lines) + "\n")
    for f in ("fig1_pipeline.pdf", "fig3_rate_accuracy_test.pdf"):
        shutil.copy(ART / "figures" / f, REPORTS / f)
    shutil.copy(ART / "figures" / "fig_gallery_test_main_r15_notitle.pdf", REPORTS / "fig_gallery.pdf")
    r = subprocess.run([str(TECTONIC), "interim_report.tex"],
                       cwd=REPORTS, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-3000:])
    from pypdf import PdfReader

    pdf = PdfReader(str(REPORTS / "interim_report.pdf"))
    n = len(pdf.pages)
    ref_page = next(i for i, p in enumerate(pdf.pages) if "References" in (p.extract_text() or ""))
    print(f"pages={n}, references start on page {ref_page + 1}")
    assert ref_page + 1 >= 3 and ref_page <= 2, "main content must be exactly <= 2 pages, references separate"
    main_text = "".join((pdf.pages[i].extract_text() or "") for i in range(ref_page))
    print("main-content words:", len(main_text.split()))


if __name__ == "__main__":
    main()
