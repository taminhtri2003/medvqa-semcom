"""Technical validation of the locked runs (solver status, optimality, constraint satisfaction, determinism).

For every VQA-RAD question and byte cap, the ROI senders are re-run with the frozen models. Each MILP call is
intercepted and checked against an exact dynamic program for the multiple-choice knapsack (integer byte costs), and
the re-encoded payload size and PSNR are compared with the logged evaluation row. Budget compliance of every logged
row of every run is checked from the result tables.

  python scripts/validate_final.py --shard 0 --n_shards 4     (CPU only)
  python scripts/validate_final.py --merge                    -> artifacts/metrics/final/validation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from med_semcom.utils import ART, append_jsonl, load_yaml, read_jsonl, write_json

OUT = ART / "metrics" / "final" / "validation"
ROI = ["learned_anatomy_cf", "learned_acc_cf", "heuristic_question_cf", "learned_anatomy_c"]


def mckp_dp(u: np.ndarray, c: np.ndarray, cap: int) -> float:
    """Exact optimum of max sum u[i, j_i] s.t. sum c[i, j_i] <= cap, one option per group (option 0 = nothing)."""
    if cap < 0:
        return float("-inf")
    dp = np.zeros(cap + 1)
    for i in range(u.shape[0]):
        new = dp.copy()
        for j in range(1, u.shape[1]):
            cj = int(c[i, j])
            if cj <= cap and u[i, j] > 0:
                cand = np.full(cap + 1, -np.inf)
                cand[cj:] = dp[: cap + 1 - cj] + u[i, j]
                new = np.maximum(new, cand)
        dp = new
    return float(dp[cap])


def run(args) -> None:
    import torch
    from run_final import load_qcain

    import med_semcom.evaluation_final as ef
    from med_semcom.base_codec import psnr
    from med_semcom.dataset import QA
    from med_semcom.evaluation import SenderConfig

    torch.set_num_threads(2)
    cfg = load_yaml("configs/final_study.yaml")
    tc, it = load_yaml("configs/teacher_labels.yaml"), load_yaml("configs/importance_train.yaml")
    scfg = SenderConfig(
        bases=[tuple(b) for b in tc["bases"]],
        grid=tuple(tc["grid"]),
        action_quality={k: tuple(v) for k, v in tc["action_quality"].items()},
        alpha=cfg["alpha"],
        tau=it["heuristic"]["tau"],
        beta=it["heuristic"]["beta"],
        anat_floor=it["heuristic"]["anat_floor"],
        target_scale=it["train"]["target_scale"],
    )
    sender = ef.FinalSender(
        scfg,
        ef.load_tables_all(*tc["grid"]),
        {"anatomy": load_qcain("qcain_anatomy", cfg["seeds"]), "question": load_qcain("qcain_question", cfg["seeds"])},
        load_qcain("qcain_acc_anatomy", cfg["seeds"]),
    )
    calls = []
    orig_solve = ef.solve_milp

    def spy(u, c, fixed, budget, *a, **k):
        al = orig_solve(u, c, fixed, budget, *a, **k)
        calls.append((u.copy(), c.copy(), float(fixed), float(budget), al))
        return al

    ef.solve_milp = spy

    log = pd.read_csv(ART / "metrics" / "final" / "vqarad_medgemma" / "per_qa_results.csv", keep_default_na=False, na_values=[""])
    log = log[log.method.isin(ROI)].set_index(["question_id", "method", "budget_ratio"])
    qa_df = ef.load_eval_qa("vqarad", cfg["caps"]["vqarad"], seed=cfg["seed"])
    imgs = sorted(qa_df.image_id.unique())
    mine = set(imgs[args.shard :: args.n_shards])
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"shard_{args.shard}.jsonl"
    done = {r["image_id"] for r in read_jsonl(f)}
    for iid, g in qa_df[qa_df.image_id.isin(mine) & ~qa_df.image_id.isin(done)].groupby("image_id"):
        rows = []
        for r in g.itertuples():
            qa = QA(
                int(r.question_id),
                int(r.image_id),
                str(r.question),
                str(r.answer),
                str(r.answer_type),
                str(r.content_type),
                str(r.modality),
                str(r.image_path),
                str(r.split),
            )
            orig = sender.image_state(qa)["orig"]
            for ratio in cfg["budget_ratios"]:
                for m in ROI:
                    calls.clear()
                    c = sender.run(qa, m, ratio)
                    rec = {
                        "question_id": qa.question_id,
                        "image_id": qa.image_id,
                        "method": m,
                        "budget_ratio": ratio,
                        "budget": int(c.budget),
                        "feasible": bool(c.feasible),
                    }
                    if calls:
                        u, cm, fixed, B, al = calls[-1]
                        cap = int(np.floor(B - fixed + 1e-9))
                        opt = mckp_dp(u, np.rint(cm).astype(int), cap)
                        rec.update(
                            status=al.status,
                            milp_obj=float(al.objective),
                            dp_obj=opt,
                            gap=float(opt - al.objective),
                            alloc_cost=float(al.total_cost),
                            solve_ms=1e3 * al.solve_time_s,
                            n_selected=int((al.choice > 0).sum()),
                        )
                    if c.feasible:
                        L = log.loc[(qa.question_id, m, ratio)]
                        rec.update(
                            bytes=int(c.nbytes),
                            logged_bytes=int(L.bytes),
                            within=bool(c.nbytes <= c.budget),
                            psnr=float(psnr(orig, c.image)),
                            logged_psnr=float(L.psnr),
                        )
                    rows.append(rec)
        for rec in rows:
            append_jsonl(f, rec)
        print("img", iid, flush=True)


def merge() -> None:
    v = pd.DataFrame([r for p in sorted(OUT.glob("shard_*.jsonl")) for r in read_jsonl(p)])
    solved = v[v.status.notna()] if "status" in v else v.iloc[:0]
    feas = v[v.feasible]
    out = {
        "roi_rows_rechecked": int(len(v)),
        "questions": int(v.question_id.nunique()),
        "images": int(v.image_id.nunique()),
        "milp_calls": int(len(solved)),
        "milp_status_counts": solved.status.value_counts().to_dict(),
        "milp_vs_dp_max_gap": float(solved.gap.max()),
        "milp_vs_dp_gap_gt_1e-6": int((solved.gap > 1e-6).sum()),
        "milp_solve_ms_median": float(solved.solve_ms.median()),
        "milp_solve_ms_p99": float(solved.solve_ms.quantile(0.99)),
        "milp_solve_ms_max": float(solved.solve_ms.max()),
        "alloc_cost_over_budget": int((solved.alloc_cost > solved.budget + 1e-9).sum()),
        "payload_over_budget": int((~feas.within).sum()),
        "bytes_mismatch_vs_log": int((feas.bytes != feas.logged_bytes).sum()),
        "psnr_max_abs_diff_vs_log": float((feas.psnr - feas.logged_psnr).abs().max()),
        "infeasible_rows": int((~v.feasible).sum()),
    }
    # budget compliance of every logged row of every run
    comp = {}
    for p in sorted((ART / "metrics" / "final").glob("*/per_qa_results.csv")):
        if "_smoke" in p.parent.name:
            continue
        d = pd.read_csv(p, keep_default_na=False, na_values=[""])
        d = d[d.budget_ratio.notna()]
        fz = d.feasible.astype(str).str.lower().eq("true")
        comp[p.parent.name] = {
            "rows": int(len(d)),
            "feasible_rows": int(fz.sum()),
            "over_budget": int((d[fz].bytes > d[fz].budget_bytes).sum()),
            "min_slack_bytes": int((d[fz].budget_bytes - d[fz].bytes).min()),
            "text_only_fallbacks": int((~fz).sum()),
        }
    out["budget_compliance"] = comp
    write_json(ART / "metrics" / "final" / "validation.json", out)
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    merge() if a.merge else run(a)


if __name__ == "__main__":
    main()
