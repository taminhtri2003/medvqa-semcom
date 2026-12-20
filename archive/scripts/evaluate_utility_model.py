"""DEV-only diagnostics for the learned utility (H3) and the additive-utility assumption.

1) Ranking metrics of the 3-seed QCAIN ensemble vs untrained heuristics on dev-image teacher labels.
2) Additivity: for dev QAs, decode base + a SET of 2-4 ROI actions (selected by QCAIN-MILP at r=0.30
   and random sets), measure the true NLL gain with the frozen VLM and compare it with the sum of the
   single-ROI teacher deltas and with the QCAIN predicted sum.
   python scripts/evaluate_utility_model.py --gpu 2 --n_qa 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

from med_semcom.dataset import load_gray, manifest  # noqa: E402
from med_semcom.learned_importance import QCAIN, assemble, mention_vector  # noqa: E402
from med_semcom.model_backend import MedGemmaBackend  # noqa: E402
from med_semcom.roi_codec import build_candidates, decode_payload, encode_payload  # noqa: E402
from med_semcom.training import group_ids, predict, ranking_metrics  # noqa: E402
from med_semcom.utils import ART, load_yaml, write_json  # noqa: E402
from train_importance import heuristic_scores, load_labels, load_tables, rows_dict  # noqa: E402


def ensemble(variant: str, b: dict, seeds) -> np.ndarray:
    ps = []
    for s in seeds:
        ck = torch.load(ART / "checkpoints" / f"qcain_{variant}_seed{s}.pt", map_location="cpu", weights_only=False)
        m = QCAIN(n_labels=ck["n_labels"], h=ck["cfg"]["train"]["hidden"], dropout=0.0)
        m.load_state_dict(ck["state"])
        ps.append(predict(m, b, ck["cfg"]["train"]["target_scale"]))
    return np.mean(ps, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--n_qa", type=int, default=60)
    args = ap.parse_args()
    tc, it = load_yaml("configs/teacher_labels.yaml"), load_yaml("configs/importance_train.yaml")
    bases = [tuple(b) for b in tc["bases"]]
    T = load_tables(*tc["grid"])
    m = manifest().set_index("question_id")
    df = load_labels()
    dv = df[df.split == "dev"].reset_index(drop=True)
    g = group_ids(dv)
    mv = np.stack([mention_vector(m.question[q], T.vocab) for q in dv.question_id])
    out: dict = {"n_dev_rows": len(dv), "n_dev_qa": int(dv.question_id.nunique()), "n_dev_images": int(dv.image_id.nunique())}
    preds = {}
    for v in ("question", "anatomy"):
        b = assemble(rows_dict(dv, bases), T, mv, v)
        preds[v] = ensemble(v, b, it["seeds"])
        out[f"ensemble_{v}"] = ranking_metrics(preds[v], dv.delta.values, g, it["train"]["rank_margin"])
        for base, sub in dv.groupby("base_scale"):
            k = (dv.base_scale == base).values
            out[f"ensemble_{v}_base{base}"] = ranking_metrics(preds[v][k], dv.delta.values[k], g[k], it["train"]["rank_margin"])
    b = assemble(rows_dict(dv, bases), T, mv, "anatomy")
    out["heuristics"] = {k: ranking_metrics(s, dv.delta.values, g, it["train"]["rank_margin"]) for k, s in heuristic_scores(b, it["heuristic"]).items()}
    dv["pred"] = preds["anatomy"]
    if args.gpu is not None:
        vlm = MedGemmaBackend(device=f"cuda:{args.gpu}")
        rng = np.random.default_rng(0)
        qids = sorted(dv.question_id.unique())
        rng.shuffle(qids)
        rec = []
        for qid in qids[: args.n_qa]:
            s = dv[(dv.question_id == qid) & (dv.base_scale == 8)]
            r = m.loc[qid]
            ic = build_candidates(load_gray(r.image_path), *tc["grid"], 8, 40, {k: tuple(v) for k, v in tc["action_quality"].items()})
            sets = []
            top = s.sort_values("pred", ascending=False)
            for k in (2, 3, 4):  # top-k regions by predicted utility (best action per region)
                best = top.drop_duplicates("region").head(k)
                sets.append(("qcain_topk", dict(zip(best.region, best.action))))
            for k in (2, 3):
                regs = rng.choice(16, k, replace=False)
                sets.append(("random", {int(i): str(rng.choice(["low", "medium", "high"])) for i in regs}))
            ims = [decode_payload(encode_payload(ic, sel)).image for _, sel in sets]
            nll = vlm.answer_nll(ims, [r.question] * len(ims), [r.answer] * len(ims))
            Lb = s.L_base.iloc[0]
            for (kind, sel), L in zip(sets, nll):
                single = s.set_index(["region", "action"])
                rec.append({"question_id": int(qid), "kind": kind, "k": len(sel), "true_gain": Lb - L,
                            "sum_single_delta": float(sum(single.loc[(i, a), "delta"] for i, a in sel.items())),
                            "sum_pred": float(sum(single.loc[(i, a), "pred"] for i, a in sel.items())),
                            "max_single_delta": float(max(single.loc[(i, a), "delta"] for i, a in sel.items()))})
        a = pd.DataFrame(rec)
        a.to_csv(ART / "metrics" / "additivity_dev.csv", index=False)
        out["additivity"] = {
            "n_sets": len(a), "n_qa": int(a.question_id.nunique()),
            "pearson_true_vs_sum_single": float(pearsonr(a.true_gain, a.sum_single_delta)[0]),
            "spearman_true_vs_sum_single": float(spearmanr(a.true_gain, a.sum_single_delta).statistic),
            "spearman_true_vs_max_single": float(spearmanr(a.true_gain, a.max_single_delta).statistic),
            "spearman_true_vs_sum_pred": float(spearmanr(a.true_gain, a.sum_pred).statistic),
            "mean_true_gain_by_kind": a.groupby("kind").true_gain.mean().to_dict(),
            "mean_sum_single_by_kind": a.groupby("kind").sum_single_delta.mean().to_dict(),
            "ratio_true_over_sum_median": float(np.median(a.true_gain / a.sum_single_delta.replace(0, np.nan))),
            "vlm_resources": vlm.resources(),
        }
    write_json(ART / "metrics" / "utility_model_eval_dev.json", out)
    print({k: v for k, v in out.items() if k != "heuristics"})


if __name__ == "__main__":
    main()
