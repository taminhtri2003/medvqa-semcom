"""Train / fit the v2 components on TRAIN labels with DEV model selection (test never read).

  python scripts/train_v2.py --part dfl  --device cuda:2   # P4 decision-focused QCAIN (3 seeds)
  python scripts/train_v2.py --part base --device cuda:2   # P1 base head (3 seeds)
  python scripts/train_v2.py --part calib                   # P2 rho/kappa (dev) + P3 interaction fit (train sets)
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from med_semcom.base_codec import psnr  # noqa: E402
from med_semcom.dataset import load_gray, manifest  # noqa: E402
from med_semcom.learned_importance import ACTIONS, QCAIN, assemble, mention_vector, n_params  # noqa: E402
from med_semcom.roi_codec import decode_payload, encode_global  # noqa: E402
from med_semcom.training import group_ids, predict, ranking_metrics  # noqa: E402
from med_semcom.utils import ART, load_yaml, read_json, sha256_file, write_json  # noqa: E402
from med_semcom.v2_models import (BaseHead, base_desc, batched_greedy, interaction_features, realized,  # noqa: E402
                                  train_base_head, train_qcain_dfl)
from train_importance import load_labels, load_tables, rows_dict  # noqa: E402

V2 = ART / "v2"


def ref_bytes(image_ids, m) -> dict:
    p = V2 / "ref_bytes.json"
    have = {int(k): v for k, v in read_json(p).items()} if p.exists() else {}
    paths = m.drop_duplicates("image_id").set_index("image_id").image_path
    for i in image_ids:
        if int(i) not in have:
            have[int(i)] = len(encode_global(load_gray(paths[i]), 1, 50))
    write_json(p, {str(k): v for k, v in have.items()})
    return have


def decision_instances(df: pd.DataFrame, ratios, refb: dict) -> dict:
    """One instance per (QA, base, budget ratio) with positive crop capacity. Rows of df must be complete groups."""
    df = df.assign(_a=df.action.map(ACTIONS.index)).reset_index(drop=True)
    RI, C, CAP, Q = [], [], [], []
    for (qid, bs, bq), g in df.groupby(["question_id", "base_scale", "base_quality"], sort=False):
        g = g.sort_values(["region", "_a"])
        idx = g.index.values
        cost = np.zeros((16, 4))
        cost[:, 1:] = g.cost.values.reshape(16, 3)
        fixed = g.base_bytes.iloc[0] + 20
        for r in ratios:
            cap = r * refb[int(g.image_id.iloc[0])] - fixed
            if cap > 0:
                RI.append(idx)
                C.append(cost)
                CAP.append(cap)
                Q.append(qid)
    return {"row_index": np.array(RI), "cost": np.array(C), "cap": np.array(CAP, float), "qa": np.array(Q)}


def load_v1_ensemble(variant: str, seeds) -> list:
    out = []
    for s in seeds:
        ck = torch.load(ART / "checkpoints" / f"qcain_{variant}_seed{s}.pt", map_location="cpu", weights_only=False)
        mm = QCAIN(n_labels=ck["n_labels"], h=ck["cfg"]["train"]["hidden"], dropout=0.0)
        mm.load_state_dict(ck["state"])
        out.append(mm.eval())
    return out


def common():
    tc, it, fc = load_yaml("configs/teacher_labels.yaml"), load_yaml("configs/importance_train.yaml"), load_yaml("configs/final.yaml")
    bases = [tuple(b) for b in tc["bases"]]
    T = load_tables(*tc["grid"])
    m = manifest()
    mq = m.set_index("question_id")
    df = load_labels()
    assert set(df.split) <= {"train", "dev"}
    tr, dv = df[df.split == "train"].reset_index(drop=True), df[df.split == "dev"].reset_index(drop=True)
    refb = ref_bytes(sorted(set(df.image_id)), m)
    return tc, it, fc, bases, T, m, mq, tr, dv, refb


def part_dfl(device: str, mu: float, warm: bool = False, lr: float | None = None, tag: str = "") -> None:
    tc, it, fc, bases, T, m, mq, tr, dv, refb = common()
    cfg = {**it["train"], "epochs": 40, "patience": 8, "dfl_batch": 64}
    if lr:
        cfg["lr"] = lr
    out = {"mu": mu, "warm_start_v1": warm, "cfg": cfg, "seeds": {}, "tag": tag}
    mtr = np.stack([mention_vector(mq.question[q], T.vocab) for q in tr.question_id])
    mdv = np.stack([mention_vector(mq.question[q], T.vocab) for q in dv.question_id])
    btr = assemble(rows_dict(tr, bases), T, mtr, "anatomy")
    bdv = assemble(rows_dict(dv, bases), T, mdv, "anatomy")
    dtr = decision_instances(tr, fc["budget_ratios"], refb)
    ddv = {**decision_instances(dv, fc["budget_ratios"], refb), "y": dv.delta.values}
    out["n_train_instances"], out["n_dev_instances"] = len(dtr["cap"]), len(ddv["cap"])
    # reference: v1 (Huber+rank) ensemble realized utility on the same dev instances
    n, k = 16, 3
    dU = np.zeros(ddv["cost"].shape)
    dU[:, :, 1:] = dv.delta.values[ddv["row_index"]].reshape(-1, n, k)
    Xo = batched_greedy(torch.as_tensor(dU), torch.as_tensor(ddv["cost"]), torch.as_tensor(ddv["cap"])).numpy()
    oracle = float((Xo * dU).sum((1, 2)).mean())
    v1 = np.mean([predict(mm, bdv, it["train"]["target_scale"]) for mm in load_v1_ensemble("anatomy", it["seeds"])], 0)
    P = np.zeros(dU.shape)
    P[:, :, 1:] = v1[ddv["row_index"]].reshape(-1, n, k)
    out["dev_oracle_realized"] = oracle
    out["dev_v1_ensemble_realized"] = float(realized(P, dU, ddv["cost"], ddv["cap"]).mean())
    gdv = group_ids(dv)
    preds = []
    for seed in it["seeds"]:
        init = None
        if warm:
            init = torch.load(ART / "checkpoints" / f"qcain_anatomy_seed{seed}.pt", map_location="cpu", weights_only=False)["state"]
        model, hist = train_qcain_dfl(btr, tr.delta.values, group_ids(tr), dtr, bdv, ddv, cfg, seed, len(T.vocab), mu, device, init)
        p = predict(model, bdv, cfg["target_scale"])
        preds.append(p)
        ck = ART / "checkpoints" / f"qcain_dfl{tag}_anatomy_seed{seed}.pt"
        torch.save({"state": model.state_dict(), "variant": "anatomy", "seed": seed, "cfg": {"train": cfg}, "mu": mu,
                    "bases": bases, "vocab": T.vocab, "n_labels": len(T.vocab), "loss": "huber+rank+mu*SPO+"}, ck)
        P[:, :, 1:] = p[ddv["row_index"]].reshape(-1, n, k)
        out["seeds"][seed] = {"checkpoint": str(ck.relative_to(ART.parent)), "sha256": sha256_file(ck), "history": hist,
                              "n_params": n_params(model), "dev_realized": float(realized(P, dU, ddv["cost"], ddv["cap"]).mean()),
                              "dev_rank": ranking_metrics(p, dv.delta.values, gdv, it["train"]["rank_margin"])}
        print("dfl seed", seed, out["seeds"][seed]["dev_realized"], out["seeds"][seed]["dev_rank"]["spearman_mean"], flush=True)
    P[:, :, 1:] = np.mean(preds, 0)[ddv["row_index"]].reshape(-1, n, k)
    out["dev_dfl_ensemble_realized"] = float(realized(P, dU, ddv["cost"], ddv["cap"]).mean())
    out["dev_dfl_ensemble_rank"] = ranking_metrics(np.mean(preds, 0), dv.delta.values, gdv, it["train"]["rank_margin"])
    print({k: v for k, v in out.items() if k.startswith("dev_")})
    v1s = []
    for mm in load_v1_ensemble("anatomy", it["seeds"]):
        P[:, :, 1:] = predict(mm, bdv, it["train"]["target_scale"])[ddv["row_index"]].reshape(-1, n, k)
        v1s.append(float(realized(P, dU, ddv["cost"], ddv["cap"]).mean()))
    out["dev_v1_single_seed_realized"] = v1s
    write_json(V2 / f"dfl_training{tag}.json", out)


def base_table(split_df: pd.DataFrame, bl: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Rows (question_id, image_id, scale, quality, bytes, psnr, y = L_b - L_(8,40)) from v2 grid + v1 two bases."""
    v1 = split_df.drop_duplicates(["question_id", "base_scale"])[["question_id", "image_id", "base_scale", "base_quality",
                                                                  "base_bytes", "L_base"]]
    L8 = v1[v1.base_scale == 8].set_index("question_id").L_base
    paths = m.drop_duplicates("image_id").set_index("image_id").image_path
    ps = {}
    rows = []
    for r in v1.itertuples():
        key = (r.image_id, r.base_scale)
        if key not in ps:
            o = load_gray(paths[r.image_id])
            ps[key] = psnr(o, decode_payload(encode_global(o, r.base_scale, r.base_quality)).image)
        rows.append((r.question_id, r.image_id, r.base_scale, r.base_quality, r.base_bytes + 20, ps[key], r.L_base - L8[r.question_id]))
    b = bl[bl.question_id.isin(L8.index)]
    for r in b.itertuples():
        rows.append((r.question_id, r.image_id, r.scale, r.quality, r.bytes, r.psnr, r.L - L8[r.question_id]))
    return pd.DataFrame(rows, columns=["question_id", "image_id", "scale", "quality", "bytes", "psnr", "y"])


def base_arrays(t: pd.DataFrame, T) -> dict:
    ii = np.array([T.img_index[int(i)] for i in t.image_id])
    qi = np.array([T.q_index[int(q)] for q in t.question_id])
    return {"glob": T.glob[ii].astype(np.float32), "txt": T.text[qi].astype(np.float32),
            "desc": base_desc(t.scale, t.quality, t.bytes, t.psnr), "y": t.y.values.astype(np.float32)}


def part_base(device: str) -> None:
    tc, it, fc, bases, T, m, mq, tr, dv, refb = common()
    bl = pd.read_parquet(ART / "teacher_labels_v2" / "base_labels.parquet")
    ttr, tdv = base_table(tr, bl, m), base_table(dv, bl, m)
    atr, adv = base_arrays(ttr, T), base_arrays(tdv, T)
    out = {"n_train_rows": len(ttr), "n_dev_rows": len(tdv), "seeds": {}}
    preds = []
    from scipy.stats import spearmanr
    for seed in it["seeds"]:
        h, info = train_base_head(atr, adv, seed, device=device)
        with torch.no_grad():
            p = h(*(torch.as_tensor(adv[k]) for k in ("glob", "txt", "desc"))).numpy()
        preds.append(p)
        ck = ART / "checkpoints" / f"basehead_seed{seed}.pt"
        torch.save({"state": h.state_dict(), "seed": seed}, ck)
        out["seeds"][seed] = {**info, "checkpoint": str(ck.relative_to(ART.parent)), "sha256": sha256_file(ck)}
    p = np.mean(preds, 0)
    tdv = tdv.assign(pred=p)
    sp = [spearmanr(g.pred, g.y).statistic for _, g in tdv.groupby("question_id") if g.y.std() > 0]
    out["dev_mae"] = float(np.abs(tdv.pred - tdv.y).mean())
    out["dev_within_qa_spearman"] = float(np.nanmean(sp))
    out["dev_pearson"] = float(np.corrcoef(tdv.pred, tdv.y)[0, 1])
    # naive descriptor-only reference: mean y per (scale, quality) cell on train
    cell = ttr.groupby(["scale", "quality"]).y.mean()
    nv = np.array([cell.get((s, q), np.nan) for s, q in zip(tdv.scale, tdv.quality)])
    ok = np.isfinite(nv)
    out["dev_mae_cell_mean_baseline"] = float(np.abs(nv[ok] - tdv.y.values[ok]).mean())
    print(out)
    write_json(V2 / "base_head.json", out)


def part_calib() -> None:
    tc, it, fc, bases, T, m, mq, tr, dv, refb = common()
    out = {}
    # ---- P3: interaction model on TRAIN multi-ROI sets with TRUE single deltas; validated on DEV sets
    sl = pd.read_parquet(ART / "teacher_labels_v2" / "set_labels.parquet")
    lab8 = pd.concat([tr, dv])
    lab8 = lab8[lab8.base_scale == 8]
    d = {(q, int(r), a): v for q, r, a, v in zip(lab8.question_id, lab8.region, lab8.action, lab8.delta)}

    def feats(sub):
        X = []
        for q, s in zip(sub.question_id, sub.selection):
            sel = ast.literal_eval(s)
            X.append(interaction_features(sel, {(i, a): d[(q, i, a)] for i, a in sel}))
        return np.array(X)
    s_tr, s_dv = sl[sl.split == "train"], sl[sl.split == "dev"]
    Xtr, Xdv = feats(s_tr), feats(s_dv)
    coef, *_ = np.linalg.lstsq(Xtr, s_tr.true_gain.values, rcond=None)
    add_coef = float(np.linalg.lstsq(Xtr[:, :1], s_tr.true_gain.values, rcond=None)[0][0])

    def r2(X, y, c):
        e = y - X @ c
        return float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())
    out["interaction"] = {"lam": float(coef[0]), "g_adj": float(coef[1]), "g_any": float(coef[2]),
                          "n_train_sets": len(s_tr), "n_dev_sets": len(s_dv),
                          "dev_r2_full": r2(Xdv, s_dv.true_gain.values, coef),
                          "dev_r2_additive_lam": r2(Xdv[:, :1], s_dv.true_gain.values, np.array([add_coef])),
                          "dev_r2_plain_sum": r2(Xdv[:, :1], s_dv.true_gain.values, np.array([1.0])),
                          "additive_lam": add_coef,
                          "mean_true_over_sum_by_kind_train": s_tr.groupby("kind").apply(
                              lambda g: float(g.true_gain.sum() / g.sum_single_delta.sum())).to_dict()}
    # ---- P2: calibration slope rho and uncertainty penalty kappa, chosen on DEV teacher labels
    mdv = np.stack([mention_vector(mq.question[q], T.vocab) for q in dv.question_id])
    bdv = assemble(rows_dict(dv, bases), T, mdv, "anatomy")
    for name in ("v1", "dfl"):
        if name == "v1":
            models = load_v1_ensemble("anatomy", it["seeds"])
        else:
            models = []
            for s in it["seeds"]:
                ck = torch.load(ART / "checkpoints" / f"qcain_dfl_anatomy_seed{s}.pt", map_location="cpu", weights_only=False)
                mm = QCAIN(n_labels=ck["n_labels"], h=ck["cfg"]["train"]["hidden"], dropout=0.0)
                mm.load_state_dict(ck["state"])
                models.append(mm.eval())
        P = np.stack([predict(mm, bdv, it["train"]["target_scale"]) for mm in models])
        mu, sd = P.mean(0), P.std(0)
        y = dv.delta.values
        rho = float(np.cov(mu, y)[0, 1] / np.var(mu))
        ddv = decision_instances(dv, fc["budget_ratios"], refb)
        n, k = 16, 3
        dU = np.zeros(ddv["cost"].shape)
        dU[:, :, 1:] = y[ddv["row_index"]].reshape(-1, n, k)
        res = {}
        for kappa in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            Pm = np.zeros(dU.shape)
            Pm[:, :, 1:] = (mu - kappa * sd)[ddv["row_index"]].reshape(-1, n, k)
            res[str(kappa)] = float(realized(Pm, dU, ddv["cost"], ddv["cap"]).mean())
        best_kappa = float(max(res, key=lambda kk: res[kk]))
        out[f"calibration_{name}"] = {"rho": rho, "realized_by_kappa": res, "kappa": best_kappa,
                                      "mean_sigma": float(sd.mean()), "mean_mu": float(mu.mean())}
    print(out)
    write_json(V2 / "calibration.json", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["dfl", "base", "calib"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--warm", action="store_true")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    V2.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    {"dfl": lambda: part_dfl(args.device, args.mu, args.warm, args.lr, args.tag), "base": lambda: part_base(args.device), "calib": part_calib}[args.part]()


if __name__ == "__main__":
    main()
