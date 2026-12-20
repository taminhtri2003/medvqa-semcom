"""Train QCAIN (LEARNED_QUESTION and LEARNED_ANATOMY) on TRAIN-image teacher labels; early-stop and
report ranking metrics on DEV-image teacher labels. Also scores untrained heuristics on the same dev labels.

  python scripts/train_importance.py --config configs/importance_train.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from med_semcom.dataset import manifest
from med_semcom.learned_importance import ACTIONS, FeatureTables, assemble, mention_vector, n_params
from med_semcom.training import group_ids, predict, ranking_metrics, train_qcain
from med_semcom.utils import ART, config_hash, load_yaml, read_json, read_jsonl, sha256_file, write_json


def load_tables(rows: int = 4, cols: int = 4) -> FeatureTables:
    f = np.load(ART / "features" / f"image_feats_{rows}x{cols}.npz")
    t = np.load(ART / "features" / "question_feats.npz")
    o = np.load(ART / "features" / f"pred_occupancy_{rows}x{cols}.npz")
    loc = read_json(ART / "metrics" / f"localizer_{rows}x{cols}.json")
    img_index = {int(i): k for k, i in enumerate(f["image_ids"])}
    assert list(o["image_ids"]) == list(f["image_ids"])
    return FeatureTables(
        f["region"],
        f["global"],
        t["emb"],
        o["occ"],
        img_index,
        {int(q): k for k, q in enumerate(t["question_ids"])},
        loc["vocab"],
    )


def load_labels(d: str = "teacher_labels") -> pd.DataFrame:
    p = ART / d / "teacher_labels.parquet"
    rows = [r for s in sorted((ART / d).glob("shard_*.jsonl")) for r in read_jsonl(s)]
    df = pd.DataFrame(rows) if rows else pd.read_parquet(p)
    df = df.drop_duplicates(["question_id", "base_scale", "base_quality", "region", "action"])
    # keep only complete groups (a QA whose 2 bases x 48 candidates are all present)
    n = df.groupby("question_id").size()
    full = n[n == n.max()].index
    return df[df.question_id.isin(full)].reset_index(drop=True)


def rows_dict(df: pd.DataFrame, bases: list) -> dict:
    return {
        "image_id": df.image_id.values,
        "question_id": df.question_id.values,
        "region": df.region.values,
        "action_idx": df.action.map(ACTIONS.index).values,
        "base_idx": np.array([bases.index((s, q)) for s, q in zip(df.base_scale, df.base_quality)]),
        "cost": df.cost.values.astype(float),
        "mse_base": df.mse_base.values,
        "mse_action": df.mse_action.values,
        "area_frac": df.area_frac.values,
        "region_row": df.region_row.values,
        "region_col": df.region_col.values,
    }


def heuristic_scores(b: dict, rel_cfg: dict) -> dict:
    """Untrained utilities evaluated on the same rows (for H3 comparison)."""
    gain = b["scal"][:, 8]
    sim = b["scal"][:, 5]
    out = {"HEURISTIC_FIDELITY(gain)": gain}
    # question relevance via softmax over the 16 regions of each (qa,base,action) is approximated row-wise by exp(sim/tau)
    out["HEURISTIC_QUESTION(sim x gain)"] = gain * (
        (1 - rel_cfg["beta"]) + rel_cfg["beta"] * np.exp((sim - 0.4) / rel_cfg["tau"])
    )
    out["HEURISTIC_ANATOMY(anat x gain)"] = gain * (
        rel_cfg["anat_floor"] + np.where(b["anat"][:, 1] > 0, b["anat"][:, 0], b["anat"][:, 2])
    )
    out["COST_ONLY(-bytes)"] = -b["scal"][:, 0]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/importance_train.yaml")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--target",
        default="nll",
        choices=["nll", "acc"],
        help="nll: Delta = L_base - L_iq; acc: sigmoid(M_iq) - sigmoid(M_base), the change in "
        "soft first-token correctness (anatomy variant only)",
    )
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    tcfg = load_yaml("configs/teacher_labels.yaml")
    bases = [tuple(b) for b in tcfg["bases"]]
    T = load_tables(*tcfg["grid"])
    m = manifest().set_index("question_id")
    df = load_labels("teacher_labels")
    assert set(df.split) <= {"train", "dev"}, "test rows in teacher labels"
    # integrity: label split must equal manifest split, and no image in both
    assert (m.loc[df.question_id, "split"].values == df.split.values).all()
    tr, dv = df[df.split == "train"].reset_index(drop=True), df[df.split == "dev"].reset_index(drop=True)
    assert not (set(tr.image_id) & set(dv.image_id))
    qtext = m["question"].to_dict()
    out = {
        "config": cfg,
        "config_hash": config_hash(cfg),
        "n_train_rows": len(tr),
        "n_dev_rows": len(dv),
        "n_train_qa": int(tr.question_id.nunique()),
        "n_dev_qa": int(dv.question_id.nunique()),
        "n_train_images": int(tr.image_id.nunique()),
        "n_dev_images": int(dv.image_id.nunique()),
        "train_image_ids": sorted(int(i) for i in tr.image_id.unique()),
        "dev_image_ids": sorted(int(i) for i in dv.image_id.unique()),
        "variants": {},
    }
    gtr, gdv = group_ids(tr), group_ids(dv)
    if args.target == "acc":
        sig = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
        tr = tr.assign(delta=sig(tr.M_iq.values) - sig(tr.M_base.values))
        dv = dv.assign(delta=sig(dv.M_iq.values) - sig(dv.M_base.values))
        cfg = {**cfg, "variants": ["anatomy"]}
        out["target"] = "acc: sigmoid(M_iq) - sigmoid(M_base)"
    ytr, ydv = tr.delta.values, dv.delta.values
    ck_dir = ART / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    for variant in cfg["variants"]:
        mtr = np.stack([mention_vector(qtext[q], T.vocab) for q in tr.question_id])
        mdv = np.stack([mention_vector(qtext[q], T.vocab) for q in dv.question_id])
        btr = assemble(rows_dict(tr, bases), T, mtr, variant)
        bdv = assemble(rows_dict(dv, bases), T, mdv, variant)
        if variant == cfg["variants"][-1]:
            out["heuristics_dev"] = {
                k: ranking_metrics(v, ydv, gdv, cfg["train"]["rank_margin"])
                for k, v in heuristic_scores(bdv, cfg["heuristic"]).items()
            }
        seeds = {}
        for seed in cfg["seeds"]:
            t0 = time.time()
            model, hist = train_qcain(btr, ytr, gtr, bdv, ydv, gdv, cfg["train"], seed, len(T.vocab), args.device)
            pdv = predict(model, bdv, cfg["train"]["target_scale"], args.device)
            ptr = predict(model, btr, cfg["train"]["target_scale"], args.device)
            pre = "qcain_acc_" if args.target == "acc" else "qcain_"
            ck = ck_dir / f"{pre}{variant}_seed{seed}.pt"
            torch.save(
                {
                    "state": model.state_dict(),
                    "variant": variant,
                    "seed": seed,
                    "cfg": cfg,
                    "bases": bases,
                    "vocab": T.vocab,
                    "n_labels": len(T.vocab),
                    "train_image_ids": out["train_image_ids"],
                    "dev_image_ids": out["dev_image_ids"],
                },
                ck,
            )
            seeds[seed] = {
                "checkpoint": str(ck.relative_to(ART.parent)),
                "sha256": sha256_file(ck),
                "n_params": n_params(model),
                "train_time_s": time.time() - t0,
                "epochs_run": len(hist),
                "history": hist,
                "dev": ranking_metrics(pdv, ydv, gdv, cfg["train"]["rank_margin"]),
                "train": ranking_metrics(ptr, ytr, gtr, cfg["train"]["rank_margin"]),
            }
            print(variant, seed, {k: round(v, 3) for k, v in seeds[seed]["dev"].items() if isinstance(v, float)}, flush=True)
        out["variants"][variant] = seeds
    for k, v in out.get("heuristics_dev", {}).items():
        print(k, {kk: round(vv, 3) for kk, vv in v.items() if isinstance(vv, float)})
    write_json(ART / "metrics" / f"importance_training{'_acc' if args.target == 'acc' else ''}.json", out)


if __name__ == "__main__":
    main()
