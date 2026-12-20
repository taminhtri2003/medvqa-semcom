"""v2 matched-budget evaluation (P1-P6) with the frozen VLM. Same structure as run_experiment.py.

  python scripts/run_experiment_v2.py --split dev --shard 0 --n_shards 2 --gpu 2
  python scripts/run_experiment_v2.py --split dev --merge
Test split requires --i_confirm_frozen and configs/protocol_v2.yaml whose hash matches configs/final_v2.yaml.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from med_semcom.dataset import QA, eval_subset, load_gray, manifest  # noqa: E402
from med_semcom.evaluation import SenderConfig, result_row  # noqa: E402
from med_semcom.evaluation_v2 import V2_TAGS, SenderV2, V2Params  # noqa: E402
from med_semcom.learned_importance import QCAIN  # noqa: E402
from med_semcom.metrics import is_correct  # noqa: E402
from med_semcom.utils import ART, config_hash, load_yaml, read_json, write_json  # noqa: E402
from med_semcom.v2_models import BaseHead  # noqa: E402
from run_experiment import load_models  # noqa: E402
from train_importance import load_tables  # noqa: E402

CFG = "configs/final_v2.yaml"


def build_sender() -> SenderV2:
    cfg, tc, it = load_yaml(CFG), load_yaml("configs/teacher_labels.yaml"), load_yaml("configs/importance_train.yaml")
    scfg = SenderConfig([tuple(b) for b in tc["bases"]], tuple(tc["grid"]), {k: tuple(v) for k, v in tc["action_quality"].items()},
                        cfg["alpha"], it["heuristic"]["tau"], it["heuristic"]["beta"], it["heuristic"]["anat_floor"],
                        it["train"]["target_scale"])
    dfl = []
    for s in cfg["v2"]["dfl_seeds"]:
        ck = torch.load(ART / "checkpoints" / f"qcain_dfl_anatomy_seed{s}.pt", map_location="cpu", weights_only=False)
        m = QCAIN(n_labels=ck["n_labels"], h=ck["cfg"]["train"]["hidden"], dropout=0.0)
        m.load_state_dict(ck["state"])
        dfl.append(m.eval())
    heads = []
    for s in cfg["v2"]["base_head_seeds"]:
        h = BaseHead()
        h.load_state_dict(torch.load(ART / "checkpoints" / f"basehead_seed{s}.pt", map_location="cpu", weights_only=False)["state"])
        heads.append(h.eval())
    c = read_json(cfg["v2"]["calibration"])
    p = V2Params(rho_v1=c["calibration_v1"]["rho"], kappa_v1=c["calibration_v1"]["kappa"], rho_dfl=c["calibration_dfl"]["rho"],
                 kappa_dfl=c["calibration_dfl"]["kappa"], lam=c["interaction"]["lam"], g_adj=c["interaction"]["g_adj"],
                 g_any=c["interaction"]["g_any"], warp_beta=cfg["v2"]["warp_beta"], alpha=cfg["alpha"],
                 lam_add=c["interaction"]["additive_lam"])
    return SenderV2(scfg, load_tables(*tc["grid"]), load_models({"learned": cfg["learned"]}), dfl, heads, p)


def main() -> None:
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--no_vlm", action="store_true", help="encode only (budget/timing check)")
    ap.add_argument("--i_confirm_frozen", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(CFG)
    out_dir = ART / "metrics" / f"eval_v2_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        df = pd.concat([pd.read_csv(p, keep_default_na=False, na_values=[""]) for p in sorted(out_dir.glob("shard_*.csv"))])
        df.to_csv(out_dir / "per_qa_results.csv", index=False)
        print(len(df), "rows")
        return
    if args.split == "test":
        proto = load_yaml("configs/protocol_v2.yaml")
        if not args.i_confirm_frozen or proto.get("frozen_config_hash") != config_hash(cfg):
            sys.exit("test evaluation refused: v2 protocol not frozen or config hash mismatch")
    sender = build_sender()
    m = manifest()
    qa_df = eval_subset(m, args.split, max_q_per_image=cfg["max_q_per_image"][args.split], seed=cfg["seed"])
    imgs = sorted(qa_df.image_id.unique())
    if args.max_images:
        imgs = imgs[: args.max_images]
    mine = set(imgs[args.shard::args.n_shards])
    qa_df = qa_df[qa_df.image_id.isin(mine)].reset_index(drop=True)
    rows, jobs = [], []
    t0 = time.time()
    for n, r in enumerate(qa_df.itertuples()):
        qa = QA.from_row(r)
        orig = load_gray(qa.image_path)
        base = {"question_id": qa.question_id, "image_id": qa.image_id, "split": qa.split, "budget_ratio": np.nan,
                "feasible": True, "within_budget": True, "answer_type": qa.answer_type, "content_type": qa.content_type,
                "modality": qa.modality}
        rows.append({**base, "method": "original", "tag": "REFERENCE"})
        jobs.append((len(rows) - 1, orig, qa))
        rows.append({**base, "method": "text_only", "tag": "REFERENCE", "bytes": 0})
        jobs.append((len(rows) - 1, None, qa))
        for ratio in cfg["budget_ratios"]:
            for meth in cfg["methods"]:
                cr, info = sender.encode(qa, meth, ratio)
                row, dec = result_row(qa, meth, ratio, cr, info, orig)
                row["tag"] = V2_TAGS.get(meth, row["tag"])
                for k in ("option", "repairs", "est_bytes", "n_options"):
                    if k in cr.params:
                        row[k] = cr.params[k]
                assert row["within_budget"], (meth, row["bytes"], row["budget_bytes"])
                rows.append(row)
                jobs.append((len(rows) - 1, dec, qa))
        if n % 20 == 0:
            print(f"[v2 {args.split} shard {args.shard}] encoded {n + 1}/{len(qa_df)} qa  {time.time() - t0:.0f}s", flush=True)
    t1 = time.time()
    if args.no_vlm:
        pd.DataFrame(rows).to_csv(out_dir / f"encode_only_shard_{args.shard}.csv", index=False)
        print("encode-only done", time.time() - t0)
        return
    from med_semcom.model_backend import MedGemmaBackend
    vlm = MedGemmaBackend(device=f"cuda:{args.gpu}", batch_size=cfg.get("vlm_batch", 16))
    preds = vlm.answer([j[1] for j in jobs], [j[2].question for j in jobs])
    for (ri, dec, qa), p in zip(jobs, preds):
        rows[ri]["pred"] = p
        rows[ri]["gold"] = qa.answer
        rows[ri]["correct"] = bool(is_correct(p, qa.answer, qa.answer_type))
        rows[ri]["text_only_fallback"] = dec is None
    df = pd.DataFrame(rows)
    df["model_revision"] = vlm.revision
    df["config_hash"] = config_hash(cfg)
    df.to_csv(out_dir / f"shard_{args.shard}.csv", index=False)
    write_json(out_dir / f"resources_shard{args.shard}.json", {**vlm.resources(), "encode_s": t1 - t0, "vlm_s": time.time() - t1,
                                                               "n_rows": len(df), "n_qa": len(qa_df)})
    print("done", len(df), vlm.resources())


if __name__ == "__main__":
    main()
