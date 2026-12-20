"""Matched-budget evaluation of all methods with the frozen VLM.

  python scripts/run_experiment.py --config configs/final.yaml --split dev --shard 0 --n_shards 2 --gpu 2
  python scripts/run_experiment.py --config configs/final.yaml --split dev --merge
Test split requires --i_confirm_frozen and a frozen protocol file whose hash matches the config.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from med_semcom.dataset import QA, eval_subset, load_gray, manifest  # noqa: E402
from med_semcom.evaluation import Sender, SenderConfig, result_row  # noqa: E402
from med_semcom.learned_importance import QCAIN  # noqa: E402
from med_semcom.metrics import is_correct  # noqa: E402
from med_semcom.model_backend import MedGemmaBackend  # noqa: E402
from med_semcom.utils import ART, config_hash, load_yaml, write_json  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_importance import load_tables  # noqa: E402


def load_models(cfg: dict) -> dict:
    out = {}
    for variant in ("question", "anatomy"):
        ms = []
        for seed in cfg["learned"]["seeds"]:
            ck = torch.load(ART / "checkpoints" / f"qcain_{variant}_seed{seed}.pt", map_location="cpu", weights_only=False)
            tc = ck["cfg"]["train"]
            m = QCAIN(n_labels=ck["n_labels"], h=tc["hidden"], dropout=tc["dropout"])
            m.load_state_dict(ck["state"])
            ms.append(m.eval())
        out[variant] = ms
    return out


def main() -> None:
    torch.set_num_threads(4)  # runtime only: avoids CPU oversubscription on the shared server
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.yaml")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--i_confirm_frozen", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out_dir = ART / "metrics" / f"eval_{args.split}{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        df = pd.concat([pd.read_csv(p, keep_default_na=False, na_values=[""]) for p in sorted(out_dir.glob("shard_*.csv"))])
        df.to_csv(out_dir / "per_qa_results.csv", index=False)
        print(len(df), "rows")
        return
    if args.split == "test":
        proto = load_yaml("configs/protocol_preregistered.yaml")
        if not args.i_confirm_frozen or proto.get("frozen_config_hash") != config_hash(cfg):
            sys.exit("test evaluation refused: protocol not frozen or config hash mismatch")
    tc = load_yaml("configs/teacher_labels.yaml")
    it = load_yaml("configs/importance_train.yaml")
    scfg = SenderConfig(bases=[tuple(b) for b in tc["bases"]], grid=tuple(tc["grid"]),
                        action_quality={k: tuple(v) for k, v in tc["action_quality"].items()}, alpha=cfg["alpha"],
                        tau=it["heuristic"]["tau"], beta=it["heuristic"]["beta"], anat_floor=it["heuristic"]["anat_floor"],
                        target_scale=it["train"]["target_scale"])
    T = load_tables(*tc["grid"])
    sender = Sender(scfg, T, load_models(cfg))
    m = manifest()
    qa_df = eval_subset(m, args.split, max_q_per_image=cfg["max_q_per_image"][args.split], seed=cfg["seed"])
    imgs = sorted(qa_df.image_id.unique())
    if args.max_images:
        imgs = imgs[: args.max_images]
    mine = set(imgs[args.shard::args.n_shards])
    qa_df = qa_df[qa_df.image_id.isin(mine)].reset_index(drop=True)
    # shuffled-question control: each QA gets the question of another image's QA (seeded, same split)
    full = eval_subset(m, args.split, max_q_per_image=cfg["max_q_per_image"][args.split], seed=cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 7)
    perm = rng.permutation(len(full))
    for _ in range(10):
        clash = full.image_id.values == full.image_id.values[perm]
        if not clash.any():
            break
        perm[clash] = rng.permutation(perm[clash])
    shuf = {int(q): (int(full.question_id.values[p]), str(full.question.values[p])) for q, p in zip(full.question_id, perm)}

    vlm = MedGemmaBackend(device=f"cuda:{args.gpu}", batch_size=cfg.get("vlm_batch", 16))
    rows, jobs = [], []
    t0 = time.time()
    for n, r in enumerate(qa_df.itertuples()):
        qa = QA.from_row(r)
        orig = load_gray(qa.image_path)
        rows.append({"question_id": qa.question_id, "image_id": qa.image_id, "split": qa.split, "method": "original",
                     "tag": "REFERENCE", "budget_ratio": np.nan, "feasible": True, "within_budget": True,
                     "answer_type": qa.answer_type, "content_type": qa.content_type, "modality": qa.modality})
        jobs.append((len(rows) - 1, orig, qa))
        rows.append({**rows[-1], "method": "text_only", "tag": "REFERENCE", "bytes": 0})
        jobs.append((len(rows) - 1, None, qa))
        for ratio in cfg["budget_ratios"]:
            for meth in cfg["methods"]:
                cr, info = sender.encode(qa, meth, ratio, shuffled=shuf[qa.question_id])
                row, dec = result_row(qa, meth, ratio, cr, info, orig)
                rows.append(row)
                jobs.append((len(rows) - 1, dec, qa))  # dec None -> text-only fallback (no image fits)
        if n % 20 == 0:
            print(f"[{args.split} shard {args.shard}] encoded {n + 1}/{len(qa_df)} qa  {time.time() - t0:.0f}s", flush=True)
    # VLM answers (deduplicated by cache keys inside the backend)
    ims = [j[1] for j in jobs]
    qs = [j[2].question for j in jobs]
    t1 = time.time()
    preds = vlm.answer(ims, qs)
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
