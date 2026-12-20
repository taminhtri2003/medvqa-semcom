"""Final-study evaluation: every method at every byte cap, answered by a frozen receiver VLM.

  python scripts/run_final.py --dataset vqarad --vlm medgemma --shard 0 --n_shards 3 --gpu 0
  python scripts/run_final.py --dataset vqarad --vlm medgemma --merge
Datasets: slake_dev (selection only), slake_test, vqarad, omni. Settings come from configs/final_study.yaml.
External datasets and slake_test require a frozen protocol (configs/protocol_final.yaml hash match).
Rows are appended per image to a JSONL shard file, so a stopped run resumes where it left off.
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

from med_semcom.codecs_ext import NeuralCodec
from med_semcom.dataset import QA
from med_semcom.evaluation import SenderConfig
from med_semcom.evaluation_final import FinalSender, load_eval_qa, load_tables_all
from med_semcom.learned_importance import QCAIN
from med_semcom.metrics import is_correct
from med_semcom.model_backend import PredictionCache
from med_semcom.utils import ART, append_jsonl, config_hash, load_yaml, read_jsonl, write_json
from med_semcom.vlm_final import HFVLM, format_prompt, mc_letter

LOCKED = {"slake_test", "vqarad", "omni"}


def load_qcain(prefix: str, seeds) -> list:
    out = []
    for s in seeds:
        p = ART / "checkpoints" / f"{prefix}_seed{s}.pt"
        if not p.exists():
            return []
        ck = torch.load(p, map_location="cpu", weights_only=False)
        tc = ck["cfg"]["train"]
        m = QCAIN(n_labels=ck["n_labels"], h=tc["hidden"], dropout=tc["dropout"])
        m.load_state_dict(ck["state"])
        out.append(m.eval())
    return out


def score(pred: str, r) -> bool:
    if r.prompt_kind == "mc":
        return mc_letter(pred, r.options) == r.answer
    return bool(is_correct(pred, r.answer, r.answer_type))


def main() -> None:
    torch.set_num_threads(3)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final_study.yaml")
    ap.add_argument("--dataset", required=True, choices=["slake_dev", "slake_test", "vqarad", "omni"])
    ap.add_argument("--vlm", default="medgemma", choices=["medgemma", "qwen3vl8b"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--max_images", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry", action="store_true", help="encode only, no VLM (timing / smoke test)")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    run = cfg["runs"][args.vlm]
    out_dir = ART / "metrics" / "final" / f"{args.dataset}_{args.vlm}{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        rows = [r for p in sorted(out_dir.glob("shard_*.jsonl")) for r in read_jsonl(p)]
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "per_qa_results.csv", index=False)
        print(len(df), "rows", df.question_id.nunique(), "qa")
        return
    if args.dataset in LOCKED and not args.tag.startswith("_smoke"):
        proto = load_yaml(cfg.get("protocol", "configs/protocol_final.yaml"))
        if proto.get("frozen_config_hash") != config_hash(cfg):
            sys.exit("refused: final protocol not frozen or config hash mismatch")
    methods = run["methods_dev"] if args.dataset == "slake_dev" else run["methods"]
    ratios = cfg["budget_ratios"]
    tc = load_yaml("configs/teacher_labels.yaml")
    it = load_yaml("configs/importance_train.yaml")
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
    T = load_tables_all(*tc["grid"])
    pfx = cfg.get("qcain_prefix", "qcain")
    models = {"anatomy": load_qcain(f"{pfx}_anatomy", cfg["seeds"]), "question": load_qcain(f"{pfx}_question", cfg["seeds"])}
    acc = load_qcain(f"{pfx}_acc_anatomy", cfg["seeds"])
    need_acc = any(m.startswith("learned_acc") for m in methods)
    assert acc or not need_acc, "accuracy-target QCAIN checkpoints missing"
    neural = NeuralCodec(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu") if "resize_mbt" in methods else None
    tiles = dict(np.load(ART / "features" / "pgp_tiles.npz")) if "pgp_jpeg_c" in methods else None
    pt = np.load(ART / "features" / "pgp_text.npz")
    ptext = {int(q): e for q, e in zip(pt["question_ids"], pt["emb"])}
    sender = FinalSender(scfg, T, models, acc, neural, tiles, ptext)

    qa_df = load_eval_qa(args.dataset, cfg["caps"].get(args.dataset), seed=cfg["seed"])
    imgs = sorted(qa_df.image_id.unique())
    if args.max_images:
        imgs = imgs[: args.max_images]
    mine = set(imgs[args.shard :: args.n_shards])
    shard_file = out_dir / f"shard_{args.shard}.jsonl"
    done = {r["image_id"] for r in read_jsonl(shard_file)}
    qa_df = qa_df[qa_df.image_id.isin(mine) & ~qa_df.image_id.isin(done)].reset_index(drop=True)
    vlm = (
        None
        if args.dry
        else HFVLM(
            args.vlm,
            f"cuda:{args.gpu}",
            batch_size=run.get("batch", 16),
            cache=PredictionCache(ART / "cache" / f"vlm_final_{args.vlm}.sqlite"),
        )
    )
    t0, n_done = time.time(), 0
    for iid, g in qa_df.groupby("image_id", sort=True):
        rows, ims, prompts = [], [], []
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
            prompt = format_prompt(qa.question, r.prompt_kind, r.options)
            orig = sender.image_state(qa)["orig"]
            base = {
                "question_id": qa.question_id,
                "image_id": qa.image_id,
                "dataset": r.dataset,
                "answer_type": qa.answer_type,
                "content_type": qa.content_type,
                "modality": qa.modality,
                "vlm": args.vlm,
                "_r": r,
            }
            rows.append({**base, "method": "original", "budget_ratio": None, "feasible": True, "bytes": None})
            ims.append(orig)
            rows.append({**base, "method": "text_only", "budget_ratio": None, "feasible": True, "bytes": 0})
            ims.append(None)
            for ratio in ratios:
                for meth in methods:
                    t1 = time.perf_counter()
                    c = sender.run(qa, meth, ratio)
                    enc_ms = 1e3 * (time.perf_counter() - t1)
                    p = c.params
                    rows.append(
                        {
                            **base,
                            "method": meth,
                            "budget_ratio": ratio,
                            "budget_bytes": c.budget,
                            "feasible": c.feasible,
                            "bytes": c.nbytes if c.feasible else 0,
                            "within_budget": (not c.feasible) or c.nbytes <= c.budget,
                            "psnr": None if c.image is None else float(_psnr(orig, c.image)),
                            "n_enhanced": p.get("n_enhanced"),
                            "filled": p.get("filled"),
                            "scale": p.get("scale", p.get("base_scale")),
                            "quality": p.get("quality", p.get("base_quality")),
                            "enc_ms": enc_ms,
                            "util_ms": p.get("util_ms"),
                            "solve_ms": p.get("solve_ms"),
                            "selection": str(p.get("selection", "")),
                        }
                    )
                    ims.append(c.image)  # None -> text-only fallback
            prompts += [prompt] * (2 + len(ratios) * len(methods))
        preds = [""] * len(ims) if args.dry else vlm.answer(ims, prompts)
        for row, pr, im in zip(rows, preds, ims):
            r = row.pop("_r")
            row.update(pred=pr, gold=r.answer, correct=score(pr, r), text_only_fallback=im is None)
            append_jsonl(shard_file, row)
        n_done += len(g)
        print(
            f"[{args.dataset}/{args.vlm} shard {args.shard}] img {iid} qa {n_done}/{len(qa_df)} {time.time() - t0:.0f}s",
            flush=True,
        )
    if args.dry:
        return
    write_json(
        out_dir / f"resources_shard{args.shard}.json",
        {**vlm.resources(), "wall_s": time.time() - t0, "config_hash": config_hash(cfg)},
    )


def _psnr(a, b):
    from med_semcom.base_codec import psnr

    return psnr(a, b)


if __name__ == "__main__":
    main()
