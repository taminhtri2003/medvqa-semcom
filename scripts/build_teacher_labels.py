"""Generate cached teacher labels on TRAIN (and DEV, for ranking diagnostics) with the frozen VLM.

Shards by image ID across worker processes (one GPU each):
  python scripts/build_teacher_labels.py --config configs/teacher_labels.yaml --shard 0 --n_shards 3 --gpu 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from med_semcom.dataset import eval_subset, manifest
from med_semcom.model_backend import MedGemmaBackend
from med_semcom.teacher_supervision import assert_teacher_rows_allowed, label_one_qa, summarize_labels
from med_semcom.utils import ART, append_jsonl, load_yaml, read_jsonl, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/teacher_labels.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--batch", type=int, default=None, help="runtime only: VLM scoring batch size")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    out_dir = ART / "teacher_labels"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        rows = [r for p in sorted(out_dir.glob("shard_*.jsonl")) for r in read_jsonl(p)]
        df = pd.DataFrame(rows).drop_duplicates(["question_id", "base_scale", "base_quality", "region", "action"])
        assert_teacher_rows_allowed(df)
        df.to_parquet(out_dir / "teacher_labels.parquet", index=False)
        res = [r for p in sorted(out_dir.glob("resources_*.json")) for r in [pd.read_json(p, typ="series").to_dict()]]
        write_json(
            out_dir / "teacher_labels_summary.json",
            {
                "summary": summarize_labels(df),
                "config": cfg,
                "workers": res,
                "by_split": {s: summarize_labels(g) for s, g in df.groupby("split")},
            },
        )
        print(summarize_labels(df))
        return
    m = manifest()
    parts = []
    for split, cap in cfg["splits"].items():
        assert split in ("train", "dev"), "teacher labels are train/dev only"
        parts.append(eval_subset(m, split, max_q_per_image=cap, seed=cfg["seed"]))
    qa = pd.concat(parts).reset_index(drop=True)
    assert_teacher_rows_allowed(qa)
    imgs = sorted(qa.image_id.unique())
    mine = set(imgs[args.shard :: args.n_shards])
    qa = qa[qa.image_id.isin(mine)]
    shard_file = out_dir / f"shard_{args.shard}.jsonl"
    done = {r["question_id"] for r in read_jsonl(shard_file)}
    qa = qa[~qa.question_id.isin(done)]
    # anytime ordering: 1st QA of every image, then 2nd, ... (train and dev interleaved)
    qa = qa.assign(_rank=qa.groupby("image_id").cumcount()).sort_values(["_rank", "image_id", "question_id"])
    vlm = MedGemmaBackend(device=f"cuda:{args.gpu}", batch_size=args.batch or cfg.get("batch_size", 16))
    bases = [tuple(b) for b in cfg["bases"]]
    aq = {k: tuple(v) for k, v in cfg["action_quality"].items()}
    t0 = time.time()
    for n, r in enumerate(qa.itertuples()):
        recs = label_one_qa(vlm, r, bases, cfg["grid"][0], cfg["grid"][1], aq)
        for rec in recs:
            append_jsonl(shard_file, rec)
        if n % 10 == 0:
            el = time.time() - t0
            print(f"[shard {args.shard}] {n + 1}/{len(qa)} qa, {el / (n + 1):.1f}s/qa, res={vlm.resources()}", flush=True)
    write_json(out_dir / f"resources_{args.shard}.json", {**vlm.resources(), "wall_s": time.time() - t0, "n_qa": len(qa)})


if __name__ == "__main__":
    main()
