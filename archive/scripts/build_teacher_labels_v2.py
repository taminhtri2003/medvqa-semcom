"""v2 teacher labels (frozen MedGemma, TRAIN/DEV images only) for the P1 base head and P3 interaction model.

For every teacher QA of configs/teacher_labels.yaml:
  (a) base-only NLL for a resize+JPEG grid (scale x quality), payload = MQ container with no patches;
  (b) true NLL gain of multi-ROI SETS on base (8,40): adjacent pairs, non-adjacent pairs, top-2/top-3 by the
      true single-ROI delta (mimics an optimizer's choice) and random triples.
  python scripts/build_teacher_labels_v2.py --shard 0 --n_shards 2 --gpu 2
  python scripts/build_teacher_labels_v2.py --merge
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

from med_semcom.base_codec import psnr  # noqa: E402
from med_semcom.dataset import load_gray, manifest  # noqa: E402
from med_semcom.model_backend import MedGemmaBackend  # noqa: E402
from med_semcom.roi_codec import build_candidates, decode_payload, encode_global, encode_payload  # noqa: E402
from med_semcom.teacher_supervision import ALLOWED_SPLITS, TestLabelAccessError, assert_teacher_rows_allowed  # noqa: E402
from med_semcom.utils import ART, append_jsonl, load_yaml, read_jsonl, write_json  # noqa: E402
from train_importance import load_labels  # noqa: E402

BASE_GRID_SCALES = [1, 2, 3, 4, 6, 8]
BASE_GRID_QUALITIES = [15, 35, 60]


def neighbours(i: int, cols: int = 4, rows: int = 4) -> list[int]:
    r, c = divmod(i, cols)
    return [rr * cols + cc for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if 0 <= rr < rows and 0 <= cc < cols]


def make_sets(lab: pd.DataFrame, rng: np.random.Generator) -> list[tuple[str, dict]]:
    """lab: single-ROI labels of one QA on base 8 (48 rows)."""
    best = lab.sort_values("delta", ascending=False).drop_duplicates("region")
    acts = ["low", "medium", "high"]
    sets = []
    for _ in range(2):
        i = int(rng.integers(16))
        j = int(rng.choice(neighbours(i)))
        sets.append(("adjacent_pair", {i: str(rng.choice(acts)), j: str(rng.choice(acts))}))
    for _ in range(2):
        while True:
            i, j = (int(x) for x in rng.choice(16, 2, replace=False))
            if j not in neighbours(i):
                break
        sets.append(("nonadjacent_pair", {i: str(rng.choice(acts)), j: str(rng.choice(acts))}))
    for k in (2, 3):
        b = best.head(k)
        sets.append((f"true_top{k}", dict(zip(b.region.astype(int), b.action))))
    regs = rng.choice(16, 3, replace=False)
    sets.append(("random_triple", {int(i): str(rng.choice(acts)) for i in regs}))
    return sets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    tc = load_yaml("configs/teacher_labels.yaml")
    out_dir = ART / "teacher_labels_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge:
        rows = [r for p in sorted(out_dir.glob("shard_*.jsonl")) for r in read_jsonl(p)]
        df = pd.DataFrame(rows)
        assert_teacher_rows_allowed(df)
        df[df.kind == "base"].drop(columns=["selection"]).to_parquet(out_dir / "base_labels.parquet", index=False)
        df[df.kind != "base"].to_parquet(out_dir / "set_labels.parquet", index=False)
        print(df.kind.value_counts())
        return
    lab = load_labels()
    assert_teacher_rows_allowed(lab)
    m = manifest().set_index("question_id")
    qids = sorted(lab.question_id.unique())
    img_of = lab.drop_duplicates("question_id").set_index("question_id").image_id
    imgs = sorted(set(img_of.values))
    mine = set(imgs[args.shard::args.n_shards])
    qids = [q for q in qids if img_of[q] in mine]
    shard_file = out_dir / f"shard_{args.shard}.jsonl"
    done = {r["question_id"] for r in read_jsonl(shard_file)}
    qids = [q for q in qids if q not in done]
    vlm = MedGemmaBackend(device=f"cuda:{args.gpu}", batch_size=16)
    aq = {k: tuple(v) for k, v in tc["action_quality"].items()}
    t0 = time.time()
    lab8 = lab[(lab.base_scale == 8)].set_index("question_id")
    for n, qid in enumerate(qids):
        r = m.loc[qid]
        if r.split not in ALLOWED_SPLITS:
            raise TestLabelAccessError(r.split)
        orig = load_gray(r.image_path)
        rng = np.random.default_rng(int(qid))
        jobs = []
        for s in BASE_GRID_SCALES:
            for q in BASE_GRID_QUALITIES:
                p = encode_global(orig, s, q)
                dec = decode_payload(p).image
                jobs.append(({"kind": "base", "scale": s, "quality": q, "bytes": len(p), "psnr": psnr(orig, dec),
                              "selection": ""}, dec))
        ic = build_candidates(orig, *tc["grid"], 8, 40, aq)
        L8 = lab8.loc[[qid]]
        for kind, sel in make_sets(L8, rng):
            dec = decode_payload(encode_payload(ic, sel)).image
            single = L8.set_index(["region", "action"]).delta
            jobs.append(({"kind": kind, "scale": 8, "quality": 40, "bytes": None, "psnr": psnr(orig, dec),
                          "selection": repr(sorted(sel.items())),
                          "sum_single_delta": float(sum(single[(i, a)] for i, a in sel.items()))}, dec))
        nll = vlm.answer_nll([j[1] for j in jobs], [r.question] * len(jobs), [r.answer] * len(jobs))
        Lb8 = float(L8.L_base.iloc[0])
        for (meta, _), L in zip(jobs, nll):
            rec = {"question_id": int(qid), "image_id": int(r.image_id), "split": r.split, **meta, "L": float(L),
                   "L_full": float(L8.L_full.iloc[0]), "L_base8": Lb8}
            if meta["kind"] != "base":
                rec["true_gain"] = Lb8 - float(L)
            append_jsonl(shard_file, rec)
        if n % 20 == 0:
            el = time.time() - t0
            print(f"[v2 shard {args.shard}] {n + 1}/{len(qids)} qa {el / (n + 1):.1f}s/qa", flush=True)
    write_json(out_dir / f"resources_{args.shard}.json", {**vlm.resources(), "wall_s": time.time() - t0, "n_qa": len(qids)})


if __name__ == "__main__":
    main()
