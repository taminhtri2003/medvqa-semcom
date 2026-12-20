"""Derived data for the byte-breakdown and example figures. Needs the VQA-RAD images and cached features, no GPU.

  PYTHONPATH=src python scripts/make_figure_data.py [--workers 10]
Re-encodes the VQA-RAD payloads of the QCAIN senders, checks every payload length against the logged run, and writes
to reports/final/figures/data/:
  payload_breakdown.csv   mean bytes per payload part, for each method and cap
  examples.json, ex*.png  two example questions with the image each method delivers
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from PIL import Image

OUT = ROOT / "reports" / "final" / "figures" / "data"
LOG = ROOT / "artifacts/metrics/final/vqarad_medgemma/per_qa_results.csv"
RATIOS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.45]
PRIMARY = "learned_anatomy_cf"
ROI = ["learned_anatomy", "learned_anatomy_c", PRIMARY]
EX_RATIO = 0.10
EX_METHODS = ["resize_jpeg_c", "resize_avif", "learned_anatomy", PRIMARY]


def load_log() -> pd.DataFrame:
    d = pd.read_csv(LOG, keep_default_na=False, na_values=[""])
    d["correct"] = d.correct.astype(str).eq("True")
    return d


def make_sender():
    import torch

    torch.set_num_threads(1)
    from run_final import load_qcain

    import med_semcom.evaluation_final as ef
    from med_semcom.evaluation import SenderConfig
    from med_semcom.utils import load_yaml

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
    return ef.FinalSender(scfg, ef.load_tables_all(*tc["grid"]), {"anatomy": load_qcain("qcain_anatomy", cfg["seeds"])}), cfg


def questions(cfg) -> pd.DataFrame:
    import med_semcom.evaluation_final as ef

    return ef.load_eval_qa("vqarad", cfg["caps"]["vqarad"], seed=cfg["seed"])


def to_qa(r):
    from med_semcom.dataset import QA

    return QA(
        int(r.question_id),
        int(r.image_id),
        str(r.question),
        str(r.answer),
        str(r.answer_type),
        "",
        "",
        str(r.image_path),
        str(r.split),
    )


def std_scan(stream: bytes) -> int:
    from med_semcom.compact_codec import _segments

    return len(_segments(stream)[1])


def compact_scan(stream: bytes) -> int:
    """Entropy-coded bytes of a compact stream: everything after the mode byte and any transmitted Huffman tables."""
    if stream[0] == 0:
        return len(stream) - 1
    off = 1
    for _ in range(2):
        off += (stream[off] << 8) | stream[off + 1]
    return len(stream) - off


def breakdown(image_ids: list[int]) -> list[dict]:
    from med_semcom.baselines import choose_base

    sender, cfg = make_sender()
    q = questions(cfg)
    rows = []
    for r in q[q.image_id.isin(image_ids)].itertuples():
        qa = to_qa(r)
        for ratio in RATIOS:
            for m in ROI:
                c = sender.run(qa, m, ratio)
                B = c.budget
                row = {
                    "question_id": qa.question_id,
                    "method": m,
                    "budget_ratio": ratio,
                    "cap": B,
                    "bytes": c.nbytes if c.feasible else 0,
                    "base": 0,
                    "crops": 0,
                    "headers": 0,
                }
                if c.feasible:
                    st = sender.image_state(qa)
                    sel = c.params["selection"]
                    if m == "learned_anatomy":
                        ic = choose_base(st["fam"], B, sender.cfg.alpha)
                        row["base"] = std_scan(ic.base_stream)
                        row["crops"] = sum(std_scan(ic.cands[(i, a)].stream) for i, a in sel.items())
                    else:
                        cc = sender._img(qa)["fam_c"][c.params["family"]]
                        k = (c.params["base_scale"], c.params["base_quality"])
                        base = sender._cur["fill"][k][0] if c.params["filled"] else cc.base_stream
                        row["base"] = compact_scan(base)
                        row["crops"] = sum(compact_scan(cc.crop_streams[(i, a)]) for i, a in sel.items())
                    row["headers"] = c.nbytes - row["base"] - row["crops"]
                rows.append(row)
    return rows


def write_breakdown(workers: int) -> None:
    log = load_log()
    ids = sorted(log.image_id.unique().tolist())
    chunks = [ids[i :: workers * 4] for i in range(workers * 4)]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as ex:  # forked workers hang after torch has run
        d = pd.DataFrame([r for part in ex.map(breakdown, chunks) for r in part])
    ref = log[log.method.isin(ROI) & log.budget_ratio.notna()][
        ["question_id", "method", "budget_ratio", "bytes", "feasible", "budget_bytes"]
    ]
    j = d.merge(ref, on=["question_id", "method", "budget_ratio"], suffixes=("", "_log"), validate="one_to_one")
    assert len(j) == len(d) == len(ref)
    ok = j.feasible.astype(str).eq("True")
    assert (j.bytes[ok] == j.bytes_log[ok]).all() and (j.bytes[~ok] == 0).all()
    d["unused"] = d.cap - d.bytes
    for c in ("base", "crops", "headers", "unused"):
        d[c + "_share"] = d[c] / d.cap
    g = d.groupby(["method", "budget_ratio"])
    out = g[
        ["cap", "bytes", "base", "crops", "headers", "unused", "base_share", "crops_share", "headers_share", "unused_share"]
    ].mean()
    out.insert(0, "n", g.size())
    out.round(6).to_csv(OUT / "payload_breakdown.csv")
    print(out.round(3).to_string())


def pick_examples(log: pd.DataFrame) -> dict:
    """First question by ID in each direction of disagreement at the example cap: full image correct, both one-word yes/no."""
    x = log[log.budget_ratio == EX_RATIO].pivot(index="question_id", columns="method", values=["correct", "pred"])
    full = set(log[(log.method == "original") & log.correct].question_id)
    yn = lambda s: s.str.lower().str.strip(" .").isin(["yes", "no"])  # noqa: E731
    both = yn(x["pred"][PRIMARY]) & yn(x["pred"]["resize_jpeg_c"]) & x.index.isin(full)
    a, b = x["correct"][PRIMARY].astype(bool), x["correct"]["resize_jpeg_c"].astype(bool)
    return {
        "ours_right": int(x.index[both & a & ~b].min()),
        "ours_wrong": int(x.index[both & ~a & b].min()),
        "n_ours_only": int((a & ~b).sum()),
        "n_jpeg_only": int((~a & b).sum()),
        "n": int(len(x)),
    }


def write_examples() -> None:
    log = load_log()
    sender, cfg = make_sender()
    q = questions(cfg)
    pick = pick_examples(log)
    info = {"ratio": EX_RATIO, **{k: pick[k] for k in ("n_ours_only", "n_jpeg_only", "n")}, "rows": []}
    for k, key in enumerate(("ours_right", "ours_wrong")):
        qa = to_qa(q[q.question_id == pick[key]].iloc[0])
        s = log[(log.question_id == qa.question_id) & ((log.budget_ratio == EX_RATIO) | (log.method == "original"))].set_index(
            "method"
        )
        orig = sender.image_state(qa)["orig"]
        row = {"question_id": qa.question_id, "question": qa.question, "gold": qa.answer, "size": list(orig.shape), "panels": []}
        for m in ["original"] + EX_METHODS:
            p = {"method": m, "answer": str(s.pred[m]), "correct": bool(s.correct[m]), "file": f"ex{k + 1}_{m}.png"}
            img = orig
            if m != "original":
                c = sender.run(qa, m, EX_RATIO)
                assert c.nbytes == int(s.bytes[m])
                img = c.image
                row["cap"] = c.budget
                p |= {
                    "bytes": c.nbytes,
                    "psnr": round(float(s.psnr[m]), 1),
                    "selection": {int(i): a for i, a in (c.params.get("selection") or {}).items()},
                }
            Image.fromarray(np.asarray(img)).save(OUT / p["file"], optimize=True)
            row["panels"].append(p)
        info["rows"].append(row)
    (OUT / "examples.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_examples()
    write_breakdown(a.workers)


if __name__ == "__main__":
    main()
