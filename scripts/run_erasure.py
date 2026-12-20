"""Erasure-channel analysis (pre-registered, descriptive). VQA-RAD, MedGemma.

Packets carry at most MTU = 1,200 payload bytes; each packet is lost independently with probability p.
  * Single streams (resize + compact JPEG and the other codecs): decodable only if every packet arrives,
    else the server answers from the question alone. The expectation is exact:
        E[correct] = (1-p)^k * correct(payload) + (1 - (1-p)^k) * correct(text only),  k = ceil(bytes / MTU).
    Repetition variant: the stream coded at half the cap is sent twice (packets of both copies independent).
  * ROI payloads (MQ v2): header + base form the mandatory packets; crop records are packed first-fit
    decreasing into packets, a crop larger than one packet gets its own packets. A crop survives if all its
    packets arrive; surviving crops are pasted, the rest of the image keeps the base. One seeded Monte-Carlo
    draw per (question, cap, p); the resulting image is answered by the VLM.

  python scripts/run_erasure.py --gpu 0 --shard 0 --n_shards 2, then --analyze
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from med_semcom.compact_codec import HEADER_SIZE2, decode_payload_v2, encode_payload_v2
from med_semcom.dataset import QA
from med_semcom.utils import ART, append_jsonl, read_jsonl, write_json

MTU = 1200
LOSS = [0.05, 0.10, 0.20]
OUT = ART / "metrics" / "final" / "erasure_vqarad"


def crop_packets(sizes: dict, mtu: int = MTU) -> dict:
    """key -> list of packet ids (first-fit decreasing; oversize crops get ceil(size/mtu) own packets)."""
    pk, load, nxt = {}, [], 0
    for k, sz in sorted(sizes.items(), key=lambda kv: -kv[1]):
        if sz > mtu:
            n = math.ceil(sz / mtu)
            pk[k] = list(range(nxt, nxt + n))
            load += [mtu] * n
            nxt += n
            continue
        for j, ld in enumerate(load):
            if ld + sz <= mtu:
                load[j] += sz
                pk[k] = [j]
                break
        else:
            pk[k] = [nxt]
            load.append(sz)
            nxt += 1
    return pk


def simulate(args) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_final import load_qcain, score

    from med_semcom.evaluation import SenderConfig
    from med_semcom.evaluation_final import FinalSender, load_eval_qa, load_tables_all
    from med_semcom.model_backend import PredictionCache
    from med_semcom.utils import load_yaml
    from med_semcom.vlm_final import HFVLM, format_prompt

    torch.set_num_threads(3)
    cfg = load_yaml("configs/final_study.yaml")
    proto = load_yaml("configs/protocol_final.yaml")
    methods = [proto["dev_selected_primary"], "heuristic_question_cf"]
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
    sender = FinalSender(
        scfg,
        load_tables_all(),
        {"anatomy": load_qcain("qcain_anatomy", cfg["seeds"])},
        load_qcain("qcain_acc_anatomy", cfg["seeds"]),
    )
    qa_df = load_eval_qa("vqarad", cfg["caps"]["vqarad"], seed=cfg["seed"])
    imgs = sorted(qa_df.image_id.unique())
    mine = set(imgs[args.shard :: args.n_shards])
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"shard_{args.shard}.jsonl"
    done = {r["image_id"] for r in read_jsonl(f)}
    qa_df = qa_df[qa_df.image_id.isin(mine) & ~qa_df.image_id.isin(done)]
    vlm = HFVLM("medgemma", f"cuda:{args.gpu}", cache=PredictionCache(ART / "cache" / "vlm_final_medgemma.sqlite"))
    for iid, g in qa_df.groupby("image_id", sort=True):
        rows, ims, prompts = [], [], []
        for r in g.itertuples():
            qa = QA(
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
            for ratio in cfg["budget_ratios"]:
                for meth in methods:
                    c = sender.run(qa, meth, ratio)
                    if not c.feasible:
                        continue
                    sel = c.params["selection"]
                    cc = sender._img(qa)["fam_c"][c.params["family"]]
                    base_len = c.params["base_bytes"]
                    base = None
                    if c.params["filled"]:
                        sc, q = c.params["base_scale"], c.params["base_quality"]
                        base = (sc, q, sender._img(qa)["fill"][(sc, q)][0])
                    k_base = math.ceil((HEADER_SIZE2 + base_len) / MTU)
                    pk = crop_packets({k: cc.cost(k) for k in sel.items()})
                    n_pk = max([p for v in pk.values() for p in v], default=-1) + 1
                    for p in LOSS:
                        rng = np.random.default_rng([int(qa.question_id), int(ratio * 100), int(p * 100), methods.index(meth)])
                        lost_base = bool((rng.random(k_base) < p).any())
                        lost = rng.random(n_pk) < p
                        surv = {i: a for (i, a) in sel.items() if not any(lost[j] for j in pk[(i, a)])}
                        img = None if lost_base else decode_payload_v2(encode_payload_v2(cc, surv, base), scfg.action_quality)
                        rows.append(
                            {
                                "question_id": qa.question_id,
                                "image_id": qa.image_id,
                                "method": meth,
                                "budget_ratio": ratio,
                                "p": p,
                                "base_lost": lost_base,
                                "n_crops": len(sel),
                                "n_crops_kept": len(surv),
                                "k_base": k_base,
                                "n_crop_packets": n_pk,
                                "bytes": c.nbytes,
                                "_r": r,
                            }
                        )
                        ims.append(img)
                        prompts.append(format_prompt(qa.question, "open"))
        preds = vlm.answer(ims, prompts)
        for row, pr in zip(rows, preds):
            r = row.pop("_r")
            row.update(pred=pr, correct=score(pr, r))
            append_jsonl(f, row)
        print("img", iid, flush=True)


def analyze() -> None:
    from med_semcom.utils import load_yaml

    cfg = load_yaml("configs/final_study.yaml")
    ratios = cfg["budget_ratios"]
    df = pd.read_csv(ART / "metrics" / "final" / "vqarad_medgemma" / "per_qa_results.csv", keep_default_na=False, na_values=[""])
    df["correct"] = df.correct.astype(str).str.lower().eq("true")
    text = df[df.method == "text_only"].set_index("question_id").correct
    out = {"mtu": MTU, "loss": LOSS, "single": {}, "roi": {}}
    for m in ["resize_jpeg_c", "resize_webp", "resize_avif", "resize_j2k", "resize_mbt"]:
        x = df[df.method == m].copy()
        x["t"] = x.question_id.map(text)
        for p in [0.0] + LOSS:
            k = np.ceil(x.bytes.clip(lower=1) / MTU)
            ps = np.where(x.feasible.astype(str).str.lower().eq("true"), (1 - p) ** k, 0.0)
            e = ps * x.correct + (1 - ps) * x.t
            out["single"].setdefault(m, {})[str(p)] = x.assign(e=e).groupby("budget_ratio").e.mean().to_dict()
            # repetition: stream at half the cap sent twice
            rep = {}
            for r in ratios:
                h = r / 2
                if not np.isclose(ratios, h).any():
                    continue
                hx = x[np.isclose(x.budget_ratio, h)]
                kk = np.ceil(hx.bytes.clip(lower=1) / MTU)
                p1 = np.where(hx.feasible.astype(str).str.lower().eq("true"), (1 - p) ** kk, 0.0)
                p2 = 1 - (1 - p1) ** 2
                rep[r] = float((p2 * hx.correct + (1 - p2) * hx.t).mean())
            out["single"][m][f"{p}_rep2"] = rep
    sim = pd.DataFrame([r for s in sorted(OUT.glob("shard_*.jsonl")) for r in read_jsonl(s)])
    sim["correct"] = sim.correct.astype(bool)
    for (m, p), g in sim.groupby(["method", "p"]):
        out["roi"].setdefault(m, {})[str(p)] = g.groupby("budget_ratio").correct.mean().to_dict()
        out["roi"][m][f"{p}_base_lost"] = float(g.base_lost.mean())
        out["roi"][m][f"{p}_crops_kept"] = float(g.n_crops_kept.sum() / max(1, g.n_crops.sum()))
    for m in sim.method.unique():
        x = df[df.method == m]
        out["roi"][m]["0.0"] = x.groupby("budget_ratio").correct.mean().to_dict()
    write_json(OUT / "summary.json", out)
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()
    if args.analyze:
        analyze()
    else:
        simulate(args)


if __name__ == "__main__":
    main()
