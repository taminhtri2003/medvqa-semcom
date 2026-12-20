"""Run the deployed sender policy on one DEV QA and draw Fig. 2 (image, grid, predicted utility,
transmitted ROIs, server reconstruction, question/answer and frozen-VLM responses).
Also logs sender-side resources (QCAIN params, utility-inference latency, model memory).

  python scripts/run_learned_policy.py --gpu 2 [--question_id N] [--ratio 0.15]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from med_semcom import plotting as P  # noqa: E402
from med_semcom.dataset import QA, eval_subset, manifest  # noqa: E402
from med_semcom.evaluation import Sender, SenderConfig  # noqa: E402
from med_semcom.learned_importance import n_params  # noqa: E402
from med_semcom.metrics import is_correct  # noqa: E402
from med_semcom.model_backend import MedGemmaBackend  # noqa: E402
from med_semcom.utils import ART, load_yaml, write_json  # noqa: E402
from run_experiment import load_models  # noqa: E402
from train_importance import load_tables  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--question_id", type=int, default=None)
    ap.add_argument("--ratio", type=float, default=0.15)
    args = ap.parse_args()
    cfg, tc, it = load_yaml("configs/final.yaml"), load_yaml("configs/teacher_labels.yaml"), load_yaml("configs/importance_train.yaml")
    scfg = SenderConfig([tuple(b) for b in tc["bases"]], tuple(tc["grid"]), {k: tuple(v) for k, v in tc["action_quality"].items()},
                        cfg["alpha"], it["heuristic"]["tau"], it["heuristic"]["beta"], it["heuristic"]["anat_floor"], it["train"]["target_scale"])
    models = load_models(cfg)
    s = Sender(scfg, load_tables(*tc["grid"]), models)
    dev = eval_subset(manifest(), "dev")
    if args.question_id is None:  # a position/abnormality question that mentions an organ (pre-chosen rule, not by outcome)
        c = dev[dev.content_type.isin(["Position", "Abnormality", "Organ"]) & dev.question.str.contains("liver|lung|kidney|heart", case=False)]
        row = c.iloc[len(c) // 2]
    else:
        row = dev[dev.question_id == args.question_id].iloc[0]
    qa = QA.from_row(row)
    st = s.image_state(qa)
    res = {}
    for meth in ("learned_anatomy", "resize_jpeg", "heuristic_question"):
        t0 = time.perf_counter()
        cr, info = s.encode(qa, meth, args.ratio)
        res[meth] = (cr, info, 1e3 * (time.perf_counter() - t0))
    vlm = MedGemmaBackend(device=f"cuda:{args.gpu}")
    names = ["original"] + list(res)
    ims = [st["orig"]] + [r[0].decoded() if r[0].feasible else None for r in res.values()]
    ans = vlm.answer(ims, [qa.question] * len(ims))
    from med_semcom.baselines import choose_base

    ic = choose_base(st["fam"], res["learned_anatomy"][1]["budget_bytes"], scfg.alpha)
    u = s.learned_utility(qa, ic, "anatomy")
    P.setup()
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.35))
    H, W = st["orig"].shape
    ax[0].imshow(st["orig"], cmap="gray")
    ax[0].imshow(u[:, 1:].max(1).reshape(4, 4), cmap="Blues", alpha=0.5, extent=(0, W, H, 0), interpolation="nearest")
    for r in ic.regions:
        ax[0].add_patch(mp.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec="white", lw=0.4))
    sel = res["learned_anatomy"][0].params.get("selection", {})
    for i, a in sel.items():
        r = ic.regions[int(i)]
        ax[0].add_patch(mp.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec=P.ORANGE, lw=1.4))
    ax[0].set_title("client: predicted utility\n(orange = transmitted ROIs)", fontsize=6.5, loc="left")
    for k, (nm, im, an) in enumerate(zip(names[:1] + names[1:3], ims[:1] + ims[1:3], ans[:1] + ans[1:3])):
        pass
    panels = [("original (reference)", ims[0], ans[0], None), ("server: QCAIN+MILP", ims[1], ans[1], res["learned_anatomy"][0]),
              ("server: resize+JPEG", ims[2], ans[2], res["resize_jpeg"][0])]
    for a_, (nm, im, an, cr) in zip(ax[1:], panels):
        a_.imshow(im, cmap="gray", vmin=0, vmax=255)
        ok = is_correct(an, qa.answer, qa.answer_type)
        nb = f"{cr.nbytes} B" if cr is not None else "full image"
        a_.set_title(f"{nm} ({nb})\nMedGemma: “{an[:22]}” {'✓' if ok else '✗'}", fontsize=6.5, loc="left")
    for a_ in ax:
        a_.axis("off")
    fig.suptitle(f"DEV example, budget r={args.ratio} ({res['learned_anatomy'][1]['budget_bytes']} B).  Q: {qa.question}   "
                 f"Gold: {qa.answer}.  SLAKE (CC BY 4.0); research illustration, not clinical.", fontsize=6.5, y=1.02)
    fig.savefig(ART / "figures" / "fig2_example_dev.png")
    fig.savefig(ART / "figures" / "fig2_example_dev.pdf")
    import torch

    mem = sum(p.numel() * p.element_size() for p in models["anatomy"][0].parameters()) * len(models["anatomy"])
    write_json(ART / "metrics" / "learned_policy_example.json", {
        "question_id": qa.question_id, "image_id": qa.image_id, "question": qa.question, "gold": qa.answer, "ratio": args.ratio,
        "answers": dict(zip(names, ans)), "bytes": {k: v[0].nbytes for k, v in res.items()},
        "budget": res["learned_anatomy"][1]["budget_bytes"], "selection": {str(k): v for k, v in sel.items()},
        "sender": {"qcain_params_per_seed": n_params(models["anatomy"][0]), "ensemble_size": len(models["anatomy"]),
                   "qcain_ensemble_bytes_fp32": mem, "utility_inference_ms": res["learned_anatomy"][1]["util_ms"],
                   "candidate_encoding_ms": st["cand_ms"], "end_to_end_encode_ms": res["learned_anatomy"][2],
                   "torch_threads": torch.get_num_threads(),
                   "note": "BiomedCLIP feature extraction (ViT-B/16, 17 crops/image) is precomputed and timed separately"},
    })
    print(dict(zip(names, ans)), sel)


if __name__ == "__main__":
    main()
