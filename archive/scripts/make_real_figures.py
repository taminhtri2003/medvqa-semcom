"""Figures built from REAL SLAKE images, real transmitted payloads and LOGGED MedGemma answers.

  python scripts/make_real_figures.py --split test --ratio 0.15 [--methods resize_jpeg learned_anatomy ...] [--tag v1]

Example selection rule (fixed before looking at outcomes): for each modality (CT, MRI, X-Ray), the QA with the
smallest question_id among CLOSED or OPEN questions that mention an organ label of the localizer vocabulary.
Payloads are re-encoded deterministically by the deployed sender and their byte counts are checked against the
logged evaluation CSV; answers/correctness are read from that CSV (no new VLM calls).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from med_semcom import plotting as P  # noqa: E402
from med_semcom.dataset import QA, manifest, question_label_mentions  # noqa: E402
from med_semcom.utils import ART, write_json  # noqa: E402

LABEL = {"original": "Original", "resize_jpeg": "Resize+JPEG", "global_jpeg": "Global JPEG",
         "heuristic_question": "Untrained Q-MILP", "learned_anatomy": "QCAIN+MILP",
         "v2_joint": "v2 joint (P1-P3)", "v2_full": "v2 full (P1-P4)", "v2_prefilter": "v2 prefilter (P5)",
         "v2_warp": "v2 warp (P6)", "v2_dfl": "DFL-QCAIN (P4)"}


def get_sender(v2: bool):
    if v2:
        from run_experiment_v2 import build_sender
        return build_sender()
    from med_semcom.evaluation import Sender, SenderConfig
    from med_semcom.utils import load_yaml
    from run_experiment import load_models
    from train_importance import load_tables
    cfg, tc, it = load_yaml("configs/final.yaml"), load_yaml("configs/teacher_labels.yaml"), load_yaml("configs/importance_train.yaml")
    scfg = SenderConfig([tuple(b) for b in tc["bases"]], tuple(tc["grid"]), {k: tuple(v) for k, v in tc["action_quality"].items()},
                        cfg["alpha"], it["heuristic"]["tau"], it["heuristic"]["beta"], it["heuristic"]["anat_floor"],
                        it["train"]["target_scale"])
    return Sender(scfg, load_tables(*tc["grid"]), load_models(cfg))


def pick_examples(split: str, res: pd.DataFrame, vocab) -> pd.DataFrame:
    m = manifest()
    m = m[m.question_id.isin(res.question_id.unique())]
    out = []
    for mod in ("CT", "MRI", "X-Ray"):
        c = m[(m.modality == mod)].sort_values("question_id")
        c = c[[len(question_label_mentions(q, vocab)) > 0 for q in c.question]]
        if len(c):
            out.append(c.iloc[0])
    return pd.DataFrame(out)


def pipeline_figure(split: str, ratio: float, method: str, results: str | None) -> None:
    """Real-image walk-through of the deployed sender for the first rule-selected example of `split`."""
    res = pd.read_csv(results or ART / "metrics" / f"eval_{split}" / "per_qa_results.csv", keep_default_na=False,
                      na_values=[""], dtype={"pred": str, "gold": str})
    v2 = method.startswith("v2_")
    sender = get_sender(v2)
    row = pick_examples(split, res, sender.T.vocab).iloc[0]
    qa = QA.from_row(row)
    st = sender.image_state(qa)
    cr, info = sender.encode(qa, method, ratio)
    B = info["budget_bytes"]
    rr = res[(res.question_id == qa.question_id) & (res.method == method) & np.isclose(res.budget_ratio, ratio)].iloc[0]
    ro = res[(res.question_id == qa.question_id) & (res.method == "original")].iloc[0]
    assert int(cr.nbytes) == int(rr["bytes"])
    from med_semcom.baselines import choose_base
    from med_semcom.roi_codec import FIXED_OVERHEAD, PATCH_RECORD
    ic = st["fam"][(cr.params["base_scale"], cr.params["base_quality"])] if (cr.params.get("base_scale"), cr.params.get("base_quality")) in st["fam"] else choose_base(st["fam"], B, sender.cfg.alpha)
    u = sender.learned_utility(qa, ic, "anatomy")
    P.setup()
    fig, ax = plt.subplots(1, 4, figsize=(7.6, 2.35), gridspec_kw={"width_ratios": [1, 1, 0.95, 1], "wspace": 0.32})
    H, W = st["orig"].shape
    ax[0].imshow(st["orig"], cmap="gray")
    ax[0].set_title("1  Client image + question", fontsize=6.8, loc="left", color=P.NAVY)
    ax[1].imshow(st["orig"], cmap="gray")
    hm = np.maximum(u[:, 1:].max(1), 0).reshape(4, 4)
    ov = np.zeros((4, 4, 4))
    ov[..., :3] = matplotlib.colors.to_rgb(P.BLUE)
    ov[..., 3] = 0.75 * hm / hm.max() if hm.max() > 0 else 0
    ax[1].imshow(ov, extent=(0, W, H, 0), interpolation="nearest")
    for r in ic.regions:
        ax[1].add_patch(mp.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec="white", lw=0.35))
    sel = cr.params.get("selection", {})
    for i in sel:
        r = ic.regions[int(i)]
        ax[1].add_patch(mp.Rectangle((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fill=False, ec=P.ORANGE, lw=1.3))
    ax[1].set_title("2  QCAIN utility (blue) → MILP\n    picks ROIs (orange)", fontsize=6.8, loc="left", color=P.NAVY)
    # exact byte breakdown
    parts = [("header+CRC", FIXED_OVERHEAD)]
    if "base_bytes" in cr.params and cr.params["base_bytes"] is not None:
        parts.append((f"base {cr.params['base_scale']}x q{cr.params['base_quality']}", cr.params["base_bytes"]))
    crop = cr.nbytes - sum(p[1] for p in parts)
    if crop > 0:
        parts.append((f"{len(sel)} ROI crops (+{PATCH_RECORD}-B records)", crop))
    bottom = 0
    for k_, ((lab, v), c) in enumerate(zip(parts, [P.INK2, P.BLUE, P.ORANGE])):
        ax[2].bar(0, v, bottom=bottom, color=c, width=0.5)
        ypos = max(bottom + v / 2, k_ * 0.13 * B)  # keep small segments' labels apart
        ax[2].text(0.32, ypos, f"{lab}\n{v} B", fontsize=5.4, va="center", color=P.INK, linespacing=0.95)
        bottom += v
    ax[2].axhline(B, color=P.NAVY, ls="--", lw=1)
    ax[2].text(-0.3, B * 1.02, f"budget {B} B", fontsize=5.8, color=P.NAVY)
    ax[2].set_xlim(-0.35, 1.9)
    ax[2].yaxis.set_major_locator(plt.MaxNLocator(4))
    ax[2].set_ylim(0, B * 1.15)
    ax[2].set_xticks([])
    ax[2].tick_params(labelsize=5.5)
    ax[2].set_title("3  Exact payload bytes", fontsize=6.8, loc="left", color=P.NAVY)
    ax[3].imshow(cr.decoded(), cmap="gray", vmin=0, vmax=255)
    ok = str(rr["correct"]) in ("True", "true", "1")
    ok0 = str(ro["correct"]) in ("True", "true", "1")
    ax[3].set_title("4  Server decodes payload only", fontsize=6.8, loc="left", color=P.NAVY)
    ax[3].set_xlabel(f"MedGemma: “{str(rr['pred'])[:20]}” {'✓' if ok else '✗'}\n(full image: “{str(ro['pred'])[:16]}” {'✓' if ok0 else '✗'})",
                     fontsize=6.2, color=P.BLUE if ok else P.ORANGE)
    for a_ in (ax[0], ax[1], ax[3]):
        a_.set_xticks([])
        a_.set_yticks([])
        a_.grid(False)
    ax[0].set_xlabel(f"Q: {qa.question[:40]}\nGold: {qa.answer}", fontsize=6.2, color=P.INK2)
    fig.suptitle(f"Real SLAKE {split} example ({qa.modality}), budget r = {ratio} of the image's JPEG-q50 size. "
                 f"Answers: logged frozen-MedGemma outputs. Not clinical.", fontsize=6.4, x=0.01, ha="left", y=1.04)
    stem = ART / "figures" / f"fig_pipeline_real_{split}_{method}_r{int(round(ratio * 100))}"
    fig.savefig(f"{stem}.png", dpi=220)
    fig.savefig(f"{stem}.pdf")
    write_json(f"{stem}.json", {"question_id": qa.question_id, "image_id": qa.image_id, "bytes": cr.nbytes, "budget": B,
                                "selection": {str(k): v for k, v in sel.items()}, "pred": rr["pred"], "gold": qa.answer})
    print("wrote", stem)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default=None, help="method for the real-image pipeline figure")
    ap.add_argument("--split", default="test")
    ap.add_argument("--ratio", type=float, default=0.15)
    ap.add_argument("--methods", nargs="+", default=["resize_jpeg", "heuristic_question", "learned_anatomy"])
    ap.add_argument("--results", default=None, help="per-QA CSV (default artifacts/metrics/eval_<split>/per_qa_results.csv)")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--no_title", action="store_true")
    args = ap.parse_args()
    if args.pipeline:
        pipeline_figure(args.split, args.ratio, args.pipeline, args.results)
        return
    v2 = any(mm.startswith("v2_") for mm in args.methods)
    res = pd.read_csv(args.results or ART / "metrics" / f"eval_{args.split}" / "per_qa_results.csv", keep_default_na=False,
                      na_values=[""], dtype={"pred": str, "gold": str})
    sender = get_sender(v2)
    ex = pick_examples(args.split, res, sender.T.vocab)
    P.setup()
    cols = ["original"] + args.methods
    fig, axes = plt.subplots(len(ex), len(cols), figsize=(1.5 * len(cols) + 0.2, 1.72 * len(ex) + 0.35))
    axes = np.atleast_2d(axes)
    log = []
    for r_, (_, row) in enumerate(ex.iterrows()):
        qa = QA.from_row(row)
        st = sender.image_state(qa)
        for c_, meth in enumerate(cols):
            ax = axes[r_, c_]
            if meth == "original":
                rr = res[(res.question_id == qa.question_id) & (res.method == "original")].iloc[0]
                im, nb = st["orig"], None
            else:
                rr = res[(res.question_id == qa.question_id) & (res.method == meth) & (np.isclose(res.budget_ratio, args.ratio))].iloc[0]
                cr, info = sender.encode(qa, meth, args.ratio)
                im = cr.decoded() if cr.feasible else None
                nb = cr.nbytes if cr.feasible else 0
                assert int(nb) == int(rr["bytes"]), (meth, nb, rr["bytes"])  # payload identical to the evaluated one
            if im is None:
                ax.text(0.5, 0.5, "no image fits\n(text only)", ha="center", va="center", fontsize=6, color=P.INK2)
                ax.set_facecolor("#eeeeee")
            else:
                ax.imshow(im, cmap="gray", vmin=0, vmax=255)
                pdir = ART / "figures" / "panels"
                pdir.mkdir(parents=True, exist_ok=True)
                from PIL import Image as _I
                _I.fromarray(im).save(pdir / f"{args.split}_q{qa.question_id}_{meth}_r{int(round(args.ratio * 100))}.png")
                sel = getattr(cr, "params", {}).get("selection", {}) if meth != "original" else {}
                if sel and "base_scale" in cr.params:
                    from med_semcom.region_utils import grid_regions
                    regs = grid_regions(*im.shape, 4, 4)
                    for i in sel:
                        g = regs[int(i)]
                        ax.add_patch(mp.Rectangle((g.x0, g.y0), g.x1 - g.x0, g.y1 - g.y0, fill=False, ec=P.ORANGE, lw=0.9))
            ok = str(rr["correct"]) in ("True", "true", "1")
            pred = str(rr["pred"])[:18]
            head = LABEL.get(meth, meth) + ("" if nb is None else f"\n{nb} B")
            ax.set_title(head, fontsize=6.2, loc="left", color=P.NAVY)
            ax.set_xlabel(f"“{pred}” {'✓' if ok else '✗'}", fontsize=6.2, color=P.BLUE if ok else P.ORANGE)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#cccccc")
            log.append({"question_id": qa.question_id, "method": meth, "bytes": nb, "pred": rr["pred"], "correct": ok})
        axes[r_, 0].set_ylabel(f"{qa.modality}\nQ: {qa.question[:38]}\nGold: {qa.answer[:20]}", fontsize=5.8, color=P.INK2)
    if not args.no_title:
        fig.suptitle(f"Real SLAKE {args.split} images at budget r = {args.ratio} (orange = ROI crops). "
                     f"Answers are the logged frozen-MedGemma outputs. Not clinical.", fontsize=6.4, x=0.01, ha="left")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.04, hspace=0.62, wspace=0.08)
    stem = ART / "figures" / f"fig_gallery_{args.split}_{args.tag}_r{int(round(args.ratio * 100))}{'_notitle' if args.no_title else ''}"
    fig.savefig(f"{stem}.png", dpi=220)
    fig.savefig(f"{stem}.pdf")
    write_json(f"{stem}.json", {"rule": __doc__, "examples": log})
    print("wrote", stem)


if __name__ == "__main__":
    main()
