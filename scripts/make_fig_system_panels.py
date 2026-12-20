"""Image panels for the system figure (Fig. 1), from one real VQA-RAD question run through the final sender.

  python scripts/make_fig_system_panels.py --qid 100351 --ratio 0.10
Writes reports/final/figures/system/{input,utility,payload,received}.png and example.json (question, answer, bytes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from med_semcom.utils import ART, load_yaml

OUT = ROOT / "reports" / "final" / "figures" / "system"
LEVEL_COLOR = {"low": "#2A78D6", "medium": "#E8702A", "high": "#B64342"}
PX = 300  # panel height in pixels


def panel(img, name, grid=None, boxes=None, heat=None):
    """Save one panel at the image's own aspect ratio (height PX pixels), with optional grid, heat map and boxes."""
    h, w = img.shape
    fig = plt.figure(figsize=(w / h, 1), dpi=PX)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="lanczos")
    if heat is not None:
        rows, cols = heat.shape
        hm = np.zeros((h, w))
        for r in range(rows):
            for c in range(cols):
                hm[r * h // rows : (r + 1) * h // rows, c * w // cols : (c + 1) * w // cols] = heat[r, c]
        ax.imshow(hm, cmap="magma", alpha=0.42, vmin=0, vmax=hm.max() if hm.max() > 0 else 1)
    if grid is not None:
        rows, cols = grid
        for r in range(1, rows):
            ax.plot([0, w], [r * h / rows] * 2, color="white", lw=0.4, alpha=0.85)
        for c in range(1, cols):
            ax.plot([c * w / cols] * 2, [0, h], color="white", lw=0.4, alpha=0.85)
    for r, c, lvl in boxes or []:
        rows, cols = grid
        ax.add_patch(plt.Rectangle((c * w / cols, r * h / rows), w / cols, h / rows, fill=False, ec=LEVEL_COLOR[lvl], lw=1.6))
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    ax.axis("off")
    fig.savefig(OUT / f"{name}.png", dpi=PX)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", type=int, default=100351)
    ap.add_argument("--ratio", type=float, default=0.10)
    a = ap.parse_args()

    from run_final import load_qcain

    import med_semcom.evaluation_final as ef
    from med_semcom.dataset import QA
    from med_semcom.evaluation import SenderConfig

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
    sender = ef.FinalSender(scfg, ef.load_tables_all(*tc["grid"]), {"anatomy": load_qcain("qcain_anatomy", cfg["seeds"])})
    q = ef.load_eval_qa("vqarad", cfg["caps"]["vqarad"], seed=cfg["seed"])
    r = q[q.question_id == a.qid].iloc[0]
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
    prim = "learned_anatomy_cf"
    c = sender.run(qa, prim, a.ratio)
    st = sender.image_state(qa)
    ic = st["fam"][c.params["family"]]
    u = sender._utility(qa, ic, "nll")[:, 1:].max(1)
    rows, cols = tc["grid"]
    heat = np.clip(u, 0, None).reshape(rows, cols)
    boxes = [(int(i) // cols, int(i) % cols, lvl) for i, lvl in c.params["selection"].items()]
    OUT.mkdir(parents=True, exist_ok=True)
    panel(st["orig"], "input")
    panel(ic.base_decoded, "utility", grid=(rows, cols), heat=heat)
    panel(c.image, "payload", grid=(rows, cols), boxes=boxes)
    panel(c.image, "received")
    log = pd.read_csv(ART / "metrics/final/vqarad_medgemma/per_qa_results.csv", keep_default_na=False, na_values=[""])
    row = log[(log.question_id == qa.question_id) & (log.method == prim) & np.isclose(log.budget_ratio.astype(float), a.ratio)]
    info = {
        "question_id": qa.question_id,
        "question": qa.question,
        "gold": qa.answer,
        "ratio": a.ratio,
        "cap": c.budget,
        "bytes": c.nbytes,
        "base_scale_initial": ic.base_scale,
        "base_scale": c.params["base_scale"],
        "base_quality": c.params["base_quality"],
        "filled": c.params["filled"],
        "selection": {int(k): v for k, v in c.params["selection"].items()},
        "answer": str(row.pred.iloc[0]) if len(row) else None,
        "correct": str(row.correct.iloc[0]) == "True" if len(row) else None,
        "size": list(st["orig"].shape),
    }
    (OUT / "example.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
