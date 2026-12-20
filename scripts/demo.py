"""Live demonstration: encode one VQA-RAD question under a byte cap, show the MILP solution and the payload, and
(optionally) ask MedGemma. The logged answer of the locked run is printed next to the live one.

  python scripts/demo.py --qid 100113 --ratio 0.10                 # sender only (CPU, a few seconds)
  python scripts/demo.py --qid 100113 --ratio 0.10 --vlm --gpu 0   # also query MedGemma live
Writes artifacts/demo/<qid>_<ratio>_<method>.png (decoded receiver input).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd

from med_semcom.utils import ART, load_yaml

METHODS = ["resize_jpeg_c", "resize_avif", "learned_anatomy", "learned_anatomy_cf"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", type=int, default=None, help="VQA-RAD question id (default: first one)")
    ap.add_argument("--ratio", type=float, default=0.10)
    ap.add_argument("--vlm", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()

    from PIL import Image
    from run_final import load_qcain, score

    import med_semcom.evaluation_final as ef
    from med_semcom.base_codec import psnr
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
    r = q.iloc[0] if a.qid is None else q[q.question_id == a.qid].iloc[0]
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
    orig = sender.image_state(qa)["orig"]
    print(f"Q{qa.question_id}: {qa.question}   gold: {qa.answer}   image {orig.shape[1]}x{orig.shape[0]}")
    log = pd.read_csv(ART / "metrics/final/vqarad_medgemma/per_qa_results.csv", keep_default_na=False, na_values=[""])
    log = log[(log.question_id == qa.question_id)]
    out = ART / "demo"
    out.mkdir(parents=True, exist_ok=True)
    vlm = None
    if a.vlm:
        from med_semcom.model_backend import PredictionCache
        from med_semcom.vlm_final import HFVLM, format_prompt

        vlm = HFVLM("medgemma", f"cuda:{a.gpu}", cache=PredictionCache(ART / "cache" / "vlm_demo.sqlite"))
    for m in METHODS:
        c = sender.run(qa, m, a.ratio)
        line = f"\n[{m}] cap B = {c.budget} B"
        if not c.feasible:
            print(line + " -> infeasible, text-only answer")
            continue
        p = c.params
        line += f" | payload {c.nbytes} B ({100 * c.nbytes / c.budget:.0f}% of cap) | PSNR {psnr(orig, c.image):.2f} dB"
        print(line)
        if "selection" in p:
            info = [f"MILP status {p.get('status', 'n/a')}"]
            if "objective" in p:
                info.append(f"objective {p['objective']:.4f}")
            if "solve_ms" in p:
                info.append(f"solve {p['solve_ms']:.1f} ms")
            info.append(f"crops {dict(p['selection'])}")
            if "base_scale" in p:
                info.append(f"base x{p['base_scale']:g} q{p['base_quality']}" + (" (refined)" if p.get("filled") else ""))
            print("  " + ", ".join(info))
        assert c.nbytes <= c.budget
        Image.fromarray(c.image).save(out / f"{qa.question_id}_{a.ratio:g}_{m}.png")
        row = log[(log.method == m) & (np.isclose(log.budget_ratio.astype(float), a.ratio))]
        if len(row):
            row = row.iloc[0]
            print(
                f"  logged run: {int(row.bytes)} B, answer '{row.pred}' -> {'correct' if str(row.correct) == 'True' else 'wrong'}"
            )
        if vlm is not None:
            pred = vlm.answer([c.image], [format_prompt(qa.question, "open")])[0]
            print(f"  live MedGemma answer: '{pred}' -> {'correct' if score(pred, r) else 'wrong'}")


if __name__ == "__main__":
    main()
