"""Export REAL assets for the report/slide diagrams (Figures 1-3) to artifacts/figures/assets/.

Deployed example: the first rule-selected TEST example of scripts/make_real_figures.py (smallest question_id among
CT questions that mention an organ of the localizer vocabulary), budget r = 0.30. The payload is re-encoded by the
deployed sender and its byte count is asserted equal to the logged evaluation CSV; answers are read from that CSV.
Training example (teacher labels): same rule applied to TRAIN questions present in the teacher-label table.
No new VLM calls; nothing here is used by any deployed policy.
  python scripts/export_figure_assets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from make_real_figures import get_sender, pick_examples  # noqa: E402
from med_semcom.baselines import choose_base  # noqa: E402
from med_semcom.dataset import QA, manifest, question_label_mentions  # noqa: E402
from med_semcom.learned_importance import mention_vector  # noqa: E402
from med_semcom.roi_codec import ACTIONS, FIXED_OVERHEAD, HEADER_SIZE, CRC_SIZE, PATCH_RECORD  # noqa: E402
from med_semcom.region_utils import grid_regions  # noqa: E402
from med_semcom.utils import ART, write_json  # noqa: E402

OUT = ART / "figures" / "assets"
RATIO = 0.30
SHOW = ("original", "text_only", "resize_jpeg", "global_jpeg", "heuristic_question", "learned_anatomy")


def save(a: np.ndarray, name: str) -> str:
    Image.fromarray(np.asarray(a, np.uint8)).save(OUT / name)
    return name


def logged(res: pd.DataFrame, qid: int, meth: str, ratio: float | None) -> dict:
    r = res[(res.question_id == qid) & (res.method == meth)]
    if ratio is not None and meth not in ("original", "text_only"):
        r = r[np.isclose(r.budget_ratio, ratio)]
    r = r.iloc[0]
    return {"pred": str(r["pred"]), "correct": str(r["correct"]) in ("True", "true", "1"),
            "bytes": None if pd.isna(r.get("bytes")) else int(r["bytes"])}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(ART / "metrics" / "eval_test" / "per_qa_results.csv", keep_default_na=False, na_values=[""],
                      dtype={"pred": str, "gold": str})
    sender = get_sender(False)
    T = sender.T
    row = pick_examples("test", res, T.vocab).iloc[0]
    qa = QA.from_row(row)
    st = sender.image_state(qa)
    B = sender.budget(qa, RATIO)
    cr, info = sender.encode(qa, "learned_anatomy", RATIO)
    lg = {m: logged(res, qa.question_id, m, RATIO) for m in SHOW}
    assert int(cr.nbytes) == lg["learned_anatomy"]["bytes"], (cr.nbytes, lg["learned_anatomy"])
    ic = choose_base(st["fam"], B, sender.cfg.alpha)
    assert (ic.base_scale, ic.base_quality) == (cr.params["base_scale"], cr.params["base_quality"])
    u = sender.learned_utility(qa, ic, "anatomy")  # (16, 4), col 0 = none
    C = ic.cost_matrix()  # exact bytes incl. 6-B record; col 0 = 0
    ii = T.img_index[qa.image_id]
    lab = question_label_mentions(qa.question, T.vocab)
    mv = mention_vector(qa.question, T.vocab)
    occ = T.occ[ii][:, np.flatnonzero(mv)].max(1) if mv.any() else T.occ[ii].max(1)
    sel = {int(k): v for k, v in cr.params["selection"].items()}
    rj, _ = sender.encode(qa, "resize_jpeg", RATIO)
    assert int(rj.nbytes) == lg["resize_jpeg"]["bytes"]
    H, W = st["orig"].shape
    files = {"orig": save(st["orig"], "ex_orig.png"), "base": save(ic.base_decoded, "ex_base_decoded.png"),
             "recon": save(cr.decoded(), "ex_recon.png"), "resize": save(rj.decoded(), "ex_resize_jpeg.png")}
    small = Image.fromarray(st["orig"]).resize((max(1, round(W / ic.base_scale)), max(1, round(H / ic.base_scale))),
                                               Image.BILINEAR)
    files["base_small"] = save(np.asarray(small), "ex_base_small_lowres.png")  # visual only: base layer resolution
    crops = {}
    for i, a in sel.items():
        c = ic.cands[(i, a)]
        crops[str(i)] = {"action": a, "bytes": int(c.cost), "file": save(c.decoded, f"ex_crop_r{i}_{a}.png"),
                         "box": [int(c.region.x0), int(c.region.y0), int(c.region.x1), int(c.region.y1)]}
    i0 = min(sel)  # first selected region (index order): shows the three actions' real decoded crops and bytes
    region_actions = {a: {"bytes": int(ic.cands[(i0, a)].cost), "file": save(ic.cands[(i0, a)].decoded, f"ex_r{i0}_{a}.png"),
                          "q": list(sender.cfg.action_quality[a])} for a in ACTIONS[1:]}
    region_actions["none"] = {"file": save(ic.base_decoded[ic.regions[i0].y0:ic.regions[i0].y1, ic.regions[i0].x0:ic.regions[i0].x1],
                                           f"ex_r{i0}_none.png"), "bytes": 0}
    regions = [[int(r.x0), int(r.y0), int(r.x1), int(r.y1)] for r in ic.regions]
    ex = {"question_id": qa.question_id, "image_id": qa.image_id, "modality": qa.modality, "question": qa.question,
          "gold": qa.answer, "answer_type": qa.answer_type, "ratio": RATIO, "budget": int(B), "ref_bytes": int(st["ref_bytes"]),
          "H": int(H), "W": int(W), "base_scale": ic.base_scale, "base_quality": ic.base_quality,
          "base_bytes": int(len(ic.base_stream)), "header_bytes": HEADER_SIZE, "crc_bytes": CRC_SIZE,
          "fixed_overhead": FIXED_OVERHEAD, "record_bytes": PATCH_RECORD, "payload_bytes": int(cr.nbytes),
          "selection": {str(k): v for k, v in sel.items()}, "crops": crops, "demo_region": i0,
          "region_actions": region_actions, "regions": regions,
          "actions": list(ACTIONS), "utility": np.round(u, 4).tolist(), "cost": C.astype(int).tolist(),
          "occupancy_mentioned": np.round(occ, 4).tolist(), "mentioned_labels": lab,
          "action_quality": {k: list(v) for k, v in sender.cfg.action_quality.items()},
          "logged": lg, "resize_bytes": int(rj.nbytes), "files": files}
    # ---- training example with real teacher labels (TRAIN split only)
    tl = pd.read_parquet(ART / "teacher_labels" / "teacher_labels.parquet")
    tl = tl[tl.split == "train"]
    m = manifest()
    m = m[m.question_id.isin(tl.question_id.unique()) & (m.modality == "CT")].sort_values("question_id")
    m = m[[len(question_label_mentions(q, T.vocab)) > 0 for q in m.question]]
    tr = QA.from_row(m.iloc[0])
    t = tl[(tl.question_id == tr.question_id) & (tl.base_scale == tl.base_scale.max())]
    dmap = t.groupby("region").delta.max().reindex(range(16)).to_numpy()
    tst = sender.image_state(tr)
    ex["train"] = {"question_id": tr.question_id, "image_id": tr.image_id, "question": tr.question, "gold": tr.answer,
                   "base_scale": float(t.base_scale.iloc[0]), "base_quality": int(t.base_quality.iloc[0]),
                   "delta_max_over_actions": np.round(dmap, 4).tolist(), "n_rows": int(len(t)),
                   "file": save(tst["orig"], "train_orig.png"),
                   "regions": [[int(r.x0), int(r.y0), int(r.x1), int(r.y1)] for r in grid_regions(*tst["orig"].shape, 4, 4)],
                   "H": int(tst["orig"].shape[0]), "W": int(tst["orig"].shape[1])}
    write_json(OUT / "example.json", ex)
    print({k: ex[k] for k in ("question_id", "question", "gold", "budget", "payload_bytes", "base_bytes", "selection")})
    print("logged:", lg)
    print("train:", ex["train"]["question_id"], ex["train"]["question"], ex["train"]["gold"])


if __name__ == "__main__":
    main()
