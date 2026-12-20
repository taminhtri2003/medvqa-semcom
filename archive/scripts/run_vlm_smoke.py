"""Phase 2 smoke: MedGemma on original vs compressed reconstructions (DEV split only), plus
a teacher-forcing tokenization check and NLL sanity values. Writes artifacts/metrics/vlm_smoke.json."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from med_semcom.baselines import global_jpeg, resize_jpeg  # noqa: E402
from med_semcom.dataset import eval_subset, load_gray, manifest  # noqa: E402
from med_semcom.metrics import is_correct  # noqa: E402
from med_semcom.model_backend import MedGemmaBackend  # noqa: E402
from med_semcom.utils import ART, env_info, pick_free_gpus, write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=24)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    gpu = args.gpu if args.gpu is not None else pick_free_gpus(1)[0]
    vlm = MedGemmaBackend(device=f"cuda:{gpu}")
    m = manifest()
    dev = eval_subset(m, "dev", max_q_per_image=3, seed=0)
    imgs = sorted(dev.image_id.unique())[: args.n_images]
    dev = dev[dev.image_id.isin(imgs)].reset_index(drop=True)
    res = {"env": env_info(), "gpu": gpu, "n_qa": len(dev), "n_images": len(imgs),
           "boundary_ok": vlm.check_tokenization_boundary("Is this a CT image?", "Yes")}
    conds: dict[str, list] = {}
    for _, r in dev.iterrows():
        a = load_gray(r.image_path)
        conds.setdefault("original", []).append(a)
        for frac in (0.01, 0.02, 0.04):
            from med_semcom.base_codec import png_size

            B = int(frac * png_size(a))
            for name, fn in (("jpeg", global_jpeg), ("resize", resize_jpeg)):
                cr = fn(a, B)
                conds.setdefault(f"{name}@{frac}", []).append(cr.decoded() if cr.feasible else None)
    t0 = time.time()
    qs = dev.question.tolist()
    summary = {}
    examples = []
    for name, ims in conds.items():
        ok = [i for i, im in enumerate(ims) if im is not None]
        preds = vlm.answer([ims[i] for i in ok], [qs[i] for i in ok])
        corr = [is_correct(p, dev.answer[i], dev.answer_type[i]) for p, i in zip(preds, ok)]
        summary[name] = {"n_feasible": len(ok), "acc": sum(corr) / max(1, len(ok))}
        if name == "original":
            examples = [{"qid": int(dev.question_id[i]), "q": qs[i], "gold": dev.answer[i], "pred": p}
                        for p, i in zip(preds[:12], ok[:12])]
    txt = vlm.answer([None] * len(qs), qs)
    summary["text_only"] = {"n_feasible": len(qs), "acc": sum(is_correct(p, g, t) for p, g, t in zip(txt, dev.answer, dev.answer_type)) / len(qs)}
    nll_full = vlm.answer_nll(conds["original"], qs, dev.answer.tolist())
    res.update(summary=summary, examples=examples, wall_s=time.time() - t0, resources=vlm.resources(),
               nll_original_mean=float(sum(nll_full) / len(nll_full)), nll_first5=nll_full[:5],
               note="DEV split only; budgets = fraction of per-image lossless PNG bytes")
    write_json(ART / "metrics" / "vlm_smoke.json", res)
    print(summary, res["boundary_ok"], res["resources"])


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
