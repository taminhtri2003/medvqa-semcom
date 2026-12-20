"""DEV-only rate profiling of global JPEG and resize+JPEG to choose the predeclared budget grid."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from med_semcom.baselines import global_jpeg, resize_jpeg
from med_semcom.base_codec import png_size
from med_semcom.dataset import eval_subset, load_gray, manifest
from med_semcom.metrics import is_correct
from med_semcom.model_backend import MedGemmaBackend
from med_semcom.utils import ART, write_json
gpu = int(sys.argv[1])
vlm = MedGemmaBackend(device=f"cuda:{gpu}")
dev = eval_subset(manifest(), "dev", max_q_per_image=3, seed=0)
FR = [0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.08]
out = {}
qs = dev.question.tolist()
orig = [load_gray(p) for p in dev.image_path]
pred = vlm.answer(orig, qs)
out["original"] = float(np.mean([is_correct(p, g, t) for p, g, t in zip(pred, dev.answer, dev.answer_type)]))
for name, fn in (("jpeg", global_jpeg), ("resize", resize_jpeg)):
    for f in FR:
        ims, idx, nb = [], [], []
        for i, a in enumerate(orig):
            cr = fn(a, int(f * png_size(a)))
            if cr.feasible:
                ims.append(cr.decoded()); idx.append(i); nb.append(cr.nbytes)
        pr = vlm.answer(ims, [qs[i] for i in idx])
        c = [is_correct(p, dev.answer[i], dev.answer_type[i]) for p, i in zip(pr, idx)]
        out[f"{name}@{f}"] = {"feasible": len(idx), "acc_feasible": float(np.mean(c)) if c else None,
                              "acc_all(infeasible=wrong)": float(np.sum(c) / len(orig)), "mean_bytes": float(np.mean(nb)) if nb else None}
        print(name, f, out[f"{name}@{f}"], flush=True)
out["n_qa"] = len(dev); out["n_images"] = int(dev.image_id.nunique()); out["resources"] = vlm.resources()
write_json(ART / "metrics" / "dev_budget_profile.json", out)
