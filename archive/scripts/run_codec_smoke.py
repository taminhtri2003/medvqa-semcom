"""Phase 1 interim check: real SLAKE images (TRAIN/DEV split only), encode -> serialize -> decode at
3 budgets, MILP vs greedy vs brute-force-checkable sizes, exact byte accounting. No VLM involved.

Writes artifacts/metrics/codec_smoke.csv, codec_smoke_summary.json and an example figure."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from med_semcom.base_codec import png_size, psnr, ssim  # noqa: E402
from med_semcom.baselines import choose_base, global_jpeg, resize_jpeg, roi_allocate  # noqa: E402
from med_semcom.dataset import load_gray, manifest  # noqa: E402
from med_semcom.optimization import solve_bruteforce, solve_milp  # noqa: E402
from med_semcom.relevance import heuristic_utility  # noqa: E402
from med_semcom.roi_codec import build_candidates, decode_payload, encode_global  # noqa: E402
from med_semcom.utils import ART, env_info, sha256_bytes, write_json  # noqa: E402

SEED = 0
BUDGET_FRACS = (0.15, 0.30, 0.45)  # fraction of per-image global-JPEG(q=50) bytes (protocol budget unit)
BASES = [(8, 40), (4, 40)]
ALPHA = 0.6
BASE = (4, 40)


def main() -> None:
    m = manifest()
    pool = m[m.split.isin(["train", "dev"])].groupby("image_id").agg(p=("image_path", "first"), mod=("modality", "first"))
    imgs = pool.sample(12, random_state=SEED)
    rows = []
    for iid, r in imgs.iterrows():
        a = load_gray(r.p)
        ref = len(encode_global(a, 1, 50))
        t0 = time.perf_counter()
        fam = {b: build_candidates(a, 4, 4, *b) for b in BASES}
        t_cand = time.perf_counter() - t0
        for f in BUDGET_FRACS:
            B = int(f * ref)
            ic = choose_base(fam, B, ALPHA)
            u = heuristic_utility(ic)  # question-agnostic distortion-gain surrogate (no labels)
            for method, fn in (("global_jpeg", global_jpeg), ("resize_jpeg", resize_jpeg)):
                cr = fn(a, B)
                rows.append(dict(image_id=iid, modality=r["mod"], H=a.shape[0], budget_frac=f, budget=B, method=method,
                                 feasible=cr.feasible, bytes=cr.nbytes, n_enh=0, objective=np.nan, status="n/a",
                                 solve_ms=np.nan, psnr=psnr(a, cr.decoded()) if cr.feasible else np.nan,
                                 ssim=ssim(a, cr.decoded()) if cr.feasible else np.nan, params=str(cr.params)))
            for solver in ("milp", "greedy"):
                t1 = time.perf_counter()
                cr = roi_allocate(ic, u, B, solver, method=f"roi_distortion_{solver}")
                enc_ms = (time.perf_counter() - t1) * 1e3
                if cr.feasible:
                    t2 = time.perf_counter()
                    dec = decode_payload(cr.payload)
                    dec_ms = (time.perf_counter() - t2) * 1e3
                rows.append(dict(image_id=iid, modality=r["mod"], H=a.shape[0], budget_frac=f, budget=B, method=cr.method,
                                 feasible=cr.feasible, bytes=cr.nbytes, n_enh=cr.params.get("n_enhanced", 0),
                                 objective=cr.params.get("objective", np.nan), status=cr.params.get("status"),
                                 solve_ms=1e3 * cr.params.get("solve_time_s", np.nan), alloc_serialize_ms=enc_ms,
                                 decode_ms=dec_ms if cr.feasible else np.nan, cand_ms=t_cand * 1e3,
                                 psnr=psnr(a, dec.image) if cr.feasible else np.nan,
                                 ssim=ssim(a, dec.image) if cr.feasible else np.nan,
                                 payload_sha256=sha256_bytes(cr.payload)[:16] if cr.feasible else "",
                                 base_bytes=len(ic.base_stream)))
    df = pd.DataFrame(rows)
    df["within_budget"] = (~df.feasible) | (df.bytes <= df.budget)
    out = ART / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "codec_smoke.csv", index=False)

    # MILP optimality check on reduced real instances (6 regions x 4 actions = 4096 combos)
    bf = []
    for iid, r in imgs.head(6).iterrows():
        ic = build_candidates(load_gray(r.p), 4, 4, *BASE)
        u, c = heuristic_utility(ic)[:6], ic.cost_matrix()[:6]
        B = ic.fixed_cost + 0.4 * c[:, -1].sum()
        mm, bb = solve_milp(u, c, ic.fixed_cost, B), solve_bruteforce(u, c, ic.fixed_cost, B)
        bf.append(dict(image_id=iid, milp_obj=mm.objective, brute_obj=bb.objective, abs_diff=abs(mm.objective - bb.objective)))
    summ = (df.groupby(["budget_frac", "method"]).agg(n=("feasible", "size"), feasible=("feasible", "sum"),
            mean_budget=("budget", "mean"), mean_bytes=("bytes", lambda s: s[s > 0].mean()),
            mean_n_enh=("n_enh", "mean"), mean_obj=("objective", "mean"), mean_psnr=("psnr", "mean"),
            mean_solve_ms=("solve_ms", "mean")).reset_index())
    summ.to_csv(out / "codec_smoke_summary.csv", index=False)
    write_json(out / "codec_smoke_summary.json", {
        "env": env_info(), "seed": SEED, "bases": BASES, "alpha": ALPHA, "budget_unit": "bytes of global JPEG q50", "grid": [4, 4], "budget_fracs": BUDGET_FRACS,
        "n_images": len(imgs), "image_ids": [int(i) for i in imgs.index], "splits_used": ["train", "dev"],
        "budget_violations": int((~df.within_budget).sum()), "n_payloads": int(df.feasible.sum()),
        "milp_statuses": df[df.method.str.contains("milp")].status.value_counts().to_dict(),
        "milp_vs_bruteforce": bf, "utility": "question-agnostic distortion gain (surrogate, no VLM)",
    })
    pd.set_option("display.width", 200)
    print(summ.round(2).to_string())
    print("violations", int((~df.within_budget).sum()), "bf max diff", max(b["abs_diff"] for b in bf))


if __name__ == "__main__":
    main()
