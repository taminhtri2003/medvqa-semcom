"""Sender policies of the study: the QCAIN baseline, BRACE and its variants, and the single-stream codecs.

BRACE adds three components to the QCAIN baseline. All run at the sender without querying the VLM:
  compact container (MQ v2): the receiver rebuilds JPEG headers, so the base and each crop cost about 150 B less.
  base refinement: after the MILP fixes the crops, the leftover bytes re-code the base layer at the
     highest-PSNR (scale, quality) that still fits (scale never coarser than the chosen base).
  accuracy-aware target (BRACE-Acc): QCAIN trained on the change in soft first-token correctness
     sigma(m_iq) - sigma(m_base) instead of the reference-answer NLL drop.
Single-stream codecs: resize + {compact JPEG, WebP, AVIF, JPEG 2000, mbt2018 neural codec}, and the
prompt-guided prefilter of Azizian & Bajic (2026) in front of compact JPEG.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from .base_codec import downscaled_size, psnr, resize
from .codecs_ext import NeuralCodec, best_single_stream, reconstruct
from .compact_codec import FIXED_OVERHEAD2, compact_encode, compact_family, decode_payload_v2, encode_payload_v2
from .dataset import QA, eval_subset, manifest
from .evaluation import Sender
from .learned_importance import ACTIONS, FeatureTables, assemble, mention_vector
from .optimization import choice_to_selection, solve_greedy, solve_milp
from .pgp import prefilter
from .relevance import distortion_gain
from .utils import ART

SINGLE = {"resize_jpeg_c": "jpeg_c", "resize_webp": "webp", "resize_avif": "avif_c", "resize_j2k": "j2k_c", "resize_mbt": "mbt"}
FILL_SCALES = [8.0, 6.0, 4.0, 3.0, 2.0, 1.5, 1.0]
FILL_Q = list(range(40, 96, 5))
ROI_FINAL = {  # method -> (utility kind, fill-up, solver)
    "heuristic_question_c": ("heuristic", False, "milp"),
    "heuristic_question_cf": ("heuristic", True, "milp"),
    "learned_anatomy_c": ("nll", False, "milp"),
    "learned_anatomy_cf": ("nll", True, "milp"),
    "learned_acc_c": ("acc", False, "milp"),
    "learned_acc_cf": ("acc", True, "milp"),
    "learned_acc_cf_greedy": ("acc", True, "greedy"),
}


@dataclass
class Coded:
    method: str
    budget: int
    feasible: bool
    nbytes: int = 0
    image: np.ndarray | None = None
    params: dict = field(default_factory=dict)


# data
def load_eval_qa(dataset: str, cap: int | None, seed: int = 0) -> pd.DataFrame:
    """Unified QA table. dataset in {slake_dev, slake_test, vqarad, omni}."""
    if dataset.startswith("slake"):
        m = manifest()
        s = eval_subset(m, dataset.split("_")[1], max_q_per_image=cap, seed=seed)
        s = s.assign(dataset="slake", options="", prompt_kind="open")
        return s
    ext = pd.read_csv(ART / "external_manifest.csv", keep_default_na=False, dtype={"answer": str, "question": str})
    s = ext[ext.dataset == dataset].copy()
    if cap:
        rng = np.random.default_rng(seed)
        s = s.assign(_r=rng.random(len(s)))
        s["_k"] = s.groupby("image_id")["_r"].rank(method="first")
        s = s[s._k <= cap].drop(columns=["_r", "_k"])
    return s.sort_values(["image_id", "question_id"]).reset_index(drop=True)


def load_tables_all(rows: int = 4, cols: int = 4) -> FeatureTables:
    """SLAKE + external feature tables in one lookup (frozen BiomedCLIP features, localizer occupancy)."""
    from .utils import read_json

    F = ART / "features"
    f, fe = np.load(F / f"image_feats_{rows}x{cols}.npz"), np.load(F / f"ext_image_feats_{rows}x{cols}.npz")
    t, te = np.load(F / "question_feats.npz"), np.load(F / "ext_question_feats.npz")
    o, oe = np.load(F / f"pred_occupancy_{rows}x{cols}.npz"), np.load(F / f"ext_pred_occupancy_{rows}x{cols}.npz")
    assert list(o["image_ids"]) == list(f["image_ids"]) and list(oe["image_ids"]) == list(fe["image_ids"])
    ids = np.concatenate([f["image_ids"], fe["image_ids"]])
    qids = np.concatenate([t["question_ids"], te["question_ids"]])
    loc = read_json(ART / "metrics" / f"localizer_{rows}x{cols}.json")
    return FeatureTables(
        np.concatenate([f["region"], fe["region"]]),
        np.concatenate([f["global"], fe["global"]]),
        np.concatenate([t["emb"], te["emb"]]),
        np.concatenate([o["occ"], oe["occ"]]),
        {int(i): k for k, i in enumerate(ids)},
        {int(q): k for k, q in enumerate(qids)},
        loc["vocab"],
    )


# sender
class FinalSender(Sender):
    def __init__(
        self,
        cfg,
        tables,
        models: dict,
        acc_models: list | None = None,
        neural: NeuralCodec | None = None,
        pgp_tiles=None,
        pgp_text=None,
    ):
        super().__init__(cfg, tables, models)
        self.acc_models = acc_models or []
        self.neural = neural
        self.pgp_tiles = pgp_tiles
        self.pgp_text = pgp_text
        self._cur = None  # per-image caches (images are processed in order)

    def _img(self, qa: QA) -> dict:
        if self._cur is None or self._cur["id"] != qa.image_id:
            st = self.image_state(qa)
            self._cur = {
                "id": qa.image_id,
                "fam_c": {k: compact_family(ic, self.cfg.action_quality) for k, ic in st["fam"].items()},
                "fill": {},
                "ss": {},
                "ss_choice": {},
            }
        return self._cur

    # utilities
    def _utility(self, qa: QA, ic, kind: str, question=None) -> np.ndarray:
        if kind == "heuristic":
            return distortion_gain(ic) * self._q_rel(qa)[:, None]
        if kind == "nll":
            return self.learned_utility(qa, ic, "anatomy")
        if kind == "acc":
            return self._learned(qa, ic, self.acc_models, "anatomy")
        raise ValueError(kind)

    def _learned(self, qa, ic, models, feat_variant) -> np.ndarray:
        n = len(ic.regions)
        keys = [(i, a) for i in range(n) for a in ACTIONS]
        bidx = [tuple(b) for b in self.cfg.bases].index((ic.base_scale, ic.base_quality))
        rows = {
            "image_id": np.full(len(keys), qa.image_id),
            "question_id": np.full(len(keys), qa.question_id),
            "region": np.array([k[0] for k in keys]),
            "action_idx": np.array([ACTIONS.index(k[1]) for k in keys]),
            "base_idx": np.full(len(keys), bidx),
            "cost": np.array([ic.cands[k].cost for k in keys], float),
            "mse_base": np.array([ic.base_mse[k[0]] for k in keys]),
            "mse_action": np.array([ic.cands[k].mse_orig for k in keys]),
            "area_frac": np.array([ic.cands[k].region.area / ic.original.size for k in keys]),
            "region_row": np.array([ic.cands[k].region.row for k in keys]),
            "region_col": np.array([ic.cands[k].region.col for k in keys]),
        }
        mv = np.repeat(mention_vector(qa.question, self.T.vocab)[None], len(keys), 0)
        bt = {k: torch.as_tensor(np.ascontiguousarray(v)) for k, v in assemble(rows, self.T, mv, feat_variant).items()}
        with torch.no_grad():
            pred = np.mean([m(bt).numpy() for m in models], 0)
        u = np.zeros((n, len(ACTIONS) + 1))
        u[:, 1:] = pred.reshape(n, len(ACTIONS))
        return u

    # ROI in the compact container
    def roi_compact(self, qa: QA, B: int, method: str) -> Coded:
        kind, fill, solver = ROI_FINAL[method]
        st, cur = self.image_state(qa), self._img(qa)
        fam, famc = st["fam"], cur["fam_c"]
        # same base rule as the QCAIN baseline, with the fixed costs of the compact container
        items = list(fam.keys())
        ok = [k for k in items if famc[k].fixed_cost <= self.cfg.alpha * B]
        if ok:
            bk = max(ok, key=lambda k: (psnr(fam[k].original, fam[k].base_decoded), -famc[k].fixed_cost))
        else:
            fit = [k for k in items if famc[k].fixed_cost <= B]
            if not fit:
                return Coded(method, B, False, params={"status": "no_base_fits"})
            bk = min(fit, key=lambda k: famc[k].fixed_cost)
        ic, cc = fam[bk], famc[bk]
        t0 = time.perf_counter()
        u = self._utility(qa, ic, kind)
        util_ms = 1e3 * (time.perf_counter() - t0)
        c = cc.cost_matrix()
        alloc = (solve_milp if solver == "milp" else solve_greedy)(u, c, cc.fixed_cost, B)
        if not alloc.feasible:
            return Coded(method, B, False, params={"status": alloc.status})
        sel = choice_to_selection(alloc.choice, ic.actions())
        crop_bytes = sum(cc.cost((i, a)) for i, a in sel.items())
        base = None
        base_psnr0 = psnr(ic.original, ic.base_decoded)
        if fill:
            avail = B - FIXED_OVERHEAD2 - crop_bytes
            best = None
            for sc in FILL_SCALES:
                if sc > ic.base_scale:
                    continue
                for q in FILL_Q:
                    k = (sc, q)
                    if k not in cur["fill"]:
                        cur["fill"][k] = self._base_point(ic.original, sc, q)
                    s, ps = cur["fill"][k]
                    if len(s) <= avail and ps > base_psnr0 + 1e-9 and (best is None or ps > best[1]):
                        best = (k, ps, s)
            if best is not None:
                base = (best[0][0], best[0][1], best[2])
        payload = encode_payload_v2(cc, sel, base)
        assert len(payload) <= B
        img = decode_payload_v2(payload, self.cfg.action_quality)
        return Coded(
            method,
            B,
            True,
            len(payload),
            img,
            {
                "n_enhanced": len(sel),
                "selection": sel,
                "base_scale": base[0] if base else ic.base_scale,
                "base_quality": base[1] if base else ic.base_quality,
                "base_bytes": len(base[2]) if base else len(cc.base_stream),
                "filled": base is not None,
                "family": bk,
                "solve_ms": 1e3 * alloc.solve_time_s,
                "util_ms": util_ms,
                "objective": alloc.objective,
                "status": alloc.status,
            },
        )

    def _base_point(self, orig, sc, q):
        h, w = orig.shape
        sh, sw = downscaled_size(h, w, sc)
        s, full = compact_encode(resize(orig, sh, sw), q)
        from .base_codec import jpeg_decode

        return s, psnr(orig, resize(jpeg_decode(full), h, w))

    # single streams
    def single(self, qa: QA, B: int, method: str) -> Coded:
        cur = self._img(qa)
        orig = self.image_state(qa)["orig"]
        if method == "pgp_jpeg_c":
            filt = prefilter(orig, self.pgp_tiles[str(qa.image_id)], self.pgp_text[qa.question_id])
            ch = best_single_stream(filt, B, "jpeg_c")
            if ch is None:
                return Coded(method, B, False, params={"status": "no_point_fits"})
            img, nb = reconstruct(filt, ch)
            return Coded(method, B, True, nb, img, {**ch, "psnr_vs_original": psnr(orig, img)})
        codec = SINGLE[method]
        key = (codec, B)
        if key not in cur["ss_choice"]:
            ch = best_single_stream(orig, B, codec, self.neural, cache=cur["ss"])
            cur["ss_choice"][key] = (ch, None if ch is None else reconstruct(orig, ch, self.neural))
        ch, rec = cur["ss_choice"][key]
        if ch is None:
            return Coded(method, B, False, params={"status": "no_point_fits"})
        return Coded(method, B, True, rec[1], rec[0], dict(ch))

    # QCAIN baseline and the other methods that use the standard container
    def standard(self, qa: QA, B_ratio: float, method: str) -> Coded:
        cr, info = self.encode(qa, method, B_ratio)
        if not cr.feasible:
            return Coded(method, info["budget_bytes"], False, params=dict(cr.params))
        p = dict(cr.params)
        return Coded(method, info["budget_bytes"], True, cr.nbytes, cr.decoded(), p)

    def run(self, qa: QA, method: str, ratio: float) -> Coded:
        B = self.budget(qa, ratio)
        if method in ROI_FINAL:
            return self.roi_compact(qa, B, method)
        if method in SINGLE or method == "pgp_jpeg_c":
            return self.single(qa, B, method)
        return self.standard(qa, ratio, method)
