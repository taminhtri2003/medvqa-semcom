"""v2 sender policies (P1-P6). All sender inputs are client pixels + question; no labels at deployment.

v2_joint        P1 joint base/ROI MILP (resize+JPEG options included) + P2 calibrated, uncertainty-penalised
                utilities + P3 learned redundancy terms; v1 QCAIN ensemble.
v2_joint_noint  P1 + P2 with the best ADDITIVE set-level shrink (no interaction terms) -> ablation of P3
v2_joint_plain  P1 only (raw ensemble mean, no calibration/penalty)     -> ablation of P2
v2_dfl          P4 only: decision-focused QCAIN ensemble in the v1 pipeline (v1 base rule + MILP)
v2_full         P1 + P2 + P3 + P4 (joint MILP with the decision-focused ensemble)
v2_prefilter    P5 single-bitstream region-adaptive JPEG (no per-crop headers), v1 QCAIN (P2-adjusted)
v2_warp         P6 question-conditioned separable warp + one JPEG (same scale as resize+JPEG), v1 QCAIN
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .base_codec import psnr
from .baselines import _max_quality_fitting, RESIZE_SCALES, CodedResult, choose_base, roi_allocate
from .dataset import QA
from .evaluation import Sender
from .joint_opt import Option, solve_joint
from .learned_importance import ACTIONS, assemble, mention_vector
from .optimization import choice_to_selection
from .prefilter_codec import encode_prefilter, prepare
from .roi_codec import decode_payload, encode_global, encode_payload, predicted_size
from .v2_models import base_desc, pair_weights
from .warp_codec import decode_warp, densities, fit_quality, warped

V2_TAGS = {"v2_joint": "V2_P1P2P3", "v2_joint_noint": "V2_P1P2", "v2_joint_plain": "V2_P1", "v2_dfl": "V2_P4",
           "v2_full": "V2_P1P2P3P4", "v2_prefilter": "V2_P5", "v2_warp": "V2_P6"}


@dataclass
class V2Params:
    rho_v1: float
    kappa_v1: float
    rho_dfl: float
    kappa_dfl: float
    lam: float
    g_adj: float
    g_any: float
    warp_beta: float = 0.6
    alpha: float = 0.6
    lam_add: float = 1.0  # best purely additive shrink (no interaction terms), fitted on train sets


class WarpResult(CodedResult):
    def decoded(self) -> np.ndarray:
        return decode_warp(self.payload)


class SenderV2(Sender):
    def __init__(self, cfg, tables, models, dfl_models, base_heads, p: V2Params):
        super().__init__(cfg, tables, models)
        self.dfl = dfl_models
        self.heads = base_heads
        self.p = p
        self._resize_opts: dict = {}
        self._pf: dict = {}

    # ---------------------------------------------------------------- learned statistics
    def stats(self, qa: QA, ic, models) -> tuple[np.ndarray, np.ndarray]:
        key = (qa.question_id, ic.base_scale, ic.base_quality, id(models))
        if not hasattr(self, "_stats"):
            self._stats = {}
        if key not in self._stats:
            if len(self._stats) > 4096:
                self._stats.clear()
            self._stats[key] = self._stats_impl(qa, ic, models)
        return self._stats[key]

    def _stats_impl(self, qa: QA, ic, models) -> tuple[np.ndarray, np.ndarray]:
        n = len(ic.regions)
        keys = [(i, a) for i in range(n) for a in ACTIONS]
        bidx = [tuple(b) for b in self.cfg.bases].index((ic.base_scale, ic.base_quality))
        rows = {"image_id": np.full(len(keys), qa.image_id), "question_id": np.full(len(keys), qa.question_id),
                "region": np.array([k[0] for k in keys]), "action_idx": np.array([ACTIONS.index(k[1]) for k in keys]),
                "base_idx": np.full(len(keys), bidx), "cost": np.array([ic.cands[k].cost for k in keys], float),
                "mse_base": np.array([ic.base_mse[k[0]] for k in keys]), "mse_action": np.array([ic.cands[k].mse_orig for k in keys]),
                "area_frac": np.array([ic.cands[k].region.area / ic.original.size for k in keys]),
                "region_row": np.array([ic.cands[k].region.row for k in keys]),
                "region_col": np.array([ic.cands[k].region.col for k in keys])}
        mv = np.repeat(mention_vector(qa.question, self.T.vocab)[None], len(keys), 0)
        b = assemble(rows, self.T, mv, "anatomy")
        bt = {k: torch.as_tensor(np.ascontiguousarray(v)) for k, v in b.items()}
        with torch.no_grad():
            P = np.stack([m(bt).numpy() for m in models]) / self.cfg.target_scale
        return P.mean(0).reshape(n, 3), P.std(0).reshape(n, 3)

    def adjusted(self, qa, ic, which: str, calibrate: bool = True) -> tuple[np.ndarray, np.ndarray]:
        models = self.models["anatomy"] if which == "v1" else self.dfl
        mu, sd = self.stats(qa, ic, models)
        if calibrate:
            rho, kappa = (self.p.rho_v1, self.p.kappa_v1) if which == "v1" else (self.p.rho_dfl, self.p.kappa_dfl)
            a = rho * (mu - kappa * sd)
        else:
            a = mu
        U = np.zeros((len(ic.regions), 4))
        U[:, 1:] = a
        return U, a.max(1)

    def base_value(self, qa: QA, desc: np.ndarray) -> np.ndarray:
        ii, qi = self.T.img_index[qa.image_id], self.T.q_index[qa.question_id]
        g = torch.as_tensor(np.repeat(self.T.glob[ii][None], len(desc), 0).astype(np.float32))
        t = torch.as_tensor(np.repeat(self.T.text[qi][None], len(desc), 0).astype(np.float32))
        with torch.no_grad():
            d = np.mean([h(g, t, torch.as_tensor(desc)).numpy() for h in self.heads], 0)
        return d  # predicted L_b - L_(8,40)  (lower = better)

    def resize_options(self, qa: QA, B: int) -> list:
        key = (qa.image_id, B)
        if key not in self._resize_opts:
            if len(self._resize_opts) > 512:
                self._resize_opts.clear()
            orig = self.image_state(qa)["orig"]
            opts = []
            for s in RESIZE_SCALES:
                r = _max_quality_fitting(orig, s, B)
                if r is not None:
                    opts.append((s, r[0], r[1], psnr(orig, decode_payload(r[1]).image)))
            self._resize_opts[key] = opts
        return self._resize_opts[key]

    # ---------------------------------------------------------------- P1 (+P2, P3, P4)
    def joint(self, qa: QA, B: int, which: str, calibrate: bool, interact: bool, method: str) -> CodedResult:
        st = self.image_state(qa)
        orig = st["orig"]
        opts, metas = [], []
        crop_ic = [ic for ic in st["fam"].values()]
        rs = self.resize_options(qa, B)
        desc = [base_desc(ic.base_scale, ic.base_quality, ic.fixed_cost, psnr(orig, ic.base_decoded)) for ic in crop_ic]
        desc += [base_desc(s, q, len(p), ps) for s, q, p, ps in rs]
        d = self.base_value(qa, np.stack(desc)) if desc else np.zeros(0)
        ref = [k for k, ic in enumerate(crop_ic) if (ic.base_scale, ic.base_quality) == (8, 40)][0]
        vals = -(d - d[ref])
        for k, ic in enumerate(crop_ic):
            U, mx = self.adjusted(qa, ic, which, calibrate)
            W = None
            if calibrate:  # set-level shrink fitted on TRAIN multi-ROI sets (with / without interaction terms)
                U = U * (self.p.lam if interact else self.p.lam_add)
            if interact:
                W = pair_weights(mx * 1.0, min(0.0, self.p.g_adj), min(0.0, self.p.g_any))
            opts.append(Option(("roi", ic.base_scale, ic.base_quality), ic.fixed_cost, float(vals[k]), U, ic.cost_matrix(), W))
            metas.append(("roi", ic))
        for j, (s, q, p, ps) in enumerate(rs):
            opts.append(Option(("resize", s, q), len(p), float(vals[len(crop_ic) + j])))
            metas.append(("resize", p))
        t0 = time.perf_counter()
        sol = solve_joint(opts, B)
        if not sol.feasible:
            return CodedResult(method, B, None, False, {"status": sol.status})
        kind, obj = metas[sol.option]
        common = {"solver": "joint_milp", "status": sol.status, "objective": sol.objective, "solve_time_s": time.perf_counter() - t0,
                  "option": str(opts[sol.option].key), "n_options": len(opts)}
        if kind == "resize":
            s, q = opts[sol.option].key[1:]
            return CodedResult(method, B, obj, True, {**common, "n_enhanced": 0, "base_scale": s, "base_quality": q,
                                                      "base_bytes": len(obj) - 20, "selection": {}})
        ic = obj
        sel = choice_to_selection(sol.choice, ic.actions())
        payload = encode_payload(ic, sel)
        assert len(payload) == predicted_size(ic, sel) and len(payload) <= B
        return CodedResult(method, B, payload, True, {**common, "n_enhanced": len(sel), "selection": sel,
                                                      "base_scale": ic.base_scale, "base_quality": ic.base_quality,
                                                      "base_bytes": len(ic.base_stream)})

    # ---------------------------------------------------------------- P5
    def prefilter(self, qa: QA, B: int, method: str) -> CodedResult:
        st = self.image_state(qa)
        if qa.image_id not in self._pf:
            if len(self._pf) > 32:
                self._pf.clear()
            self._pf[qa.image_id] = (prepare(st["orig"], *self.cfg.grid), {}, {})
        pst, cache, ccache = self._pf[qa.image_id]
        ic8 = st["fam"][(8, 40)]
        U, _ = self.adjusted(qa, ic8, "v1", True)  # columns: none, low, medium, high
        t0 = time.perf_counter()
        from .prefilter_codec import choose_operating_point
        op = choose_operating_point(pst, B, self.p.alpha, cache)
        if op is None:
            return CodedResult(method, B, None, False, {"status": "no_operating_point"})
        full_col = 3 if op[1] >= 70 else 2
        util = np.c_[np.zeros(len(U)), U[:, 1], U[:, full_col]]
        out = encode_prefilter(pst, util, B, self.p.alpha, cache, ccache)
        if not out["feasible"]:
            return CodedResult(method, B, None, False, {"status": out["status"]})
        sel = {int(i): ("low" if l == 1 else "native") for i, l in enumerate(out["level"]) if l > 0}
        return CodedResult(method, B, out["payload"], True, {"solver": "milp+repair", "status": "ok", "selection": sel,
                                                             "n_enhanced": out["n_enhanced"], "base_scale": out["scale"],
                                                             "base_quality": out["quality"], "repairs": out["repairs"],
                                                             "est_bytes": out["est_bytes"], "solve_time_s": time.perf_counter() - t0})

    # ---------------------------------------------------------------- P6
    def warp(self, qa: QA, B: int, method: str) -> CodedResult:
        st = self.image_state(qa)
        orig = st["orig"]
        opts = self.resize_options(qa, B)
        if not opts:
            return CodedResult(method, B, None, False, {"status": "no_scale_fits"})
        s_rj = max(opts, key=lambda o: o[3])[0]  # the resize+JPEG choice (max client PSNR)
        mu, _ = self.stats(qa, st["fam"][(8, 40)], self.models["anatomy"])
        imp = np.maximum(mu.max(1), 0).reshape(self.cfg.grid)
        dr, dc = densities(imp, self.p.warp_beta)
        t0 = time.perf_counter()
        if not hasattr(self, "_warp_cache"):
            self._warp_cache = {}
        for s in [x for x in RESIZE_SCALES if x >= s_rj]:
            wk = (qa.question_id, s, bytes(dr), bytes(dc))
            if wk not in self._warp_cache:
                if len(self._warp_cache) > 256:
                    self._warp_cache.clear()
                self._warp_cache[wk] = warped(orig, s, dr, dc)
            f = fit_quality(orig, s, dr, dc, B, small=self._warp_cache[wk])
            if f is not None:
                return WarpResult(method, B, f[1], True, {"solver": "rule", "status": "ok", "base_scale": s, "base_quality": f[0],
                                                          "n_enhanced": int((imp > 0).sum()), "dens_r": dr.tolist(),
                                                          "dens_c": dc.tolist(), "solve_time_s": time.perf_counter() - t0,
                                                          "selection": {}})
        return CodedResult(method, B, None, False, {"status": "no_scale_fits"})

    # ---------------------------------------------------------------- dispatch
    def encode(self, qa: QA, method: str, ratio: float, shuffled=None):
        if not method.startswith("v2_"):
            return super().encode(qa, method, ratio, shuffled)
        st = self.image_state(qa)
        B = self.budget(qa, ratio)
        info = {"budget_bytes": B, "ref_bytes": st["ref_bytes"], "util_ms": 0.0, "cand_ms": st["cand_ms"]}
        t0 = time.perf_counter()
        if method == "v2_joint":
            cr = self.joint(qa, B, "v1", True, True, method)
        elif method == "v2_joint_noint":
            cr = self.joint(qa, B, "v1", True, False, method)
        elif method == "v2_joint_plain":
            cr = self.joint(qa, B, "v1", False, False, method)
        elif method == "v2_full":
            cr = self.joint(qa, B, "dfl", True, True, method)
        elif method == "v2_dfl":
            ic = choose_base(st["fam"], B, self.cfg.alpha)
            if ic is None:
                cr = CodedResult(method, B, None, False, {"status": "no_base_fits"})
            else:
                U, _ = self.adjusted(qa, ic, "dfl", calibrate=False)
                cr = roi_allocate(ic, U, B, "milp", method)
        elif method == "v2_prefilter":
            cr = self.prefilter(qa, B, method)
        elif method == "v2_warp":
            cr = self.warp(qa, B, method)
        else:
            raise ValueError(method)
        info["util_ms"] = 1e3 * (time.perf_counter() - t0)
        return cr, info
