"""Sender-side policies and the matched-budget evaluation loop.

Deployed sequence per QA: client pixels + question -> base family + ROI candidates (exact bytes) ->
utility u[i,q] (heuristic / learned / oracle) -> MILP or greedy -> payload -> server decode -> frozen VLM.
Only ORACLE_* methods read gold annotations (detection boxes), and they are analysis-only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .anatomy_localizer import occupancy_targets
from .base_codec import psnr
from .baselines import CodedResult, choose_base, global_jpeg, resize_jpeg, roi_allocate
from .dataset import QA, load_gray
from .learned_importance import ACTIONS, QCAIN, FeatureTables, assemble, mention_vector
from .relevance import anatomy_relevance, distortion_gain, random_utility, softmax_relevance
from .roi_codec import build_candidates, encode_global

METHOD_TAGS = {
    "global_jpeg": "BASELINE",
    "resize_jpeg": "BASELINE",
    "roi_fidelity": "HEURISTIC_FIDELITY",
    "random_roi_s0": "RANDOM",
    "random_roi_s1": "RANDOM",
    "random_roi_s2": "RANDOM",
    "heuristic_question": "HEURISTIC_QUESTION",
    "heuristic_anatomy": "HEURISTIC_ANATOMY",
    "heuristic_anatomy_greedy": "HEURISTIC_ANATOMY",
    "learned_question": "LEARNED_QUESTION",
    "learned_anatomy": "LEARNED_ANATOMY",
    "learned_anatomy_greedy": "LEARNED_ANATOMY",
    "learned_anatomy_shuffledq": "CONTROL_SHUFFLED_QUESTION",
    "oracle_anatomy": "ORACLE_ANATOMY",
}


@dataclass
class SenderConfig:
    bases: list
    grid: tuple
    action_quality: dict
    alpha: float
    tau: float
    beta: float
    anat_floor: float
    target_scale: float


class Sender:
    def __init__(self, cfg: SenderConfig, tables: FeatureTables, models: dict[str, list[QCAIN]]):
        self.cfg = cfg
        self.T = tables
        self.models = models
        self._img_cache: dict[int, dict] = {}
        self._baseline_cache: dict[tuple, CodedResult] = {}

    # per-image client precomputation
    def image_state(self, qa: QA) -> dict:
        if qa.image_id not in self._img_cache:
            if len(self._img_cache) > 64:
                self._img_cache.clear()
            orig = load_gray(qa.image_path)
            t0 = time.perf_counter()
            fam = {tuple(b): build_candidates(orig, *self.cfg.grid, b[0], b[1], self.cfg.action_quality) for b in self.cfg.bases}
            self._img_cache[qa.image_id] = {
                "orig": orig,
                "fam": fam,
                "ref_bytes": len(encode_global(orig, 1, 50)),
                "cand_ms": 1e3 * (time.perf_counter() - t0),
            }
        return self._img_cache[qa.image_id]

    def budget(self, qa: QA, ratio: float) -> int:
        return int(ratio * self.image_state(qa)["ref_bytes"])

    # utilities
    def _q_rel(self, qa: QA) -> np.ndarray:
        ii = self.T.img_index[qa.image_id]
        sim = self.T.region[ii] @ self.T.text[self.T.q_index[qa.question_id]]
        return softmax_relevance(sim, self.cfg.tau, self.cfg.beta)

    def _a_rel(self, qa: QA, occ: np.ndarray) -> np.ndarray:
        mv = mention_vector(qa.question, self.T.vocab)
        return anatomy_relevance(occ, list(np.flatnonzero(mv)), self.cfg.anat_floor)

    def learned_utility(
        self, qa: QA, ic, variant: str, question_id: int | None = None, question: str | None = None
    ) -> np.ndarray:
        n = len(ic.regions)
        keys = [(i, a) for i in range(n) for a in ACTIONS]
        bidx = [tuple(b) for b in self.cfg.bases].index((ic.base_scale, ic.base_quality))
        rows = {
            "image_id": np.full(len(keys), qa.image_id),
            "question_id": np.full(len(keys), question_id or qa.question_id),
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
        mv = np.repeat(mention_vector(question or qa.question, self.T.vocab)[None], len(keys), 0)
        b = assemble(rows, self.T, mv, variant)
        bt = {k: torch.as_tensor(np.ascontiguousarray(v)) for k, v in b.items()}
        with torch.no_grad():
            pred = np.mean([m(bt).numpy() for m in self.models[variant]], 0) / self.cfg.target_scale
        u = np.zeros((n, len(ACTIONS) + 1))
        u[:, 1:] = pred.reshape(n, len(ACTIONS))
        return u

    # one method at one budget
    def encode(self, qa: QA, method: str, ratio: float, shuffled: tuple[int, str] | None = None) -> tuple[CodedResult, dict]:
        st = self.image_state(qa)
        B = self.budget(qa, ratio)
        orig = st["orig"]
        info = {"budget_bytes": B, "ref_bytes": st["ref_bytes"], "util_ms": 0.0, "cand_ms": st["cand_ms"]}
        if method in ("global_jpeg", "resize_jpeg"):  # question-independent: cache per (image, method, budget)
            key = (qa.image_id, method, B)
            if key not in self._baseline_cache:
                if len(self._baseline_cache) > 512:
                    self._baseline_cache.clear()
                self._baseline_cache[key] = (global_jpeg if method == "global_jpeg" else resize_jpeg)(orig, B)
            return self._baseline_cache[key], info
        ic = choose_base(st["fam"], B, self.cfg.alpha)
        if ic is None:
            return CodedResult(method, B, None, False, {"status": "no_base_fits"}), info
        t0 = time.perf_counter()
        solver = "greedy" if method.endswith("_greedy") else "milp"
        g = distortion_gain(ic)
        if method == "roi_fidelity":
            u = g
        elif method.startswith("random_roi"):
            u = random_utility(ic, seed=int(method[-1]) * 1000 + qa.question_id)
            solver = "greedy"  # random order fill
        elif method == "heuristic_question":
            u = g * self._q_rel(qa)[:, None]
        elif method.startswith("heuristic_anatomy"):
            ii = self.T.img_index[qa.image_id]
            u = g * (self._q_rel(qa) * self._a_rel(qa, self.T.occ[ii]))[:, None]
        elif method == "learned_question":
            u = self.learned_utility(qa, ic, "question")
        elif method.startswith("learned_anatomy"):
            if method.endswith("shuffledq"):
                assert shuffled is not None
                u = self.learned_utility(qa, ic, "anatomy", question_id=shuffled[0], question=shuffled[1])
            else:
                u = self.learned_utility(qa, ic, "anatomy")
        elif method == "oracle_anatomy":  # ANALYSIS ONLY: gold boxes of this image
            occ = occupancy_targets(qa.image_path, self.T.vocab, *self.cfg.grid)
            u = g * self._a_rel(qa, occ)[:, None]
        else:
            raise ValueError(method)
        info["util_ms"] = 1e3 * (time.perf_counter() - t0)
        cr = roi_allocate(ic, u, B, solver, method)
        return cr, info


def result_row(qa: QA, method: str, ratio: float, cr: CodedResult, info: dict, orig: np.ndarray) -> dict:
    dec = cr.decoded() if cr.feasible else None
    p = cr.params
    return {
        "question_id": qa.question_id,
        "image_id": qa.image_id,
        "split": qa.split,
        "method": method,
        "tag": METHOD_TAGS.get(method, method),
        "budget_ratio": ratio,
        "budget_bytes": info["budget_bytes"],
        "ref_bytes": info["ref_bytes"],
        "feasible": cr.feasible,
        "bytes": cr.nbytes if cr.feasible else 0,
        "within_budget": (not cr.feasible) or cr.nbytes <= info["budget_bytes"],
        "n_enhanced": p.get("n_enhanced", 0),
        "base_scale": p.get("base_scale", p.get("scale")),
        "base_quality": p.get("base_quality", p.get("quality")),
        "base_bytes": p.get("base_bytes"),
        "solver_status": p.get("status"),
        "solve_ms": 1e3 * p["solve_time_s"] if "solve_time_s" in p else None,
        "util_ms": info["util_ms"],
        "objective": p.get("objective"),
        "psnr": psnr(orig, dec) if dec is not None else None,
        "answer_type": qa.answer_type,
        "content_type": qa.content_type,
        "modality": qa.modality,
        "selection": str(p.get("selection", {})),
    }, dec
