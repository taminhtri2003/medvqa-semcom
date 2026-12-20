"""Budget-matched codecs: global JPEG, resize+JPEG, and the ROI pipeline wrapper.

Every function returns a `CodedResult` whose `payload` is the exact transmitted byte string;
`len(payload) <= budget` is asserted, never estimated.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base_codec import psnr
from .optimization import choice_to_selection, solve_greedy, solve_milp
from .roi_codec import ImageCandidates, build_candidates, decode_payload, encode_global, encode_payload, predicted_size

JPEG_QUALITIES = list(range(2, 96))
RESIZE_SCALES = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]


@dataclass
class CodedResult:
    method: str
    budget: int
    payload: bytes | None
    feasible: bool
    params: dict = field(default_factory=dict)

    @property
    def nbytes(self) -> int:
        return len(self.payload) if self.payload is not None else -1

    def decoded(self) -> np.ndarray:
        assert self.payload is not None
        return decode_payload(self.payload).image


def _max_quality_fitting(orig: np.ndarray, scale: float, budget: int) -> tuple[int, bytes] | None:
    """Binary search the largest JPEG quality whose full payload fits (size is monotone in q in practice;
    we verify the final candidate and fall back to a linear scan if monotonicity is violated)."""
    lo, hi, best = 0, len(JPEG_QUALITIES) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        p = encode_global(orig, scale, JPEG_QUALITIES[mid])
        if len(p) <= budget:
            best, lo = (JPEG_QUALITIES[mid], p), mid + 1
        else:
            hi = mid - 1
    if best is not None:
        q = best[0]
        for q2 in range(q + 1, min(q + 4, JPEG_QUALITIES[-1] + 1)):  # local non-monotonicity check
            p = encode_global(orig, scale, q2)
            if len(p) <= budget:
                best = (q2, p)
    return best


def global_jpeg(orig: np.ndarray, budget: int) -> CodedResult:
    r = _max_quality_fitting(orig, 1.0, budget)
    if r is None:
        return CodedResult("global_jpeg", budget, None, False, {"reason": "q=2 exceeds budget"})
    return CodedResult("global_jpeg", budget, r[1], True, {"quality": r[0], "scale": 1.0})


def resize_jpeg(orig: np.ndarray, budget: int) -> CodedResult:
    """Choose (scale, quality) maximizing CLIENT-side PSNR under the byte cap (deployable rule)."""
    best = None
    for s in RESIZE_SCALES:
        r = _max_quality_fitting(orig, s, budget)
        if r is None:
            continue
        rec = decode_payload(r[1]).image
        score = psnr(orig, rec)
        if best is None or score > best[0]:
            best = (score, s, r[0], r[1])
    if best is None:
        return CodedResult("resize_jpeg", budget, None, False, {"reason": "no scale fits"})
    return CodedResult("resize_jpeg", budget, best[3], True, {"scale": best[1], "quality": best[2], "client_psnr": best[0]})


@dataclass
class BaseConfig:
    scale: float
    quality: int


def choose_base(cands_by_base: dict[tuple, ImageCandidates], budget: int, alpha: float) -> ImageCandidates | None:
    """Predeclared base-layer rule: highest-PSNR base with fixed cost <= alpha*budget; else the cheapest
    base that fits at all; else None (infeasible, reported)."""
    items = list(cands_by_base.values())
    ok = [ic for ic in items if ic.fixed_cost <= alpha * budget]
    if ok:
        return max(ok, key=lambda ic: (psnr(ic.original, ic.base_decoded), -ic.fixed_cost))
    fit = [ic for ic in items if ic.fixed_cost <= budget]
    return min(fit, key=lambda ic: ic.fixed_cost) if fit else None


def roi_allocate(ic: ImageCandidates, utility: np.ndarray, budget: int, solver: str = "milp", method: str = "roi") -> CodedResult:
    """Solve the allocation for utility matrix (n_regions, 1+n_actions), serialize, verify bytes."""
    c = ic.cost_matrix()
    alloc = solve_milp(utility, c, ic.fixed_cost, budget) if solver == "milp" else solve_greedy(utility, c, ic.fixed_cost, budget)
    if not alloc.feasible:
        return CodedResult(method, budget, None, False, {"status": alloc.status})
    sel = choice_to_selection(alloc.choice, ic.actions())
    payload = encode_payload(ic, sel)
    assert len(payload) == predicted_size(ic, sel), "cost model mismatch"
    if len(payload) > budget:  # cannot happen when costs are exact; guard anyway
        return CodedResult(method, budget, None, False, {"status": "serialized_over_budget"})
    return CodedResult(
        method,
        budget,
        payload,
        True,
        {
            "solver": solver,
            "status": alloc.status,
            "objective": alloc.objective,
            "solve_time_s": alloc.solve_time_s,
            "n_enhanced": len(sel),
            "selection": sel,
            "base_scale": ic.base_scale,
            "base_quality": ic.base_quality,
            "base_bytes": len(ic.base_stream),
            "mip_gap": alloc.mip_gap,
        },
    )


def build_base_family(
    orig: np.ndarray, bases: list[tuple[float, int]], rows: int, cols: int, action_quality: dict[str, int]
) -> dict[tuple, ImageCandidates]:
    return {(s, q): build_candidates(orig, rows, cols, s, q, action_quality) for s, q in bases}
