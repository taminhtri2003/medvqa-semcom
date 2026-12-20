"""P5: overhead-free region-adaptive coding. ONE standard JPEG bitstream, no per-crop headers.

The sender composes a native-size image whose grid regions are pre-filtered at one of three detail levels
(0 = 8x down/up-sampled background, 1 = 2x down/up, 2 = native), then encodes it as a single JPEG at
(scale s, quality Q) inside the unchanged MQ v1 container (no patches). The server decoder is the standard
`decode_payload`. Region costs are estimated by measured single-region encodes (JPEG blocks are almost
independent); the final payload is serialized and measured, and a repair loop drops the lowest
utility-per-byte enhancement until len(payload) <= budget, so byte accounting stays exact.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .base_codec import downscaled_size, resize
from .optimization import solve_milp
from .region_utils import grid_regions
from .roi_codec import FIXED_OVERHEAD, encode_global

LEVELS = (8, 2, 1)  # detail level -> down/up factor (0 = background)
QUALITIES = (85, 70, 50, 35, 20, 10)
SCALES = (1, 2)


def _blur(img: np.ndarray, f: int) -> np.ndarray:
    if f == 1:
        return img
    h, w = img.shape
    return resize(resize(img, *downscaled_size(h, w, f)), h, w)


@dataclass
class PrefilterState:
    original: np.ndarray
    regions: list
    layers: list  # per level, full-size filtered image

    def compose(self, level: np.ndarray) -> np.ndarray:
        out = self.layers[0].copy()
        for r, l in zip(self.regions, level):
            if l > 0:
                out[r.slice()] = self.layers[int(l)][r.slice()]
        return out


def prepare(original: np.ndarray, rows: int = 4, cols: int = 4) -> PrefilterState:
    h, w = original.shape
    return PrefilterState(original, grid_regions(h, w, rows, cols), [_blur(original, f) for f in LEVELS])


def payload_for(st: PrefilterState, level: np.ndarray, s: int, q: int) -> bytes:
    return encode_global(st.compose(level), s, q)


def cost_table(st: PrefilterState, s: int, q: int) -> tuple[int, np.ndarray]:
    """fixed = bytes of the all-background payload; c[i, l] = measured increment of region i at level l."""
    n = len(st.regions)
    zero = np.zeros(n, int)
    fixed = len(payload_for(st, zero, s, q))
    c = np.zeros((n, len(LEVELS)))
    for i in range(n):
        for l in range(1, len(LEVELS)):
            lv = zero.copy()
            lv[i] = l
            c[i, l] = max(1, len(payload_for(st, lv, s, q)) - fixed)
    return fixed, c


def choose_operating_point(st: PrefilterState, budget: int, alpha: float, cache: dict) -> tuple | None:
    """Predeclared rule (mirrors the v1 base rule): first (s, Q) in preference order whose all-background
    payload <= alpha*B; else the cheapest that fits; else None."""
    cands = []
    for s in SCALES:
        for q in QUALITIES:
            key = (s, q)
            if key not in cache:
                cache[key] = len(payload_for(st, np.zeros(len(st.regions), int), s, q))
            cands.append((key, cache[key]))
    for key, f in cands:
        if f <= alpha * budget:
            return key
    fit = [(f, key) for key, f in cands if f <= budget]
    return min(fit)[1] if fit else None


def encode_prefilter(st: PrefilterState, util: np.ndarray, budget: int, alpha: float, cache: dict, cost_cache: dict) -> dict:
    """util: (n, 3) with column 0 = 0 (background). Returns dict with payload or infeasible status."""
    t0 = time.perf_counter()
    op = choose_operating_point(st, budget, alpha, cache)
    if op is None:
        return {"feasible": False, "status": "no_operating_point"}
    s, q = op
    if op not in cost_cache:
        cost_cache[op] = cost_table(st, s, q)
    fixed, c = cost_cache[op]
    alloc = solve_milp(util, c, fixed, budget)
    level = alloc.choice.copy() if alloc.feasible else np.zeros(len(st.regions), int)
    payload = payload_for(st, level, s, q)
    repairs = 0
    while len(payload) > budget and level.any():
        on = np.flatnonzero(level)
        eff = util[on, level[on]] / c[on, level[on]]
        level[on[np.argmin(eff)]] = 0
        payload = payload_for(st, level, s, q)
        repairs += 1
    if len(payload) > budget:
        return {"feasible": False, "status": "background_over_budget"}
    # fill-up (label-free): spend leftover bytes on a higher global quality for the same level map
    for q2 in sorted(x for x in QUALITIES if x > q):
        p2 = payload_for(st, level, s, q2)
        if len(p2) > budget:
            break
        payload, q = p2, q2
    return {"feasible": True, "payload": payload, "scale": s, "quality": q, "level": level, "repairs": repairs,
            "n_enhanced": int((level > 0).sum()), "est_bytes": float(fixed + c[np.arange(len(level)), level].sum()),
            "fixed": fixed, "solve_time_s": time.perf_counter() - t0, "overhead": FIXED_OVERHEAD}
