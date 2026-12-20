"""Prompt-guided prefiltering baseline (re-implementation of Azizian & Bajic, ICME 2026, training-free).

Published recipe (their Sec. III; hyper-parameters as reported):
  * resize the image up to the next multiple of t = 224 per side; slide 224x224 tiles with the stride in
    {224, 112, 56} whose tile count is closest to 24;
  * s = softmax(20 * cos(text, tile)) * k  (k tiles, mean score 1); pixels covered by several tiles
    average their scores, one value per stride x stride block;
  * blur each block with an 11x11 Gaussian (reflect padding), sigma = s1 * (smax / s1) ** (1 - s),
    s1 = 0.2, smax = 3.0; then code the filtered image with a standard codec.
Deviations, all documented: the scorer is BiomedCLIP ViT-B/16 (medical images; the paper used the
general-domain TinyCLIP), prompt pre-processing is stop-word removal only (no lemmatization or
POS pruning), and sigma is quantized to 24 log-spaced levels for speed. The codec stage uses the
same budget rule as every other single-stream baseline (compact JPEG, best client PSNR w.r.t. the
filtered image under the byte cap).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .base_codec import resize

TILE, TILE_NUM, LOGIT_SCALE, S1, SMAX = 224, 24, 20.0, 0.2, 3.0
_STOP = set(
    """a an the is are was were be been being of in on at to for from by with and or not no does do did this that
these those there here it its what which who whom whose how where when why can could would should will shall may might
image picture shown show seen see scan photo answer single word short phrase only please""".split()
)


@dataclass
class TileLayout:
    h: int
    w: int
    H: int
    W: int
    stride: int

    def boxes(self):
        ys = range(0, self.H - TILE + 1, self.stride)
        xs = range(0, self.W - TILE + 1, self.stride)
        return [(y, x) for y in ys for x in xs]

    def crops(self, a: np.ndarray):
        big = resize(a, self.H, self.W) if (self.H, self.W) != a.shape else a
        return [np.ascontiguousarray(big[y : y + TILE, x : x + TILE]) for y, x in self.boxes()]


def tile_layout(h: int, w: int) -> TileLayout:
    H, W = -(-h // TILE) * TILE, -(-w // TILE) * TILE
    best = None
    for st in (224, 112, 56):
        n = ((H - TILE) // st + 1) * ((W - TILE) // st + 1)
        if best is None or abs(n - TILE_NUM) < best[0]:
            best = (abs(n - TILE_NUM), st)
    return TileLayout(h, w, H, W, best[1])


def prompt_text(question: str, options: dict | None = None) -> str:
    text = question + (" " + " ".join(options.values()) if options else "")
    toks = [t for t in re.findall(r"[a-z0-9\-]+", text.lower()) if t not in _STOP]
    return " ".join(toks) or question


def score_map(lay: TileLayout, tile_emb: np.ndarray, text_emb: np.ndarray) -> np.ndarray:
    """Per-pixel relevance on the resized (H, W) grid."""
    z = LOGIT_SCALE * tile_emb @ text_emb
    p = np.exp(z - z.max())
    s = p / p.sum() * len(p)
    acc = np.zeros((lay.H, lay.W))
    cnt = np.zeros((lay.H, lay.W))
    for (y, x), v in zip(lay.boxes(), s):
        acc[y : y + TILE, x : x + TILE] += v
        cnt[y : y + TILE, x : x + TILE] += 1
    return acc / np.maximum(cnt, 1)


def prefilter(a: np.ndarray, tile_emb: np.ndarray, text_emb: np.ndarray, n_levels: int = 24) -> np.ndarray:
    lay = tile_layout(*a.shape)
    sm = score_map(lay, tile_emb, text_emb)
    st = lay.stride
    # block-wise sigma on the resized grid, mapped to native pixels
    by, bx = lay.H // st, lay.W // st
    blk = sm[: by * st, : bx * st].reshape(by, st, bx, st).mean((1, 3))
    sigma = S1 * (SMAX / S1) ** (1.0 - blk)
    sigma *= a.shape[0] / lay.H  # resized-pixel units -> native pixels
    levels = np.geomspace(0.05, SMAX * a.shape[0] / lay.H + 1e-9, n_levels)
    lev = np.abs(np.log(sigma[..., None]) - np.log(levels)).argmin(-1)
    out = a.astype(np.float64).copy()
    ys = np.round(np.arange(by + 1) * st * a.shape[0] / lay.H).astype(int)
    xs = np.round(np.arange(bx + 1) * st * a.shape[1] / lay.W).astype(int)
    blurred = {}
    for li in np.unique(lev):
        sg = levels[li]
        if sg < 0.1:
            continue
        blurred[li] = gaussian_filter(a.astype(np.float64), sg, mode="reflect", truncate=5.0 / sg)
        for i, j in zip(*np.nonzero(lev == li)):
            out[ys[i] : ys[i + 1], xs[j] : xs[j + 1]] = blurred[li][ys[i] : ys[i + 1], xs[j] : xs[j + 1]]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
