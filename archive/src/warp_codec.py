"""P6: question-conditioned separable warping ("learning to zoom" applied as a byte-exact codec).

The sender resamples the image on a non-uniform separable grid whose density follows the predicted
question-conditioned region importance, so relevant rows/columns receive more of the (h', w') pixels,
then encodes ONE JPEG. The quantized densities travel in the header, so the server can invert the warp.

Container 'MW' v1 (big-endian), all bytes counted:
  magic 'MW' | version u8 | W u16 | H u16 | w' u16 | h' u16 | nr u8 | nc u8 | dens_r nr x u8 | dens_c nc x u8 |
  jpeg_len u32 | JPEG | CRC32
"""
from __future__ import annotations

import struct
import zlib

import numpy as np

from .base_codec import jpeg_decode, jpeg_encode
from .region_utils import grid_regions
from .roi_codec import PayloadError

MAGIC = b"MW"
VERSION = 1
HEAD = ">2sBHHHHBB"
DENS_SCALE = 64.0


def _edges(n: int, k: int) -> np.ndarray:
    g = grid_regions(n, 1, k, 1)
    return np.array([r.y0 for r in g] + [n], float)


def _cdf(n: int, dens: np.ndarray):
    """Piecewise-linear CDF over [0, n] for piecewise-constant density on k cells (rounded linspace edges)."""
    e = _edges(n, len(dens))
    mass = dens * np.diff(e)
    cm = np.r_[0, np.cumsum(mass)] / mass.sum()
    return e, cm


def _inv(n: int, dens: np.ndarray, t: np.ndarray) -> np.ndarray:
    e, cm = _cdf(n, dens)
    return np.interp(t, cm, e)


def down_matrix(n: int, m: int, dens: np.ndarray) -> np.ndarray:
    """(m, n) box-filter matrix: output sample k averages input [G(k/m), G((k+1)/m)] with fractional weights."""
    b = _inv(n, dens, np.arange(m + 1) / m)
    lo, hi = b[:-1, None], b[1:, None]
    i = np.arange(n)[None, :]
    R = np.clip(np.minimum(hi, i + 1) - np.maximum(lo, i), 0, None)
    s = R.sum(1, keepdims=True)
    return np.divide(R, s, out=np.zeros_like(R), where=s > 0)


def up_matrix(n: int, m: int, dens: np.ndarray) -> np.ndarray:
    """(n, m) linear interpolation from warped sample centres back to the native pixel centres."""
    c = _inv(n, dens, (np.arange(m) + 0.5) / m)
    U = np.zeros((n, m))
    y = np.arange(n) + 0.5
    j = np.clip(np.searchsorted(c, y) - 1, 0, m - 2) if m > 1 else np.zeros(n, int)
    if m == 1:
        U[:, 0] = 1
        return U
    t = np.clip((y - c[j]) / np.maximum(c[j + 1] - c[j], 1e-9), 0, 1)
    U[np.arange(n), j] = 1 - t
    U[np.arange(n), j + 1] = t
    return U


def densities(importance: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """importance: (rows, cols) >= 0. Returns quantized u8 densities (mean ~1 * DENS_SCALE)."""
    def one(a):
        if a.sum() <= 0:
            d = np.ones_like(a)
        else:
            d = (1 - beta) + beta * len(a) * a / a.sum()
        return np.clip(np.round(d * DENS_SCALE), 1, 255).astype(np.uint8)
    return one(importance.sum(1)), one(importance.sum(0))


def warp(img: np.ndarray, out_h: int, out_w: int, dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
    H, W = img.shape
    Ry, Rx = down_matrix(H, out_h, dr.astype(float)), down_matrix(W, out_w, dc.astype(float))
    return np.clip(np.round(Ry @ img.astype(np.float64) @ Rx.T), 0, 255).astype(np.uint8)


def unwarp(small: np.ndarray, H: int, W: int, dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
    h, w = small.shape
    Uy, Ux = up_matrix(H, h, dr.astype(float)), up_matrix(W, w, dc.astype(float))
    return np.clip(np.round(Uy @ small.astype(np.float64) @ Ux.T), 0, 255).astype(np.uint8)


def warped(img: np.ndarray, scale: float, dr: np.ndarray, dc: np.ndarray) -> np.ndarray:
    H, W = img.shape
    h, w = max(1, int(round(H / scale))), max(1, int(round(W / scale)))
    return warp(img, h, w, dr, dc)


def pack_warp(small: np.ndarray, H: int, W: int, quality: int, dr: np.ndarray, dc: np.ndarray) -> bytes:
    h, w = small.shape
    j = jpeg_encode(small, quality)
    body = struct.pack(HEAD, MAGIC, VERSION, W, H, w, h, len(dr), len(dc)) + bytes(dr) + bytes(dc)
    body += struct.pack(">I", len(j)) + j
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def decode_warp(payload: bytes) -> np.ndarray:
    """Server-side decoder: uses only the payload."""
    body, crc = payload[:-4], struct.unpack(">I", payload[-4:])[0]
    if zlib.crc32(body) & 0xFFFFFFFF != crc:
        raise PayloadError("CRC mismatch")
    hs = struct.calcsize(HEAD)
    magic, ver, W, H, w, h, nr, nc = struct.unpack(HEAD, body[:hs])
    if magic != MAGIC or ver != VERSION:
        raise PayloadError("bad magic")
    off = hs
    dr = np.frombuffer(body[off: off + nr], np.uint8)
    off += nr
    dc = np.frombuffer(body[off: off + nc], np.uint8)
    off += nc
    (ln,) = struct.unpack(">I", body[off: off + 4])
    off += 4
    small = jpeg_decode(body[off: off + ln])
    if off + ln != len(body) or small.shape != (h, w):
        raise PayloadError("length/shape mismatch")
    return unwarp(small, H, W, dr, dc)


def encode_warp(img: np.ndarray, scale: float, quality: int, dr: np.ndarray, dc: np.ndarray) -> bytes:
    return pack_warp(warped(img, scale, dr, dc), *img.shape, quality, dr, dc)


def fit_quality(img: np.ndarray, scale: float, dr, dc, budget: int, small: np.ndarray | None = None) -> tuple[int, bytes] | None:
    """Largest JPEG quality whose MW payload fits. The warp is computed once (it does not depend on quality)."""
    if small is None:
        small = warped(img, scale, dr, dc)
    H, W = img.shape

    def encode_warp(_img, _s, q, _dr, _dc):
        return pack_warp(small, H, W, q, dr, dc)
    lo, hi, best = 2, 95, None
    while lo <= hi:
        mid = (lo + hi) // 2
        p = encode_warp(img, scale, mid, dr, dc)
        if len(p) <= budget:
            best, lo = (mid, p), mid + 1
        else:
            hi = mid - 1
    if best is not None:
        for q2 in range(best[0] + 1, min(best[0] + 4, 96)):
            p = encode_warp(img, scale, q2, dr, dc)
            if len(p) <= budget:
                best = (q2, p)
    return best
