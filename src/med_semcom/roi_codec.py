"""Base-layer + ROI-enhancement codec with an exact, self-contained binary container.

Payload layout (big-endian), every byte counted in `transmitted_bytes`:

    header  16 B : magic 'MQ' | version u8 | flags u8 | W u16 | H u16 | base_scale_x10 u8 |
                   grid_rows u8 | grid_cols u8 | base_len u32 | n_patches u8
    base    base_len B : baseline JPEG of the (down-scaled) image
    patches n x (6 B record [region u8 | action u8 | len u32] + len B JPEG crop at native res)
    trailer 4 B : CRC32 over everything before it

Hence  len(payload) = FIXED_OVERHEAD + len(base) + sum_i (PATCH_RECORD + len(crop_i))  exactly,
so MILP costs c[i,q] = len(crop_iq) + PATCH_RECORD are additive (crops are independent bitstreams).
The server decoder sees only the payload bytes: it decodes the base, bicubic-upsamples to (H, W)
and hard-pastes each decoded crop at the grid cell signalled by its region index (no blending).
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

from .base_codec import decode_base, downscaled_size, encode_base, jpeg_decode, jpeg_encode, resize
from .region_utils import Region, grid_regions

MAGIC = b"MQ"
VERSION = 1
HEADER_FMT = ">2sBBHHBBBIB"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 16
PATCH_FMT = ">BBI"
PATCH_RECORD = struct.calcsize(PATCH_FMT)  # 6
CRC_SIZE = 4
FIXED_OVERHEAD = HEADER_SIZE + CRC_SIZE  # 20

ACTIONS = ("none", "low", "medium", "high")
# action -> (crop down-scale factor, JPEG quality). Scale-2 crops are bicubic-upsampled by the server;
# the decoder infers the scale from the decoded crop shape vs. the signalled region shape.
DEFAULT_ACTION_QUALITY = {"low": (2, 50), "medium": (1, 50), "high": (1, 85)}


class PayloadError(ValueError):
    pass


@dataclass
class Candidate:
    region: Region
    action: str
    action_code: int
    stream: bytes
    decoded: np.ndarray
    mse_orig: float  # local MSE of decoded crop vs original crop (client-side diagnostic)

    @property
    def cost(self) -> int:
        return len(self.stream) + PATCH_RECORD


@dataclass
class ImageCandidates:
    """Everything the sender precomputes for one image: base layer and all ROI action bitstreams."""

    original: np.ndarray
    rows: int
    cols: int
    base_scale: float
    base_quality: int
    base_stream: bytes
    base_decoded: np.ndarray
    regions: list[Region]
    cands: dict[tuple[int, str], Candidate] = field(default_factory=dict)
    base_mse: list[float] = field(default_factory=list)

    @property
    def fixed_cost(self) -> int:
        return FIXED_OVERHEAD + len(self.base_stream)

    def actions(self) -> list[str]:
        return [a for a in ACTIONS if a != "none" and (0, a) in self.cands]

    def cost_matrix(self) -> np.ndarray:
        acts = self.actions()
        c = np.zeros((len(self.regions), len(acts) + 1))
        for (i, a), cd in self.cands.items():
            c[i, acts.index(a) + 1] = cd.cost
        return c

    def mse_matrix(self) -> np.ndarray:
        """mse[i, k]: local MSE vs original after action k (k=0 -> base only)."""
        acts = self.actions()
        d = np.zeros((len(self.regions), len(acts) + 1))
        d[:, 0] = self.base_mse
        for (i, a), cd in self.cands.items():
            d[i, acts.index(a) + 1] = cd.mse_orig
        return d


def _fit_crop(crop: np.ndarray, h: int, w: int) -> np.ndarray:
    """Decoded crop -> region size (identity at native scale, bicubic up-sampling otherwise)."""
    return crop if crop.shape == (h, w) else resize(crop, h, w)


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def build_candidates(
    original: np.ndarray,
    rows: int = 4,
    cols: int = 4,
    base_scale: float = 4,
    base_quality: int = 30,
    action_quality: dict[str, tuple[int, int]] | None = None,
) -> ImageCandidates:
    aq = action_quality or DEFAULT_ACTION_QUALITY
    h, w = original.shape
    base_stream = encode_base(original, base_scale, base_quality)
    base_dec = decode_base(base_stream, h, w)
    regs = grid_regions(h, w, rows, cols)
    ic = ImageCandidates(original, rows, cols, base_scale, base_quality, base_stream, base_dec, regs)
    for r in regs:
        sl = r.slice()
        ic.base_mse.append(_mse(base_dec[sl], original[sl]))
        for a, (sc, q) in aq.items():
            crop = np.ascontiguousarray(original[sl])
            ch, cw = crop.shape
            if sc != 1:
                crop = resize(crop, *downscaled_size(ch, cw, sc))
            s = jpeg_encode(crop, q)
            dec = _fit_crop(jpeg_decode(s), ch, cw)
            ic.cands[(r.index, a)] = Candidate(r, a, ACTIONS.index(a), s, dec, _mse(dec, original[sl]))
    return ic


def predicted_size(ic: ImageCandidates, selection: dict[int, str]) -> int:
    return ic.fixed_cost + sum(ic.cands[(i, a)].cost for i, a in selection.items() if a != "none")


def encode_payload(ic: ImageCandidates, selection: dict[int, str]) -> bytes:
    sel = sorted((i, a) for i, a in selection.items() if a != "none")
    if len(sel) > 255:
        raise PayloadError("too many patches")
    h, w = ic.original.shape
    body = struct.pack(
        HEADER_FMT, MAGIC, VERSION, 0, w, h, int(round(ic.base_scale * 10)), ic.rows, ic.cols, len(ic.base_stream), len(sel)
    )
    body += ic.base_stream
    for i, a in sel:
        cd = ic.cands[(i, a)]
        body += struct.pack(PATCH_FMT, i, cd.action_code, len(cd.stream)) + cd.stream
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode_global(original: np.ndarray, scale: float, quality: int) -> bytes:
    """Baseline payloads (global JPEG / resize+JPEG) in the same container: base only, no patches."""
    h, w = original.shape
    base = encode_base(original, scale, quality)
    body = struct.pack(HEADER_FMT, MAGIC, VERSION, 0, w, h, int(round(scale * 10)), 1, 1, len(base), 0) + base
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


@dataclass
class DecodedPayload:
    image: np.ndarray
    width: int
    height: int
    grid: tuple[int, int]
    patches: list[tuple[int, int, int]]  # (region, action_code, nbytes)
    base_len: int


def decode_payload(payload: bytes) -> DecodedPayload:
    """Server-side decoder. Uses ONLY `payload`; validates CRC and all lengths."""
    if len(payload) < FIXED_OVERHEAD:
        raise PayloadError("payload too short")
    body, crc = payload[:-CRC_SIZE], struct.unpack(">I", payload[-CRC_SIZE:])[0]
    if zlib.crc32(body) & 0xFFFFFFFF != crc:
        raise PayloadError("CRC mismatch")
    magic, ver, _flags, w, h, _s10, rows, cols, base_len, n = struct.unpack(HEADER_FMT, body[:HEADER_SIZE])
    if magic != MAGIC or ver != VERSION:
        raise PayloadError("bad magic/version")
    off = HEADER_SIZE
    base = body[off : off + base_len]
    off += base_len
    img = decode_base(base, h, w).copy()
    regs = grid_regions(h, w, rows, cols)
    patches = []
    for _ in range(n):
        i, code, ln = struct.unpack(PATCH_FMT, body[off : off + PATCH_RECORD])
        off += PATCH_RECORD
        r = regs[i]
        rh, rw = r.y1 - r.y0, r.x1 - r.x0
        raw = jpeg_decode(body[off : off + ln])
        off += ln
        if raw.shape[0] > rh or raw.shape[1] > rw:
            raise PayloadError(f"patch {i} larger than region")
        crop = _fit_crop(raw, rh, rw)
        img[r.slice()] = crop
        patches.append((i, code, ln))
    if off != len(body):
        raise PayloadError("trailing bytes")
    return DecodedPayload(img, w, h, (rows, cols), patches, base_len)
