"""Compact JPEG streams and the "MQ v2" container (header-sharing, byte-exact, lossless w.r.t. JPEG).

A baseline grayscale JPEG written by libjpeg (Pillow) carries ~185-200 B of headers: SOI, APP0/JFIF,
DQT (quantization table, 69 B), SOF0, one or two DHT segments, SOS and EOI. For a small crop this is
up to half of its bytes. Sender and receiver share the codec library, so the receiver can rebuild
everything except the Huffman tables from (height, width, quality):

    compact stream = [mode u8] [DHT payload, only if mode == OPT] [entropy-coded scan data]

mode STD: the scan was coded with the standard (Annex K) Huffman tables (optimize=False);
mode OPT: the scan used image-optimized tables; their DHT segments are sent verbatim (without the
          0xFFC4 markers, which the receiver re-inserts from the length fields).
The sender encodes both and keeps the shorter one. The rebuilt JPEG equals the sender's JPEG byte for
byte (asserted in tests), so decoded pixels are identical to the standard container: teacher labels
and VLM inputs are unchanged, only the byte cost falls.

Container MQ v2 (big-endian):
    header 15 B: magic 'MR' | version u8 | W u16 | H u16 | base_scale_x10 u8 | base_quality u8 |
                 grid (rows<<4 | cols) u8 | n_patches u8 | base_len u32
    base   compact stream
    patches n x (4 B record [region u8 | action u8 | len u16] + compact crop stream)
    trailer 4 B CRC32
len(payload) = FIXED_OVERHEAD + |base| + sum_i (PATCH_RECORD + |crop_i|), costs stay additive.
Crop quality and scale are implied by the action code (shared action table), crop size by the grid.
"""

from __future__ import annotations

import io
import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from .base_codec import decode_base, downscaled_size, jpeg_decode, resize
from .region_utils import grid_regions

MODE_STD, MODE_OPT = 0, 1
MAGIC2 = b"MR"
VERSION2 = 2
HEADER_FMT2 = ">2sBHHBBBBI"  # magic, ver, W, H, scale*10, base_q, grid, n_patches, base_len
HEADER_SIZE2 = struct.calcsize(HEADER_FMT2)  # 15
PATCH_FMT2 = ">BBH"
PATCH_RECORD2 = struct.calcsize(PATCH_FMT2)  # 4
CRC_SIZE = 4
FIXED_OVERHEAD2 = HEADER_SIZE2 + CRC_SIZE  # 19


class CompactError(ValueError):
    pass


def _encode(arr: np.ndarray, quality: int, optimize: bool) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(
        buf, format="JPEG", quality=int(quality), optimize=optimize, progressive=False, subsampling=0
    )
    return buf.getvalue()


def _segments(b: bytes) -> tuple[list[tuple[int, bytes]], bytes]:
    """Split a baseline JPEG into [(marker, segment payload incl. length)] up to SOS, and the scan data."""
    if b[:2] != b"\xff\xd8":
        raise CompactError("not a JPEG")
    i, segs = 2, []
    while True:
        if b[i] != 0xFF:
            raise CompactError("bad marker")
        m = b[i + 1]
        ln = (b[i + 2] << 8) | b[i + 3]
        segs.append((m, b[i + 2 : i + 2 + ln]))
        i += 2 + ln
        if m == 0xDA:
            break
    if b[-2:] != b"\xff\xd9":
        raise CompactError("missing EOI")
    return segs, b[i:-2]


@lru_cache(maxsize=4096)
def _template(h: int, w: int, quality: int) -> tuple[bytes, bytes, bytes]:
    """(prefix before DHT, standard DHT segments, SOS segment) of libjpeg's output for an (h, w, q) image."""
    segs, _ = _segments(_encode(np.zeros((h, w), np.uint8), quality, optimize=False))
    pre = b"\xff\xd8" + b"".join(b"\xff" + bytes([m]) + p for m, p in segs if m not in (0xC4, 0xDA))
    dht = b"".join(b"\xff\xc4" + p for m, p in segs if m == 0xC4)
    sos = b"".join(b"\xff\xda" + p for m, p in segs if m == 0xDA)
    return pre, dht, sos


def compact_encode(arr: np.ndarray, quality: int) -> tuple[bytes, bytes]:
    """Return (compact stream, equivalent standard JPEG). The shorter of STD/OPT Huffman coding is kept."""
    best = None
    for mode, opt in ((MODE_STD, False), (MODE_OPT, True)):
        full = _encode(arr, quality, opt)
        segs, data = _segments(full)
        body = bytes([mode])
        if mode == MODE_OPT:
            body += b"".join(p for m, p in segs if m == 0xC4)  # each payload starts with its own length
        body += data
        if best is None or len(body) < len(best[0]):
            best = (body, full)
    return best


def compact_to_jpeg(stream: bytes, h: int, w: int, quality: int) -> bytes:
    """Receiver: rebuild the standard JPEG from a compact stream and the shared (h, w, quality)."""
    if not stream:
        raise CompactError("empty stream")
    mode, rest = stream[0], stream[1:]
    pre, dht_std, sos = _template(h, w, quality)
    if mode == MODE_STD:
        dht = dht_std
    elif mode == MODE_OPT:
        n_std = dht_std.count(b"\xff\xc4")  # same number of tables as the standard header (2 for grayscale)
        dht, off = b"", 0
        for _ in range(n_std):
            ln = (rest[off] << 8) | rest[off + 1]
            dht += b"\xff\xc4" + rest[off : off + ln]
            off += ln
        rest = rest[off:]
    else:
        raise CompactError(f"bad mode {mode}")
    return pre + dht + sos + rest + b"\xff\xd9"


def compact_decode(stream: bytes, h: int, w: int, quality: int) -> np.ndarray:
    return jpeg_decode(compact_to_jpeg(stream, h, w, quality))


# MQ v2 container
@dataclass
class CompactCandidates:
    """Compact re-coding of an ImageCandidates family: same pixels, fewer bytes."""

    ic: object  # roi_codec.ImageCandidates
    base_quality: int
    base_stream: bytes
    crop_streams: dict  # (region, action) -> compact bytes
    action_quality: dict  # action -> (scale, quality)

    @property
    def fixed_cost(self) -> int:
        return FIXED_OVERHEAD2 + len(self.base_stream)

    def cost(self, key) -> int:
        return PATCH_RECORD2 + len(self.crop_streams[key])

    def cost_matrix(self) -> np.ndarray:
        acts = self.ic.actions()
        c = np.zeros((len(self.ic.regions), len(acts) + 1))
        for i, a in self.ic.cands:
            c[i, acts.index(a) + 1] = self.cost((i, a))
        return c


ACTION_CODES = ("none", "low", "medium", "high")


def compact_family(ic, action_quality: dict) -> CompactCandidates:
    """Re-encode the base and every crop of `ic` as compact streams (pixels identical by construction)."""
    h, w = ic.original.shape
    sh, sw = downscaled_size(h, w, ic.base_scale)
    base_small = resize(ic.original, sh, sw)
    bs, full = compact_encode(base_small, ic.base_quality)
    assert jpeg_decode(full).shape == (sh, sw)
    crops = {}
    for (i, a), cd in ic.cands.items():
        sc, q = action_quality[a]
        crop = np.ascontiguousarray(ic.original[cd.region.slice()])
        if sc != 1:
            crop = resize(crop, *downscaled_size(*crop.shape, sc))
        crops[(i, a)] = compact_encode(crop, q)[0]
    return CompactCandidates(ic, ic.base_quality, bs, crops, action_quality)


def recode_base(cc: CompactCandidates, scale: float, quality: int) -> tuple[bytes, np.ndarray]:
    """Compact base stream at another (scale, quality) and its server-side reconstruction."""
    h, w = cc.ic.original.shape
    sh, sw = downscaled_size(h, w, scale)
    s, full = compact_encode(resize(cc.ic.original, sh, sw), quality)
    return s, resize(jpeg_decode(full), h, w)


def encode_payload_v2(cc: CompactCandidates, selection: dict, base: tuple | None = None) -> bytes:
    """base: optional (scale, quality, stream) overriding the family's base (fill-up rule)."""
    ic = cc.ic
    scale, q, bstream = (ic.base_scale, cc.base_quality, cc.base_stream) if base is None else base
    sel = sorted((i, a) for i, a in selection.items() if a != "none")
    h, w = ic.original.shape
    grid = (ic.rows << 4) | ic.cols
    body = struct.pack(HEADER_FMT2, MAGIC2, VERSION2, w, h, int(round(scale * 10)), q, grid, len(sel), len(bstream))
    body += bstream
    for i, a in sel:
        s = cc.crop_streams[(i, a)]
        if len(s) > 0xFFFF:
            raise CompactError("crop too long for u16 length")
        body += struct.pack(PATCH_FMT2, i, ACTION_CODES.index(a), len(s)) + s
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def encode_single_v2(arr: np.ndarray, scale: float, quality: int) -> bytes:
    """Single-stream (resize+JPEG) payload in the compact container: base only, 1x1 grid, no patches."""
    h, w = arr.shape
    sh, sw = downscaled_size(h, w, scale)
    s, _ = compact_encode(resize(arr, sh, sw), quality)
    body = struct.pack(HEADER_FMT2, MAGIC2, VERSION2, w, h, int(round(scale * 10)), quality, (1 << 4) | 1, 0, len(s)) + s
    return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)


def decode_payload_v2(payload: bytes, action_quality: dict) -> np.ndarray:
    """Server-side decoder for MQ v2: uses only the payload and the shared action table."""
    if len(payload) < FIXED_OVERHEAD2:
        raise CompactError("payload too short")
    body, crc = payload[:-CRC_SIZE], struct.unpack(">I", payload[-CRC_SIZE:])[0]
    if zlib.crc32(body) & 0xFFFFFFFF != crc:
        raise CompactError("CRC mismatch")
    magic, ver, w, h, s10, bq, grid, n, blen = struct.unpack(HEADER_FMT2, body[:HEADER_SIZE2])
    if magic != MAGIC2 or ver != VERSION2:
        raise CompactError("bad magic/version")
    scale = s10 / 10
    rows, cols = grid >> 4, grid & 15
    off = HEADER_SIZE2
    sh, sw = downscaled_size(h, w, scale)
    img = decode_base(compact_to_jpeg(body[off : off + blen], sh, sw, bq), h, w).copy()
    off += blen
    regs = grid_regions(h, w, rows, cols)
    for _ in range(n):
        i, code, ln = struct.unpack(PATCH_FMT2, body[off : off + PATCH_RECORD2])
        off += PATCH_RECORD2
        r = regs[i]
        sc, q = action_quality[ACTION_CODES[code]]
        rh, rw = r.y1 - r.y0, r.x1 - r.x0
        ch, cw = downscaled_size(rh, rw, sc) if sc != 1 else (rh, rw)
        crop = compact_decode(body[off : off + ln], ch, cw, q)
        off += ln
        img[r.slice()] = crop if crop.shape == (rh, rw) else resize(crop, rh, rw)
    if off != len(body):
        raise CompactError("trailing bytes")
    return img
