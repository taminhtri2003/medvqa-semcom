"""Additional single-stream codec baselines under the same exact-byte rule as resize+JPEG.

Every baseline sends one image bitstream in a 19-byte container (15-B header with W, H, scale, codec
and quality fields + 4-B CRC32, the same fixed overhead as MQ v2), so cost = 19 + len(stream).
The sender chooses the (resize scale, quality) pair with the highest client-side PSNR whose payload
fits the byte cap; if none fits, the client sends text only.

Codecs
  jpeg_c   baseline JPEG, compact stream (compact_codec: headers rebuilt by the receiver)
  webp     lossy WebP (libwebp via Pillow, method 4); RIFF overhead is ~26 B, left as is
  avif_c   AVIF (libavif/aom via Pillow, speed 6) with the ISOBMFF boxes rebuilt by the receiver
  j2k_c    JPEG 2000 Part 1 codestream (OpenJPEG, 9/7 irreversible, single quality layer, rate control
           by target ratio) with its main header rebuilt by the receiver
  mbt      learned codec of Minnen et al. (NeurIPS 2018), CompressAI 'mbt2018-mean' (mean-scale hyperprior,
           MSE-trained) qualities 1..8, exact entropy-coded strings; grayscale replicated to RGB, decoded
           channels averaged. (cheng2020-anchor was too slow: its autoregressive entropy coder runs serially.)

Template compaction (avif_c, j2k_c): for given (h, w, codec settings) the receiver encodes two fixed
template images and finds the header bytes that differ between them; these are length fields. A real
stream is sent without its header; the receiver copies the template header and adds the length
difference to each 4-byte field that ends at a differing byte. The sender checks that the rebuild is
byte-identical and otherwise sends the full stream (1-byte mode flag in both cases).
"""

from __future__ import annotations

import io
import struct
from functools import lru_cache

import numpy as np
from PIL import Image

from .base_codec import downscaled_size, psnr, resize
from .compact_codec import FIXED_OVERHEAD2, compact_decode, compact_encode

SCALES = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
CONTAINER = FIXED_OVERHEAD2  # 19 B for every single-stream payload
WEBP_Q = list(range(0, 101, 4))
AVIF_Q = list(range(0, 101, 4))
NEURAL_Q = [1, 2, 3, 4, 5, 6, 7, 8]


# raw encoders / decoders
def _pil_save(a: np.ndarray, fmt: str, **kw) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a, mode="L").save(b, fmt, **kw)
    return b.getvalue()


def _pil_load(b: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(b))
    im.load()
    return np.asarray(im.convert("L"), dtype=np.uint8)


def webp_encode(a: np.ndarray, q: int) -> bytes:
    return _pil_save(a, "WEBP", quality=int(q), method=4)


def avif_encode(a: np.ndarray, q: int) -> bytes:
    return _pil_save(a, "AVIF", quality=int(q), speed=6)


def j2k_encode(a: np.ndarray, target_bytes: int) -> bytes:
    ratio = max(1.0, a.size / max(16, target_bytes))
    return _pil_save(a, "JPEG2000", quality_mode="rates", quality_layers=[ratio], irreversible=True, codec="j2k")


# template compaction
def _split(full: bytes, kind: str) -> tuple[int, int]:
    """(header length, tail length) of a stream."""
    if kind == "avif":
        i = 0
        while i < len(full):
            n, t = struct.unpack(">I4s", full[i : i + 8])
            if t == b"mdat":
                return i + 8, 0
            i += n
        raise ValueError("no mdat")
    if kind == "j2k":
        k = full.find(b"\xff\x93")
        return k + 2, 2
    raise ValueError(kind)


@lru_cache(maxsize=2048)
def _templates(kind: str, h: int, w: int, param: int):
    enc = avif_encode if kind == "avif" else j2k_encode
    t0 = enc(np.zeros((h, w), np.uint8), param)
    rng = np.random.default_rng(12345)
    t1 = enc((rng.random((h, w)) * 255).astype(np.uint8), param if kind == "avif" else max(64, param // 2))
    h0, _ = _split(t0, kind)
    h1, _ = _split(t1, kind)
    if h0 != h1:
        return t0, None
    ends = [i + 1 for i in range(h0) if t0[i] != t1[i] and (i + 1 == h0 or t0[i + 1] == t1[i + 1])]
    return t0, ends


def template_compact(full: bytes, kind: str, h: int, w: int, param: int) -> bytes:
    t0, ends = _templates(kind, h, w, param)
    if ends is not None:
        hx, tx = _split(full, kind)
        s = b"\x00" + full[hx : len(full) - tx]
        if template_rebuild(s, kind, h, w, param) == full:
            return s
    return b"\x01" + full


def template_rebuild(s: bytes, kind: str, h: int, w: int, param: int) -> bytes:
    if s[0] == 1:
        return s[1:]
    t0, ends = _templates(kind, h, w, param)
    h0, tl0 = _split(t0, kind)
    body = s[1:]
    total = h0 + len(body) + tl0
    d = total - len(t0)
    hdr = bytearray(t0[:h0])
    for e in ends:
        v = struct.unpack(">I", bytes(hdr[e - 4 : e]))[0] + d
        hdr[e - 4 : e] = struct.pack(">I", v & 0xFFFFFFFF)
    return bytes(hdr) + body + t0[len(t0) - tl0 :]


# neural codec
class NeuralCodec:
    """CompressAI mbt2018-mean (pretrained, MSE), one model per quality, exact bitstreams."""

    def __init__(self, device: str = "cuda:0"):
        import torch
        from compressai.zoo import mbt2018_mean

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        self.torch = torch
        self.device = device
        self.models = {}
        for q in NEURAL_Q:
            m = mbt2018_mean(quality=q, pretrained=True).eval().to(device)
            m.update(force=True)
            self.models[q] = m

    def _pad(self, a: np.ndarray):
        h, w = a.shape
        H, W = -(-h // 64) * 64, -(-w // 64) * 64
        p = np.pad(a, ((0, H - h), (0, W - w)), mode="edge")
        x = self.torch.tensor(p, dtype=self.torch.float32, device=self.device)[None, None].repeat(1, 3, 1, 1) / 255.0
        return x

    def encode(self, a: np.ndarray, q: int) -> tuple[bytes, np.ndarray]:
        torch = self.torch
        m = self.models[q]
        with torch.inference_mode():
            out = m.compress(self._pad(a))
            strings = [s[0] for s in out["strings"]]
            rec = m.decompress([[s] for s in strings], out["shape"])["x_hat"]
        stream = b"".join(_len_field(len(s)) + s for s in strings)
        dec = (rec[0].mean(0).clamp(0, 1) * 255).round().byte().cpu().numpy()[: a.shape[0], : a.shape[1]]
        return stream, dec


def _len_field(n: int) -> bytes:
    """2-B length per string; 0xFFFF escapes to a further 4-B length (only for streams far above any cap)."""
    return struct.pack(">H", n) if n < 0xFFFF else struct.pack(">HI", 0xFFFF, n)


# budget rule
def _encode_point(codec: str, a_small: np.ndarray, q: int, neural: NeuralCodec | None = None):
    """-> (stream bytes, decoded small image)."""
    h, w = a_small.shape
    if codec == "jpeg_c":
        s, _ = compact_encode(a_small, q)
        return s, compact_decode(s, h, w, q)
    if codec == "webp":
        s = webp_encode(a_small, q)
        return s, _pil_load(s)
    if codec == "avif_c":
        full = avif_encode(a_small, q)
        return template_compact(full, "avif", h, w, q), _pil_load(full)
    if codec == "mbt":
        return neural.encode(a_small, q)
    raise ValueError(codec)


def best_single_stream(
    orig: np.ndarray, budget: int, codec: str, neural: NeuralCodec | None = None, cache: dict | None = None
) -> dict | None:
    """Highest client-PSNR (scale, quality) payload with CONTAINER + len(stream) <= budget, or None.
    cache maps (codec, scale, q) -> (nbytes, psnr) so several budgets reuse the same encodes."""
    cache = {} if cache is None else cache
    h, w = orig.shape
    best = None
    for sc in SCALES:
        sh, sw = downscaled_size(h, w, sc)
        if min(sh, sw) < 8:
            continue
        small = resize(orig, sh, sw)
        if codec == "j2k_c":
            cand = _j2k_fit(orig, small, sc, budget, cache)
            if cand and (best is None or cand["psnr"] > best["psnr"]):
                best = cand
            continue
        grid = {"jpeg_c": list(range(2, 96)), "webp": WEBP_Q, "avif_c": AVIF_Q, "mbt": NEURAL_Q}[codec]

        def point(q):
            k = (codec, sc, q)
            if k not in cache:
                s, dec_small = _encode_point(codec, small, q, neural)
                cache[k] = (CONTAINER + len(s), psnr(orig, resize(dec_small, h, w)))
            return cache[k]

        # bytes are (near-)monotone in quality: binary search the largest fitting q, then check 3 above
        lo, hi, fit = 0, len(grid) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            if point(grid[mid])[0] <= budget:
                fit, lo = mid, mid + 1
            else:
                hi = mid - 1
        if fit is None:
            continue
        for k2 in range(fit + 1, min(fit + 4, len(grid))):
            if point(grid[k2])[0] <= budget:
                fit = k2
        nb, ps = point(grid[fit])
        if best is None or ps > best["psnr"]:
            best = {"codec": codec, "scale": sc, "quality": grid[fit], "bytes": nb, "psnr": ps}
    return best


def _j2k_fit(orig, small, sc, budget, cache):
    """Largest OpenJPEG target size whose payload fits (bisection; OpenJPEG rate control under- or
    overshoots by a few percent, so the target is searched rather than set to the budget)."""
    h, w = orig.shape
    sh, sw = small.shape

    def point(t):
        k = ("j2k_c", sc, t)
        if k not in cache:
            full = j2k_encode(small, t)
            s = template_compact(full, "j2k", sh, sw, t)
            cache[k] = (CONTAINER + len(s), psnr(orig, resize(_pil_load(full), h, w)))
        return cache[k]

    lo, hi, best = 40, max(41, 2 * budget), None
    for _ in range(12):
        if lo > hi:
            break
        mid = (lo + hi) // 2
        if point(mid)[0] <= budget:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    if best is None:
        return None
    nb, ps = point(best)
    return {"codec": "j2k_c", "scale": sc, "quality": int(best), "bytes": nb, "psnr": ps}


def reconstruct(orig: np.ndarray, choice: dict, neural: NeuralCodec | None = None) -> tuple[np.ndarray, int]:
    """Re-encode a chosen point; return (server-side decoded image at native size, exact payload bytes).
    The decode path uses only the transmitted stream (plus the shared templates / codec tables)."""
    h, w = orig.shape
    sc, q, codec = choice["scale"], choice["quality"], choice["codec"]
    sh, sw = downscaled_size(h, w, sc)
    small = resize(orig, sh, sw)
    if codec == "j2k_c":
        full = j2k_encode(small, q)
        s = template_compact(full, "j2k", sh, sw, q)
        dec = _pil_load(template_rebuild(s, "j2k", sh, sw, q))
    elif codec == "avif_c":
        s = template_compact(avif_encode(small, q), "avif", sh, sw, q)
        dec = _pil_load(template_rebuild(s, "avif", sh, sw, q))
    else:
        s, dec = _encode_point(codec, small, q, neural)
    nb = CONTAINER + len(s)
    assert nb == choice["bytes"], (nb, choice)
    return resize(dec, h, w), nb
