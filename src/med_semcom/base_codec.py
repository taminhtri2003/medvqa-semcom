"""Standard-format (baseline JPEG, PIL/libjpeg) encode/decode for 8-bit grayscale arrays."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

JPEG_KW = dict(optimize=True, progressive=False, subsampling=0)


def jpeg_encode(arr: np.ndarray, quality: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="JPEG", quality=int(quality), **JPEG_KW)
    return buf.getvalue()


def jpeg_decode(b: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(b))
    im.load()
    return np.asarray(im.convert("L"), dtype=np.uint8)


def png_size(arr: np.ndarray) -> int:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG", optimize=True)
    return len(buf.getvalue())


def downscaled_size(h: int, w: int, scale: int) -> tuple[int, int]:
    return max(1, int(round(h / scale))), max(1, int(round(w / scale)))


def resize(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    if arr.shape == (h, w):
        return arr
    im = Image.fromarray(arr, mode="L")
    # LANCZOS for down-sampling at the client, BICUBIC for up-sampling at the server (documented).
    method = Image.LANCZOS if (h < arr.shape[0]) else Image.BICUBIC
    return np.asarray(im.resize((w, h), method), dtype=np.uint8)


def encode_base(arr: np.ndarray, scale: int, quality: int) -> bytes:
    h, w = arr.shape
    sh, sw = downscaled_size(h, w, scale)
    return jpeg_encode(resize(arr, sh, sw), quality)


def decode_base(b: bytes, h: int, w: int) -> np.ndarray:
    """Server side: decode base JPEG and up-sample (bicubic) to the signalled native size."""
    return resize(jpeg_decode(b), h, w)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, data_range=255))
