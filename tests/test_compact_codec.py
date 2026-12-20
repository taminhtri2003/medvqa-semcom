"""MQ v2 compact container: rebuilt JPEGs are byte-identical, pixels equal the standard container,
sizes are exact and additive, and every stream is shorter than its standard JPEG."""

import numpy as np
import pytest

from med_semcom.base_codec import jpeg_encode
from med_semcom.compact_codec import (
    FIXED_OVERHEAD2,
    PATCH_RECORD2,
    compact_encode,
    compact_family,
    compact_to_jpeg,
    decode_payload_v2,
    encode_payload_v2,
    encode_single_v2,
)
from med_semcom.roi_codec import DEFAULT_ACTION_QUALITY, build_candidates, decode_payload, encode_global, encode_payload


def _img(h, w, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    a = 120 + 60 * np.sin(x / 9.0) * np.cos(y / 13.0) + rng.normal(0, 12, (h, w))
    return np.clip(a, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("shape,q", [((64, 64), 50), ((37, 91), 85), ((256, 200), 40), ((8, 8), 10)])
def test_rebuild_is_byte_identical(shape, q):
    a = _img(*shape)
    s, full = compact_encode(a, q)
    assert compact_to_jpeg(s, *shape, q) == full
    assert len(s) < len(jpeg_encode(a, q))


def test_container_matches_standard_pixels_and_sizes():
    a = _img(203, 177, 3)
    ic = build_candidates(a, 4, 4, 4, 40, DEFAULT_ACTION_QUALITY)
    cc = compact_family(ic, DEFAULT_ACTION_QUALITY)
    rng = np.random.default_rng(1)
    for _ in range(6):
        sel = {int(i): str(rng.choice(["low", "medium", "high"])) for i in rng.choice(16, 5, replace=False)}
        p2 = encode_payload_v2(cc, sel)
        assert len(p2) == FIXED_OVERHEAD2 + len(cc.base_stream) + sum(cc.cost((i, a_)) for i, a_ in sel.items())
        assert np.array_equal(decode_payload_v2(p2, DEFAULT_ACTION_QUALITY), decode_payload(encode_payload(ic, sel)).image)
        assert len(p2) < len(encode_payload(ic, sel))
    assert all(PATCH_RECORD2 + len(cc.crop_streams[k]) < ic.cands[k].cost for k in ic.cands)


def test_single_stream_matches_resize_jpeg():
    a = _img(300, 260, 5)
    for sc, q in [(1, 50), (2, 30), (3, 70)]:
        p1, p2 = encode_global(a, sc, q), encode_single_v2(a, sc, q)
        assert np.array_equal(decode_payload_v2(p2, DEFAULT_ACTION_QUALITY), decode_payload(p1).image)
        assert len(p2) < len(p1)
