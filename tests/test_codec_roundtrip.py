import struct

import numpy as np
import pytest

from med_semcom.roi_codec import FIXED_OVERHEAD, PayloadError, build_candidates, decode_payload, encode_payload, predicted_size


def test_roundtrip_base_only(synth_image):
    ic = build_candidates(synth_image, 4, 4, 4, 30)
    p = encode_payload(ic, {})
    d = decode_payload(p)
    assert np.array_equal(d.image, ic.base_decoded)
    assert len(p) == FIXED_OVERHEAD + len(ic.base_stream)


def test_roundtrip_with_patches_matches_sender_view(synth_image):
    ic = build_candidates(synth_image, 4, 4, 4, 30)
    sel = {0: "high", 5: "low", 15: "medium"}
    d = decode_payload(encode_payload(ic, sel))
    exp = ic.base_decoded.copy()
    for i, a in sel.items():
        exp[ic.regions[i].slice()] = ic.cands[(i, a)].decoded
    assert np.array_equal(d.image, exp)
    assert [(i, c) for i, c, _ in d.patches] == [(0, 3), (5, 1), (15, 2)]


def test_decoder_uses_only_payload(synth_image):
    """Server output must be identical when the client original is destroyed after encoding."""
    img = synth_image.copy()
    ic = build_candidates(img, 4, 4, 4, 30)
    p = encode_payload(ic, {3: "high"})
    ref = decode_payload(p).image.copy()
    ic.original[:] = 0
    img[:] = 255
    assert np.array_equal(decode_payload(p).image, ref)


def test_crc_detects_corruption(synth_image):
    ic = build_candidates(synth_image, 4, 4, 4, 30)
    p = bytearray(encode_payload(ic, {1: "low"}))
    p[30] ^= 0xFF
    with pytest.raises(PayloadError):
        decode_payload(bytes(p))


def test_header_fields(synth_image):
    ic = build_candidates(synth_image, 2, 3, 2, 50)
    p = encode_payload(ic, {4: "high"})
    magic, ver, _, w, h, s10, r, c, bl, n = struct.unpack(">2sBBHHBBBIB", p[:16])
    assert (magic, w, h, r, c, n, s10) == (b"MQ", 240, 200, 2, 3, 1, 20)
    assert bl == len(ic.base_stream)
    assert predicted_size(ic, {4: "high"}) == len(p)
