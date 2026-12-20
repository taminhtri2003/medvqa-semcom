from med_semcom.baselines import global_jpeg, resize_jpeg


def test_jpeg_and_resize_fit_budget(synth_image):
    for B in (400, 800, 1500, 3000, 8000):
        for fn in (global_jpeg, resize_jpeg):
            r = fn(synth_image, B)
            if r.feasible:
                assert r.nbytes <= B
    assert resize_jpeg(synth_image, 800).feasible


def test_global_jpeg_uses_max_quality(synth_image):
    from med_semcom.roi_codec import encode_global

    r = global_jpeg(synth_image, 3000)
    q = r.params["quality"]
    if q < 95:
        assert len(encode_global(synth_image, 1.0, q + 1)) > 3000 or len(encode_global(synth_image, 1.0, q + 4)) > 3000
