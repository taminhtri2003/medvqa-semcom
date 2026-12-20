"""GPU test (opt-in: RUN_GPU_TESTS=1 GPU_ID=<id>): greedy answers and NLL are deterministic; weights frozen."""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_GPU_TESTS") != "1", reason="set RUN_GPU_TESTS=1")


def test_deterministic_and_frozen(synth_image, tmp_path):
    from med_semcom.model_backend import MedGemmaBackend, PredictionCache

    vlm = MedGemmaBackend(device=f"cuda:{os.environ.get('GPU_ID', '0')}", cache=PredictionCache(tmp_path / "c.sqlite"))
    assert not any(p.requires_grad for p in vlm.model.parameters())
    a1 = vlm._generate([synth_image], ["What is shown?"])
    a2 = vlm._generate([synth_image], ["What is shown?"])
    assert a1 == a2
    n1 = vlm._score([synth_image], "What is shown?", "circle")
    n2 = vlm._score([synth_image], "What is shown?", "circle")
    assert np.allclose(n1, n2, atol=1e-3)
