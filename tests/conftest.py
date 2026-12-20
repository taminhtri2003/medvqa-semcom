import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def synth_image():
    """SYNTHETIC_TEST_ONLY: smooth gradient + disc + noise, 8-bit grayscale."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:200, 0:240]
    a = 60 + 0.5 * x + 0.3 * y + 80 * (((x - 120) ** 2 + (y - 90) ** 2) < 40**2) + rng.normal(0, 6, (200, 240))
    return np.clip(a, 0, 255).astype(np.uint8)
