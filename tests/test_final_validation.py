"""Final study: the MILP solver against an exact dynamic program, and the neural-codec length field."""

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from validate_final import mckp_dp

from med_semcom.codecs_ext import _len_field
from med_semcom.optimization import solve_milp


def test_milp_matches_exact_dp():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n, k = 16, 4
        u = rng.normal(0, 0.1, size=(n, k))
        u[:, 0] = 0
        c = rng.integers(50, 900, size=(n, k)).astype(float)
        c[:, 0] = 0
        fixed, budget = float(rng.integers(100, 600)), float(rng.integers(800, 6000))
        al = solve_milp(u, c, fixed, budget)
        assert al.status == "optimal" and al.total_cost <= budget
        opt = mckp_dp(u, c.astype(int), int(budget - fixed))
        assert abs(opt - al.objective) < 1e-5


def test_length_field_escape():
    assert _len_field(10) == struct.pack(">H", 10)
    assert _len_field(70000) == struct.pack(">HI", 0xFFFF, 70000)
