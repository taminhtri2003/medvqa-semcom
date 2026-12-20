import numpy as np
import pytest

from med_semcom.optimization import solve_bruteforce, solve_greedy, solve_milp


@pytest.mark.parametrize("seed", range(25))
def test_milp_matches_bruteforce(seed):
    rng = np.random.default_rng(seed)
    n, k = 6, 4
    u = rng.normal(0.5, 1.0, (n, k))
    u[:, 0] = 0
    c = np.sort(rng.integers(50, 800, (n, k)), 1).astype(float)
    c[:, 0] = 0
    fixed = 300.0
    B = fixed + rng.uniform(0.1, 0.7) * c[:, -1].sum()
    m, b, g = solve_milp(u, c, fixed, B), solve_bruteforce(u, c, fixed, B), solve_greedy(u, c, fixed, B)
    assert m.feasible and m.total_cost <= B
    assert abs(m.objective - b.objective) < 1e-6
    assert g.objective <= m.objective + 1e-6


def test_infeasible_when_base_exceeds_budget():
    u = np.ones((3, 2))
    c = np.ones((3, 2)) * 10
    assert not solve_milp(u, c, 100, 50).feasible
    assert not solve_greedy(u, c, 100, 50).feasible


def test_negative_utilities_select_none():
    u = -np.ones((4, 3))
    u[:, 0] = 0
    c = np.ones((4, 3))
    c[:, 0] = 0
    assert (solve_milp(u, c, 0, 100).choice == 0).all()
