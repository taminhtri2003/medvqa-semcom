"""Multiple-choice knapsack allocation: exact MILP (SciPy/HiGHS), greedy, brute force.

Decision x[i,k] in {0,1}, k=0 is 'none' (cost 0, utility 0).
    max  sum u[i,k] x[i,k]
    s.t. fixed_cost + sum c[i,k] x[i,k] <= budget,   sum_k x[i,k] = 1  for all i.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

TIE_EPS = 1e-9  # deterministic tie-break: among equal-utility solutions prefer fewer bytes


@dataclass
class Allocation:
    choice: np.ndarray  # (n_regions,) chosen action column index (0 = none)
    objective: float
    total_cost: float  # fixed + incremental (predicted bytes)
    status: str
    solve_time_s: float
    mip_gap: float | None = None
    feasible: bool = True


def _infeasible(n: int, fixed: float, status: str, t: float) -> Allocation:
    return Allocation(np.zeros(n, dtype=int), float("nan"), fixed, status, t, None, False)


def solve_milp(u: np.ndarray, c: np.ndarray, fixed: float, budget: float, time_limit: float = 10.0) -> Allocation:
    t0 = time.perf_counter()
    n, k = u.shape
    if fixed > budget:
        return _infeasible(n, fixed, "infeasible_base_exceeds_budget", time.perf_counter() - t0)
    u = u.copy()
    u[:, 0] = 0.0
    c = c.copy()
    c[:, 0] = 0.0
    obj = -(u - TIE_EPS * c).ravel()
    A_onehot = np.zeros((n, n * k))
    for i in range(n):
        A_onehot[i, i * k : (i + 1) * k] = 1
    cons = [LinearConstraint(A_onehot, 1, 1), LinearConstraint(c.ravel()[None, :], -np.inf, budget - fixed)]
    res = milp(
        obj,
        constraints=cons,
        integrality=np.ones(n * k),
        bounds=Bounds(0, 1),
        options={"time_limit": time_limit, "mip_rel_gap": 0.0},
    )
    dt = time.perf_counter() - t0
    if res.x is None:
        return _infeasible(n, fixed, f"milp_failed:{res.message}", dt)
    x = np.round(res.x).reshape(n, k)
    choice = x.argmax(1)
    cost = fixed + float(c[np.arange(n), choice].sum())
    objective = float(u[np.arange(n), choice].sum())
    gap = getattr(res, "mip_gap", None)
    status = "optimal" if res.status == 0 else f"status_{res.status}:{res.message}"
    return Allocation(choice, objective, cost, status, dt, gap, cost <= budget + 1e-9)


def solve_greedy(u: np.ndarray, c: np.ndarray, fixed: float, budget: float) -> Allocation:
    """Utility-per-byte greedy with incremental upgrades for the multiple-choice knapsack."""
    t0 = time.perf_counter()
    n, k = u.shape
    if fixed > budget:
        return _infeasible(n, fixed, "infeasible_base_exceeds_budget", time.perf_counter() - t0)
    choice = np.zeros(n, dtype=int)
    spent = fixed
    while True:
        best, best_r = None, 0.0
        for i in range(n):
            cu, cc = u[i, choice[i]], c[i, choice[i]]
            for j in range(1, k):
                du, dc = u[i, j] - cu, c[i, j] - cc
                if du <= 0 or spent + dc > budget:
                    continue
                r = du / max(dc, 1e-9)
                if r > best_r + 1e-15:
                    best, best_r = (i, j, dc), r
        if best is None:
            break
        i, j, dc = best
        choice[i] = j
        spent += dc
    obj = float(u[np.arange(n), choice].sum())
    return Allocation(choice, obj, spent, "greedy", time.perf_counter() - t0, None, spent <= budget + 1e-9)


def solve_bruteforce(u: np.ndarray, c: np.ndarray, fixed: float, budget: float) -> Allocation:
    """Exhaustive search (only for tiny instances: k**n combinations)."""
    t0 = time.perf_counter()
    n, k = u.shape
    if k**n > 2_000_000:
        raise ValueError("instance too large for brute force")
    u = u.copy()
    u[:, 0] = 0.0
    c = c.copy()
    c[:, 0] = 0.0
    best, best_obj, best_cost = None, -np.inf, np.inf
    rows = np.arange(n)
    for combo in itertools.product(range(k), repeat=n):
        idx = np.array(combo)
        cost = fixed + c[rows, idx].sum()
        if cost > budget:
            continue
        obj = u[rows, idx].sum()
        if obj > best_obj + 1e-12 or (abs(obj - best_obj) <= 1e-12 and cost < best_cost):
            best, best_obj, best_cost = idx, obj, cost
    if best is None:
        return _infeasible(n, fixed, "infeasible", time.perf_counter() - t0)
    return Allocation(best, float(best_obj), float(best_cost), "bruteforce", time.perf_counter() - t0)


def choice_to_selection(choice: np.ndarray, actions: list[str]) -> dict[int, str]:
    """Map column indices (0=none, j -> actions[j-1]) to a region->action dict."""
    return {i: actions[j - 1] for i, j in enumerate(choice) if j > 0}
