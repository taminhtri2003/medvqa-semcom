"""v2 allocation: JOINT base-layer + ROI selection with interaction terms (P1 + P3), exact MILP (HiGHS).

Options b = 1..nB. Each option has an exact fixed cost F_b (container + base JPEG) and a predicted value v_b
(minus the predicted answer NLL relative to a reference base). Crop-capable options additionally carry an ROI
utility matrix U_b (n, 1+k) (column 0 = none) with exact incremental crop costs C_b, and optional pairwise
interaction weights W_b (n, n), W_b[i, j] <= 0 (redundancy), applied when regions i and j are BOTH enhanced.

    max  sum_b v_b z_b + sum_{b,i,q>0} U_b[i,q] x_biq + sum_{b,i<j} W_b[i,j] s_bij
    s.t. sum_b z_b = 1
         sum_{q>0} x_biq <= z_b                       (crops only under the chosen crop-capable base)
         sum_b F_b z_b + sum_{b,i,q>0} C_b[i,q] x_biq <= B
         s_bij >= y_bi + y_bj - 1,  s_bij >= 0,  y_bi = sum_{q>0} x_biq   (exact linearisation since W <= 0)
         z, x binary.
Every option that is a plain resize+JPEG payload is crop-free, so the conventional baseline is always a
feasible point of this program (dominance under the predicted objective).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

TIE_EPS = 1e-9


@dataclass
class Option:
    key: tuple
    fixed: int
    value: float
    U: np.ndarray | None = None  # (n, 1+k)
    C: np.ndarray | None = None  # (n, 1+k)
    W: np.ndarray | None = None  # (n, n), <= 0, only upper triangle used
    meta: dict = field(default_factory=dict)


@dataclass
class JointSolution:
    option: int
    choice: np.ndarray | None  # (n,) column index or None for crop-free options
    objective: float
    total_cost: float
    status: str
    solve_time_s: float
    feasible: bool


def solve_joint(options: list[Option], budget: float, time_limit: float = 3.0) -> JointSolution:
    t0 = time.perf_counter()
    ok = [o for o in options if o.fixed <= budget]
    if not ok:
        return JointSolution(-1, None, float("nan"), float("nan"), "infeasible", time.perf_counter() - t0, False)
    # variable layout
    idx, nvar = [], 0
    for o in options:
        ent = {"z": nvar}
        nvar += 1
        if o.U is not None:
            n, k = o.U.shape
            ent["x"] = nvar
            nvar += n * (k - 1)
            pairs = []
            if o.W is not None:
                for i in range(n):
                    for j in range(i + 1, n):
                        if o.W[i, j] < 0:
                            pairs.append((i, j))
            ent["pairs"] = pairs
            ent["s"] = nvar
            nvar += len(pairs)
        idx.append(ent)
    obj = np.zeros(nvar)
    cost = np.zeros(nvar)
    ub = np.ones(nvar)
    rows = []  # (coeff dict, lo, hi)
    for o, ent in zip(options, idx):
        obj[ent["z"]] = o.value - TIE_EPS * o.fixed
        cost[ent["z"]] = o.fixed
        if o.fixed > budget:
            ub[ent["z"]] = 0
        if o.U is None:
            continue
        n, k = o.U.shape
        for i in range(n):
            row = {ent["z"]: -1.0}
            for q in range(1, k):
                v = ent["x"] + i * (k - 1) + (q - 1)
                obj[v] = o.U[i, q] - TIE_EPS * o.C[i, q]
                cost[v] = o.C[i, q]
                row[v] = 1.0
            rows.append((row, -np.inf, 0.0))
        for p, (i, j) in enumerate(ent["pairs"]):
            sv = ent["s"] + p
            obj[sv] = o.W[i, j]
            row = {sv: -1.0}
            for q in range(1, k):
                row[ent["x"] + i * (k - 1) + (q - 1)] = 1.0
                row[ent["x"] + j * (k - 1) + (q - 1)] = 1.0
            rows.append((row, -np.inf, 1.0))  # y_i + y_j - s <= 1
    A = lil_matrix((len(rows) + 2, nvar))
    lo, hi = [], []
    for r, (row, a, b) in enumerate(rows):
        for v, c in row.items():
            A[r, v] = c
        lo.append(a)
        hi.append(b)
    for ent in idx:
        A[len(rows), ent["z"]] = 1
    lo.append(1)
    hi.append(1)
    A[len(rows) + 1, :] = cost[None, :]
    lo.append(-np.inf)
    hi.append(budget)
    integ = np.ones(nvar)
    for ent in idx:  # s variables are continuous (tight at optimum)
        if "s" in ent:
            integ[ent["s"]: ent["s"] + len(ent["pairs"])] = 0
    res = milp(-obj, constraints=[LinearConstraint(A.tocsr(), lo, hi)], integrality=integ, bounds=Bounds(0, ub),
               options={"time_limit": time_limit, "mip_rel_gap": 0.0})
    dt = time.perf_counter() - t0
    if res.x is None:  # time limit without incumbent: best base option alone (always feasible, no crops)
        fb = max((b for b, o in enumerate(options) if o.fixed <= budget), key=lambda b: options[b].value)
        o = options[fb]
        ch = np.zeros(o.U.shape[0], int) if o.U is not None else None
        return JointSolution(fb, ch, float(o.value), float(o.fixed), f"fallback_base_only:{res.message}", dt, True)
    x = res.x
    b = int(np.argmax([x[e["z"]] for e in idx]))
    o, ent = options[b], idx[b]
    choice = None
    total = float(o.fixed)
    objective = float(o.value)
    if o.U is not None:
        n, k = o.U.shape
        xb = np.round(x[ent["x"]: ent["x"] + n * (k - 1)]).reshape(n, k - 1)
        choice = np.where(xb.max(1) > 0.5, xb.argmax(1) + 1, 0)
        total += float(o.C[np.arange(n), choice].sum())
        objective += float(o.U[np.arange(n), choice].sum())
        if o.W is not None:
            on = choice > 0
            objective += float(sum(o.W[i, j] for i in range(n) for j in range(i + 1, n) if on[i] and on[j]))
    status = "optimal" if res.status == 0 else f"status_{res.status}"
    return JointSolution(b, choice, objective, total, status, dt, total <= budget + 1e-9)


def joint_bruteforce(options: list[Option], budget: float) -> tuple[float, int, np.ndarray | None]:
    """Exhaustive check for tiny instances (tests)."""
    import itertools

    best = (-np.inf, -1, None)
    for b, o in enumerate(options):
        if o.fixed > budget:
            continue
        if o.U is None:
            if o.value > best[0]:
                best = (o.value, b, None)
            continue
        n, k = o.U.shape
        for combo in itertools.product(range(k), repeat=n):
            c = np.array(combo)
            cost = o.fixed + o.C[np.arange(n), c].sum()
            if cost > budget:
                continue
            val = o.value + o.U[np.arange(n), c].sum()
            if o.W is not None:
                val += sum(o.W[i, j] for i in range(n) for j in range(i + 1, n) if c[i] > 0 and c[j] > 0)
            if val > best[0] + 1e-12:
                best = (val, b, c)
    return best
