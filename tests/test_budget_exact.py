import numpy as np

from med_semcom.baselines import roi_allocate
from med_semcom.roi_codec import build_candidates


def test_milp_payload_never_exceeds_budget(synth_image):
    ic = build_candidates(synth_image, 4, 4, 4, 30)
    rng = np.random.default_rng(1)
    u = np.concatenate([np.zeros((16, 1)), rng.random((16, 3))], 1)
    for B in [ic.fixed_cost - 1, ic.fixed_cost, ic.fixed_cost + 500, ic.fixed_cost + 3000, 10**6]:
        for solver in ("milp", "greedy"):
            r = roi_allocate(ic, u, B, solver)
            if B < ic.fixed_cost:
                assert not r.feasible
            else:
                assert r.feasible and r.nbytes <= B


def test_cost_model_is_exact(synth_image):
    ic = build_candidates(synth_image, 4, 4, 4, 30)
    u = np.ones((16, 4))
    u[:, 0] = 0
    r = roi_allocate(ic, u, ic.fixed_cost + 4000, "milp")
    c = ic.cost_matrix()
    pred = ic.fixed_cost + sum(c[i, ic.actions().index(a) + 1] for i, a in r.params["selection"].items())
    assert pred == r.nbytes
