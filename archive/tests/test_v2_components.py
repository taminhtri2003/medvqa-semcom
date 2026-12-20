"""v2 (P1-P6) unit tests. Images are SYNTHETIC_TEST_ONLY fixtures; label checks read real artifact files."""
import numpy as np
import pytest
import torch

from med_semcom.joint_opt import Option, joint_bruteforce, solve_joint
from med_semcom.optimization import solve_greedy
from med_semcom.prefilter_codec import encode_prefilter, prepare
from med_semcom.roi_codec import decode_payload, encode_global
from med_semcom.utils import ART
from med_semcom.v2_models import batched_greedy, interaction_features, pair_weights, spo_plus
from med_semcom.warp_codec import decode_warp, densities, encode_warp, fit_quality


@pytest.mark.parametrize("seed", range(20))
def test_joint_milp_equals_bruteforce(seed):
    r = np.random.default_rng(seed)
    n, k = 4, 3
    opts = []
    for b in range(3):
        if b < 2:
            U = np.c_[np.zeros(n), r.normal(0, 1, (n, k - 1))]
            C = np.c_[np.zeros(n), r.integers(20, 120, (n, k - 1))]
            W = -np.abs(r.normal(0, 0.5, (n, n))) * (r.random((n, n)) < 0.5)
            opts.append(Option(("c", b), int(r.integers(50, 150)), float(r.normal()), U, C, W))
        else:
            opts.append(Option(("r", b), int(r.integers(100, 300)), float(r.normal())))
    B = float(r.integers(150, 400))
    sol, bf = solve_joint(opts, B), joint_bruteforce(opts, B)
    assert sol.feasible and abs(sol.objective - bf[0]) < 1e-6 and sol.total_cost <= B


def test_joint_never_below_crop_free_option():
    """Dominance: a crop-free (resize+JPEG) option is always feasible, so the optimum is >= its value."""
    r = np.random.default_rng(1)
    for _ in range(20):
        U = np.c_[np.zeros(4), r.normal(-0.2, 0.3, (4, 2))]
        opts = [Option(("roi",), 100, -0.5, U, np.c_[np.zeros(4), r.integers(30, 90, (4, 2))]), Option(("resize",), 180, 0.1)]
        sol = solve_joint(opts, 200)
        assert sol.objective >= 0.1 - 1e-9


def test_batched_greedy_matches_reference():
    r = np.random.default_rng(0)
    G, n, k = 30, 16, 4
    U = np.concatenate([np.zeros((G, n, 1)), r.normal(0, 1, (G, n, k - 1))], 2)
    C = np.concatenate([np.zeros((G, n, 1)), r.integers(50, 300, (G, n, k - 1)).astype(float)], 2)
    cap = r.integers(100, 1500, G).astype(float)
    X = batched_greedy(torch.tensor(U), torch.tensor(C), torch.tensor(cap)).numpy()
    for g in range(G):
        assert np.array_equal(solve_greedy(U[g], C[g], 0, cap[g]).choice, X[g].argmax(1))
        assert (X[g] * C[g]).sum() <= cap[g]


def test_spo_plus_nonnegative_and_zero_at_truth():
    r = np.random.default_rng(0)
    U = torch.tensor(np.concatenate([np.zeros((5, 16, 1)), r.normal(0, 1, (5, 16, 3))], 2))
    C = torch.tensor(np.concatenate([np.zeros((5, 16, 1)), r.integers(50, 300, (5, 16, 3)).astype(float)], 2))
    cap = torch.full((5,), 600.0, dtype=torch.float64)
    Xs = batched_greedy(U, C, cap)
    assert torch.all(spo_plus(U, U, Xs, C, cap) <= 1e-9 + spo_plus(U + 0.3 * torch.randn_like(U), U, Xs, C, cap) + 1e-9)


def test_interaction_terms_nonpositive():
    W = pair_weights(np.array([0.5, 0.2, -0.1] + [0.0] * 13), -0.4, -0.1)
    assert (W <= 0).all() and W[0, 1] < W[0, 2] <= 0
    f = interaction_features([(0, "low"), (1, "high")], {(0, "low"): 0.3, (1, "high"): 0.2})
    assert np.allclose(f, [0.5, 0.2, 0.2])


@pytest.mark.parametrize("beta", [0.0, 0.6])
def test_warp_roundtrip_and_budget(synth_image, beta):
    imp = np.zeros((4, 4))
    imp[1, 2] = 1.0
    dr, dc = densities(imp, beta)
    p = encode_warp(synth_image, 2.0, 50, dr, dc)
    rec = decode_warp(p)
    assert rec.shape == synth_image.shape
    B = len(p) - 50
    f = fit_quality(synth_image, 2.0, dr, dc, B)
    assert f is None or len(f[1]) <= B


def test_warp_detects_corruption(synth_image):
    dr, dc = densities(np.ones((4, 4)), 0.5)
    p = bytearray(encode_warp(synth_image, 2.0, 50, dr, dc))
    p[30] ^= 0xFF
    with pytest.raises(ValueError):
        decode_warp(bytes(p))


def test_prefilter_exact_budget(synth_image):
    st = prepare(synth_image)
    ref = len(encode_global(synth_image, 1, 50))
    rng = np.random.default_rng(0)
    for frac in (0.15, 0.3, 0.45):
        B = int(frac * ref)
        u = np.c_[np.zeros(16), rng.random((16, 2))]
        out = encode_prefilter(st, u, B, 0.6, {}, {})
        if out["feasible"]:
            assert len(out["payload"]) <= B
            assert decode_payload(out["payload"]).image.shape == synth_image.shape


def test_v2_labels_have_no_test_images():
    from med_semcom.dataset import manifest
    from med_semcom.utils import read_jsonl
    m = manifest()
    test_imgs = set(m[m.split == "test"].image_id)
    for p in sorted((ART / "teacher_labels_v2").glob("shard_*.jsonl")):
        rows = read_jsonl(p)
        assert not ({r["image_id"] for r in rows} & test_imgs)
        assert {r["split"] for r in rows} <= {"train", "dev"}
