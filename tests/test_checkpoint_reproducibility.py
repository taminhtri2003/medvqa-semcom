import numpy as np
import torch

from med_semcom.training import train_qcain


def _toy(n_groups=12, seed=0):
    rng = np.random.default_rng(seed)
    N = n_groups * 48
    b = {
        "reg": rng.normal(size=(N, 512)).astype(np.float32),
        "glob": rng.normal(size=(N, 512)).astype(np.float32),
        "txt": rng.normal(size=(N, 512)).astype(np.float32),
        "scal": rng.normal(size=(N, 9)).astype(np.float32),
        "anat": rng.random((N, 3)).astype(np.float32),
        "occ_m": rng.random((N, 4)).astype(np.float32),
        "action": rng.integers(0, 3, N),
        "base": rng.integers(0, 2, N),
    }
    y = b["scal"][:, 8] * 0.1 + 0.01 * rng.normal(size=N)  # SYNTHETIC_TEST_ONLY target
    return b, y, np.repeat(np.arange(n_groups), 48)


CFG = dict(
    hidden=32,
    dropout=0.0,
    lr=1e-3,
    weight_decay=0.0,
    epochs=3,
    patience=5,
    batch_size=96,
    target_scale=10.0,
    huber_delta=1.0,
    lambda_reg=1.0,
    lambda_rank=1.0,
    rank_margin=0.001,
)


def test_same_seed_same_weights():
    b, y, g = _toy()
    m1, _ = train_qcain(b, y, g, b, y, g, CFG, seed=3, n_labels=4)
    m2, _ = train_qcain(b, y, g, b, y, g, CFG, seed=3, n_labels=4)
    for (k, v1), v2 in zip(m1.state_dict().items(), m2.state_dict().values()):
        assert torch.equal(v1, v2), k
