"""Hand-designed (untrained) utilities: distortion gain, question relevance, anatomy relevance.

utility[i,k] = relevance_i * max(0, D_i(base) - D_i(action k)),  D = local MSE normalized by 255^2,
weighted by region area fraction. Column 0 ('none') is always 0.
"""

from __future__ import annotations

import numpy as np

from .roi_codec import ImageCandidates


def distortion_gain(ic: ImageCandidates) -> np.ndarray:
    d = ic.mse_matrix() / 255.0**2
    area = np.array([r.area for r in ic.regions], float)
    area /= area.sum()
    g = np.maximum(0.0, d[:, :1] - d) * area[:, None]
    g[:, 0] = 0.0
    return g


def softmax_relevance(scores: np.ndarray, tau: float, beta: float) -> np.ndarray:
    """Mix of uniform and softmax(scores/tau); mean over regions is 1."""
    s = (scores - scores.max()) / max(tau, 1e-6)
    p = np.exp(s)
    p /= p.sum()
    return (1 - beta) + beta * len(scores) * p


def anatomy_relevance(occ: np.ndarray, label_idx: list[int], floor: float = 0.2) -> np.ndarray:
    """occ: (n_regions, n_labels) predicted occupancy probabilities (deployable localizer) or oracle
    0/1 coverage. If the question mentions labels, use their max occupancy; else 'any label'."""
    p = occ[:, label_idx].max(1) if label_idx else occ.max(1)
    return floor + p


def heuristic_utility(ic: ImageCandidates, relevance: np.ndarray | None = None) -> np.ndarray:
    g = distortion_gain(ic)
    if relevance is None:
        return g
    return g * relevance[:, None]


def random_utility(ic: ImageCandidates, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = rng.random((len(ic.regions), len(ic.actions()) + 1))
    u[:, 0] = 0
    return u
