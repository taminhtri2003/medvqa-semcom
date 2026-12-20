"""Answer normalization, correctness and image-clustered paired bootstrap."""

from __future__ import annotations

import re

import numpy as np

_NUM = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
# Alias table: written from SLAKE answer vocabulary conventions (train/dev only), never from test.
ALIASES = {
    "x ray": "xray",
    "x-ray": "xray",
    "xray": "xray",
    "chest x ray": "xray",
    "computed tomography": "ct",
    "ct scan": "ct",
    "magnetic resonance imaging": "mri",
    "mr": "mri",
    "t1 weighted": "t1",
    "t2 weighted": "t2",
    "transverse plane": "transverse",
    "axial": "transverse",
    "axial plane": "transverse",
    "coronal plane": "coronal",
    "sagittal plane": "sagittal",
    "upper left": "left upper",
    "upper right": "right upper",
    "lower left": "left lower",
    "lower right": "right lower",
}
_ARTICLES = re.compile(r"\b(the|a|an)\b")


def normalize_answer(s: str) -> str:
    s = str(s).lower().strip()
    s = s.split("\n")[0]
    s = re.sub(r"[\*\"`]", "", s)
    s = re.sub(r"^(answer|final answer)\s*[:\-]\s*", "", s)
    s = s.replace("-", " ")
    s = re.sub(r"[^\w\s,]", " ", s)
    s = _ARTICLES.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip().rstrip(",").strip()
    s = " ".join(_NUM.get(t, t) for t in s.split())
    return ALIASES.get(s, s)


def _set_form(s: str) -> frozenset[str]:
    parts = re.split(r",|\band\b", s)
    return frozenset(p.strip() for p in parts if p.strip())


def is_correct(pred: str, gold: str, answer_type: str) -> bool:
    """Normalized exact match. CLOSED: compare leading yes/no token. OPEN: exact match after
    normalization, order-insensitive for comma/'and' lists."""
    p, g = normalize_answer(pred), normalize_answer(gold)
    if answer_type == "CLOSED" and g in {"yes", "no"}:
        first = p.split(" ")[0] if p else ""
        return first == g
    if p == g:
        return True
    return _set_form(p) == _set_form(g) and len(_set_form(g)) > 1


def clustered_bootstrap_diff(
    correct_a: np.ndarray, correct_b: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict:
    """Paired difference mean(a) - mean(b) with 95% CI, resampling image IDs (clusters) with replacement."""
    rng = np.random.default_rng(seed)
    a, b = correct_a.astype(float), correct_b.astype(float)
    uniq, inv = np.unique(clusters, return_inverse=True)
    sa = np.bincount(inv, a, len(uniq))
    sb = np.bincount(inv, b, len(uniq))
    cnt = np.bincount(inv, None, len(uniq))
    diffs = np.empty(n_boot)
    for t in range(n_boot):
        s = rng.integers(0, len(uniq), len(uniq))
        diffs[t] = (sa[s].sum() - sb[s].sum()) / cnt[s].sum()
    d = (a.sum() - b.sum()) / len(a)
    return {
        "diff": float(d),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "n_qa": int(len(a)),
        "n_images": int(len(uniq)),
        "n_boot": n_boot,
    }
