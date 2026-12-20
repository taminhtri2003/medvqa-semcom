"""SLAKE loading, image-grouped re-splitting, anatomy boxes and question-organ parsing.

The official SLAKE train/validation/test files are split at the QA level and share
images (audited: 130 train/val, 142 train/test, 26 val/test shared images). We therefore
build a seeded, image-grouped, modality x location stratified split over all images.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .utils import ART, DATA_RAW, IMG_DIR

OFFICIAL_FILES = {"train": "train.json", "validation": "validation.json", "test": "test.json"}
SPLIT_SEED = 20261107
SPLIT_FRACS = {"train": 0.65, "dev": 0.15, "test": 0.20}


def load_official() -> pd.DataFrame:
    rows = []
    for split, fn in OFFICIAL_FILES.items():
        with open(DATA_RAW / fn) as f:
            for r in json.load(f):
                r = dict(r)
                r["official_split"] = split
                rows.append(r)
    df = pd.DataFrame(rows)
    df["image_id"] = df["img_id"].astype(int)
    df["question_id"] = df["qid"].astype(int)
    df["image_path"] = df["img_name"].map(lambda s: str(IMG_DIR / s))
    df["answer"] = df["answer"].astype(str)
    return df


def make_image_grouped_split(df: pd.DataFrame, seed: int = SPLIT_SEED) -> dict[int, str]:
    """Assign every image ID to exactly one of train/dev/test, stratified by modality x location."""
    img = df.groupby("image_id").agg(modality=("modality", "first"), location=("location", "first")).reset_index()
    rng = np.random.default_rng(seed)
    assign: dict[int, str] = {}
    for _, g in img.groupby(["modality", "location"], sort=True):
        ids = sorted(g["image_id"].tolist())
        rng.shuffle(ids)
        n = len(ids)
        n_test = int(round(SPLIT_FRACS["test"] * n))
        n_dev = int(round(SPLIT_FRACS["dev"] * n))
        for k, i in enumerate(ids):
            assign[int(i)] = "test" if k < n_test else ("dev" if k < n_test + n_dev else "train")
    return assign


def build_manifest() -> pd.DataFrame:
    df = load_official()
    assign = make_image_grouped_split(df)
    df["split"] = df["image_id"].map(assign)
    df["language"] = df["q_lang"]
    det = {i: load_boxes(p) for i, p in df.groupby("image_id")["image_path"].first().items()}
    df["box_available"] = df["image_id"].map(lambda i: len(det[i]) > 0)
    df["mask_available"] = df["image_path"].map(lambda p: _mask_nonzero(p))
    df["visually_grounded"] = df["base_type"] == "vqa"
    cols = [
        "question_id",
        "image_id",
        "split",
        "official_split",
        "question",
        "answer",
        "language",
        "answer_type",
        "content_type",
        "modality",
        "location",
        "base_type",
        "visually_grounded",
        "image_path",
        "mask_available",
        "box_available",
    ]
    return df[cols].sort_values(["split", "image_id", "question_id"]).reset_index(drop=True)


@lru_cache(maxsize=4096)
def _mask_nonzero(image_path: str) -> bool:
    p = Path(image_path).with_name("mask.png")
    if not p.exists():
        return False
    return bool(np.asarray(Image.open(p))[..., :3].max() > 0)


def manifest(path: Path | None = None) -> pd.DataFrame:
    path = path or ART / "data_manifest.csv"
    if not Path(path).exists():
        m = build_manifest()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        m.to_csv(path, index=False)
    # keep_default_na=False: SLAKE has literal answers such as "None" that pandas would turn into NaN
    return pd.read_csv(path, keep_default_na=False, dtype={"answer": str, "question": str})


def eval_subset(m: pd.DataFrame, split: str, max_q_per_image: int | None = None, seed: int = 0) -> pd.DataFrame:
    """English, visually grounded QA for a split; optional seeded cap of QA per image."""
    s = m[(m.split == split) & (m.language == "en") & (m.visually_grounded)].copy()
    if max_q_per_image:
        rng = np.random.default_rng(seed)
        s = s.assign(_r=rng.random(len(s)))
        s["_rank"] = s.groupby("image_id")["_r"].rank(method="first")
        s = s[s["_rank"] <= max_q_per_image].drop(columns=["_r", "_rank"])
    return s.sort_values(["image_id", "question_id"]).reset_index(drop=True)


# images
@lru_cache(maxsize=1024)
def load_gray(image_path: str) -> np.ndarray:
    """Client-side original: 8-bit grayscale (all SLAKE images audited as R=G=B within 10 levels)."""
    return np.asarray(Image.open(image_path).convert("L"), dtype=np.uint8)


def load_boxes(image_path: str) -> list[tuple[str, tuple[float, float, float, float]]]:
    """detection.json -> list of (label, (x, y, w, h)) in source pixel coordinates."""
    p = Path(image_path).with_name("detection.json")
    if not p.exists():
        return []
    out = []
    with open(p) as f:
        for d in json.load(f):
            for k, v in d.items():
                out.append((str(k).strip(), tuple(float(x) for x in v)))
    return out


# organ vocabulary
def build_label_vocab(m: pd.DataFrame, min_images: int = 5) -> list[str]:
    """Box labels that occur on >= min_images TRAIN images (train-only vocabulary)."""
    from collections import Counter

    c: Counter = Counter()
    for p in m[m.split == "train"].groupby("image_id")["image_path"].first():
        for lab in {lab for lab, _ in load_boxes(p)}:
            c[lab] += 1
    return sorted([k for k, v in c.items() if v >= min_images])


_SYN = {
    "lungs": "lung",
    "kidneys": "kidney",
    "eyes": "eye",
    "ears": "ear",
    "bowel": "bowel",
    "intestine": "bowel",
    "cardiac": "heart",
    "hepatic": "liver",
    "renal": "kidney",
    "pulmonary": "lung",
    "cerebral": "brain",
    "tumor": "tumor",
    "tumour": "tumor",
}


def _norm_tokens(s: str) -> list[str]:
    toks = re.findall(r"[a-z]+", s.lower())
    return [_SYN.get(t, t) for t in toks]


_STOP = {"left", "right", "head", "cancer", "non", "enhancing", "small", "lobe"}


def question_label_mentions(question: str, vocab: list[str]) -> list[str]:
    """Deployable lexical match between question text and box-label vocabulary (no answers used).

    A label is mentioned if its head noun appears in the question; a laterality word in the
    label must also appear if the question names a side.
    """
    qt = set(_norm_tokens(question))
    out = []
    for lab in vocab:
        lt = _norm_tokens(lab)
        heads = [t for t in lt if t not in _STOP] or lt
        if not all(h in qt for h in heads):
            continue
        sides = {"left", "right"} & set(lt)
        qsides = {"left", "right"} & qt
        if sides and qsides and not (sides & qsides):
            continue
        out.append(lab)
    return out


@dataclass(frozen=True)
class QA:
    question_id: int
    image_id: int
    question: str
    answer: str
    answer_type: str
    content_type: str
    modality: str
    image_path: str
    split: str

    @staticmethod
    def from_row(r) -> "QA":
        return QA(
            int(r.question_id),
            int(r.image_id),
            str(r.question),
            str(r.answer),
            str(r.answer_type),
            str(r.content_type),
            str(r.modality),
            str(r.image_path),
            str(r.split),
        )
