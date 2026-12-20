"""Prepare external evaluation sets (never used for training, tuning or model selection).

VQA-RAD (Lau et al., 2018; HF flaviagiammarino/vqa-rad, CC0): all 2,244 QA on 314 unique images (train and
  test files pooled, images de-duplicated by content hash). Answer type: CLOSED if the answer is yes/no.
OmniMedVQA open-access (Hu et al., CVPR 2024): multiple-choice QA from grayscale radiology modalities
  (CT, MR, X-ray, ultrasound). Modality-recognition questions are excluded (answerable without image
  detail). One QA per image; 150 QA per modality, spread evenly over source datasets; seeded.

Images are stored as 8-bit grayscale PNG with the long side capped at 1024 px (Lanczos), the same
range as SLAKE (240-1024 px). IDs are offset (VQA-RAD 100000+, OmniMedVQA 200000+) to stay disjoint
from SLAKE IDs. Output: artifacts/external_manifest.csv.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from PIL import Image

from med_semcom.utils import ART, ROOT, write_json

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "interim"
MAX_SIDE = 1024
SEED = 20261218
OMNI_MODALITIES = ["CT(Computed Tomography)", "MR (Mag-netic Resonance Imaging)", "X-Ray", "ultrasound"]
OMNI_PER_MODALITY = 150


def to_gray_png(im: Image.Image, path: Path) -> tuple[int, int, int]:
    g = im.convert("L")
    w, h = g.size
    if max(w, h) > MAX_SIDE:
        s = MAX_SIDE / max(w, h)
        g = g.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    g.save(path)
    a = np.asarray(im.convert("RGB")).astype(int)
    chroma = int(max(np.abs(a[..., 0] - a[..., 1]).max(), np.abs(a[..., 1] - a[..., 2]).max()))
    return g.size[1], g.size[0], chroma


def vqarad() -> pd.DataFrame:
    d = pd.concat(
        [pd.read_parquet(RAW / "vqarad" / f"{s}.parquet").assign(source_split=s) for s in ["train", "test"]], ignore_index=True
    )
    d["h"] = d.image.map(lambda x: hashlib.sha1(x["bytes"]).hexdigest())
    first = d.drop_duplicates("h").reset_index(drop=True)
    img_id = {h: 100000 + k for k, h in enumerate(first.h)}
    meta = {}
    for _, r in first.iterrows():
        p = OUT / "vqarad" / f"{img_id[r.h]}.png"
        meta[r.h] = (str(p), *to_gray_png(Image.open(io.BytesIO(r.image["bytes"])), p))
    rows = []
    for k, r in d.iterrows():
        ans = str(r.answer).strip()
        rows.append(
            dict(
                question_id=100000 + k,
                image_id=img_id[r.h],
                dataset="vqarad",
                split="ext_vqarad",
                question=str(r.question).strip(),
                answer=ans,
                answer_type="CLOSED" if ans.lower() in ("yes", "no") else "OPEN",
                content_type="",
                modality="",
                image_path=meta[r.h][0],
                height=meta[r.h][1],
                width=meta[r.h][2],
                chroma=meta[r.h][3],
                options="",
                prompt_kind="open",
                source_split=r.source_split,
            )
        )
    return pd.DataFrame(rows)


def omni() -> pd.DataFrame:
    zp = RAW / "omnimedvqa" / "OmniMedVQA.zip"
    z = zipfile.ZipFile(zp)
    qa = []
    for n in z.namelist():
        if "/QA_information/Open-access/" in n and n.endswith(".json"):
            qa += json.loads(z.read(n))
    d = pd.DataFrame(qa)
    d = d[d.modality_type.isin(OMNI_MODALITIES) & (d.question_type != "Modality Recognition")].copy()
    names = set(z.namelist())
    d["zip_path"] = "OmniMedVQA/" + d.image_path
    d = d[d.zip_path.isin(names)]
    d = d.sample(frac=1.0, random_state=SEED).drop_duplicates("zip_path")  # one QA per image
    picked = []
    for mod in OMNI_MODALITIES:
        g = d[d.modality_type == mod]
        dsets = sorted(g.dataset.unique())
        per = {ds: g[g.dataset == ds] for ds in dsets}
        take, k = [], 0
        while len(take) < OMNI_PER_MODALITY and any(len(v) > 0 for v in per.values()):  # round-robin over datasets
            ds = dsets[k % len(dsets)]
            if len(per[ds]):
                take.append(per[ds].iloc[0])
                per[ds] = per[ds].iloc[1:]
            k += 1
        picked += take
    s = pd.DataFrame(picked).reset_index(drop=True)
    rows = []
    for k, r in s.iterrows():
        opts = [str(r[f"option_{c}"]) for c in "ABCD" if isinstance(r.get(f"option_{c}"), str) and r[f"option_{c}"].strip()]
        letters = "ABCD"[: len(opts)]
        gold = [letters[i] for i, o in enumerate(opts) if o.strip() == str(r.gt_answer).strip()]
        if len(gold) != 1:
            continue
        iid = 200000 + k
        p = OUT / "omni" / f"{iid}.png"
        hh, ww, chroma = to_gray_png(Image.open(io.BytesIO(z.read(r.zip_path))), p)
        rows.append(
            dict(
                question_id=200000 + k,
                image_id=iid,
                dataset="omni",
                split="ext_omni",
                question=str(r.question).strip(),
                answer=gold[0],
                answer_type="MC",
                content_type=str(r.question_type),
                modality=str(r.modality_type),
                image_path=str(p),
                height=hh,
                width=ww,
                chroma=chroma,
                options=json.dumps(dict(zip(letters, opts))),
                prompt_kind="mc",
                source_split=str(r.dataset),
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    v, o = vqarad(), omni()
    m = pd.concat([v, o], ignore_index=True)
    m["language"] = "en"
    m["visually_grounded"] = True
    m.to_csv(ART / "external_manifest.csv", index=False)
    summ = {}
    for ds, g in m.groupby("dataset"):
        summ[ds] = {
            "n_qa": len(g),
            "n_images": int(g.image_id.nunique()),
            "answer_type": g.answer_type.value_counts().to_dict(),
            "max_side": [int(g.height.combine(g.width, max).min()), int(g.height.combine(g.width, max).max())],
            "images_with_chroma_gt10": int((g.groupby("image_id").chroma.first() > 10).sum()),
            "by_modality": g.modality.value_counts().to_dict(),
            "by_content": g.content_type.value_counts().to_dict(),
            "by_source": g.source_split.value_counts().to_dict(),
        }
    write_json(ART / "metrics" / "external_datasets.json", summ)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
