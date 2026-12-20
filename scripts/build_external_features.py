"""Frozen BiomedCLIP features + deployable localizer occupancy for the external sets (client pixels and
question text only; no answers read), and BiomedCLIP tile embeddings for the prompt-guided prefilter
baseline (all datasets, including SLAKE dev/test).

  python scripts/build_external_features.py --gpu 0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json

import numpy as np
import pandas as pd
import torch

from med_semcom.anatomy_localizer import LocalizerHead
from med_semcom.dataset import load_gray, manifest
from med_semcom.feature_cache import FEAT_DIR, BiomedCLIP, region_crops
from med_semcom.pgp import prompt_text, tile_layout
from med_semcom.utils import ART


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    ext = pd.read_csv(ART / "external_manifest.csv", keep_default_na=False, dtype={"answer": str, "question": str})
    clip = BiomedCLIP(dev)
    paths = ext.groupby("image_id").image_path.first()
    ids = sorted(paths.index)
    reg, glob = [], []
    for i in ids if not (FEAT_DIR / "ext_image_feats_4x4.npz").exists() else []:
        a = load_gray(paths[i])
        reg.append(clip.images(region_crops(a, 4, 4)))
        glob.append(clip.images([a])[0])
    if reg:
        reg, glob = np.stack(reg), np.stack(glob)
    else:
        f = np.load(FEAT_DIR / "ext_image_feats_4x4.npz")
        assert list(f["image_ids"]) == ids
        reg, glob = f["region"], f["global"]
    np.savez(FEAT_DIR / "ext_image_feats_4x4.npz", image_ids=np.array(ids), region=reg, **{"global": glob})
    np.savez(
        FEAT_DIR / "ext_question_feats.npz", question_ids=ext.question_id.values, emb=clip.texts(ext.question.tolist(), bs=32)
    )
    ck = torch.load(ART / "checkpoints" / "localizer_4x4.pt", map_location="cpu", weights_only=False)
    head = LocalizerHead(reg.shape[-1], reg.shape[1], len(ck["vocab"]))
    head.load_state_dict(ck["state"])
    head.eval()
    with torch.no_grad():
        occ = torch.sigmoid(head(torch.tensor(reg).float(), torch.tensor(glob).float())).numpy()
    np.savez(FEAT_DIR / "ext_pred_occupancy_4x4.npz", image_ids=np.array(ids), occ=occ)
    # prompt-guided prefilter (Azizian & Bajic 2026) tile embeddings, for every evaluated image
    m = manifest()
    sl = m[m.split.isin(["dev", "test"])].groupby("image_id").image_path.first()
    allp = pd.concat([sl, paths])
    tiles = {}
    for i, p in allp.items():
        a = load_gray(p)
        lay = tile_layout(*a.shape)
        tiles[str(int(i))] = clip.images([t for t in lay.crops(a)])
    np.savez(FEAT_DIR / "pgp_tiles.npz", **tiles)
    en = m[m.split.isin(["dev", "test"]) & (m.language == "en")]
    qids = list(en.question_id) + list(ext.question_id)
    texts = [prompt_text(q) for q in en.question] + [
        prompt_text(q, json.loads(o) if o else None) for q, o in zip(ext.question, ext.options)
    ]
    np.savez(FEAT_DIR / "pgp_text.npz", question_ids=np.array(qids), emb=clip.texts(texts, bs=32))
    print("ext images", len(ids), "pgp images", len(tiles))


if __name__ == "__main__":
    main()
