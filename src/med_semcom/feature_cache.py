"""Frozen BiomedCLIP features computed from CLIENT pixels and question text only (no labels).

region embeddings: each grid cell crop of the original image -> 512-d normalized image embedding;
global embedding: whole image; question embedding: 512-d normalized text embedding.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import load_gray
from .region_utils import grid_regions
from .utils import ART

CLIP_ID = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
FEAT_DIR = ART / "features"


class BiomedCLIP:
    def __init__(self, device: str = "cuda:0"):
        import open_clip
        import torch

        self.torch = torch
        self.model, self.preprocess = open_clip.create_model_from_pretrained(CLIP_ID)
        self.tok = open_clip.get_tokenizer(CLIP_ID)
        self.model = self.model.to(device).eval()
        self.device = device
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def images(self, arrs: list[np.ndarray], bs: int = 64) -> np.ndarray:
        from PIL import Image

        torch = self.torch
        out = []
        for s in range(0, len(arrs), bs):
            x = torch.stack([self.preprocess(Image.fromarray(a, mode="L").convert("RGB")) for a in arrs[s : s + bs]]).to(
                self.device
            )
            with torch.inference_mode():
                f = self.model.encode_image(x)
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    def texts(self, texts: list[str], bs: int = 256) -> np.ndarray:
        torch = self.torch
        out = []
        for s in range(0, len(texts), bs):
            t = self.tok(texts[s : s + bs], context_length=256).to(self.device)
            with torch.inference_mode():
                f = self.model.encode_text(t)
            out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)


def region_crops(img: np.ndarray, rows: int, cols: int) -> list[np.ndarray]:
    return [np.ascontiguousarray(img[r.slice()]) for r in grid_regions(*img.shape, rows, cols)]


def build_image_features(image_paths: dict[int, str], rows: int, cols: int, device: str) -> dict:
    clip = BiomedCLIP(device)
    ids = sorted(image_paths)
    reg, glob = [], []
    for i in ids:
        a = load_gray(image_paths[i])
        reg.append(clip.images(region_crops(a, rows, cols)))
        glob.append(clip.images([a])[0])
    return {"image_ids": np.array(ids), "region": np.stack(reg), "global": np.stack(glob), "clip_params": clip.n_params}


def load_features(rows: int = 4, cols: int = 4) -> tuple[dict, dict]:
    f = np.load(FEAT_DIR / f"image_feats_{rows}x{cols}.npz")
    t = np.load(FEAT_DIR / "question_feats.npz", allow_pickle=True)
    img = {"index": {int(i): k for k, i in enumerate(f["image_ids"])}, "region": f["region"], "global": f["global"]}
    txt = {"index": {int(q): k for k, q in enumerate(t["question_ids"])}, "emb": t["emb"]}
    return img, txt


def feature_path(rows: int, cols: int) -> Path:
    return FEAT_DIR / f"image_feats_{rows}x{cols}.npz"
