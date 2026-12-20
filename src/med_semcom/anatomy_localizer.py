"""Deployable anatomy localizer: grid-cell x label occupancy from frozen BiomedCLIP region features.

Trained ONLY on train-split detection boxes (target: label box covers > MIN_COVER of the cell).
At inference it uses client pixels only, never gold boxes/masks. Gold boxes on dev images are
used for localization metrics; gold boxes on test images are used only by the ORACLE_ANATOMY analysis.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .dataset import load_boxes, load_gray
from .region_utils import box_region_overlap, grid_regions

MIN_COVER = 0.05


def occupancy_targets(image_path: str, vocab: list[str], rows: int, cols: int) -> np.ndarray:
    h, w = load_gray(image_path).shape
    regs = grid_regions(h, w, rows, cols)
    y = np.zeros((len(regs), len(vocab)), np.float32)
    li = {l: k for k, l in enumerate(vocab)}
    for lab, box in load_boxes(image_path):
        if lab not in li:
            continue
        for r in regs:
            if box_region_overlap(box, r) > MIN_COVER:
                y[r.index, li[lab]] = 1.0
    return y


class LocalizerHead(nn.Module):
    def __init__(self, d: int, n_regions: int, n_labels: int, hidden: int = 256):
        super().__init__()
        self.pos = nn.Embedding(n_regions, 32)
        self.net = nn.Sequential(nn.Linear(2 * d + 32, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, n_labels))

    def forward(self, reg: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        # reg (B, R, d), glob (B, d)
        B, R, _ = reg.shape
        pos = self.pos(torch.arange(R, device=reg.device))[None].expand(B, R, -1)
        x = torch.cat([reg, glob[:, None].expand(B, R, -1), pos], -1)
        return self.net(x)


def train_localizer(reg_tr, glob_tr, y_tr, reg_dev, glob_dev, y_dev, epochs=300, lr=1e-3, wd=1e-3, seed=0, device="cpu"):
    torch.manual_seed(seed)
    m = LocalizerHead(reg_tr.shape[-1], reg_tr.shape[1], y_tr.shape[-1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    T = lambda a: torch.tensor(a, dtype=torch.float32, device=device)  # noqa: E731
    Xr, Xg, Y = T(reg_tr), T(glob_tr), T(y_tr)
    Dr, Dg, DY = T(reg_dev), T(glob_dev), T(y_dev)
    pw = ((1 - Y.mean((0, 1))) / Y.mean((0, 1)).clamp_min(1e-3)).clamp(1, 20)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best, best_state, hist = 1e9, None, []
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xr), device=device)
        for s in range(0, len(perm), 64):
            b = perm[s : s + 64]
            loss = lossf(m(Xr[b], Xg[b]), Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            dl = float(lossf(m(Dr, Dg), DY))
            tl = float(lossf(m(Xr, Xg), Y))
        hist.append((ep, tl, dl))
        if dl < best:
            best, best_state = dl, {k: v.clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_state)
    return m, hist


def localization_metrics(prob: np.ndarray, y: np.ndarray, vocab: list[str]) -> dict:
    from sklearn.metrics import roc_auc_score

    out = {}
    pred = prob > 0.5
    inter = (pred & (y > 0)).sum((0, 1))
    union = (pred | (y > 0)).sum((0, 1))
    dice = 2 * inter / np.maximum(1, pred.sum((0, 1)) + (y > 0).sum((0, 1)))
    aucs = {}
    for k, lab in enumerate(vocab):
        yy, pp = y[..., k].ravel(), prob[..., k].ravel()
        if 0 < yy.sum() < len(yy):
            aucs[lab] = float(roc_auc_score(yy, pp))
    out["per_label"] = {
        lab: {
            "auroc": aucs.get(lab),
            "cell_iou": float(inter[k] / max(1, union[k])),
            "cell_dice": float(dice[k]),
            "n_pos_cells": int(y[..., k].sum()),
        }
        for k, lab in enumerate(vocab)
    }
    out["macro_auroc"] = float(np.mean(list(aucs.values())))
    any_y, any_p = y.max(-1).ravel(), prob.max(-1).ravel()
    out["any_label_auroc"] = float(roc_auc_score(any_y, any_p)) if 0 < any_y.sum() < len(any_y) else None
    w = y.sum((0, 1))
    out["weighted_cell_dice"] = float((dice * w).sum() / max(1, w.sum()))
    return out
