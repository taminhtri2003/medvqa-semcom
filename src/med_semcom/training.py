"""Training / validation of QCAIN on teacher labels (train images) with dev-image early stopping.

L = lambda_reg * Huber(u_hat, s*Delta) + lambda_rank * pairwise logistic ranking within (QA, base) groups.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from .learned_importance import QCAIN, to_torch


def group_ids(df: pd.DataFrame) -> np.ndarray:
    return df.groupby(["question_id", "base_scale", "base_quality"], sort=False).ngroup().values


def ranking_metrics(pred: np.ndarray, target: np.ndarray, groups: np.ndarray, margin: float = 0.02) -> dict:
    sp, pa, n_pairs = [], [], 0
    top1 = []
    for g in np.unique(groups):
        m = groups == g
        p, t = pred[m], target[m]
        if len(p) < 3 or np.std(t) < 1e-8:
            continue
        s = spearmanr(p, t).statistic
        if np.isfinite(s):
            sp.append(s)
        d_t = t[:, None] - t[None]
        d_p = p[:, None] - p[None]
        sel = np.abs(d_t) > margin
        if sel.any():
            pa.append(((np.sign(d_p) == np.sign(d_t)) & sel).sum() / sel.sum())
            n_pairs += int(sel.sum())
        top1.append(float(t[np.argmax(p)] >= np.quantile(t, 0.9)))
    return {
        "spearman_mean": float(np.mean(sp)) if sp else float("nan"),
        "n_groups": len(sp),
        "pairwise_acc": float(np.mean(pa)) if pa else float("nan"),
        "n_pairs": n_pairs,
        "top1_in_top10pct": float(np.mean(top1)) if top1 else float("nan"),
        "pearson_global": float(np.corrcoef(pred, target)[0, 1]),
        "mae": float(np.mean(np.abs(pred - target))),
    }


def pairwise_loss(u: torch.Tensor, y: torch.Tensor, g: torch.Tensor, margin: float, n_pairs: int, gen) -> torch.Tensor:
    """Sample index pairs within the same group; logistic loss on correctly ordering them."""
    n = len(u)
    i = torch.randint(0, n, (n_pairs,), generator=gen, device=u.device)
    # partner from same group: random offset inside the sorted-by-group batch
    j = torch.randint(0, n, (n_pairs,), generator=gen, device=u.device)
    same = (g[i] == g[j]) & ((y[i] - y[j]).abs() > margin)
    if same.sum() == 0:
        return u.sum() * 0
    i, j = i[same], j[same]
    s = torch.sign(y[i] - y[j])
    return F.softplus(-s * (u[i] - u[j])).mean()


def train_qcain(
    tr: dict,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    dv: dict,
    y_dv: np.ndarray,
    g_dv: np.ndarray,
    cfg: dict,
    seed: int,
    n_labels: int,
    device: str = "cpu",
) -> tuple[QCAIN, list[dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    model = QCAIN(n_labels=n_labels, h=cfg["hidden"], dropout=cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    s = cfg["target_scale"]
    Ttr, Tdv = to_torch(tr, device), to_torch(dv, device)
    ytr = torch.tensor(y_tr * s, dtype=torch.float32, device=device)
    gtr = torch.tensor(g_tr, device=device)
    # mini-batches are whole groups so ranking pairs exist inside a batch
    groups = np.unique(g_tr)
    hist, best, best_state, bad = [], -1e9, None, 0
    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        rng = np.random.default_rng(seed + ep)
        rng.shuffle(groups)
        order = np.argsort(np.argsort(groups))  # rank of each group in shuffled order
        grp_rank = order[np.searchsorted(np.unique(g_tr), g_tr)]
        perm = np.argsort(grp_rank, kind="stable")
        bs = cfg["batch_size"]
        tot = []
        for st in range(0, len(perm), bs):
            b = perm[st : st + bs]
            bt = {k: v[b] for k, v in Ttr.items()}
            u = model(bt)
            lr_ = F.huber_loss(u, ytr[b], delta=cfg["huber_delta"])
            lk = pairwise_loss(u, ytr[b], gtr[b], cfg["rank_margin"] * s, 16 * len(b), gen)
            loss = cfg["lambda_reg"] * lr_ + cfg["lambda_rank"] * lk
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot.append([float(lr_), float(lk)])
        model.eval()
        with torch.no_grad():
            pdv = model(Tdv).cpu().numpy() / s
        met = ranking_metrics(pdv, y_dv, g_dv, cfg["rank_margin"])
        rec = {
            "epoch": ep,
            "train_huber": float(np.mean([t[0] for t in tot])),
            "train_rank": float(np.mean([t[1] for t in tot])),
            "dev_spearman": met["spearman_mean"],
            "dev_pairwise_acc": met["pairwise_acc"],
            "dev_mae": met["mae"],
            "epoch_s": time.time() - t0,
        }
        hist.append(rec)
        score = met["spearman_mean"]
        if score > best + 1e-4:
            best, best_state, bad = score, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, hist


def predict(model: QCAIN, b: dict, scale: float, device: str = "cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(to_torch(b, device)).cpu().numpy() / scale
