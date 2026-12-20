"""v2 learned components.

P1  BaseHead: predicts d_b = L(base b) - L(base (8,40)) for any resize+JPEG / ROI base layer from frozen image and
    question embeddings plus exact codec descriptors (scale, quality, bytes, PSNR). Lets the joint MILP trade
    a better base against ROI crops in one objective (nats/token).
P2  calibration rho (slope of true on predicted single-ROI delta, dev) and uncertainty penalty kappa * sigma
    (ensemble std) against the optimizer's curse.
P3  interaction model fitted on TRAIN multi-ROI sets with TRUE single deltas:
        gain(S) ~= lam * sum_i d_i + g_adj * sum_{adjacent i<j} min(d_i+, d_j+) + g_any * sum_{i<j} min(d_i+, d_j+)
P4  decision-focused training of QCAIN: SPO+ loss (Elmachtoub & Grigas) through a batched greedy
    multiple-choice-knapsack oracle at the four budget ratios, added to the Huber + ranking loss.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .learned_importance import QCAIN, to_torch
from .training import pairwise_loss


# ----------------------------------------------------------------------------------------------- P1
def base_desc(scale, quality, nbytes, psnr_db) -> np.ndarray:
    scale, quality, nbytes, psnr_db = (np.asarray(x, float) for x in (scale, quality, nbytes, psnr_db))
    return np.stack([np.log2(scale) / 3, quality / 100, np.log(nbytes) / 10, psnr_db / 50, (psnr_db / 50) ** 2,
                     np.log2(scale) / 3 * quality / 100], -1).astype(np.float32)


class BaseHead(nn.Module):
    def __init__(self, d: int = 512, h: int = 64, n_desc: int = 6, dropout: float = 0.1):
        super().__init__()
        self.pq, self.pg = nn.Linear(d, h), nn.Linear(d, h)
        self.mlp = nn.Sequential(nn.Linear(3 * h + n_desc, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, glob, txt, desc):
        q, g = self.pq(txt), self.pg(glob)
        return self.mlp(torch.cat([q, g, q * g, desc], -1)).squeeze(-1)


def train_base_head(tr: dict, dv: dict, seed: int, epochs: int = 200, lr: float = 2e-3, device: str = "cpu"):
    """tr/dv: dict(glob, txt, desc, y, grp). y = L_b - L_(8,40) of the same QA. Loss: MSE + within-QA ranking."""
    torch.manual_seed(seed)
    m = BaseHead().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    T = {k: torch.as_tensor(v, device=device) for k, v in tr.items()}
    D = {k: torch.as_tensor(v, device=device) for k, v in dv.items()}
    gen = torch.Generator(device=device).manual_seed(seed)
    best, state, bad = 1e9, None, 0
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(T["y"]), generator=gen, device=device)
        for st in range(0, len(perm), 2048):
            b = perm[st:st + 2048]
            p = m(T["glob"][b], T["txt"][b], T["desc"][b])
            loss = F.smooth_l1_loss(p, T["y"][b], beta=0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            pd_ = m(D["glob"], D["txt"], D["desc"])
            val = float(F.smooth_l1_loss(pd_, D["y"], beta=0.5))
        if val < best - 1e-5:
            best, state, bad = val, {k: v.detach().clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 20:
                break
    m.load_state_dict(state)
    return m.cpu().eval(), {"best_dev_loss": best, "epochs": ep + 1}


# ----------------------------------------------------------------------------------------------- P3
def interaction_features(sel: list[tuple[int, str]], d: dict, cols: int = 4) -> np.ndarray:
    """sel: [(region, action)], d: (region, action) -> single delta. Returns [sum d, adj-min-sum, any-min-sum]."""
    vals = [(i, d[(i, a)]) for i, a in sel]
    s = sum(v for _, v in vals)
    adj = anyp = 0.0
    for x in range(len(vals)):
        for y in range(x + 1, len(vals)):
            (i, di), (j, dj) = vals[x], vals[y]
            mn = min(max(di, 0), max(dj, 0))
            anyp += mn
            ri, ci = divmod(i, cols)
            rj, cj = divmod(j, cols)
            if abs(ri - rj) + abs(ci - cj) == 1:
                adj += mn
    return np.array([s, adj, anyp])


def pair_weights(m: np.ndarray, g_adj: float, g_any: float, cols: int = 4) -> np.ndarray:
    """W[i, j] = (g_adj * adjacent + g_any) * min(m_i+, m_j+), clipped to <= 0 (m_i = best predicted gain of region i)."""
    n = len(m)
    mp = np.maximum(m, 0)
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            ri, ci = divmod(i, cols)
            rj, cj = divmod(j, cols)
            g = g_any + (g_adj if abs(ri - rj) + abs(ci - cj) == 1 else 0.0)
            W[i, j] = min(0.0, g * min(mp[i], mp[j]))
    return W


# ----------------------------------------------------------------------------------------------- P4
@torch.no_grad()
def batched_greedy(U: torch.Tensor, C: torch.Tensor, cap: torch.Tensor, max_iter: int = 64) -> torch.Tensor:
    """Greedy MCKP for G independent groups. U, C: (G, n, k) with column 0 = none (0 utility, 0 cost).
    cap: (G,) crop byte capacity. Returns one-hot X (G, n, k)."""
    G, n, k = U.shape
    ch = torch.zeros(G, n, dtype=torch.long, device=U.device)
    spent = torch.zeros(G, device=U.device)
    ar = torch.arange(G, device=U.device)
    for _ in range(max_iter):
        cu = U.gather(2, ch[..., None])  # (G, n, 1)
        cc = C.gather(2, ch[..., None])
        du, dc = U - cu, C - cc
        ok = (du > 1e-12) & (spent[:, None, None] + dc <= cap[:, None, None])
        ratio = torch.where(dc > 0, du / dc.clamp_min(1e-9), du * 1e9)
        ratio = torch.where(ok, ratio, torch.full_like(ratio, -1.0))
        flat = ratio.view(G, -1)
        best, arg = flat.max(1)
        go = best > 0
        if not go.any():
            break
        i, j = arg // k, arg % k
        spent = spent + torch.where(go, dc.view(G, -1)[ar, arg], torch.zeros_like(spent))
        ch[ar[go], i[go]] = j[go]
    return F.one_hot(ch, k).float()


def spo_plus(u_hat: torch.Tensor, u: torch.Tensor, x_star: torch.Tensor, C: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    """SPO+ for maximisation: max_x (2u_hat - u).x - 2 u_hat.x* + u.x*  (gradient 2(x_tilde - x*))."""
    x_t = batched_greedy((2 * u_hat - u).detach(), C, cap)
    return ((2 * u_hat - u) * x_t).sum((1, 2)) - (2 * u_hat * x_star).sum((1, 2)) + (u * x_star).sum((1, 2))


def realized(u_pred: np.ndarray, u_true: np.ndarray, C: np.ndarray, cap: np.ndarray) -> np.ndarray:
    """Realized TRUE (single-delta) utility of the allocation chosen with u_pred (greedy oracle)."""
    X = batched_greedy(torch.as_tensor(u_pred), torch.as_tensor(C), torch.as_tensor(cap)).numpy()
    return (X * u_true).sum((1, 2))


def train_qcain_dfl(tr: dict, y_tr: np.ndarray, g_tr: np.ndarray, dec_tr: dict, dv: dict, dec_dv: dict, cfg: dict,
                    seed: int, n_labels: int, mu: float, device: str = "cpu", init_state: dict | None = None):
    """dec_*: dict(row_index (G, n*k) indices into the row table in region-major/action order, cost (G, n, k+1),
    cap (G,), qa_group (G,)): decision instances (QA x base x budget). Model selection on DEV realized utility."""
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    model = QCAIN(n_labels=n_labels, h=cfg["hidden"], dropout=cfg["dropout"]).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    s = cfg["target_scale"]
    Ttr, Tdv = to_torch(tr, device), to_torch(dv, device)
    ytr = torch.tensor(y_tr * s, dtype=torch.float32, device=device)
    gtr = torch.tensor(g_tr, device=device)
    RI = torch.as_tensor(dec_tr["row_index"], device=device)
    Ctr = torch.as_tensor(dec_tr["cost"], dtype=torch.float32, device=device)
    CAP = torch.as_tensor(dec_tr["cap"], dtype=torch.float32, device=device)
    G, nk = RI.shape
    n = Ctr.shape[1]
    k = Ctr.shape[2] - 1
    Utrue = torch.zeros(G, n, k + 1, device=device)
    Utrue[:, :, 1:] = ytr[RI].view(G, n, k)
    Xstar = batched_greedy(Utrue, Ctr, CAP)
    # dev decision instances (fixed)
    dRI = dec_dv["row_index"]
    dC, dCAP = dec_dv["cost"], dec_dv["cap"]
    y_dv = dec_dv["y"]
    dU = np.zeros(dC.shape)
    dU[:, :, 1:] = y_dv[dRI].reshape(len(dRI), n, k)
    dX = batched_greedy(torch.as_tensor(dU), torch.as_tensor(dC), torch.as_tensor(dCAP)).numpy()
    opt_val = (dX * dU).sum((1, 2))

    def dev_eval():
        model.eval()
        with torch.no_grad():
            p = model(Tdv).cpu().numpy() / s
        P = np.zeros(dC.shape)
        P[:, :, 1:] = p[dRI].reshape(len(dRI), n, k)
        r = realized(P, dU, dC, dCAP)
        return float(r.mean()), float((opt_val - r).mean()), p

    hist, best, best_state, bad = [], -1e9, None, 0
    for ep in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        perm = torch.randperm(G, generator=gen, device=device)
        tot = []
        for st in range(0, G, cfg["dfl_batch"]):
            b = perm[st:st + cfg["dfl_batch"]]
            ri = RI[b].reshape(-1)
            bt = {kk: v[ri] for kk, v in Ttr.items()}
            u = model(bt)
            uh = torch.zeros(len(b), n, k + 1, device=device)
            uh[:, :, 1:] = u.view(len(b), n, k)
            l_spo = spo_plus(uh, Utrue[b], Xstar[b], Ctr[b], CAP[b]).mean()
            l_reg = F.huber_loss(u, ytr[ri], delta=cfg["huber_delta"])
            l_rank = pairwise_loss(u, ytr[ri], gtr[ri], cfg["rank_margin"] * s, 16 * len(ri), gen)
            loss = cfg["lambda_reg"] * l_reg + cfg["lambda_rank"] * l_rank + mu * l_spo
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot.append([float(l_reg), float(l_rank), float(l_spo)])
        dev_real, dev_regret, _ = dev_eval()
        t = np.mean(tot, 0)
        hist.append({"epoch": ep, "huber": float(t[0]), "rank": float(t[1]), "spo": float(t[2]),
                     "dev_realized": dev_real, "dev_regret": dev_regret, "epoch_s": time.time() - t0})
        if dev_real > best + 1e-5:
            best, best_state, bad = dev_real, {kk: v.detach().clone() for kk, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model.cpu().eval(), hist
