"""QCAIN: Question-Conditioned Anatomical Importance Network.

g_theta(I, Q, r_i, q) -> u_hat[i, q], the predicted reduction of the frozen VLM's reference-answer NLL
when ROI action q is added to the base layer. Inputs are all sender-side and label-free at deployment:
  * frozen BiomedCLIP region / global image embeddings (client pixels) and question text embedding;
  * predicted anatomy occupancy from the deployable localizer, and its overlap with labels mentioned
    in the question (lexical; no answers);
  * codec features: exact incremental bytes, local MSE before/after the action, area, position, base id.
Variant 'question' zeros every anatomy feature (identical architecture) -> LEARNED_QUESTION.
Variant 'anatomy' uses them -> LEARNED_ANATOMY.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

ACTIONS = ("low", "medium", "high")
N_SCALAR = 9
N_ANAT_SCALAR = 3


@dataclass
class FeatureTables:
    """Frozen lookup tables shared by training and deployment."""

    region: np.ndarray  # (n_img, R, d)
    glob: np.ndarray  # (n_img, d)
    text: np.ndarray  # (n_q, d)
    occ: np.ndarray  # (n_img, R, L) predicted occupancy (deployable)
    img_index: dict
    q_index: dict
    vocab: list


def mention_vector(question: str, vocab: list[str]) -> np.ndarray:
    from .dataset import question_label_mentions

    v = np.zeros(len(vocab), np.float32)
    for lab in question_label_mentions(question, vocab):
        v[vocab.index(lab)] = 1
    return v


def assemble(rows: dict, T: FeatureTables, mentions: np.ndarray, variant: str, occ_override: np.ndarray | None = None) -> dict:
    """rows: dict of equal-length arrays with keys image_id, question_id, region, action_idx, base_idx,
    cost, mse_base, mse_action, area_frac, region_row, region_col. mentions: (N, L) multi-hot per row."""
    ii = np.array([T.img_index[int(i)] for i in rows["image_id"]])
    qi = np.array([T.q_index[int(q)] for q in rows["question_id"]])
    reg = T.region[ii, rows["region"]]
    glob = T.glob[ii]
    txt = T.text[qi]
    occ = occ_override if occ_override is not None else T.occ[ii, rows["region"]]
    sim = (reg * txt).sum(-1)
    gain = (rows["mse_base"] - rows["mse_action"]) / 255.0**2
    scal = np.stack(
        [
            np.log1p(rows["cost"]) / 10,
            100 * gain,
            np.log1p(rows["mse_base"]) / 10,
            np.log1p(rows["mse_action"]) / 10,
            rows["area_frac"] * 16,
            sim,
            rows["region_row"] / 3,
            rows["region_col"] / 3,
            100 * gain * rows["area_frac"] * 16,
        ],
        1,
    ).astype(np.float32)
    has = mentions.max(1)
    anat_m = (occ * mentions).max(1)
    anat = np.stack([anat_m, has, occ.max(1)], 1).astype(np.float32)
    occ_m = (occ * mentions).astype(np.float32)
    if variant == "question":
        anat = np.zeros_like(anat)
        occ_m = np.zeros_like(occ_m)
    return {
        "reg": reg.astype(np.float32),
        "glob": glob.astype(np.float32),
        "txt": txt.astype(np.float32),
        "scal": scal,
        "anat": anat,
        "occ_m": occ_m,
        "action": np.asarray(rows["action_idx"], np.int64),
        "base": np.asarray(rows["base_idx"], np.int64),
    }


class QCAIN(nn.Module):
    def __init__(self, d: int = 512, n_labels: int = 38, n_bases: int = 2, h: int = 128, dropout: float = 0.2):
        super().__init__()
        self.pq = nn.Linear(d, h)
        self.pr = nn.Linear(d, h)
        self.pg = nn.Linear(d, 64)
        self.pocc = nn.Linear(n_labels, 32)
        self.act = nn.Embedding(len(ACTIONS), 16)
        self.base = nn.Embedding(n_bases, 8)
        inp = 3 * h + 64 + 32 + 16 + 8 + N_SCALAR + N_ANAT_SCALAR
        self.mlp = nn.Sequential(
            nn.LayerNorm(inp),
            nn.Linear(inp, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        # multiplicative gate: utility is anchored to the measured local distortion gain
        self.gate = nn.Sequential(nn.Linear(inp, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, b: dict) -> torch.Tensor:
        q, r = self.pq(b["txt"]), self.pr(b["reg"])
        x = torch.cat(
            [
                q,
                r,
                q * r,
                self.pg(b["glob"]),
                self.pocc(b["occ_m"]),
                self.act(b["action"]),
                self.base(b["base"]),
                b["scal"],
                b["anat"],
            ],
            -1,
        )
        gain = b["scal"][:, 8:9]  # area-weighted distortion gain (>=~0)
        return (self.mlp(x) + torch.nn.functional.softplus(self.gate(x)) * gain).squeeze(-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def to_torch(b: dict, device: str = "cpu", idx: np.ndarray | None = None) -> dict:
    return {k: torch.as_tensor(v if idx is None else v[idx], device=device) for k, v in b.items()}
