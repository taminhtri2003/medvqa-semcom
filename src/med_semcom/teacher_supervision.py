"""Offline teacher labels from the FROZEN VLM (train/dev images only).

For QA (I, Q, A) and base layer b:  L_base = NLL(A | decode(base_b), Q),
L_iq = NLL(A | decode(base_b + single ROI action (i, q)), Q),  Delta_iq = L_base - L_iq (>0 = helps).
The reference answer A is only ever read for rows whose split is in ALLOWED_SPLITS.
"""

from __future__ import annotations

import time

import pandas as pd

from .dataset import load_gray
from .roi_codec import build_candidates, decode_payload, encode_payload

ALLOWED_SPLITS = ("train", "dev")


class TestLabelAccessError(RuntimeError):
    __test__ = False  # not a pytest class


def assert_teacher_rows_allowed(df: pd.DataFrame) -> None:
    bad = set(df.split) - set(ALLOWED_SPLITS)
    if bad:
        raise TestLabelAccessError(f"teacher supervision refused for splits {bad}")


def label_one_qa(vlm, row, bases: list[tuple[int, int]], rows: int, cols: int, action_quality=None) -> list[dict]:
    if row.split not in ALLOWED_SPLITS:
        raise TestLabelAccessError(row.split)
    orig = load_gray(row.image_path)
    out = []
    t0 = time.time()
    l_full, m_full = vlm.answer_scores([orig], [row.question], [row.answer])[0]
    for bs, bq in bases:
        ic = build_candidates(orig, rows, cols, bs, bq, action_quality)
        keys = [None] + list(ic.cands.keys())
        ims = []
        for k in keys:
            sel = {} if k is None else {k[0]: k[1]}
            ims.append(decode_payload(encode_payload(ic, sel)).image)  # server-side reconstruction only
        sc = vlm.answer_scores(ims, [row.question] * len(ims), [row.answer] * len(ims))
        nll = [x[0] for x in sc]
        mg = [x[1] for x in sc]
        l_base, m_base = nll[0], mg[0]
        bm = ic.base_mse
        for k, li, mi in zip(keys[1:], nll[1:], mg[1:]):
            cd = ic.cands[k]
            out.append(
                dict(
                    question_id=int(row.question_id),
                    image_id=int(row.image_id),
                    split=row.split,
                    base_scale=bs,
                    base_quality=bq,
                    base_bytes=len(ic.base_stream),
                    region=k[0],
                    action=k[1],
                    region_row=cd.region.row,
                    region_col=cd.region.col,
                    cost=cd.cost,
                    mse_base=bm[k[0]],
                    mse_action=cd.mse_orig,
                    area_frac=cd.region.area / orig.size,
                    L_full=l_full,
                    L_base=l_base,
                    L_iq=li,
                    delta=l_base - li,
                    M_full=m_full,
                    M_base=m_base,
                    M_iq=mi,
                )
            )
    for o in out:
        o["label_time_s"] = (time.time() - t0) / max(1, len(out))
    return out


def summarize_labels(df: pd.DataFrame) -> dict:
    g = df.groupby(["question_id", "base_scale"])
    return {
        "n_rows": int(len(df)),
        "n_qa": int(df.question_id.nunique()),
        "n_images": int(df.image_id.nunique()),
        "splits": df.split.value_counts().to_dict(),
        "delta_mean": float(df.delta.mean()),
        "delta_std": float(df.delta.std()),
        "delta_q": {str(q): float(df.delta.quantile(q)) for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
        "frac_positive": float((df.delta > 0).mean()),
        "frac_abs_lt_0.01": float((df.delta.abs() < 0.01).mean()),
        "L_base_minus_L_full_mean": float((df.L_base - df.L_full).groupby(df.question_id).first().mean()),
        "per_group_std_mean": float(g.delta.std().mean()),
    }
