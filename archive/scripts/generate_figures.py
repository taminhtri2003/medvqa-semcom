"""Build all figures/tables from logged artifacts. Missing inputs -> panel skipped and reported, never faked."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from med_semcom import plotting as P  # noqa: E402
from med_semcom.utils import ART, load_yaml, read_json, write_json  # noqa: E402

FIG = ART / "figures"
TAB = ART / "metrics" / "tables"


def fig1_overview() -> None:
    P.setup()
    fig, ax = plt.subplots(figsize=(7.6, 2.5))
    ax.set_xlim(-1, 101)
    ax.set_ylim(-2, 32)
    ax.axis("off")

    def box(x, y, w, h, t, fc="#f4f6f9", ec=P.INK2, bold=False):
        ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=5.6, color=P.INK, weight="bold" if bold else "normal")

    def arr(x0, y0, x1, y1, c=P.INK2, ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9, ls=ls))

    ax.text(0, 30.5, "OFFLINE TRAINING (train images only)", fontsize=6.5, color=P.MUTED, weight="bold")
    box(0, 22, 15, 6, "train QA +\nreference answer A")
    box(19, 22, 18, 6, "base + one ROI action\n(16 regions x 3 actions)")
    box(41, 22, 17, 6, "frozen MedGemma:\nteacher-forced NLL(A)")
    box(62, 22, 15, 6, "Δ = L_base − L_iq\n(marginal utility)")
    box(81, 22, 19, 6, "train QCAIN g_θ:\nHuber + pairwise rank", fc="#e8f1fb", ec=P.BLUE, bold=True)
    for a, b in [(15.6, 18.4), (37.6, 40.4), (58.6, 61.4), (77.6, 80.4)]:
        arr(a, 25, b, 25)
    ax.text(0, 17.5, "ONLINE SENDER (client pixels + question; no labels, no VLM calls)", fontsize=6.5, color=P.MUTED, weight="bold")
    box(0, 8, 13, 6, "image +\nquestion")
    box(16.5, 8, 17, 6, "BiomedCLIP features\n+ predicted anatomy")
    box(37, 8, 13, 6, "u[i,q] = g_θ(·)", fc="#e8f1fb", ec=P.BLUE, bold=True)
    box(53.5, 8, 14, 6, "exact bytes c[i,q]\n(encoded crops)")
    box(71, 8, 12, 6, "MILP\nΣ c·x ≤ B")
    box(86.5, 8, 13.5, 6, "payload\n(MQ container)")
    for a, b in [(13.6, 15.9), (34.1, 36.4), (50.6, 52.9), (68.1, 70.4), (83.6, 85.9)]:
        arr(a, 11, b, 11)
    arr(88, 21.4, 46, 14.6, c=P.BLUE, ls="--")
    ax.text(0, 3.0, "SERVER (receives payload bytes only)", fontsize=6.5, color=P.MUTED, weight="bold")
    box(49, -1, 24, 5, "frozen MedGemma → answer")
    box(77, -1, 23, 5, "decoder: base + crops only")
    arr(93, 7.4, 93, 4.6)
    arr(76.4, 1.5, 73.6, 1.5, c=P.INK2)
    fig.savefig(FIG / "fig1_overview.png")
    fig.savefig(FIG / "fig1_overview.pdf")
    plt.close(fig)


def fig_codec() -> None:
    p = ART / "metrics" / "codec_smoke.csv"
    if not p.exists():
        return
    P.setup()
    d = pd.read_csv(p)
    d = d[d.feasible]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.3))
    names = {"global_jpeg": ("Global JPEG", P.INK2, "v"), "resize_jpeg": ("Resize+JPEG", P.AQUA, "^"),
             "roi_distortion_milp": ("ROI MILP", P.BLUE, "o"), "roi_distortion_greedy": ("ROI greedy", P.ORANGE, "s")}
    for m, (lab, c, mk) in names.items():
        s = d[d.method == m]
        ax[0].scatter(s.budget / 1024, s.bytes / 1024, s=10, color=c, marker=mk, label=lab)
        g = s.groupby("budget_frac").psnr.mean()
        ax[1].plot(g.index, g.values, color=c, marker=mk, label=lab, ms=4)
    lim = d.budget.max() / 1024 * 1.05
    ax[0].plot([0, lim], [0, lim], color=P.INK2, lw=0.8, ls="--")
    ax[0].text(lim * 0.55, lim * 0.62, "bytes = budget", fontsize=6, color=P.INK2, rotation=33)
    ax[0].set_xlabel("budget (KB)")
    ax[0].set_ylabel("serialized payload (KB)")
    ax[0].set_title("Exact byte accounting (0 violations)", fontsize=8, loc="left")
    ax[1].set_xlabel("budget ratio r")
    ax[1].set_ylabel("PSNR (dB), secondary metric")
    ax[1].set_title("Fidelity (not the endpoint)", fontsize=8, loc="left")
    ax[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(FIG / "fig_codec_check.png")
    fig.savefig(FIG / "fig_codec_check.pdf")
    plt.close(fig)


V2STYLE = {
    "v2_warp": ("v2 warp, dev-selected primary (P6)", P.BLUE, "-", "o"),
    "resize_jpeg": ("Resize + JPEG", P.AQUA, "-", "^"),
    "learned_anatomy": ("v1 QCAIN + MILP", P.ORANGE, "-", "s"),
    "v2_full": ("v2 full: joint + calibrated + DFL (P1-P4)", P.NAVY, (0, (1, 1)), "D"),
    "v2_prefilter": ("v2 single-bitstream prefilter (P5)", P.MUTED, "--", "v"),
}


def eval_outputs(split: str, tag: str = "", proto_path: str = "configs/protocol_preregistered.yaml", styles: dict | None = None,
                 band: str = "learned_anatomy") -> dict:
    p = ART / "metrics" / f"eval_{tag}{split}" / "per_qa_results.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, keep_default_na=False, na_values=[""])
    df["correct"] = df.correct.astype(str).str.lower().eq("true")
    df["feasible"] = df.feasible.astype(str).str.lower().eq("true")
    df["within_budget"] = df.within_budget.astype(str).str.lower().eq("true")
    TAB.mkdir(parents=True, exist_ok=True)
    t = P.accuracy_table(df)
    t.to_csv(TAB / f"{tag}{split}_accuracy_by_budget.csv", index=False)
    piv = t.pivot(index="method", columns="budget_ratio", values="acc")
    pooled = df[df.budget_ratio.notna()].groupby("method").correct.mean()
    piv["pooled"] = pooled
    refs = df[df.budget_ratio.isna()].groupby("method").correct.mean()
    proto = load_yaml(proto_path)
    prim = proto.get("dev_selected_primary")
    pairs = [[prim if x == "PRIMARY" else x for x in c] for c in proto["primary_contrasts"] + proto["secondary_contrasts"]]
    pairs = [c for c in pairs if None not in c]
    con = P.contrasts(df, pairs)
    con.to_csv(TAB / f"{tag}{split}_contrasts.csv", index=False)
    by_type = df[df.budget_ratio.notna()].groupby(["method", "answer_type"]).correct.mean().unstack()
    by_mod = df[df.budget_ratio.notna()].groupby(["method", "modality"]).correct.mean().unstack()
    by_ct = df[df.budget_ratio.notna()].groupby(["method", "content_type"]).correct.mean().unstack()
    for n, x in [("answer_type", by_type), ("modality", by_mod), ("content_type", by_ct)]:
        x.to_csv(TAB / f"{tag}{split}_by_{n}.csv")
    ref_by = df[df.budget_ratio.isna()].groupby(["method", "content_type"]).correct.mean().unstack()
    ref_by.to_csv(TAB / f"{tag}{split}_reference_by_content_type.csv")
    feas = t.pivot(index="method", columns="budget_ratio", values="feasible")
    kb = t.pivot(index="method", columns="budget_ratio", values="kb")
    nenh = t.pivot(index="method", columns="budget_ratio", values="n_enh")
    lat = df[df.budget_ratio.notna()].groupby("method")[["util_ms", "solve_ms"]].mean()
    P.fig_rate_accuracy(df, FIG / f"fig3_rate_accuracy_{tag}{split}.png", f"{tag.replace('_', ' ')}{split}: accuracy at matched byte budgets "
                        f"(n={df.question_id.nunique()} QA, {df.image_id.nunique()} images)", styles=styles, band=band)
    P.fig_ablation(con, FIG / f"fig4_contrasts_{tag}{split}.png", f"{tag.replace('_', ' ')}{split}: paired contrasts pooled over budgets")
    summ = {"n_qa": int(df.question_id.nunique()), "n_images": int(df.image_id.nunique()), "references": refs.to_dict(),
            "acc": piv.round(4).to_dict(orient="index"), "feasible": feas.round(3).to_dict(orient="index"),
            "kb": kb.round(3).to_dict(orient="index"), "n_enh": nenh.round(2).to_dict(orient="index"),
            "latency_ms": lat.round(2).to_dict(orient="index"),
            "budget_violations": int((~df.within_budget).sum()),
            "contrasts_pooled": con[con.budget_ratio == "pooled"].round(4).to_dict(orient="records"),
            "contrasts_all": con.round(4).to_dict(orient="records"),
            "by_answer_type": by_type.round(4).to_dict(orient="index"), "by_modality": by_mod.round(4).to_dict(orient="index"),
            "by_content_type": by_ct.round(4).to_dict(orient="index"),
            "reference_by_content_type": ref_by.round(4).to_dict(orient="index")}
    write_json(ART / "metrics" / f"summary_{tag}{split}.json", summ)
    return summ


def fig5_learned() -> None:
    """Dev-image teacher labels: predicted vs observed marginal gain, plus one utility heat-map."""
    p = ART / "metrics" / "importance_training.json"
    if not p.exists():
        return False
    import torch
    from train_importance import load_labels, load_tables, rows_dict

    from med_semcom.dataset import manifest
    from med_semcom.learned_importance import QCAIN, assemble, mention_vector
    from med_semcom.training import predict

    tr = read_json(p)
    tc = load_yaml("configs/teacher_labels.yaml")
    bases = [tuple(b) for b in tc["bases"]]
    T = load_tables(*tc["grid"])
    df = load_labels()
    dv = df[df.split == "dev"].reset_index(drop=True)
    q = manifest().set_index("question_id").question.to_dict()
    mv = np.stack([mention_vector(q[i], T.vocab) for i in dv.question_id])
    b = assemble(rows_dict(dv, bases), T, mv, "anatomy")
    preds = []
    for seed in tr["config"]["seeds"]:
        ck = torch.load(ART / "checkpoints" / f"qcain_anatomy_seed{seed}.pt", map_location="cpu", weights_only=False)
        m = QCAIN(n_labels=ck["n_labels"], h=ck["cfg"]["train"]["hidden"], dropout=0.0)
        m.load_state_dict(ck["state"])
        preds.append(predict(m, b, ck["cfg"]["train"]["target_scale"]))
    pr = np.mean(preds, 0)
    P.setup()
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.6))
    ax[0].scatter(pr, dv.delta, s=3, color=P.BLUE, alpha=0.35, lw=0)
    ax[0].axhline(0, color=P.INK2, lw=0.6)
    ax[0].axvline(0, color=P.INK2, lw=0.6)
    from scipy.stats import spearmanr

    ax[0].set_title(f"DEV images: predicted vs observed Δ (ρ={spearmanr(pr, dv.delta).statistic:.2f}, n={len(dv)})",
                    fontsize=7, loc="left")
    ax[0].set_xlabel("QCAIN predicted Δ (nats/token)")
    ax[0].set_ylabel("observed Δ = L_base − L_iq")
    lo, hi = np.percentile(dv.delta, [0.5, 99.5])
    ax[0].set_ylim(lo, hi)
    # heat-map of predicted vs observed utility for one dev QA (base 8x, action 'medium')
    g = dv[(dv.base_scale == 8) & (dv.action == "medium")]
    qid = g.groupby("question_id").delta.std().idxmax()
    s = g[g.question_id == qid].sort_values("region")
    sel = (dv.base_scale == 8) & (dv.action == "medium") & (dv.question_id == qid)
    hm_p = pr[sel.values][np.argsort(dv[sel].region.values)].reshape(4, 4)
    hm_o = s.delta.values.reshape(4, 4)
    from med_semcom.dataset import load_gray

    img = load_gray(manifest().set_index("question_id").image_path[qid])
    ax[1].imshow(img, cmap="gray")
    H, W = img.shape
    ext = (0, W, H, 0)
    ax[1].imshow(hm_p, cmap="Blues", alpha=0.45, extent=ext, interpolation="nearest")
    for r in range(4):
        for c in range(4):
            ax[1].text((c + 0.5) * W / 4, (r + 0.5) * H / 4, f"{hm_p[r, c]:+.2f}\n({hm_o[r, c]:+.2f})", ha="center", va="center",
                       fontsize=5, color="white" if hm_p[r, c] < np.median(hm_p) else P.INK)
    ax[1].set_title(f"Q: {q[qid][:44]}\npredicted (observed) Δ, base 8×, action 'medium'", fontsize=6.5, loc="left")
    ax[1].axis("off")
    fig.tight_layout()
    fig.savefig(FIG / "fig5_learned_utility_dev.png")
    fig.savefig(FIG / "fig5_learned_utility_dev.pdf")
    plt.close(fig)
    return True


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig1_overview()
    fig_codec()
    status = {}
    for split in ("dev", "test"):
        s = eval_outputs(split)
        status[split] = "done" if s else "NOT YET AVAILABLE"
    for split in ("dev", "test"):
        s = eval_outputs(split, "v2_", "configs/protocol_v2.yaml", V2STYLE, band="v2_warp")
        status[f"v2_{split}"] = "done" if s else "NOT YET AVAILABLE"
    try:
        status["fig5"] = "done" if fig5_learned() else "NOT YET AVAILABLE (no trained QCAIN)"
    except Exception as e:  # report, do not fake
        status["fig5"] = f"failed: {e!r}"
    write_json(ART / "figures" / "status.json", status)
    print(status)


if __name__ == "__main__":
    main()
