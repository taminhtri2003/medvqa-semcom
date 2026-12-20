"""Extract frozen BiomedCLIP features (all images, client pixels + question text only) and train the
anatomy localizer on TRAIN boxes; early stopping and metrics on DEV boxes. Test boxes are not read."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from med_semcom.anatomy_localizer import localization_metrics, occupancy_targets, train_localizer
from med_semcom.dataset import build_label_vocab, manifest
from med_semcom.feature_cache import FEAT_DIR, BiomedCLIP, build_image_features, feature_path, load_features
from med_semcom.utils import ART, sha256_file, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--grid", type=int, nargs=2, default=[4, 4])
    args = ap.parse_args()
    dev = f"cuda:{args.gpu}"
    R, C = args.grid
    m = manifest()
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    if not feature_path(R, C).exists():
        f = build_image_features(m.groupby("image_id").image_path.first().to_dict(), R, C, dev)
        np.savez(feature_path(R, C), image_ids=f["image_ids"], region=f["region"], **{"global": f["global"]})
    if not (FEAT_DIR / "question_feats.npz").exists():
        en = m[m.language == "en"]
        clip = BiomedCLIP(dev)
        np.savez(FEAT_DIR / "question_feats.npz", question_ids=en.question_id.values, emb=clip.texts(en.question.tolist()))
    img, _ = load_features(R, C)
    vocab = build_label_vocab(m, min_images=5)
    paths = m.groupby("image_id").image_path.first()
    split = m.groupby("image_id").split.first()

    def stack(s):
        ids = [i for i in sorted(paths.index) if split[i] == s]
        k = [img["index"][i] for i in ids]
        return ids, img["region"][k], img["global"][k]

    tr_ids, rtr, gtr = stack("train")
    dv_ids, rdv, gdv = stack("dev")
    ytr = np.stack([occupancy_targets(paths[i], vocab, R, C) for i in tr_ids])
    ydv = np.stack([occupancy_targets(paths[i], vocab, R, C) for i in dv_ids])
    model, hist = train_localizer(rtr, gtr, ytr, rdv, gdv, ydv, device=dev)
    with torch.no_grad():
        pdv = torch.sigmoid(model(torch.tensor(rdv, device=dev), torch.tensor(gdv, device=dev))).cpu().numpy()
        # predictions for ALL images (deployable: features only); stored for downstream use
        pall = (
            torch.sigmoid(model(torch.tensor(img["region"], device=dev).float(), torch.tensor(img["global"], device=dev).float()))
            .cpu()
            .numpy()
        )
    met = localization_metrics(pdv, ydv, vocab)
    ck = ART / "checkpoints" / f"localizer_{R}x{C}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "vocab": vocab, "grid": [R, C]}, ck)
    np.savez(
        ART / "features" / f"pred_occupancy_{R}x{C}.npz", image_ids=np.array(sorted(img["index"], key=img["index"].get)), occ=pall
    )
    write_json(
        ART / "metrics" / f"localizer_{R}x{C}.json",
        {
            "vocab": vocab,
            "n_labels": len(vocab),
            "train_images": tr_ids,
            "dev_images": dv_ids,
            "n_params": sum(p.numel() for p in model.parameters()),
            "checkpoint_sha256": sha256_file(ck),
            "best_dev_bce": min(h[2] for h in hist),
            "epochs": len(hist),
            "dev_metrics": met,
            "train_pos_rate": float(ytr.mean()),
            "min_cover": 0.05,
        },
    )
    print(
        len(vocab),
        "labels | dev macro AUROC",
        round(met["macro_auroc"], 3),
        "any-label AUROC",
        met["any_label_auroc"],
        "weighted cell Dice",
        round(met["weighted_cell_dice"], 3),
    )


if __name__ == "__main__":
    main()
