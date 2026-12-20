"""Audit the downloaded SLAKE release; write artifacts/data_manifest.csv, docs/dataset_audit.md,
artifacts/metrics/dataset_audit.json and artifacts/figures/dataset_examples.png.

Data source: https://huggingface.co/datasets/BoKelvin/SLAKE (linked from the official page
https://www.med-vqa.com/slake/ as an official distribution; license CC BY 4.0 per the dataset card).
Download it first with scripts/download_slake.sh.
"""

from __future__ import annotations

import collections
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from PIL import Image

from med_semcom.dataset import build_label_vocab, build_manifest, load_boxes, load_official
from med_semcom.utils import ART, DATA_RAW, IMG_DIR, ROOT, sha256_file, write_json


def main() -> None:
    off = load_official()
    man = build_manifest()
    man.to_csv(ART / "data_manifest.csv", index=False)
    a: dict = {
        "source": "https://huggingface.co/datasets/BoKelvin/SLAKE (official link from med-vqa.com/slake)",
        "license": "CC BY 4.0 (dataset card)",
        "files_sha256": {f: sha256_file(DATA_RAW / f) for f in ["train.json", "validation.json", "test.json", "imgs.zip"]},
    }
    I = {s: set(off[off.official_split == s].image_id) for s in ["train", "validation", "test"]}
    a["official"] = {s: {"qa": int((off.official_split == s).sum()), "images": len(I[s])} for s in I}
    a["official_image_overlap"] = {
        "train&validation": len(I["train"] & I["validation"]),
        "train&test": len(I["train"] & I["test"]),
        "validation&test": len(I["validation"] & I["test"]),
    }
    a["official_exclusive_images"] = {s: len(I[s] - set().union(*[I[t] for t in I if t != s])) for s in I}
    a["qid_unique"] = bool(off.question_id.is_unique)
    a["dup_image_question_en"] = int(off[off.q_lang == "en"].duplicated(["image_id", "question"]).sum())
    a["languages"] = off.q_lang.value_counts().to_dict()
    dirs = sorted(d for d in os.listdir(IMG_DIR) if d.startswith("xmlab"))
    sizes, gray, mask_nz, mask_mode, box_n, labels = collections.Counter(), 0, 0, collections.Counter(), [], collections.Counter()
    for d in dirs:
        im = Image.open(IMG_DIR / d / "source.jpg")
        sizes[f"{im.size[0]}x{im.size[1]}"] += 1
        arr = np.asarray(im.convert("RGB")).astype(int)
        gray += int(np.abs(arr[..., 0] - arr[..., 1]).max() <= 10 and np.abs(arr[..., 1] - arr[..., 2]).max() <= 10)
        mk = Image.open(IMG_DIR / d / "mask.png")
        mask_mode[mk.mode] += 1
        mask_nz += int(np.asarray(mk)[..., :3].max() > 0)
        bx = load_boxes(str(IMG_DIR / d / "source.jpg"))
        box_n.append(len(bx))
        for lab, _ in bx:
            labels[lab] += 1
    a["images"] = {
        "folders": len(dirs),
        "referenced_by_qa": int(off.image_id.nunique()),
        "sizes": dict(sizes),
        "near_grayscale": gray,
        "mask_nonzero": mask_nz,
        "mask_modes": dict(mask_mode),
        "images_with_boxes": int(sum(n > 0 for n in box_n)),
        "boxes_total": int(sum(box_n)),
        "n_box_labels": len(labels),
        "top_box_labels": dict(labels.most_common(15)),
    }
    a["mask_note"] = (
        "mask.png encodings are heterogeneous: CT/MRI masks use the mask.txt intensity codes; most X-ray masks "
        "use other values (small indices or anti-aliased intensities). detection.json boxes are uniform "
        "{label:[x,y,w,h]} in source pixels, so boxes (not masks) are used for anatomy supervision."
    )
    sp = man.groupby("split")
    a["resplit"] = {
        "method": "seeded (20261107) image-grouped split stratified by modality x location, 65/15/20",
        "images": sp.image_id.nunique().to_dict(),
        "qa_all": sp.size().to_dict(),
        "qa_en_visual": man[(man.language == "en") & man.visually_grounded].groupby("split").size().to_dict(),
        "qa_en_knowledge": man[(man.language == "en") & ~man.visually_grounded].groupby("split").size().to_dict(),
        "images_crossing_splits": int((man.groupby("image_id").split.nunique() > 1).sum()),
    }
    en = man[(man.language == "en") & man.visually_grounded]
    a["en_visual_by_split"] = {
        s: {
            "answer_type": g.answer_type.value_counts().to_dict(),
            "modality": g.modality.value_counts().to_dict(),
            "content_type": g.content_type.value_counts().to_dict(),
        }
        for s, g in en.groupby("split")
    }
    a["train_box_vocab_min5"] = build_label_vocab(man, 5)
    write_json(ART / "metrics" / "dataset_audit.json", a)
    write_report(a)
    examples(man)
    print("audit written")


def write_report(a: dict) -> None:
    r = a["resplit"]
    L = [
        "# SLAKE dataset audit",
        "",
        f"Source: {a['source']}. License: {a['license']}. Downloaded 2026-11-07 (Asia/Bangkok). "
        "The HF copy renames `validate.json` to `validation.json`; no other change is stated on the card.",
        "",
        "## Official files (QA-level splits)",
        "",
        "| split | QA rows | images | images exclusive to split |",
        "|---|---|---|---|",
    ]
    for s, v in a["official"].items():
        L.append(f"| {s} | {v['qa']} | {v['images']} | {a['official_exclusive_images'][s]} |")
    o = a["official_image_overlap"]
    L += [
        "",
        f"The official splits share images: train and validation share {o['train&validation']}, "
        f"train and test {o['train&test']}, validation and test {o['validation&test']} images. Only "
        f"{a['official_exclusive_images']['test']} images occur exclusively in the official test file, too few for a held-out set. "
        "This project therefore re-splits by image ID (below), and its results are not comparable with numbers reported on the official split.",
        "",
        f"Question IDs unique: {a['qid_unique']}. Duplicate (image, English question) pairs: {a['dup_image_question_en']}. "
        f"Languages (QA rows): {a['languages']}.",
        "",
        "## Images and annotations",
        "",
        f"- {a['images']['folders']} image folders, {a['images']['referenced_by_qa']} referenced by QA. Sizes: {a['images']['sizes']}.",
        f"- Near-grayscale (R=G=B within 10 levels): {a['images']['near_grayscale']} / {a['images']['folders']} -> coded as 8-bit grayscale.",
        f"- mask.png with non-zero pixels: {a['images']['mask_nonzero']}; modes {a['images']['mask_modes']}. {a['mask_note']}",
        f"- detection.json: {a['images']['images_with_boxes']} images with >=1 box, {a['images']['boxes_total']} boxes, "
        f"{a['images']['n_box_labels']} labels. Most frequent: {a['images']['top_box_labels']}.",
        f"- Box labels on >=5 TRAIN images (localizer vocabulary, {len(a['train_box_vocab_min5'])}): {', '.join(a['train_box_vocab_min5'])}.",
        "",
        "## Image-grouped re-split used in this project",
        "",
        f"Method: {r['method']}. Images crossing splits: {r['images_crossing_splits']}.",
        "",
        "| split | images | QA (all) | English visual QA | English knowledge QA |",
        "|---|---|---|---|---|",
    ]
    for s in ["train", "dev", "test"]:
        L.append(f"| {s} | {r['images'][s]} | {r['qa_all'][s]} | {r['qa_en_visual'][s]} | {r['qa_en_knowledge'][s]} |")
    L += ["", "English visually grounded QA (`base_type == vqa`) by split:", ""]
    for s, v in a["en_visual_by_split"].items():
        L.append(f"- {s}: answer type {v['answer_type']}; modality {v['modality']}; content {v['content_type']}")
    L += [
        "",
        "Patient IDs are not provided in SLAKE; grouping is by image ID only (several images could come from one patient).",
        "",
        "Files: `artifacts/data_manifest.csv`, `artifacts/metrics/dataset_audit.json`, `artifacts/figures/dataset_examples.png`.",
    ]
    (ROOT / "docs" / "dataset_audit.md").write_text("\n".join(L) + "\n")


def examples(man: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    tr = man[(man.split == "train") & (man.language == "en") & man.visually_grounded]
    picks = []
    for mod in ["CT", "MRI", "X-Ray"]:
        g = tr[(tr.modality == mod) & tr.box_available]
        picks.append(g.iloc[len(g) // 3])
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.8))
    for a_, r in zip(ax, picks):
        a_.imshow(np.asarray(Image.open(r.image_path).convert("L")), cmap="gray")
        for lab, (x, y, w, h) in load_boxes(r.image_path):
            a_.add_patch(mpatches.Rectangle((x, y), w, h, fill=False, ec="#4C9BE8", lw=1))
        a_.set_title(f"{r.modality} | Q: {r.question[:38]}\nA: {r.answer}", fontsize=8)
        a_.axis("off")
    fig.suptitle(
        "SLAKE train-split examples with detection boxes (CC BY 4.0, Liu et al. 2021). Not for clinical use.", fontsize=8
    )
    fig.tight_layout()
    fig.savefig(ART / "figures" / "dataset_examples.png", dpi=200)


if __name__ == "__main__":
    main()
