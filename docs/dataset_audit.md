# SLAKE dataset audit

Source: https://huggingface.co/datasets/BoKelvin/SLAKE (official link from med-vqa.com/slake). License: CC BY 4.0 (dataset card). Downloaded 2026-11-07 (Asia/Bangkok). The HF copy renames `validate.json` to `validation.json`; no other change is stated on the card.

## Official files (QA-level splits)

| split | QA rows | images | images exclusive to split |
|---|---|---|---|
| train | 9835 | 586 | 314 |
| validation | 2099 | 174 | 18 |
| test | 2094 | 180 | 12 |

The official splits share images: train and validation share 130, train and test 142, validation and test 26 images. Only 12 images occur exclusively in the official test file, too few for a held-out set. This project therefore re-splits by image ID (below), and its results are not comparable with numbers reported on the official split.

Question IDs unique: True. Duplicate (image, English question) pairs: 7. Languages (QA rows): {'en': 7033, 'zh': 6995}.

## Images and annotations

- 642 image folders, 642 referenced by QA. Sizes: {'256x256': 30, '320x320': 10, '512x512': 282, '1024x1024': 179, '288x288': 1, '240x240': 140}.
- Near-grayscale (R=G=B within 10 levels): 642 / 642 -> coded as 8-bit grayscale.
- mask.png with non-zero pixels: 581; modes {'RGBA': 222, 'RGB': 420}. mask.png encodings are heterogeneous: CT/MRI masks use the mask.txt intensity codes; most X-ray masks use other values (small indices or anti-aliased intensities). detection.json boxes are uniform {label:[x,y,w,h]} in source pixels, so boxes (not masks) are used for anatomy supervision.
- detection.json: 580 images with >=1 box, 1622 boxes, 44 labels. Most frequent: {'Brain Edema': 183, 'Liver': 175, 'Brain Non-enhancing Tumor': 147, 'Brain Enhancing Tumor': 107, 'Small Bowel': 101, 'Spinal Cord': 98, 'Colon': 59, 'Spleen': 53, 'Liver Cancer': 53, 'Left Kidney': 50, 'Right Kidney': 40, 'Right Lung': 38, 'Cardiomegaly': 35, 'Left Lung': 35, 'Atelectasis': 29}.
- Box labels on >=5 TRAIN images (localizer vocabulary, 38): Atelectasis, Bladder, Brain Edema, Brain Enhancing Tumor, Brain Non-enhancing Tumor, Brain Stem, Cardiomegaly, Colon, Duodenum, Effusion, Esophagus, Heart, Infiltrate, Larynx, Left Femoral Head, Left Kidney, Left Lung, Left Mandible, Left Parotid, Left Temporal Lobe, Liver, Liver Cancer, Lung Cancer, Mass, Nodule, Pneumonia, Pneumothorax, Rectum, Right Femoral Head, Right Kidney, Right Lung, Right Mandible, Right Parotid, Right Temporal Lobe, Small Bowel, Spinal Cord, Spleen, Stomach.

## Image-grouped re-split used in this project

Method: seeded (20261107) image-grouped split stratified by modality x location, 65/15/20. Images crossing splits: 0.

| split | images | QA (all) | English visual QA | English knowledge QA |
|---|---|---|---|---|
| train | 417 | 9100 | 3994 | 579 |
| dev | 97 | 2143 | 925 | 150 |
| test | 128 | 2785 | 1229 | 156 |

English visually grounded QA (`base_type == vqa`) by split:

- dev: answer type {'OPEN': 538, 'CLOSED': 387}; modality {'CT': 408, 'X-Ray': 288, 'MRI': 229}; content {'Organ': 271, 'Position': 179, 'Abnormality': 140, 'Modality': 112, 'Size': 67, 'Quantity': 58, 'Plane': 57, 'Color': 33, 'Shape': 8}
- test: answer type {'OPEN': 739, 'CLOSED': 490}; modality {'CT': 578, 'X-Ray': 357, 'MRI': 294}; content {'Organ': 358, 'Position': 239, 'Abnormality': 202, 'Modality': 153, 'Size': 96, 'Plane': 72, 'Quantity': 58, 'Color': 39, 'Shape': 12}
- train: answer type {'OPEN': 2345, 'CLOSED': 1649}; modality {'CT': 1846, 'X-Ray': 1180, 'MRI': 968}; content {'Organ': 1147, 'Position': 798, 'Abnormality': 656, 'Modality': 487, 'Size': 284, 'Plane': 240, 'Quantity': 212, 'Color': 130, 'Shape': 40}

Patient IDs are not provided in SLAKE; grouping is by image ID only (several images could come from one patient).

Files: `artifacts/data_manifest.csv`, `artifacts/metrics/dataset_audit.json`, `artifacts/figures/dataset_examples.png`.
