# Learned model training (QCAIN and v2 components)

All numbers below are read from logged artifacts. Test images are never used for labels, training, early stopping
or calibration (`tests/test_teacher_label_train_only.py`, `tests/test_v2_components.py`).

## v1 teacher labels (`artifacts/teacher_labels/`)
- Frozen MedGemma 1.5 4B-it (revision 91850547), BF16, teacher-forced, length-normalized NLL of the reference answer.
- 1,445 QA (1,251 train / 194 dev), 514 images, 2 base layers (8x q40, 4x q40) x 48 single-ROI actions
  (16 regions x {low, medium, high}) = **138,720 labels**; Delta = L_base - L_with_ROI.
- Distribution: median ~0.000, 50.8 % positive, 18.8 % with |Delta| < 0.01; 1 % / 99 % quantiles -2.50 / +2.42 nats/token.
  On average the base-only image raises answer NLL by 0.25 nats/token over the full image.
- Cost: 140,008 VLM forward passes, 7.2 GPU-hours (25,862 GPU-seconds) on 2 RTX 3090, ~4.4 h wall-clock.

## v1 QCAIN (`scripts/train_importance.py`, `configs/importance_train.yaml`)
- 257,578 trainable parameters per model; inputs: frozen BiomedCLIP region/global/question embeddings, predicted
  anatomy occupancy of question-mentioned labels, exact crop bytes and local distortion.
- Loss: Huber on 10 x Delta + pairwise logistic ranking within (QA, base) groups; AdamW lr 1e-3, wd 0.01, batch of
  10 whole groups; early stopping on mean per-group dev Spearman (patience 10). 3 seeds per variant; GPU 2.

| variant | seed | dev Spearman | pairwise acc | epochs | train s | SHA-256 (prefix) |
|---|---|---|---|---|---|---|
| question | 0 | 0.229 | 0.592 | 27 | 43.0 | a5b4262c692d |
| question | 1 | 0.255 | 0.603 | 28 | 37.0 | 5c527e4b535c |
| question | 2 | 0.240 | 0.598 | 28 | 35.5 | ee9fd968469b |
| anatomy | 0 | 0.233 | 0.596 | 23 | 31.4 | 4f09115fa5bc |
| anatomy | 1 | 0.260 | 0.607 | 41 | 59.7 | 3749202a58ed |
| anatomy | 2 | 0.249 | 0.604 | 27 | 42.8 | d718e3e1ec62 |

3-seed ensembles on dev: anatomy Spearman 0.272 / pairwise 0.613; question 0.253 / 0.601. Untrained utilities:
fidelity 0.082, question-aware 0.083, anatomy-aware 0.083; bytes-only -0.036.

Additivity (60 dev QA, 300 multi-ROI sets measured with the VLM): true set gain vs sum of single deltas Pearson 0.77,
Spearman 0.71; for QCAIN top-k sets the realized gain (0.17) is about 1/3 of the summed single deltas (0.52).

## v2 components (`scripts/train_v2.py`, `scripts/select_dfl.py`)
See `artifacts/v2/*.json` for full histories; summary values are filled in `reports/experiment_log.md`.
- **P4 decision-focused QCAIN**: loss = Huber + ranking + mu x SPO+ through a batched greedy multiple-choice
  knapsack oracle over (QA, base, budget ratio) instances (train images). Model selection: dev realized
  single-label utility. Variants: from scratch (mu=1), warm start from v1 (lr 3e-4, mu in {1, 0.3}), and a
  warm-start control with mu = 0 (no SPO+), reported but not selectable.
- **P1 base head** (BaseHead, MLP on frozen global/question embeddings + scale/quality/bytes/PSNR): predicts
  L(base) - L(8x q40) from v2 base-only labels on a resize+JPEG grid (train), early-stopped on dev.
- **P2/P3**: calibration slope rho and uncertainty penalty kappa chosen on dev teacher labels; interaction
  coefficients (lam, g_adj, g_any) fitted by least squares on TRAIN multi-ROI set labels using true single deltas.
