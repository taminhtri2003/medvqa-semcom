# Limitations

## Scope and validity
- **No clinical claim.** SLAKE is a small research VQA set; MedGemma is a research model. Accuracy here says
  nothing about diagnostic safety. Answers were scored by normalized exact match, which under-credits paraphrases.
- **Re-split.** Official SLAKE splits share images, so we re-split by image. Our numbers are not comparable to
  published SLAKE results. Patient IDs are unavailable; images of one patient could still fall in different splits.
- **Single VLM, single prompt, greedy decoding.** Utilities are learned for this frozen model and prompt; transfer
  to other VLMs or prompts is untested.
- **Small test set.** 128 test images; confidence intervals are clustered by image, but many QA share an image,
  so effective sample size is far below the QA count.

## Codec
- Independent JPEG crops pay ~159 B of headers each; a production ROI codec (shared tables, JPEG 2000/HEVC ROI,
  learned codecs) would change the rate trade-offs. Hard-pasted crops create visible cell borders.
- A 4x4 grid is coarse: small lesions can span cell borders or occupy a tiny fraction of a cell.
- Only two base layers and three actions are considered; the base rule (alpha = 0.6) was fixed a priori, not tuned.
- Budgets are normalized per image to its JPEG-q50 size; an absolute-link-budget view would weight images differently.

## Learned utility
- **Additivity.** Teacher labels are single-ROI marginal effects; the MILP sums them. Interactions between
  enhancements are measured only on a dev subset (`artifacts/metrics/utility_model_eval_dev.json`).
- **Teacher target.** Length-normalized reference-answer NLL is a surrogate for exact-match correctness. It can
  decrease while the greedy answer stays wrong (and vice versa); answers with several valid phrasings are scored on
  one string. Labels are noisy and heavy-tailed.
- **Training data.** <= 3 QA per training image (417 images) to limit duplicate-question inflation; 2 bases.
- **Anatomy features** come from a grid-level localizer trained on boxes, not pixel masks; for X-ray the box labels
  are mostly findings (e.g., cardiomegaly), and coverage of some organs is thin. The question-to-label link is a
  lexical match and misses synonyms and unnamed structures.
- Sender cost excludes BiomedCLIP feature extraction from the per-QA latency reported for QCAIN; it is a separate,
  reported cost (ViT-B/16 on 17 crops per image).

## v2 study (P1-P6)
- **Second look at the test split.** v2 was designed after the single v1 test run had been seen (v1 lost to
  resize+JPEG at r <= 0.20). Although every v2 fit and selection used train/dev only and the protocol was frozen
  before the v2 test run, the test split is no longer untouched for v2; v2 test numbers are a second frozen
  evaluation and carry more risk of optimistic bias than the v1 numbers.
- **Dev selection is optimistic.** The P4 variant, the uncertainty penalty kappa and the v2 primary method were all
  selected on dev; dev numbers for the selected options are biased upward.
- **P4 attribution.** A warm-started control without the SPO+ term reaches similar dev decision quality, so the
  gain of the "decision-focused" model over v1 cannot be attributed to the SPO+ loss itself.
- **Base-only labels are noisy.** Within one question, base-only NLL varies with std ~0.7 nats/token across base
  layers, larger than the average quality trend (~0.3); the base head mostly learns the average trend.
- **P5/P6 reuse the v1 QCAIN** trained on crop-container labels (zero-shot transfer to a different codec).
  P5 region costs are estimated from single-region encodes and repaired after exact serialization.
