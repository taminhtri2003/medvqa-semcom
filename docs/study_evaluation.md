# Review of the interim study

This review led to the design of the final study.

Sources: the interim report (8 November 2026), the experiment log and limitations note in `archive/reports/`, the
protocol files in `archive/configs/`, and a rerun of the data, codec and localizer steps on 18 December 2026
(re-split, localizer AUROC 0.984 and Dice 0.592, and the codec check all reproduced exactly).

## What the study does well

- The cost model is exact. Payload length is asserted equal to the predicted size, the MILP was checked against
  brute force, and 89,266 payloads had no budget violation.
- The data split avoids leakage. The official SLAKE splits share 142 images between train and test; the study
  re-split by image and says that its numbers are not comparable to the literature for that reason.
- The test run was pre-registered and frozen by a config hash, null results were reported, and the
  question-shuffling control shows that QCAIN uses the question (-1.9 points when shuffled).
- Uncertainty is clustered by image, which is the right unit when several questions share an image.

## Problems, ranked by how much they limit the conclusions

### 1. The operating range leaves almost no room for any method to win

With the full image the VLM scores 45.9%. At the tightest cap (r = 0.15) resize+JPEG already scores 43.5%, and at r = 0.30
and above several capped methods match or exceed the full image. The largest gain any allocation method could show at
r = 0.15 is about 2.4 points, and close to zero above. Effects of 1 to 2 points are therefore the most this design
can show, and say little about how much allocation matters. The caps need to extend to lower rates, where the
full-image ceiling is far from the codec baselines. The final study uses six caps from r = 0.05 to 0.45.

### 2. The container charges each crop a full JPEG header

Each crop and the base layer are independent baseline JPEG files of about 190 B of headers each (measured: APP0 18
B, quantization table 69 B, frame 13 B, Huffman tables about 84 B, scan 10 B, markers 4 B). On small SLAKE images,
r = 0.15 is about 600 B, so the base plus two crops spend about half of the budget on headers. This explains much of
the loss to resize+JPEG at tight caps, which pays one header. The interim report names header overhead as one of
three causes but does not remove it. The final study adds a compact container. The receiver rebuilds the header from
shared tables, so the JPEG is byte-identical and the pixels are the same. The resize+JPEG baseline gets the same
container to keep the comparison fair.

### 3. QCAIN leaves 19% of the cap unspent

The MILP stops adding crops when no remaining crop has positive predicted utility, and the bytes are lost.
Resize+JPEG uses 98% of the cap. The final study adds a step that re-codes the base layer at the best scale and
quality the leftover bytes allow.

### 4. The training target is far from the evaluation metric

The label is the drop in length-normalized NLL of the reference answer. Exact-match accuracy depends on whether the
greedy answer flips, which the NLL drop does not capture: a large NLL drop on an already-correct answer changes
nothing. The interim log also shows that summed single-crop labels overstate the realized gain of a crop set by
about three times. Dev ranking quality was modest (Spearman 0.247). The final study trains a second QCAIN on the
change in soft first-token correctness, sigma(m_iq) - sigma(m_base), where m is the log-probability margin of the
gold first token over the best other token. It comes from the same forward pass as the NLL, so labelling cost does
not change.

### 5. The test split was used more than once

The first method was frozen and tested once. A second family of methods was then designed with that test result
known, and evaluated on the same 128 test images. Any later SLAKE test number is therefore a repeated look at the
same data. The primary test set of the final study is VQA-RAD, which was never used for training, tuning or
selection. OmniMedVQA is a second external set. SLAKE test stays as an in-distribution replication and is labelled
as one.

### 6. The baselines are weak for a compression study

The strongest baseline is resize+JPEG. Modern standard codecs (WebP, AVIF, JPEG 2000) and learned codecs typically
give 1 to 3 dB more PSNR at the same bytes, and a prompt-aware baseline from the 2026 literature exists
[azizian2026pgp]. A gain over JPEG can vanish against a better codec. The final study compares resizing with compact
JPEG, WebP, AVIF, JPEG 2000 and the mbt2018 neural codec, all at the same exact caps and container overhead. It also
re-implements prompt-guided prefiltering.

### 7. One VLM, one prompt, one dataset

Utilities are learned for MedGemma with one open-ended prompt on SLAKE. Transfer to other receivers, prompt formats
or image sources is untested. The final study adds VQA-RAD (open and closed questions), OmniMedVQA (multiple-choice
prompt, four modalities, 15 source datasets) and a Qwen3-VL-8B receiver on VQA-RAD.

### 8. The channel is error-free

For a communication-systems study the link model is thin. A base plus independent crops degrades gracefully under
packet loss, while a single JPEG stream does not; the interim study does not test this. The final study keeps the
error-free cap as the primary setting and adds a packet-loss analysis.

### 9. Smaller issues

- Several primary and secondary contrasts were reported without multiplicity control. The final protocol applies
  Holm's method to the three primary contrasts.
- The base rule (alpha = 0.6) and the 4x4 grid were fixed a priori and never varied.
- Exact match under-credits correct paraphrases of open answers; the same scorer is used for all methods, so the
  bias is shared, but absolute accuracies are low (45.9% for the full image).
- MedGemma was trained on SLAKE and VQA-RAD examples [sellergren2025medgemma], so full-image accuracy may be
  inflated by exposure. Paired codec comparisons on the same images are not affected in the same way.

## Verdict

The interim result is correct as reported: learned utilities beat the untrained question-aware MILP (+1.6 points, CI
[+0.7, +2.4]) and do not beat resize+JPEG (-0.5, CI [-1.9, +0.8]). The design could hardly show more. The narrow
range of caps, the header paid by every crop and the unspent bytes all work against sending crops, and with one weak
codec baseline and one dataset a win would have meant little. The final study addresses each of these.
