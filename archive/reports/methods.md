# Methods

## System model (no wireless channel)
An imaging client holds an 8-bit grayscale image `I` (all 642 SLAKE images are R=G=B within 10 levels) and a
question `Q`. It sends a fully decodable byte string to a remote inference server that runs a frozen medical VLM
(MedGemma 1.5 4B-it, revision `91850547`, BF16, greedy decoding, fixed prompt). The communication cost is the exact
length of that byte string. The question text travels with the request identically for every method and is not
counted in the image payload. No channel errors, retransmission or latency model are simulated; a link-time
figure, if quoted, is `bytes*8 / R` for a fixed rate R.

## Codec (`src/med_semcom/base_codec.py`, `roi_codec.py`)
- Base layer: Lanczos down-scaling by factor s in {8, 4}, baseline JPEG (libjpeg via Pillow, optimized Huffman
  tables) at q=40. The server decodes and bicubic-upsamples to the signalled native size.
- Regions: 4x4 grid with integer rounded-linspace boundaries (exact cover).
- Actions per region: none; low = 2x-down-scaled crop JPEG q50; medium = native crop q50; high = native crop q85.
  Each crop is an independent JPEG bitstream, so costs add exactly.
- Container "MQ v1": 16-byte header (magic, version, W, H, scale, grid, base length, patch count), the base stream,
  a 6-byte record per patch (region, action, length) followed by its crop, and a CRC32 trailer.
  `len(payload) = 20 + |base| + sum_i (6 + |crop_i|)`; tests assert equality with the predicted size.
- Server decoder: reads only the payload; hard-pastes decoded crops (up-sampled if 2x) over the up-sampled base.
  No blending, so block edges at cell borders are visible; deterministic.

## Allocation (`optimization.py`)
x[i,q] in {0,1}, u[i,none]=0, c[i,none]=0:
`max sum u[i,q] x[i,q]  s.t.  B0 + 20 + sum c[i,q] x[i,q] <= B,  sum_q x[i,q] = 1`.
Solved exactly with SciPy `milp` (HiGHS), mip_rel_gap = 0, tie-break by a 1e-9 x bytes penalty. Greedy
utility-per-byte with incremental upgrades is the ablation. Base layer: the predeclared rule picks, among the two
bases, the highest-PSNR one whose fixed cost is <= 0.6 B, else the cheapest that fits, else the method is
infeasible and the client sends text only.

## Utilities
- Fidelity (question-agnostic): area-weighted local MSE reduction, `g[i,q] = a_i * max(0, D_i(base) - D_i(q))`.
- HEURISTIC_QUESTION: `g * rel_Q`, where `rel_Q = 0.5 + 0.5 * 16 * softmax(cos(e_Q, e_{r_i}) / 0.05)` with frozen
  BiomedCLIP ViT-B/16 crop embeddings and PubMedBERT text embedding.
- HEURISTIC_ANATOMY: `g * rel_Q * (0.2 + p_i)`, `p_i` = predicted occupancy of the label(s) named in the question
  (lexical match against the train box vocabulary), or of any label if none is named.
- Anatomy localizer: MLP on frozen BiomedCLIP region + global embeddings + cell position -> 38 box labels;
  trained on train-image boxes (target: box covers > 5 % of the cell), early stopping on dev boxes.
- ORACLE_ANATOMY (analysis only): same as heuristic anatomy but with gold boxes of the evaluated image.
- RANDOM: random utilities, greedy fill (3 seeds).

## QCAIN (`learned_importance.py`, `training.py`)
Inputs for (I, Q, r_i, q): BiomedCLIP question, region and global embeddings (projected to 128/128/64), their
elementwise product, predicted-occupancy of question-named labels (38-d, projected), action and base embeddings,
9 codec scalars (log bytes, local MSE before/after, gain, area, position, CLIP similarity) and 3 anatomy scalars.
Output `u_hat = MLP(x) + softplus(gate(x)) * gain`. LEARNED_QUESTION uses the same network with all anatomy inputs
set to zero. Trainable parameters are reported in `artifacts/metrics/importance_training.json`.

Teacher target: for each train QA (<= 3 per image) and each base, `Delta_iq = L_base - L_iq` where L is MedGemma's
teacher-forced, length-normalized NLL of the reference answer given the decoded image (only answer tokens scored;
prefix/answer tokenization boundary verified). Loss: `Huber(u_hat, 10*Delta) + pairwise logistic ranking` on pairs
in the same (QA, base) group with |Delta_i - Delta_j| > 0.01. AdamW, early stopping on mean per-group Spearman over
dev-image labels; 3 seeds; deployed predictor = mean of the 3 seeds. The VLM is never queried at deployment.

## Evaluation
See `reports/benchmark_protocol.md` and `configs/protocol_preregistered.yaml`.
