# Experiment log (chronological, Asia/Bangkok time)

## 2026-11-07
- 23:17 Preflight. 7x RTX 3090 (shared). No HF token -> MedGemma HTTP 401. Asked the user; user logged in (`taminhtri`).
- 23:20 SLAKE downloaded from the official HF distribution (BoKelvin/SLAKE). 9835/2099/2094 QA rows; 642 image folders.
- 23:30 Audit: official splits share images (130 train/val, 142 train/test, 26 val/test). Only 12 test-exclusive images.
  Decision: seeded image-grouped re-split (417/97/128 images).
- 23:45 MedGemma 1.5 4B-it pinned at revision 91850547d9f0. Model-card API (AutoModelForImageTextToText) works with
  transformers 5.22.2. Smoke (8 dev images, 24 QA): original 62.5 %, text-only 20.8 %; resize+JPEG at 1 % of PNG bytes 0/12.
  Tokenization boundary check for teacher forcing: OK.

## 2026-11-08
- 00:00 Codec v1 used fixed base (4x, q30) + native-resolution crops: base infeasible for 7/12 images at the lowest budget,
  crops ~1.1 KB. Changed BEFORE any VQA evaluation: base family {(8,40),(4,40)} with alpha rule; actions
  low=(2x, q50), medium=(1x, q50), high=(1x, q85). JPEG header overhead per crop measured: 159 B (WebP: 42 B); JPEG kept
  for like-for-like comparison with the JPEG baselines.
- 00:05 Budget unit: lossless-PNG fractions are badly heterogeneous across native sizes (240-1024 px). Switched to the
  image's own global-JPEG(q50) size; base(8x) <= 0.143 of it for every train/dev image checked. Grid {0.15,0.20,0.30,0.45}.
- 00:10 Dev rate profile (global JPEG / resize+JPEG, dev only) started; stopped early to respect the 2-GPU limit.
  Partial: global JPEG infeasible for all dev images at <= 1 % of PNG bytes.
- 00:15 Teacher labelling launched (2 shards). Shard 1 crashed: pandas read SLAKE answer "None" as NaN (45 rows).
  Fixed (`keep_default_na=False`), restarted both shards with round-robin (anytime) ordering. Cache keeps finished work.
- 00:20 Server policy notice: 3 GPUs in use (limit 2). Third job had already finished/been stopped; since then GPUs 2 and 3 only.
- 00:25 Localizer (BiomedCLIP region features -> 38 box labels; train boxes only): dev macro AUROC 0.984,
  weighted cell Dice 0.592.
- 00:35 Codec check under final protocol (12 train/dev images x 3 budgets x 4 codecs): 0 budget violations;
  MILP objective == brute force on 6 real sub-instances; ROI PSNR below resize+JPEG at every budget.
- 00:50 Protocol pre-registered (`configs/protocol_preregistered.yaml`) before any learned/heuristic ROI VQA evaluation.
- 02:25 User pointed to GEMeX (Liu et al., ICCV 2025, arXiv:2411.16778). Inspected https://huggingface.co/datasets/BoKelvin/GEMeX-VQA
  (BoKelvin/GEMeX redirects there): 4 JSONL files, ~80 QA rows (closed-ended: 20 rows / 11 images), no images; image paths
  point to MIMIC-CXR-JPG (PhysioNet credentialed access) and records embed MIMIC report text. Not usable for this study
  without credentialed MIMIC-CXR-JPG; the downloaded sample was deleted. Recorded as future work: per-question grounding
  boxes are direct supervision for question-conditioned importance.
- 04:53 Teacher labels complete: 1445 QA (1251 train / 194 dev), 514 images, 138,720 single-ROI labels; median Delta ~0,
  50.8 % positive, 18.8 % |Delta| < 0.01; base-only NLL exceeds full-image NLL by 0.25 nats/token on average.
- 04:58 QCAIN trained on GPU 2 (6 runs, 31-60 s each). Dev per-QA Spearman: anatomy 0.233/0.260/0.249, question
  0.229/0.255/0.240 (seeds 0/1/2); untrained heuristics 0.082-0.083. 257,578 trainable parameters per model.
- 05:49 Dev matched-budget evaluation (386 QA, 97 images, cap 4 QA/image; 0 budget violations). Pooled accuracy:
  learned_anatomy 46.2, resize_jpeg 45.9, learned_question 44.9, heuristic_question 44.2, global_jpeg 38.2;
  full image 45.6, text only 15.3. Contrasts (95 % image-bootstrap CI): LA-HQ +2.1 [+0.4,+3.9]; LA-RJ +0.3 [-2.1,+2.7];
  LA-LQ +1.4 [+0.4,+2.5]; LA-shuffled-question +2.9 [+1.2,+4.7]; LA-greedy +0.1 [-0.4,+0.6].
  Dev go criterion (LA >= HQ) met. Note: several budgeted methods exceed the full-image reference at r >= 0.30 by
  2-4 points on dev; with ~386 QA the SE is ~2.5 points, so this is not interpreted as a real gain.
- 05:51 Additivity (60 dev QA, 300 multi-ROI sets, VLM-measured): true gain vs sum of single-ROI Delta Pearson 0.77,
  Spearman 0.71; for QCAIN top-k sets the realized gain is ~1/3 of the summed singles (selection/winner's-curse effect).
- 05:54 Runtime-only change: torch.set_num_threads(4) in run_experiment.py (dev QCAIN scoring had 323 ms/call from CPU
  oversubscription). Protocol frozen: config hash 11aef798620e2ee9, 6 QCAIN checkpoint SHA256s recorded.
- 05:55 Single test run launched (1229 QA, 128 images, GPUs 2+3).
- 07:37 Test run complete (1229 QA, 128 images, 71,282 rows, 0 budget violations). Pooled accuracy: resize_jpeg 45.0,
  learned_anatomy 44.5, learned_question 44.0, heuristic_question 43.0, random ROI 42.3-42.4, global_jpeg 37.8;
  full image 45.9, text only 13.6. Pre-registered contrasts (95 % image-bootstrap CI): LA-HQ +1.6 [+0.7,+2.4]
  (H1 success criterion MET: lower bound > 0); LA-RJ -0.5 [-1.9,+0.8] (no gain over resize+JPEG); LA-GJ +6.7 [+5.2,+8.3];
  LA-LQ +0.5 [-0.1,+1.2]; HA-HQ +0.0; LA-greedy +0.1 [-0.2,+0.4]; LA-shuffled-question +1.9 [+1.0,+2.8];
  LA-RF +1.3 [+0.5,+2.2]; oracle-HA +0.3 [-0.4,+1.0]. No re-tuning after test.
- 08:05 v2 study started at the user's request (P1-P6: joint base/ROI MILP, calibration + uncertainty penalty,
  interaction terms, decision-focused training, single-bitstream prefilter codec, question-conditioned warp codec).
  HONESTY NOTE: designed after seeing the v1 test result; v2 test will be a second frozen evaluation.
- 08:08 v2 teacher labels launched (train/dev only; GPUs 2+3): base-only NLL on a resize+JPEG grid (6 scales x 3
  qualities) and 7 multi-ROI sets per QA. (First launch used a different Python env by mistake; killed after 1 QA and
  restarted with the project env, outputs discarded.)
- 08:15 Joint MILP verified against brute force (40 random instances, 0 mismatches); batched greedy == reference greedy.
- 08:17 P4 decision-focused QCAIN (Huber+rank+SPO+, from scratch, 3 seeds): dev realized single-label utility 0.219
  vs 0.265 for the v1 ensemble (oracle 1.338) -> worse. Tried warm start from v1 checkpoints (lr 3e-4), mu in {1, 0.3};
  selection by dev realized utility only.
- 08:25 configs/protocol_v2.yaml written BEFORE any v2 VLM evaluation (contrasts, dev rule for the primary method,
  success criteria). 29 v2 unit tests pass. Smoke run of all v2 methods on 6 dev QA: 0 budget violations.
- 08:31 P5 fill-up rule added before any VLM evaluation (raise global JPEG quality while the payload still fits).
- 08:35 P4 variants (dev realized single-label utility of 3-seed ensembles; oracle 1.338, v1 ensemble 0.265):
  scratch mu=1 0.219; warm mu=1 0.289 (selected, installed as qcain_dfl_anatomy_seed*); warm mu=0.3 0.280.
  Control warm mu=0 (no SPO+) 0.292 -> the dev gain comes from warm-started low-lr training with decision-quality
  early stopping, NOT from the SPO+ term. Reported as such; control was not a selection candidate.
- 08:45 Dry run of base head / calibration on partial v2 labels (code check only; refit on full labels later).
  Set-level fit: plain sum of single deltas R^2 = -0.50 on dev sets, additive shrink lam ~0.5 R^2 ~0.71, adding
  interaction terms does not improve dev R^2. Ablation v2_joint_noint therefore uses the best ADDITIVE shrink.
  Joint MILP time limit 3 s with base-only fallback (feasible by construction). Encode-only timing: ~2.3 s/QA.
- 09:18 v2 labels complete (1,445 QA; 26,010 base-only + 8,670 multi-ROI set labels; train/dev only).
  P1 base head (3 seeds): dev MAE 0.748 vs 0.783 for a per-(scale,quality) mean; within-QA Spearman 0.17 (noisy target).
  P3 set model on 8,757 train sets: lam 0.68, g_adj -0.07, g_any -0.31; dev R^2 0.717 (vs additive lam=0.49: 0.707;
  plain sum: -0.244). P2 on dev labels: rho 1.29, kappa 0.5 (v1); rho 1.01, kappa 1.0 (P4 model).
- 09:22 v2 dev evaluation launched (386 QA, 97 images, GPUs 2+3).
- 09:36 v2 dev run stopped before any VLM output: P6 encoding took ~9 s per call on 1024x1024 images (warp recomputed
  for every JPEG quality tried). Refactor: warp computed once per (question, scale) and reused; vectorized
  resampling matrix (identical to the loop version, max abs diff 0; payloads byte-identical). Relaunched 09:38.
- 10:05 v2 dev results (386 QA, 0 budget violations). Pooled accuracy: learned_anatomy (v1) 46.2, v2_warp 46.1,
  resize_jpeg 45.9, v2_dfl 45.6, heuristic_question 44.2, v2_joint_noint 44.1, v2_joint_plain 43.3, v2_prefilter 43.3,
  v2_full 43.3, v2_joint 43.2. Contrasts: P1 (joint_plain - v1) -2.9 [-4.6,-1.2]; P2 (noint - plain) +0.8 [-0.1,+1.7];
  P3 (joint - noint) -0.9 [-2.2,+0.3]; P4 (dfl - v1) -0.7 [-1.7,+0.3]; P4 in joint (full - joint) +0.1;
  P5 (prefilter - v1) -2.9 [-4.8,-0.9] (prefilter infeasible for 11.4 % of images at r=0.15 -> text only);
  P6 (warp - resize) +0.1 [-1.0,+1.3]. Diagnosis of P1: the joint MILP picks the 8x base + crops in 49-69 % of
  cases at r=0.45 (v1 rule: 4x base always) and full-resolution low-quality resize options; the base-value head is
  weak (within-QA Spearman 0.17) because base-only NLL labels are noisy. No change was made after seeing these.
- 10:09 v2 protocol frozen: primary (rule: best dev pooled among candidates) = v2_warp; config hash 366b2ddab4d942e4.
- 10:10 Single v2 test run launched (1229 QA; 4 processes, GPUs 2+3 only).
- 11:24 v2 test run complete (1229 QA, 128 images, 51,618 rows, 0 budget violations). Shared methods reproduce the v1
  test run: payload bytes identical for all 17,206 shared rows, answers identical for 99.99 % (2 differ).
  Pooled accuracy: resize_jpeg 45.0, learned_anatomy (v1) 44.5, v2_dfl 44.5, v2_warp 44.1, v2_prefilter 43.1,
  heuristic_question 43.0, v2_joint_noint 41.9, v2_joint_plain 41.9, v2_joint 41.7, v2_full 41.6.
  Pre-registered v2 primary (dev-selected v2_warp): - resize_jpeg -0.9 [-1.6,-0.2] (success criterion NOT met; the
  warp is significantly worse than uniform resize on test, dev had +0.1); - learned_anatomy -0.4 [-1.6,+0.8];
  - heuristic_question +1.1 [+0.2,+2.2]. Ablations: P1 -2.6 [-3.6,-1.7]; P2 +0.0 [-0.4,+0.5]; P3 -0.2 [-0.9,+0.5];
  P4 -0.1 [-0.7,+0.5]; P4 in joint -0.1 [-1.0,+0.7]; P5 vs v1 -1.4 [-2.7,-0.2] (infeasible 10.5 % at r=0.15).
  Conclusion: none of P1-P6 improved on v1; v1 QCAIN+MILP remains the best learned method. No re-tuning after test.
- 11:30 generate_figures: PRIMARY placeholder in protocol_v2 contrasts now substituted by the frozen dev-selected
  method (analysis code only; no method or data change).
- 11:40-12:05 Report rebuilt (2 pages main content + references; real-image Fig. 1 pipeline and Fig. 3 gallery;
  v2 test table). Slides rebuilt (5 slides, real SLAKE images, native accuracy chart, speaker notes); deck passes the
  OOXML validator; LibreOffice is unavailable, so visual QA used an approximate matplotlib renderer.
  Full test suite: 85 passed, 1 skipped (opt-in GPU test).

## 2026-11-08 17:30 — report/slides restructured (no new experiments, no new VLM calls)
- On request, the interim report and the slides now report ONLY the pre-registered method and its single frozen test run;
  the exploratory P1–P6 work (above) stays in this log, configs and artifacts but is not in the report/slides. Version labels removed.
- New Figures 1–3 are native PowerPoint diagrams (`reports/report_figures.pptx`, `scripts/build_report_figures.py`) with real
  SLAKE images and logged numbers, rendered to vector PDF by `scripts/pptx_figkit.py` (LibreOffice unavailable; a portable
  download was blocked by the permission policy). Assets: `scripts/export_figure_assets.py` (rule-selected test q26 at r=0.30,
  payload 7,191 B asserted equal to the logged CSV; training example q19 for teacher labels).
- CORRECTION: the previous report said "138,720 teacher labels from training images only". The table holds 120,096 TRAIN labels
  (417 images, 1,251 questions) and 18,624 DEV labels (97 images) used only for early stopping. Report/slides now state this.
- Payload count in the report is now dev+test of the pre-registered run only (89,266; 0 violations).
- Previous report/deck kept in the session scratchpad (interim_report_with_v2.*, presentation_with_v2.pptx).

## 2026-11-08 18:00 — Figures 1–3 merged into one multi-panel figure (no new experiments)
- `scripts/build_report_figures.py` now draws ONE native-PowerPoint figure (a offline labels, b sender, c server,
  d exact crop costs, e payload to scale) -> `reports/report_figures.pptx`, `reports/fig1_pipeline.pdf`. Fewer boxes
  (only the two model chips), dashed rules between panels, arrows carry the flow.
- Report: Figure 1 = combined figure, Figure 2 = test rate–accuracy, Table 1, Figure 3 = rule-selected real-image gallery
  (r=0.15, logged answers). Still 2 pages + references. Deck: slide 2 is the combined figure; slide 3 formulation + guarantees.
