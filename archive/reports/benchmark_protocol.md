# Benchmark protocol (human-readable copy of `configs/protocol_preregistered.yaml`)

Written 2026-11-08 00:50 ICT, before any downstream VQA evaluation of ROI policies.

- **Data.** Image-grouped re-split of SLAKE (seed 20261107). Evaluation population: English, visually grounded
  (`base_type == vqa`) questions. Dev check: up to 4 QA per dev image. Test: all 1229 English visual QA on 128 images.
- **Fixed VLM.** MedGemma 1.5 4B-it, revision 91850547, BF16, greedy, max 16 new tokens, one prompt for all methods.
- **Budgets.** `B = r * bytes(global JPEG q50 of the image)`, r in {0.15, 0.20, 0.30, 0.45}. If a method has no
  feasible payload, the client sends text only and that answer is scored.
- **Methods.** global JPEG; resize+JPEG (client-PSNR-optimal scale/quality under B); fidelity-only ROI MILP;
  random ROI (3 seeds); heuristic question MILP; heuristic question+anatomy MILP and greedy; LEARNED_QUESTION MILP;
  LEARNED_ANATOMY MILP (primary) and greedy; LEARNED_ANATOMY with a shuffled question (control);
  ORACLE_ANATOMY (gold boxes, analysis only). References: full image, text only.
- **Metric.** Normalized exact match (`metrics.is_correct`; alias list written from SLAKE conventions, not from test).
- **Statistics.** Paired differences, 95 % percentile CI from 2000 bootstrap resamples of image IDs.
- **Primary contrasts.** LEARNED_ANATOMY - HEURISTIC_QUESTION (H1), - RESIZE_JPEG, - GLOBAL_JPEG, pooled over budgets.
- **Success.** Test: CI lower bound of LEARNED_ANATOMY - HEURISTIC_QUESTION > 0. Null/negative results are reported.
- **Lock.** `run_experiment.py --split test` refuses to run unless `configs/final.yaml` matches the hash written by
  `scripts/freeze_protocol.py`. The test split is run once.
