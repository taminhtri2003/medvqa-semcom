# Implementation plan and status

Project: learning question-conditioned anatomical importance for rate-constrained medical VQA.
Status legend: **Done** (run, artifact exists) / **Running** / **Planned** / **Blocked**.

| # | Stage | Acceptance check | Status |
|---|---|---|---|
| 0 | Preflight: env, GPUs, HF access, data | `artifacts/logs/environment.json`; MedGemma revision pinned | Done |
| 1 | SLAKE audit + image-grouped re-split | 0 images crossing splits; `reports/dataset_audit.md` | Done |
| 2 | Byte-exact base+ROI codec, MQ container, CRC | round-trip, server-only decode, size == prediction (tests) | Done |
| 3 | MILP (HiGHS) + greedy + brute force | MILP == brute force on random and real instances | Done |
| 4 | Budget-matched JPEG / resize+JPEG controls | every payload <= budget (tests + logs) | Done |
| 5 | Frozen MedGemma backend, cache, teacher-forced NLL | prefix-token boundary check; deterministic greedy answers | Done |
| 6 | Deployable anatomy localizer (train boxes only) | dev AUROC / cell Dice logged | Done |
| 7 | Teacher labels (train + dev images, 2 bases x 48 actions) | no test rows (test + assertion) | Running |
| 8 | QCAIN training, 2 variants x 3 seeds | checkpoints + SHA256 + image-ID lists; dev ranking metrics | Planned (after 7) |
| 9 | Dev matched-budget evaluation, additivity check | dev results, success criterion vs protocol | Planned |
| 10 | Freeze protocol, single test run | config hash recorded before test | Planned |
| 11 | Figures, tables, interim report (2 pp) + 5-slide deck | built from logged artifacts only | Planned |

Known blockers: none at present (MedGemma access granted by the user; 2-GPU-per-user server limit respected).

Hardware: shared server, 7x RTX 3090 24 GB; this project uses at most 2 GPUs at a time (GPU 2 and GPU 3).
MedGemma BF16 peak memory 10.4-10.9 GB per process; teacher labelling ~21-24 s per QA (98 forwards) per GPU.

## Status 2026-11-08 ~12:00
- DONE v1: data audit/re-split, codec + MILP, teacher labels, QCAIN (2 variants x 3 seeds), dev check, freeze,
  single pre-registered test run (LA - HQ +1.6 [+0.7,+2.4]; LA - resize -0.5 [-1.9,+0.8]).
- DONE v2 (P1-P6, user request after v1 test): labels, base head, calibration, interaction fit, decision-focused
  fine-tuning (+ no-SPO+ control), prefilter and warp codecs, 29 new unit tests, protocol_v2 written before any v2 VLM
  run, dev selection, frozen second test run: negative (primary v2_warp - resize -0.9 [-1.6,-0.2]).
- DONE deliverables: reports/interim_report.pdf (2 pages + refs), reports/presentation.pptx (5 slides, notes),
  real-image figures, AI use declaration (needs the author's name/ID and policy wording).
- NOT DONE: run_learned_policy.py sender-latency figure (superseded by make_real_figures.py; QCAIN latency is in
  summary_*.json latency_ms); GPU-only consistency test (opt-in, skipped).
