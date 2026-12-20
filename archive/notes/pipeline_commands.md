# Baseline pipeline (QCAIN) and exploratory variants

This page keeps the commands of the original QCAIN pipeline that the final study reproduces, and of an
exploratory variant study (`configs/protocol_v2.yaml`). The final study is described in the main README.

## Setup

Run commands from the repository root. The project requires Python 3.11; the recorded
environment uses PyTorch 2.6.0 with CUDA 12.4. The training/evaluation workflow expects
an NVIDIA GPU with enough memory for MedGemma (about 11 GB per process).

```bash
conda create -p ./.conda python=3.11 -y
./.conda/bin/python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
./.conda/bin/python -m pip install -r requirements.txt
conda install -p ./.conda -c conda-forge tectonic   # only for building the PDF report
# MedGemma is gated: accept the Health AI Developer Foundations terms at
# https://huggingface.co/google/medgemma-1.5-4b-it, then:
./.conda/bin/hf auth login
```

### Prepare SLAKE

SLAKE is not included in this repository. Obtain it from the official distribution
linked at <https://www.med-vqa.com/slake/> (Hugging Face dataset
<https://huggingface.co/datasets/BoKelvin/SLAKE>, CC BY 4.0). Download and unpack it
from the repository root:

```bash
mkdir -p data/raw/slake
for f in train.json validation.json test.json mask.txt README.md imgs.zip; do
  curl -fL "https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/main/$f" \
    -o "data/raw/slake/$f"
done
unzip -q data/raw/slake/imgs.zip -d data/raw/slake/extracted
```

The expected paths are `data/raw/slake/{train.json,validation.json,test.json}` and
`data/raw/slake/extracted/imgs/xmlab*/`. Review the dataset license and cite its
original authors when redistributing derived material.

## Reproduce

Run from the repository root. The following commands use `.conda/bin/python`; replace
GPU IDs `2` and `3` with available device IDs. Keep no more than two simultaneous
MedGemma processes on a shared server. Data, model weights, caches, logs, and generated
artifacts are intentionally excluded from Git; scripts recreate them locally.
For each two-shard step below, run the command once with `--shard 0` and once with
`--shard 1` (using GPU IDs 2 and 3, or reusing one GPU sequentially), then run the
same script with `--merge`.

### Checks and v1 experiment

Set up the Python package path once:

```bash
export PYTHONPATH=src
```

| step | command | output |
|---|---|---|
| preflight | `./.conda/bin/python scripts/check_environment.py` | `artifacts/logs/environment.json` |
| audit + re-split | `./.conda/bin/python scripts/audit_slake.py` | `reports/dataset_audit.md`, `artifacts/data_manifest.csv` |
| unit tests | `./.conda/bin/python -m pytest -q tests` (optional GPU test: `RUN_GPU_TESTS=1 GPU_ID=2`) | |
| codec + MILP check | `./.conda/bin/python scripts/run_codec_smoke.py` | `artifacts/metrics/codec_smoke*.{csv,json}` |
| VLM smoke | `./.conda/bin/python scripts/run_vlm_smoke.py --gpu 2` | `artifacts/metrics/vlm_smoke.json` |
| features + localizer | `./.conda/bin/python scripts/train_localizer.py --gpu 2` | `artifacts/metrics/localizer_4x4.json` |
| teacher labels | `./.conda/bin/python scripts/build_teacher_labels.py --shard 0 --n_shards 2 --gpu 2` (also run shard `1` on GPU `3`), then `./.conda/bin/python scripts/build_teacher_labels.py --merge` | `artifacts/teacher_labels/` |
| train QCAIN | `./.conda/bin/python scripts/train_importance.py` | `artifacts/checkpoints/qcain_*`, `artifacts/metrics/importance_training.json` |
| dev evaluation | `./.conda/bin/python scripts/run_experiment.py --split dev --shard 0 --n_shards 2 --gpu 2` (also run shard `1` on GPU `3`), then `./.conda/bin/python scripts/run_experiment.py --split dev --merge` | `artifacts/metrics/eval_dev/` |
| utility diagnostics | `./.conda/bin/python scripts/evaluate_utility_model.py --gpu 2` | `artifacts/metrics/utility_model_eval_dev.json` |
| freeze | `./.conda/bin/python scripts/freeze_protocol.py` | hash in `configs/protocol_preregistered.yaml` |
| test (once) | run shards `0` and `1` with `--split test --n_shards 2 --i_confirm_frozen`, then run `./.conda/bin/python scripts/run_experiment.py --split test --merge` | `artifacts/metrics/eval_test/` |
| figures/tables | `./.conda/bin/python scripts/generate_figures.py` | `artifacts/figures/`, `artifacts/metrics/summary_*.json` |
| example + sender cost | `./.conda/bin/python scripts/run_learned_policy.py --gpu 2` | `artifacts/figures/fig2_example_dev.png` |
| report / slides | `./.conda/bin/python scripts/build_interim_report.py`; `./.conda/bin/python scripts/build_presentation.py` | `reports/interim_report.pdf`, `reports/presentation.pptx` |

`scripts/pipeline_after_teacher.sh` chains label merge, training, dev evaluation, diagnostics, and figures.
The test set is intentionally run once per frozen protocol; do not use test results for tuning.

### v2 study (P1-P6, after the v1 test run; see `configs/protocol_v2.yaml`)
| step | command | output |
|---|---|---|
| v2 labels (train/dev) | `./.conda/bin/python scripts/build_teacher_labels_v2.py --shard 0 --n_shards 2 --gpu 2` (also run shard `1` on GPU `3`), then `./.conda/bin/python scripts/build_teacher_labels_v2.py --merge` | `artifacts/teacher_labels_v2/` |
| P4 decision-focused QCAIN | `./.conda/bin/python scripts/train_v2.py --part dfl --device cuda:2 [--warm --lr 3e-4 --mu 1 --tag _w1]`; `./.conda/bin/python scripts/select_dfl.py` | `artifacts/v2/dfl_*.json` |
| P1 base head | `./.conda/bin/python scripts/train_v2.py --part base --device cuda:2` | `artifacts/v2/base_head.json` |
| P2/P3 calibration + interactions | `./.conda/bin/python scripts/train_v2.py --part calib` | `artifacts/v2/calibration.json` |
| v2 dev eval | `./.conda/bin/python scripts/run_experiment_v2.py --split dev --shard 0 --n_shards 2 --gpu 2` (also run shard `1` on GPU `3`), then `./.conda/bin/python scripts/run_experiment_v2.py --split dev --merge` | `artifacts/metrics/eval_v2_dev/` |
| v2 freeze | `./.conda/bin/python scripts/freeze_protocol_v2.py` | primary method + hashes in `configs/protocol_v2.yaml` |
| v2 test (once) | run shards `0` and `1` with `--split test --n_shards 2 --i_confirm_frozen`, then run `./.conda/bin/python scripts/run_experiment_v2.py --split test --merge` | `artifacts/metrics/eval_v2_test/` |
| real-image figures | `./.conda/bin/python scripts/make_real_figures.py --split test --ratio 0.15 --methods ...`; then `--pipeline <method>` | `artifacts/figures/fig_gallery_*`, `fig_pipeline_real_*` |

## Layout
`src/med_semcom/`: `dataset` (loading, re-split), `base_codec`/`roi_codec` (MQ container), `optimization` (MILP,
greedy, brute force), `baselines`, `relevance` (heuristic utilities), `feature_cache` (BiomedCLIP),
`anatomy_localizer`, `model_backend` (MedGemma + cache), `teacher_supervision`, `learned_importance` (QCAIN),
`training`, `evaluation` (sender policies), `metrics`, `plotting`; v2: `joint_opt` (joint base/ROI MILP with
interaction terms), `v2_models` (base head, interaction model, batched greedy, SPO+ training), `prefilter_codec` (P5),
`warp_codec` (P6), `evaluation_v2`.
Docs: `reports/methods.md`, `reports/benchmark_protocol.md`, `reports/dataset_audit.md`,
`reports/learned_model_training.md`, `reports/limitations.md`, `reports/experiment_log.md`.

The `.gitignore` excludes downloaded data, the local environment, generated artifacts, and rendered
report files. `.gitattributes` normalizes text line endings and identifies common binary formats.

## Key deviations from the original brief (documented)
- Official SLAKE splits share images; an image-grouped re-split is used, so numbers are not comparable to the
  official-split literature.
- Budgets are normalized to each image's own JPEG-q50 size (PNG fractions were infeasible for small images).
- Anatomy supervision uses detection boxes, because mask encodings are inconsistent across modalities.
