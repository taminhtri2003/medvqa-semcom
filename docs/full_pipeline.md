# Full pipeline

These steps run the models again, from the raw datasets to the paper. To rebuild the paper from the stored results
instead, use `bash reproduce.sh`.

You need Python 3.11 and an NVIDIA GPU with 40 GB of memory. One MedGemma process takes about 11 GB and one Qwen3-VL-8B
process about 20 GB, so a smaller GPU works if you run fewer shards at a time. The times below are for one A100.

## 1. Environment

```bash
uv venv --python 3.11 --seed .venv
.venv/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install numpy==2.4.6 pandas==3.1.1   # compressai downgrades both
export PYTHONPATH=src
```

MedGemma is gated. Accept the terms on its [model page](https://huggingface.co/google/medgemma-1.5-4b-it), then log in
with `.venv/bin/hf auth login`. The MedGemma revision is pinned in the code. The reported Qwen3-VL-8B results used
revision `0c351dd0`.

## 2. Data

```bash
bash scripts/download_slake.sh
bash scripts/download_external.sh                              # VQA-RAD and OmniMedVQA, about 11 GB
.venv/bin/python scripts/check_environment.py                  # GPU, model access and data

.venv/bin/python scripts/audit_slake.py                        # split SLAKE by image, 1 min
.venv/bin/python scripts/train_localizer.py --gpu 0            # features and anatomy localizer, 10 min
.venv/bin/python scripts/prepare_external.py                   # external test sets
.venv/bin/python scripts/build_external_features.py --gpu 0    # 15 min with the previous step
```

The official SLAKE splits share images, so the first step splits the data again by image. See the
[dataset audit](dataset_audit.md).

## 3. Training and method selection

```bash
bash scripts/pipeline_final_dev.sh      # teacher labels (2.5 h), QCAIN training (5 min), SLAKE dev run (1 h)
```

The primary method is chosen on the SLAKE dev images by a rule fixed in advance ([dev results](dev_results.md)).
`scripts/freeze_final.py` applies the rule and writes the choice, the config hash and the model checksums to
[`configs/protocol_final.yaml`](../configs/protocol_final.yaml). The committed protocol is already frozen, so you do
not need to run this script to repeat the study.

## 4. Test runs

```bash
bash scripts/pipeline_final_locked.sh
```

This runs VQA-RAD, OmniMedVQA, the packet-loss analysis, Qwen3-VL-8B on VQA-RAD, SLAKE test, the solver check and the
statistics. Each dataset takes 2 to 4 hours. Results are saved after every image, so you can stop the script and start
it again. The test runs refuse to start if `configs/final_study.yaml` does not match the frozen hash.

## 5. Tables, figures and PDF

```bash
uv venv --python 3.11 .venv-a
uv pip install --python .venv-a/bin/python -r requirements-analysis.txt
.venv-a/bin/python scripts/make_final_tables.py
.venv-a/bin/python scripts/make_final_figures.py
cd reports/final && latexmk -pdf final_report.tex
```

Fig. 1 is a drawn diagram (`reports/final/figures/fig_system.pdf`). Its image panels, byte counts and answer come from
`scripts/make_fig_system_panels.py`, which runs the sender on VQA-RAD question 100351. `scripts/make_figure_data.py` makes
the data for the byte-breakdown and example figures. The output of both scripts is already committed. Running them again
needs the VQA-RAD images and features.

## Single steps

Long steps are split into shards by image. Run one process per shard, then merge:

```bash
.venv/bin/python scripts/run_final.py --dataset vqarad --shard 0 --n_shards 3 --gpu 0
.venv/bin/python scripts/run_final.py --dataset vqarad --merge
```

| Step | Script | Output in `artifacts/` |
|---|---|---|
| Teacher labels | `build_teacher_labels.py` | `teacher_labels/` |
| QCAIN training | `train_importance.py`, again with `--target acc` | `checkpoints/` |
| Evaluation | `run_final.py --dataset {slake_dev,slake_test,vqarad,omni}`, optionally `--vlm qwen3vl8b` | `metrics/final/<dataset>_<vlm>/` |
| Packet loss | `run_erasure.py`, then `--analyze` | `metrics/final/erasure_vqarad/` |
| Solver check (CPU) | `validate_final.py` | `metrics/final/validation.json` |
| Statistics (CPU) | `analyze_final.py` | `metrics/final/summary.json` |
