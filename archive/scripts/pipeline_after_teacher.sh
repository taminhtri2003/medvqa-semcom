#!/usr/bin/env bash
# Runs after teacher labelling: merge -> train QCAIN (CPU) -> dev eval (GPUs 2,3) -> additivity (GPU 2) -> figures.
# Uses at most 2 GPUs (server policy). Logs in artifacts/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.conda/bin/python
L=artifacts/logs
while ps -eo args | grep -q "^.conda/bin/python scripts/build_teacher_labels.py"; do sleep 60; done
echo "[$(date +%T)] teacher done" >> $L/pipeline.log
$PY scripts/build_teacher_labels.py --merge > $L/teacher_merge.log 2>&1
echo "[$(date +%T)] merged" >> $L/pipeline.log
$PY scripts/train_importance.py --config configs/importance_train.yaml --device cuda:2 > $L/train_importance.log 2>&1
echo "[$(date +%T)] trained" >> $L/pipeline.log
$PY scripts/run_experiment.py --config configs/final.yaml --split dev --shard 0 --n_shards 2 --gpu 2 > $L/eval_dev_0.log 2>&1 &
P0=$!
$PY scripts/run_experiment.py --config configs/final.yaml --split dev --shard 1 --n_shards 2 --gpu 3 > $L/eval_dev_1.log 2>&1 &
P1=$!
wait $P0 $P1
$PY scripts/run_experiment.py --config configs/final.yaml --split dev --merge >> $L/pipeline.log 2>&1
echo "[$(date +%T)] dev eval done" >> $L/pipeline.log
$PY scripts/evaluate_utility_model.py --gpu 2 --n_qa 60 > $L/utility_eval.log 2>&1
echo "[$(date +%T)] utility eval done" >> $L/pipeline.log
$PY scripts/generate_figures.py > $L/figures.log 2>&1
echo "[$(date +%T)] figures done" >> $L/pipeline.log
