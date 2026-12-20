#!/usr/bin/env bash
# Single pre-registered test run (frozen config), 2 GPUs, then merge + figures.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
PY=.conda/bin/python
L=artifacts/logs
echo "[$(date +%T)] test start" >> $L/pipeline.log
$PY scripts/run_experiment.py --config configs/final.yaml --split test --i_confirm_frozen --shard 0 --n_shards 2 --gpu 2 > $L/eval_test_0.log 2>&1 &
P0=$!
$PY scripts/run_experiment.py --config configs/final.yaml --split test --i_confirm_frozen --shard 1 --n_shards 2 --gpu 3 > $L/eval_test_1.log 2>&1 &
P1=$!
wait $P0 $P1
$PY scripts/run_experiment.py --config configs/final.yaml --split test --merge >> $L/pipeline.log 2>&1
echo "[$(date +%T)] test eval done" >> $L/pipeline.log
$PY scripts/generate_figures.py > $L/figures.log 2>&1
echo "[$(date +%T)] figures done" >> $L/pipeline.log
