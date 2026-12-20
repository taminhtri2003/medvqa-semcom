#!/usr/bin/env bash
# v2 pipeline after labels: merge -> base head + calibration -> dev eval (2 GPUs) -> merge -> summaries/figures.
set -e
cd "$(dirname "$0")/.."
PY=.conda/bin/python
L=artifacts/logs
log(){ echo "[$(date +%H:%M:%S)] $*" >> $L/pipeline_v2.log; }
log "v2 pipeline start"
$PY scripts/build_teacher_labels_v2.py --merge >> $L/pipeline_v2.log 2>&1
log "labels merged"
$PY scripts/train_v2.py --part base --device cuda:2 > $L/v2_base.log 2>&1
log "base head done"
$PY scripts/train_v2.py --part calib > $L/v2_calib.log 2>&1
log "calibration done"
$PY scripts/run_experiment_v2.py --split dev --shard 0 --n_shards 2 --gpu 2 > $L/v2_dev_0.log 2>&1 &
$PY scripts/run_experiment_v2.py --split dev --shard 1 --n_shards 2 --gpu 3 > $L/v2_dev_1.log 2>&1 &
wait
$PY scripts/run_experiment_v2.py --split dev --merge >> $L/pipeline_v2.log 2>&1
log "v2 dev eval done"
$PY scripts/generate_figures.py > $L/v2_figures_dev.log 2>&1
log "v2 dev figures done"
