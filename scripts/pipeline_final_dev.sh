#!/usr/bin/env bash
# Development stage on one GPU: teacher labels, QCAIN training, SLAKE dev evaluation.
# Needs the features and manifests from the data steps in docs/full_pipeline.md. Logs go to artifacts/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
L=artifacts/logs
mkdir -p $L

run3() {  # log name, then the command; runs three shards and fails if any of them fails
  local name=$1 rc=0 pids=()
  shift
  for s in 0 1 2; do
    $PY "$@" --shard $s --n_shards 3 --gpu 0 > "$L/${name}_$s.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

run3 teacher scripts/build_teacher_labels.py
$PY scripts/build_teacher_labels.py --merge > $L/teacher_merge.log 2>&1
$PY scripts/train_importance.py --device cuda:0 > $L/train_importance.log 2>&1
$PY scripts/train_importance.py --device cuda:0 --target acc > $L/train_importance_acc.log 2>&1
run3 final_dev scripts/run_final.py --dataset slake_dev
$PY scripts/run_final.py --dataset slake_dev --merge > $L/final_dev_merge.log 2>&1
echo "Development stage finished."
