#!/usr/bin/env bash
# Test stage on one GPU, run after scripts/freeze_final.py: VQA-RAD, OmniMedVQA, erasure channel,
# Qwen3-VL-8B on VQA-RAD, SLAKE test, solver validation, statistics. A stopped run resumes where it left off.
# MedGemma uses three shards on the GPU and Qwen3-VL-8B one process. Logs go to artifacts/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
L=artifacts/logs
mkdir -p $L
log() { echo "[$(date +%T)] $*" >> $L/final.log; }

waitall() {  # fail the pipeline if any background shard failed
  local rc=0
  for p in "$@"; do wait "$p" || rc=1; done
  return $rc
}

run3() {  # dataset (resumable: finished images are skipped)
  local pids=()
  for s in 0 1 2; do
    $PY scripts/run_final.py --dataset "$1" --shard $s --n_shards 3 --gpu 0 >> $L/final_$1_$s.log 2>&1 &
    pids+=($!)
  done
  waitall "${pids[@]}"
  $PY scripts/run_final.py --dataset "$1" --merge >> $L/final.log 2>&1
  log "$1 done"
}

run3 vqarad
run3 omni
pids=()
for s in 0 1 2; do
  $PY scripts/run_erasure.py --gpu 0 --shard $s --n_shards 3 >> $L/erasure_$s.log 2>&1 &
  pids+=($!)
done
waitall "${pids[@]}"
$PY scripts/run_erasure.py --analyze > $L/erasure_analyze.log 2>&1
log "erasure done"
$PY scripts/run_final.py --dataset vqarad --vlm qwen3vl8b > $L/final_vqarad_qwen_0.log 2>&1
$PY scripts/run_final.py --dataset vqarad --vlm qwen3vl8b --merge >> $L/final.log 2>&1
log "qwen done"
run3 slake_test
pids=()
for s in 0 1 2 3; do
  $PY scripts/validate_final.py --shard $s --n_shards 4 > $L/validate_$s.log 2>&1 &
  pids+=($!)
done
waitall "${pids[@]}"
$PY scripts/validate_final.py --merge > $L/validate_merge.log 2>&1
$PY scripts/analyze_final.py > $L/analyze_final.log 2>&1
log "test stage done"
