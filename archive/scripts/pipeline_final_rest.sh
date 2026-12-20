#!/usr/bin/env bash
# Remaining locked runs on two GPUs (resumable). Lane per GPU: one Qwen3-VL-8B worker + one MedGemma worker that
# works through SLAKE-test shards in turn. Merges and the analysis run when both lanes are done.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
L=artifacts/logs
log() { echo "[$(date +%T)] $*" >> $L/queue.log; }
rc=0
$PY scripts/run_final.py --dataset vqarad --vlm qwen3vl8b --shard 0 --n_shards 2 --gpu 1 >> $L/final_vqarad_qwen_0.log 2>&1 & q0=$!
$PY scripts/run_final.py --dataset vqarad --vlm qwen3vl8b --shard 1 --n_shards 2 --gpu 0 >> $L/final_vqarad_qwen_1.log 2>&1 & q1=$!
( for s in 0 2 4; do $PY scripts/run_final.py --dataset slake_test --shard $s --n_shards 6 --gpu 0 >> $L/final_slake_test_$s.log 2>&1 || exit 1; done ) & a=$!
( for s in 1 3 5; do $PY scripts/run_final.py --dataset slake_test --shard $s --n_shards 6 --gpu 1 >> $L/final_slake_test_$s.log 2>&1 || exit 1; done ) & b=$!
log "rest: started qwen + slake_test lanes"
for p in $q0 $q1 $a $b; do wait $p || rc=1; done
[ $rc -eq 0 ] || { log "rest: a worker FAILED"; exit 1; }
$PY scripts/run_final.py --dataset vqarad --vlm qwen3vl8b --merge >> $L/final.log 2>&1
$PY scripts/run_final.py --dataset slake_test --merge >> $L/final.log 2>&1
$PY scripts/validate_final.py --merge > $L/validate_merge.log 2>&1
$PY scripts/analyze_final.py > $L/analyze_final.log 2>&1
log "rest: all done"
