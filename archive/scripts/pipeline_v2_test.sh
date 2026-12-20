#!/usr/bin/env bash
# Single frozen v2 test run. 4 encoding processes, still only GPUs 2 and 3 (two processes per GPU).
set -e
cd "$(dirname "$0")/.."
PY=.conda/bin/python; L=artifacts/logs
log(){ echo "[$(date +%H:%M:%S)] $*" >> $L/pipeline_v2.log; }
log "v2 test start"
for s in 0 1 2 3; do
  g=$((2 + s % 2))
  $PY scripts/run_experiment_v2.py --split test --i_confirm_frozen --shard $s --n_shards 4 --gpu $g > $L/v2_test_$s.log 2>&1 &
done
wait
$PY scripts/run_experiment_v2.py --split test --merge >> $L/pipeline_v2.log 2>&1
log "v2 test eval done"
$PY scripts/generate_figures.py > $L/v2_figures_test.log 2>&1
log "v2 test figures done"
