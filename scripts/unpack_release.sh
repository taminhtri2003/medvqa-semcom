#!/usr/bin/env bash
# Unpack the bundled results and trained models into artifacts/ so that every number, table and figure
# of the final report can be rebuilt without a GPU.
#   bash scripts/unpack_release.sh
set -euo pipefail
cd "$(dirname "$0")/.."
(cd release && sha256sum -c SHA256SUMS)
tar -xzf release/final_results.tar.gz
tar -xzf release/final_models.tar.gz
echo "Unpacked into artifacts/: per-question results, erasure and validation records, QCAIN checkpoints,"
echo "teacher labels and data manifests."
