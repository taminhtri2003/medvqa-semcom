#!/usr/bin/env bash
# Rebuild every statistic, table and figure of the paper from the results bundled in release/, then the PDF.
# Runs on a CPU and takes a few minutes, mostly for installing packages. Needs Python 3.11 or uv; the PDF also needs latexmk and IEEEtran.
#   bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"
ENV=.venv-a
PY=$ENV/bin/python

echo "[1/4] Python environment ($ENV)"
if [ ! -x "$PY" ]; then
  if command -v uv >/dev/null; then
    uv venv -q --python 3.11 "$ENV"
  else
    python3.11 -m venv "$ENV"
  fi
fi
if command -v uv >/dev/null; then
  uv pip install -q --python "$PY" -r requirements-analysis.txt
else
  "$PY" -m pip install -q -r requirements-analysis.txt
fi

echo "[2/4] Bundled results"
bash scripts/unpack_release.sh

echo "[3/4] Statistics, tables and figures"
export PYTHONPATH=src
mkdir -p artifacts/logs
LOG=artifacts/logs/reproduce.log
: > "$LOG"
run() {
  echo "  $*"
  "$PY" "$@" >> "$LOG" 2>&1 || { tail -n 20 "$LOG"; echo "Failed: $*"; exit 1; }
}
run scripts/validate_final.py --merge
run scripts/run_erasure.py --analyze
run scripts/analyze_final.py
run scripts/make_final_tables.py
run scripts/make_final_figures.py

echo "[4/4] Paper"
if command -v latexmk >/dev/null && kpsewhich IEEEtran.cls >/dev/null; then
  (cd reports/final && latexmk -g -pdf -interaction=nonstopmode final_report.tex) >> "$LOG" 2>&1 \
    || { tail -n 20 "$LOG"; echo "Failed: latexmk"; exit 1; }
  echo "Done: reports/final/final_report.pdf"
else
  echo "latexmk or IEEEtran is missing, so the PDF was not rebuilt. The committed copy is reports/final/final_report.pdf"
fi
echo "Statistics: artifacts/metrics/final/summary_tables.md"
