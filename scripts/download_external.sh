#!/usr/bin/env bash
# Download the external test sets used by the final study into data/raw/ (about 11 GB, mostly OmniMedVQA).
#   VQA-RAD (CC0):        https://huggingface.co/datasets/flaviagiammarino/vqa-rad
#   OmniMedVQA (open):    https://huggingface.co/datasets/foreverbeliever/OmniMedVQA
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw/vqarad data/raw/omnimedvqa
for s in train test; do
  f=$(curl -s "https://huggingface.co/api/datasets/flaviagiammarino/vqa-rad" | python3 -c \
      "import json,sys;print([x['rfilename'] for x in json.load(sys.stdin)['siblings'] if '/$s-' in x['rfilename']][0])")
  curl -fL "https://huggingface.co/datasets/flaviagiammarino/vqa-rad/resolve/main/$f" -o "data/raw/vqarad/$s.parquet"
done
curl -fL "https://huggingface.co/datasets/foreverbeliever/OmniMedVQA/resolve/main/OmniMedVQA.zip" \
  -o data/raw/omnimedvqa/OmniMedVQA.zip
