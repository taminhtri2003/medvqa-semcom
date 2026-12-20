#!/usr/bin/env bash
# Download SLAKE (CC BY 4.0) into data/raw/slake/.
#   https://huggingface.co/datasets/BoKelvin/SLAKE
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/raw/slake
mkdir -p "$D"
for f in train.json validation.json test.json mask.txt README.md imgs.zip; do
  curl -fL "https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/main/$f" -o "$D/$f"
done
unzip -qo "$D/imgs.zip" -d "$D/extracted"
echo "SLAKE is in $D"
