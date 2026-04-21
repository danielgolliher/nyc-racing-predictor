#!/usr/bin/env bash
# End-to-end pipeline: pull data → features → train/score → render map
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate

echo "[1/4] Pulling data..."
python src/pull_data.py all

echo "[2/4] Building features..."
python src/features.py

echo "[3/4] Training + scoring tonight..."
python src/model.py

echo "[4/4] Rendering map + brief..."
python src/render_map.py

echo ""
echo "Done. Open output/index.html"
