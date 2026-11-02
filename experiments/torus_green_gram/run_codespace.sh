#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
python3 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
mkdir -p build
.venv/bin/python test_smoke.py
.venv/bin/python validate_geometry.py --sides 8 16 --defects 16 --seeds 37 71 --output build/geometry_smoke.json > build/geometry_stdout.json
.venv/bin/python warp_green_implicit.py --sides 8 16 --defects 0 1 4 16 --seeds 37 71 --repeat 2 > build/green_smoke.csv
echo "PASS: Green-Gram CPU smoke tests. Outputs under build/"
echo "Full benchmark: .venv/bin/python warp_green_implicit.py --repeat 5 > build/green_results_full.csv"
