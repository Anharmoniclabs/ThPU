#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "$(id -u)" -eq 0 ]]; then ADMIN=(); else ADMIN=(sudo); fi
if [[ "${TGPU_SKIP_APT:-0}" != "1" ]]; then
  "${ADMIN[@]}" apt-get update
  DEBIAN_FRONTEND=noninteractive "${ADMIN[@]}" apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip build-essential make git pkg-config \
    iverilog verilator yosys
fi
python3 -m venv "$HERE/.venv"
"$HERE/.venv/bin/python" -m pip install --disable-pip-version-check -r "$HERE/requirements.txt"
echo "AnharmonicLabs Topological GPU ready: cd hardware/topogpu && make all"
