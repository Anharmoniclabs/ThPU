#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
if [[ "$(id -u)" -eq 0 ]]; then ADMIN=(); else ADMIN=(sudo); fi
if [[ "${TGPU_SKIP_APT:-0}" != "1" ]]; then
  "${ADMIN[@]}" apt-get update
  DEBIAN_FRONTEND=noninteractive "${ADMIN[@]}" apt-get install -y --no-install-recommends \
    python3 python3-venv python3-pip python3-dev libpython3-dev build-essential make git pkg-config \
    iverilog verilator yosys clang lld nodejs
fi
python3 -m venv "$HERE/.venv"
"$HERE/.venv/bin/python" -m pip install --disable-pip-version-check -r "$HERE/requirements.txt"
# Cocotb embeds this interpreter into the HDL simulator; the venv alone is insufficient.
if ! "$HERE/.venv/bin/python" - <<'PY'
from pathlib import Path
from find_libpython import find_libpython
path = find_libpython()
if not path or not Path(path).is_file():
    raise SystemExit("ERROR: libpython not discoverable. Install: sudo apt-get install -y python3-dev libpython3-dev")
print("cocotb libpython:", path)
PY
then
  echo "ERROR: Cannot start cocotb without a matching shared libpython." >&2
  exit 2
fi
echo "AnharmonicLabs Topological GPU ready: cd hardware/topogpu && make all"
