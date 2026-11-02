#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
echo "AnharmonicLabs TGPU Codespace"
for cmd in python3 iverilog vvp verilator yosys g++ clang node openroad scons docker; do
 if command -v "$cmd" >/dev/null; then echo "$cmd: $(command -v "$cmd")"
 else echo "$cmd: NOT_INSTALLED"; fi
done
if [[ -x "$HERE/.venv/bin/python" ]]; then
 "$HERE/.venv/bin/python" - <<'PY'
import cocotb, numpy
from pathlib import Path
from find_libpython import find_libpython
print("cocotb", cocotb.__version__, "numpy", numpy.__version__)
path = find_libpython()
if not path or not Path(path).is_file():
    raise SystemExit("ERROR: shared libpython unavailable; run sudo apt-get install -y python3-dev libpython3-dev")
print("libpython:", path)
PY
else echo "Venv missing: make setup";fi
