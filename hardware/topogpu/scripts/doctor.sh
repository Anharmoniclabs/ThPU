#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
echo "AnharmonicLabs TGPU Codespace"
for cmd in python3 iverilog vvp verilator yosys openroad scons docker; do
 if command -v "$cmd" >/dev/null; then echo "$cmd: $(command -v "$cmd")"
 else echo "$cmd: NOT_INSTALLED"; fi
done
if [[ -x "$HERE/.venv/bin/python" ]]; then
 "$HERE/.venv/bin/python" -c 'import cocotb,numpy;print("cocotb",cocotb.__version__,"numpy",numpy.__version__)'
else echo "Venv missing: make setup";fi
