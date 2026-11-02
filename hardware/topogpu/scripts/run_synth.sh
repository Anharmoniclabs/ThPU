#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
command -v yosys >/dev/null || { echo 'yosys missing: make setup' >&2;exit 2; }
mkdir -p "$HERE/build/yosys"
yosys -Q -T -l "$HERE/build/yosys/synthesis.log" -p "
 read_verilog -sv $HERE/rtl/tgpu_alu.sv $HERE/rtl/tgpu_decoder.sv $HERE/rtl/tgpu_graph_accum.sv $HERE/rtl/tgpu_compute_tile.sv;
 hierarchy -check -top tgpu_compute_tile;
 proc; opt; check -assert;
 synth -top tgpu_compute_tile;
 check -assert; stat;
 write_json $HERE/build/yosys/tgpu_compute_tile.json;
"
echo "PASS: generic RTL synthesis (not timing closure/PPA)"
