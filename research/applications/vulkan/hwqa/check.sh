#!/usr/bin/env bash
# Usage: bash hwqa/check.sh TILE_SOURCE_DIRECTORY OUTPUT_DIRECTORY
# Requires Verilator (C++ compiler, make) and Yosys with ABC + Xilinx synthesis library.
set -euo pipefail
tile=$(realpath "${1:?provide pinned tile source directory}")
mkdir -p "${2:?provide an output directory}"
out=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
top="$here/thpu_axi_lite.sv"
rtl=("$tile/rtl/tgpu_alu.sv" "$tile/rtl/tgpu_decoder.sv" "$tile/rtl/tgpu_graph_accum.sv" "$tile/rtl/tgpu_compute_tile.sv" "$here/../fabric/thpu_fabric4.sv" "$top")
verilator --cc --exe --build -j 2 --Mdir "$out/bus_test" --top-module thpu_axi_lite -GBASE_ADDR=1073741824 "${rtl[@]}" "$here/test_axi.cpp" >"$out/bus_build.log" 2>&1 || { tail -45 "$out/bus_build.log"; exit 1; }
"$out/bus_test/Vthpu_axi_lite" | tee "$out/axi_test.txt"
{
    for f in "${rtl[@]}"; do printf 'read_verilog -sv "%s"\n' "$f"; done
    echo 'hierarchy -check -top thpu_axi_lite'
    echo 'select -assert-count 4 thpu_fabric4/t:tgpu_compute_tile'
    echo 'synth_xilinx -family xc7 -flatten -noiopad -noclkbuf -top thpu_axi_lite'
    echo 'check -assert'
    echo 'tee -q -o cells.json stat -json'
} >"$out/synth.ys"
(cd "$out" && yosys -Q -q -l synth.log synth.ys)
