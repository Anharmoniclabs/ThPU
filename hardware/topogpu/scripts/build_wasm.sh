#!/usr/bin/env bash
# This compiles an independent functional reference to WebAssembly.
# Do NOT mistake it for Verilated RTL or an actual GPU timing model.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
command -v clang >/dev/null || { echo "Missing clang. Install: sudo apt-get install -y clang lld" >&2; exit 2; }
command -v node >/dev/null || { echo "Missing node. Install Node.js before make wasm" >&2; exit 2; }
OUT="$HERE/build/wasm"
mkdir -p "$OUT"
clang --target=wasm32 -O2 -nostdlib -Wl,--no-entry \
 -Wl,--export=tgpu_wasm_eval -Wl,--strip-all \
 "$HERE/host/wasm/tgpu_wasm_ref.c" -o "$OUT/tgpu_wasm_ref.wasm"
node "$HERE/host/wasm/test_wasm.mjs" "$OUT/tgpu_wasm_ref.wasm"
echo "WASM functional reference: $OUT/tgpu_wasm_ref.wasm"
