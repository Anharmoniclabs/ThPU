#!/usr/bin/env bash
# An opt-in, heavy gem5 Garnet_standalone baseline. Uses Mesh_XY, not the TGPU torus.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
GEM5_DIR="${GEM5_DIR:-$HERE/.cache/gem5}"
case "${1:-help}" in
 setup)
  if [[ ! -d "$GEM5_DIR/.git" ]]; then
   mkdir -p "$(dirname "$GEM5_DIR")"
   git clone --branch stable --depth 1 https://github.com/gem5/gem5.git "$GEM5_DIR"
  fi
  command -v scons >/dev/null || { echo 'Install gem5 dependencies: sudo apt-get install -y scons python3-dev libprotobuf-dev protobuf-compiler libboost-all-dev zlib1g-dev libhdf5-dev libpng-dev libcapstone-dev libfmt-dev' >&2;exit 2; }
  pushd "$GEM5_DIR" >/dev/null
  scons defconfig build/NULL build_opts/NULL
  scons setconfig build/NULL RUBY_PROTOCOL_GARNET_STANDALONE=y
  scons build/NULL/gem5.opt -j "${GEM5_JOBS:-2}"
  popd >/dev/null
  ;;
 run)
  [[ -x "$GEM5_DIR/build/NULL/gem5.opt" ]] || { echo 'gem5 missing; run make garnet-setup' >&2;exit 2; }
  mkdir -p "$HERE/build/garnet"
  for pattern in uniform_random neighbor bit_complement; do
   for rate in 0.01 0.03; do
    name="${pattern}_${rate}"
    mkdir -p "$HERE/build/garnet/$name"
    "$GEM5_DIR/build/NULL/gem5.opt" --outdir="$HERE/build/garnet/$name" \
     "$GEM5_DIR/configs/example/garnet_synth_traffic.py" \
     --num-cpus=64 --num-dirs=64 --network=garnet \
     --topology=Mesh_XY --mesh-rows=8 --sim-cycles=10000 \
     --synthetic="$pattern" --injectionrate="$rate" \
     > "$HERE/build/garnet/$name.stdout.log" 2>&1
   done
  done
  "$HERE/.venv/bin/python" "$HERE/gem5/summarize_garnet.py" "$HERE/build/garnet"
  ;;
 *) echo 'Usage: bash scripts/run_garnet.sh {setup|run}';exit 2;;
esac
