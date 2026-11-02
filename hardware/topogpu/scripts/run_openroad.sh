#!/usr/bin/env bash
# Optional full ORFS physical-design flow. Dependencies not included in fast setup.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ORFS_ROOT="${ORFS_ROOT:-$HERE/.cache/OpenROAD-flow-scripts}"
if [[ "${1:-run}" == setup ]]; then
 mkdir -p "$(dirname "$ORFS_ROOT")"
 if [[ ! -d "$ORFS_ROOT/.git" ]]; then
  git clone --depth 1 --recurse-submodules https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts.git "$ORFS_ROOT"
 else git -C "$ORFS_ROOT" submodule update --init --recursive;fi
 echo 'ORFS sources downloaded. Install supported OpenROAD/Yosys binaries or Docker separately.'
 exit 0
fi
[[ -f "$ORFS_ROOT/flow/Makefile" ]] || { echo 'ORFS missing: bash scripts/run_openroad.sh setup' >&2;exit 2; }
command -v openroad >/dev/null || { echo 'OpenROAD missing. See https://openroad-flow-scripts.readthedocs.io/en/latest/user/BuildWithPrebuilt.html' >&2;exit 2; }
command -v yosys >/dev/null || { echo 'Yosys missing.' >&2;exit 2; }
mkdir -p "$HERE/build"
make -C "$ORFS_ROOT/flow" DESIGN_CONFIG="$HERE/openroad/config.mk" NUM_CORES="${ORFS_JOBS:-2}" 2>&1 | tee "$HERE/build/openroad.log"
