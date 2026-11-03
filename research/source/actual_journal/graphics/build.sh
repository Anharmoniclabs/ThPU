#!/bin/sh
set -eu
src=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "${1:?Usage: build.sh WORK_DIR}"
out=$(CDPATH= cd -- "$1" && pwd)
mkdir -p "$out/vendors"
python3 - "$src/green.cl" "$out/green_source.h" <<'PY'
import hashlib
import sys
from pathlib import Path
data = Path(sys.argv[1]).read_bytes()
if hashlib.sha256(data).hexdigest() != "a9790131748eb0d1ad53c89759f47fa001beed8d2031a39c1803a44a3989dbe5":
    raise SystemExit("The kernel source differs from the audited 64x64 specialization")
with Path(sys.argv[2]).open("w") as target:
    target.write("static const unsigned char green_source[] = {\n")
    for i in range(0, len(data), 32):
        target.write(",".join(str(b) for b in data[i:i+32]) + ",\n")
    target.write("};\n")
PY
cc -std=c11 -O2 -fPIC -Wall -Wextra -Wno-deprecated-declarations -Werror=incompatible-pointer-types \
    -I"$src/include" -I"$out" -shared -Wl,-Bsymbolic-functions \
    "$src/icd.c" "$src/kernel.c" -l:libfftw3.so.3 -lm -o "$out/libthpu_green_icd.so"
printf '%s\n' "$out/libthpu_green_icd.so" > "$out/vendors/thpu.icd"
printf 'Probe-only OpenCL ICD ready: OCL_ICD_VENDORS=%s/vendors\n' "$out"
