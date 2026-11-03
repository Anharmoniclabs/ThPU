"""Build the actual C++ CPU kernel and check it against independent float64 block rotations."""
import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
WRAPPER = """#include "thpu_neox_cpu.hpp"
extern "C" void rotate(float *x, const int32_t *p, int h, int n, int d,
    float b, float scale, float ext, float attn, float lo, float hi) {
    thpu_neox_rotate(x, p, h, n, d, b, scale, ext, attn, lo, hi);
}"""


def run():
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder) / "check.cpp"
        lib = src.with_suffix(".so")
        src.write_text(WRAPPER)
        subprocess.run(["c++", "-std=c++11", "-O2", "-shared", "-fPIC", "-I", str(HERE),
                        str(src), "-o", str(lib)], check=True)
        rotate = ctypes.CDLL(str(lib)).rotate
        rotate.argtypes = [np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS"),
                           np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS"),
                           *([ctypes.c_int]*3), *([ctypes.c_float]*6)]
        rotate.restype = None
        cases = []
        rng = np.random.default_rng(37)
        for heads, dim, positions in ((1, 2, [0, 1]), (4, 32, [0, 7, 1023]),
                                     (28, 128, [0, 1, 32, 256, 511]),
                                     (4, 128, [0, 1, 32, 256, 511])):
            for base, scale, ext, attn in ((1e6, 1., 0., 1.), (1e4, .25, .7, 1.15)):
                p = np.asarray(positions, dtype=np.int32)
                x = rng.normal(size=(len(p), heads, dim)).astype(np.float32)
                y = x.copy()
                rotate(y, p, heads, len(p), dim, base, scale, ext, attn, 1., dim/4)
                # Construct explicit 2×2 blocks from the analytic double-precision frequencies.
                j = np.arange(dim//2)
                blend = np.clip((dim/4 - j) / max(dim/4 - 1., .001), 0, 1) * ext
                angles = p[:, None] * base ** (-2*j / dim) * (scale*(1-blend) + blend)
                gain = attn * (1 + (0.1*np.log(1/scale) if ext else 0))
                c, s = np.cos(angles)*gain, np.sin(angles)*gain
                blocks = np.stack((c,-s,s,c), axis=-1).reshape(len(p),dim//2,2,2)
                pair = np.stack((x[:, :, :dim//2], x[:, :, dim//2:]), axis=-1)
                z = np.einsum("npij,nhpj->nhpi", blocks, pair)
                ref = np.concatenate((z[...,0],z[...,1]), axis=-1)
                l2 = float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
                error = float(np.max(abs(y-ref)))
                if not 0 <= l2 < 5e-5:
                    raise AssertionError((heads, dim, positions, base, l2))
                cases.append(dict(heads=heads, dims=dim, positions=positions, base=base,
                                  relative_l2=l2, max_abs_error=error))
    return {"scope":"executed compiled C++ CPU rotation versus independent float64 analytic oracle",
            "cases":cases, "max_relative_l2":max(c["relative_l2"] for c in cases),
            "max_abs_error":max(c["max_abs_error"] for c in cases)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json", type=Path)
    args = cli.parse_args()
    text = json.dumps(run(), indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(text)
    else:
        print(text)
