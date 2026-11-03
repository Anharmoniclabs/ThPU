"""Compile against an existing tile build and compare RTL results to an integer oracle.

Usage: python test_projection.py PATH_TO_tgpu_host.h PATH_TO_libtgpu_host.so
"""
import ctypes as c
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time


def round_away(a):
    return int(math.copysign(math.floor(abs(a) + 0.5), a))


def oracle(w, x):
    expected = 0.0
    instructions = 0
    for start in range(0, len(w), 64):
        ww, xx = w[start:start + 64], x[start:start + 64]
        wm, xm = max(map(abs, ww)), max(map(abs, xx))
        q = lambda v, m: round_away(v * (32767 / m)) if m else 0
        terms = [round_away(q(a, wm) * q(b, xm) / 32768) for a, b in zip(ww, xx)]
        groups = [terms[i:i + 4] for i in range(0, len(terms), 4)]
        instructions += sum(1 + len(g) * (sum(g) > 32767 or sum(g) < -32768) for g in groups)
        expected += sum(terms) * ((32768.0 / 32767**2) * wm * xm)
    return c.c_float(expected).value, instructions


def main():
    header, tile_lib = [Path(p).resolve(strict=True) for p in sys.argv[1:]]
    source = Path(__file__).resolve().with_name('projection.cpp')
    rng = random.Random(773)
    F, U = c.c_float, c.c_uint64
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'projection.so'
        subprocess.run(['c++', '-O3', '-Wall', '-Wextra', '-Werror', '-std=c++17',
                        '-fPIC', '-shared', str(source), '-I', str(header.parent),
                        str(tile_lib), '-o', str(lib)], check=True)
        driver = c.CDLL(str(tile_lib))
        driver.tgpu_create.restype = c.c_void_p
        driver.tgpu_destroy.argtypes = [c.c_void_p]
        tile = driver.tgpu_create()
        assert tile
        project = c.CDLL(str(lib)).thpu_project_row
        project.argtypes = [c.c_void_p, c.POINTER(F), c.POINTER(F), c.c_int, c.POINTER(F),
                            c.POINTER(U), c.POINTER(U)]
        total = products = 0
        counts, ops, dst = U(0), U(0), F()
        def run(w, x, n=1):
            for _ in range(n):
                status = project(tile, w, x, len(w), c.byref(dst), c.byref(counts), c.byref(ops))
                assert status == 0

        try:
            lengths = [1, 2, 3, 4, 15, 63, 64, 65, 129, 8192]
            for n in lengths:
                for kind in ('random', 'positive_clip', 'negative_clip', 'zero', 'tiny', 'cancellation'):
                    w = [rng.gauss(0, 1) for _ in range(n)]
                    x = [rng.gauss(0, 1) for _ in range(n)]
                    if kind in ('positive_clip', 'negative_clip'):
                        w = [1.0] * n
                        x = [1.0 if kind == 'positive_clip' else -1.0] * n
                    if kind == 'zero': w = [0.0] * n
                    if kind == 'tiny': w = [i * 1e-38 for i in w]
                    if kind == 'cancellation':
                        w = [(-1.0)**i * (i // 64 + 1) for i in range(n)]
                        x = [1.0] * n
                    w, x = (F*n)(*w), (F*n)(*x)
                    expected, steps = oracle(list(w), list(x))
                    run(w, x)
                    assert dst.value == expected, (n, kind, dst.value, expected)
                    total += steps
                    products += n
                    assert (counts.value, ops.value) == (total, products)
            for invalid in (float('nan'), float('inf')):
                dst.value = -542
                assert project(tile, (F*1)(invalid), (F*1)(2), 1, c.byref(dst),
                               c.byref(counts), c.byref(ops)) != 0
                assert (dst.value, counts.value, ops.value) == (-542, total, products)
            n = 8192
            w = (F*n)(*[rng.gauss(0, 0.04) for i in range(n)])
            x = (F*n)(*[rng.gauss(0, 1) for i in range(n)])
            start = time.perf_counter()
            run(w, x, 192)
            elapsed = time.perf_counter() - start
            print('60 bit-exact value + instruction-count cases and two nonfinite rejections passed')
            print(f'{192*n/elapsed/1e6:.2f} million logical RTL products/s (hot row, this host only)')
        finally:
            driver.tgpu_destroy(tile)


if __name__ == '__main__':
    main()
