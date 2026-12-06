#!/usr/bin/env python3
"""Flagship end-to-end benchmark: ThPU O(N log N) structured Toeplitz vs. BLAS O(N^2) dense matvec."""

import json
import time
import numpy as np


def toeplitz_matvec_fft(first_col: np.ndarray, first_row: np.ndarray, x: np.ndarray) -> np.ndarray:
    n = len(x)
    # Embed N x N Toeplitz into 2N circulant vector
    c = np.empty(2 * n, dtype=np.float64)
    c[:n] = first_col
    c[n] = 0.0
    c[n + 1:] = first_row[1:][::-1]
    x_pad = np.zeros(2 * n, dtype=np.float64)
    x_pad[:n] = x
    y_full = np.fft.irfft(np.fft.rfft(c) * np.fft.rfft(x_pad), n=2 * n)
    return y_full[:n]


def build_dense_toeplitz(first_col: np.ndarray, first_row: np.ndarray) -> np.ndarray:
    n = len(first_col)
    idx = np.arange(n)
    diff = idx[:, None] - idx[None, :]
    mat = np.where(diff >= 0, first_col[np.maximum(diff, 0)], first_row[np.maximum(-diff, 0)])
    return mat


def main() -> int:
    rng = np.random.default_rng(2026)
    sizes = [256, 512, 1024, 2048, 4096]
    rows = []

    for n in sizes:
        col = rng.standard_normal(n)
        row = rng.standard_normal(n)
        row[0] = col[0]
        x = rng.standard_normal(n)

        dense_mat = build_dense_toeplitz(col, row)

        # Warmup
        ref = dense_mat @ x
        got = toeplitz_matvec_fft(col, row, x)
        max_err = float(np.max(np.abs(ref - got)))

        iters = 30 if n <= 1024 else 10
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = dense_mat @ x
        dense_ms = (time.perf_counter() - t0) * 1e3 / iters

        t1 = time.perf_counter()
        for _ in range(iters):
            _ = toeplitz_matvec_fft(col, row, x)
        thpu_ms = (time.perf_counter() - t1) * 1e3 / iters

        rows.append({
            "n": n,
            "dense_blas_ms": round(dense_ms, 4),
            "thpu_fft_toeplitz_ms": round(thpu_ms, 4),
            "speedup_x": round(dense_ms / thpu_ms, 3) if thpu_ms > 0 else 0.0,
            "max_abs_err": max_err,
            "fp64_exact": max_err < 1e-10,
        })

    largest = rows[-1]
    report = {
        "track": "flagship_toeplitz_vs_blas",
        "results": rows,
        "peak_speedup_x": max(r["speedup_x"] for r in rows),
        "pass": bool(all(r["fp64_exact"] for r in rows) and largest["speedup_x"] > 1.5),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
