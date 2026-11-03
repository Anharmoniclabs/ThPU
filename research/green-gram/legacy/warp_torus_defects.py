#!/usr/bin/env python3
"""Complex FFT + Woodbury vs sparse LU on a unit-weight square torus.
Run: python warp_torus_defects.py > results.csv
Dependencies: NumPy and SciPy. Times are single-thread CPU medians, in ms.
Coordinates are known except in the deliberately misordered negative control.
"""
import argparse
import csv
import os
import sys
from statistics import median
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy import sparse
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu


def torus_edges(side):
    nodes = np.arange(side**2).reshape(side, side)
    u = np.repeat(nodes.ravel(), 2)
    v = np.stack([np.roll(nodes, -1, 1), np.roll(nodes, -1, 0)], axis=-1).ravel()
    return u, v


def edits(side, count, rng):
    """Nested alternating deletions/additions with no repeated edge."""
    u, v = torus_edges(side)
    base = {tuple(sorted(pair)) for pair in zip(u, v)}
    remove = rng.permutation(len(u))
    added = set()
    result = []
    for j in range(count):
        if j % 2 == 0:
            idx = remove[j // 2]
            result.append((u[idx], v[idx], -1))
        else:
            while True:
                a, b = sorted(rng.integers(side**2, size=2))
                if a != b and (a, b) not in base and (a, b) not in added:
                    break
            added.add((a, b))
            result.append((a, b, 1))
    return np.array(result, dtype=int).reshape(-1, 3)


def sparse_operator(side, shift, changes):
    u, v = torus_edges(side)
    a, b, delta = changes.T
    u, v = np.r_[u, a], np.r_[v, b]
    weights = np.r_[np.ones(2 * side**2), delta]
    row, col = np.r_[u, v, u, v], np.r_[u, v, v, u]
    values = np.r_[weights, weights, -weights, -weights]
    lap = sparse.coo_matrix((values, (row, col)), shape=(side**2, side**2)).tocsc()
    lap.eliminate_zeros()
    return lap + shift * sparse.eye(side**2, format="csc")


def fft_solver(side, shift, changes):
    freq = 4 * np.sin(np.pi * np.arange(side) / side)**2
    symbol = shift + freq[:, None] + freq[None, :]

    def clean(rhs):
        grid = rhs.reshape(side, side, -1)
        coeff = np.fft.fft2(grid, axes=(0, 1), norm="ortho")
        out = np.fft.ifft2(coeff / symbol[:, :, None], axes=(0, 1), norm="ortho")
        return out.reshape(rhs.shape)

    if not len(changes):
        return clean
    a, b, delta = changes.T
    # The response to a point impulse at any vertex is a shifted Green function.
    green = np.fft.ifft2(1 / symbol).real
    Z = np.empty((side**2, len(delta)))
    for j, (u, v) in enumerate(zip(a, b)):
        first = np.roll(green, divmod(int(u), side), axis=(0, 1))
        second = np.roll(green, divmod(int(v), side), axis=(0, 1))
        Z[:, j] = (first - second).ravel()
    small = np.diag(1.0 / delta) + Z[a] - Z[b]
    factor = lu_factor(small.astype(complex))

    def solve(rhs):
        y = clean(rhs)
        return y - Z @ lu_solve(factor, y[a] - y[b])
    return solve


def timed(fn, repeat):
    times = []
    for _ in range(repeat):
        start = perf_counter()
        value = fn()
        times.append(1000 * (perf_counter() - start))
    return value, median(times)


def rel(actual, expected):
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def trial(side, shift, changes, rhs, permutation, repeat):
    matrix = sparse_operator(side, shift, changes)
    def sparse_setup():
        return splu(sparse_operator(side, shift, changes).astype(complex)).solve
    factories = [lambda: fft_solver(side, shift, changes), sparse_setup]
    # Warm both code paths, then measure construction and a batch solve separately.
    for factory in factories:
        factory()(rhs)
    structured, fft_setup = timed(factories[0], repeat)
    reference, lu_setup = timed(factories[1], repeat)
    x, fft_apply = timed(lambda: structured(rhs), repeat)
    truth, lu_apply = timed(lambda: reference(rhs), repeat)
    error, residual = rel(x, truth), rel(matrix @ x, rhs)

    # Observed vertex i corresponds to canonical vertex permutation[i].
    inverse = np.argsort(permutation)
    observed_rhs = rhs[permutation]
    oracle = structured(observed_rhs[inverse])[permutation]
    perm_error = rel(oracle, truth[permutation])
    observed_changes = changes.copy()
    observed_changes[:, :2] = inverse[changes[:, :2]]
    wrong_grid = fft_solver(side, shift, observed_changes)(observed_rhs)
    blind_error = rel(wrong_grid, truth[permutation])
    if max(error, residual, perm_error) > 1e-10:
        raise ArithmeticError(f"failed numerical checks: {error}, {residual}, {perm_error}")
    return (error, residual, perm_error, blind_error, fft_setup, lu_setup, fft_apply, lu_apply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sides", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--defects", nargs="+", type=int, default=[0, 1, 4, 16, 64])
    parser.add_argument("--seeds", nargs="+", type=int, default=[37, 71, 101])
    parser.add_argument("--shift", type=float, default=0.5)
    parser.add_argument("--rhs", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if not np.isfinite(args.shift) or args.shift <= 0 or min(args.rhs, args.repeat) < 1:
        parser.error("shift, rhs, and repeat must be positive")
    if min(args.sides) < 3 or min(args.defects) < 0 or min(args.seeds) < 0:
        parser.error("require side >= 3 and nonnegative defect counts and seeds")
    writer = csv.writer(sys.stdout)
    writer.writerow(("side","vertices","defects","seed","rhs","shift","relative_error",
                     "relative_residual","permutation_oracle_error","blind_grid_error",
                     "fft_setup_ms","sparse_setup_ms","fft_batch_ms","sparse_batch_ms"))
    for side in args.sides:
        n = side**2
        maximum = max(args.defects)
        if (maximum+1)//2 > 2*n or maximum//2 > n*(n-1)//2 - 2*n:
            parser.error("requested more distinct edits than this torus can support")
        for seed in args.seeds:
            edit_rng, signal_rng, label_rng = map(np.random.default_rng,
                                                  np.random.SeedSequence(seed).spawn(3))
            changes = edits(side, maximum, edit_rng)
            shape = (n, args.rhs)
            rhs = signal_rng.normal(size=shape) + 1j * signal_rng.normal(size=shape)
            permutation = label_rng.permutation(n)
            for k in args.defects:
                result = trial(side, args.shift, changes[:k], rhs, permutation, args.repeat)
                writer.writerow((side, n, k, seed, args.rhs, args.shift, *result))


if __name__ == "__main__":
    main()
