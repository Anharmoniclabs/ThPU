#!/usr/bin/env python3
"""Deterministic correctness gate for the AnharmonicLabs torus Green-Gram solver.
No timing threshold: speed must be calibrated on the user's hardware.
"""
import numpy as np
from scipy.sparse.linalg import splu
from warp_torus_defects import edits, sparse_operator, fft_solver
from warp_green_implicit import implicit_green_solver


def relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    checked = 0
    maximum = 0.0
    for side in (8, 16):
        n = side * side
        for seed in (37, 71):
            edit_rng, rhs_rng, perm_rng = map(
                np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
            changes = edits(side, 16, edit_rng)
            rhs = rhs_rng.normal(size=(n, 4)) + 1j * rhs_rng.normal(size=(n, 4))
            for k in (0, 1, 4, 16):
                ch = changes[:k]
                operator = sparse_operator(side, 0.5, ch)
                truth = splu(operator.astype(complex)).solve(rhs)
                implicit = implicit_green_solver(side, 0.5, ch)(rhs)
                explicit = fft_solver(side, 0.5, ch)(rhs)
                error = relative(implicit, truth)
                residual = relative(operator @ implicit, rhs)
                baseline_error = relative(explicit, truth)
                maximum = max(maximum, error, residual, baseline_error)
                assert max(error, residual, baseline_error) < 1e-10, (
                    side, seed, k, error, residual, baseline_error)
                checked += 1
            perm = perm_rng.permutation(n)
            inverse = np.argsort(perm)
            observed = rhs[perm]
            correct = implicit_green_solver(side, 0.5, changes)(
                observed[inverse])[perm]
            reference = splu(
                sparse_operator(side, 0.5, changes).astype(complex)).solve(rhs)
            assert relative(correct, reference[perm]) < 1e-10
            relabeled = changes.copy()
            relabeled[:, :2] = inverse[changes[:, :2]]
            wrong = implicit_green_solver(side, 0.5, relabeled)(observed)
            assert relative(wrong, reference[perm]) > 1e-3
    print(
        f"PASS: {checked} explicit/implicit/sparse comparisons; "
        f"max relative error or residual {maximum:.3e}; permutation controls PASS")


if __name__ == "__main__":
    main()
