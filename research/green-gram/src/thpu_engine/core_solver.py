"""Shifted Green-Gram solver for positively weighted, edited 2D square tori.

The journal module retains the original measured implementation. This CPU
variant excludes the torus constant from Green differences and handles one
analytic constant mode per connected component of the edited graph.
"""

import warnings

import numpy as np
from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
from scipy.sparse.csgraph import connected_components

from . import journal as j


def make_problem(side, k, seed, rhs_count, shift):
    """Capacity-checked entry to the journal's deterministic problem generator."""
    if not all(isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))
               for x in (side, k, seed, rhs_count)):
        raise ValueError("side, k, seed and rhs_count must be integers")
    side, k, seed, rhs_count = map(int, (side, k, seed, rhs_count))
    if side < 3 or k < 0 or seed < 0 or rhs_count < 1:
        raise ValueError("expected side>=3, k>=0, seed>=0 and rhs_count>=1")
    if not np.isfinite(shift) or shift <= 0:
        raise ValueError("shift must be finite and positive")
    n = side * side
    edges = 2 * n
    nonedges = n * (n - 1) // 2 - edges
    if (k + 1) // 2 > edges or k // 2 > nonedges:
        raise ValueError("defect count exceeds the alternating edit generator's capacity")
    return j.make_problem(side, k, seed, rhs_count, shift)


def implicit_green_solver(problem):
    """Factor once and return a complex128 solve callable for one or more RHS.

    Edits are integer (u, v, +/-1) rows. Repeated or cancelling edits are
    allowed if final edge weights are nonnegative. mu must be finite and >0.
    At mu=0 a caller must specify a gauge and provide compatible RHS separately.
    No sparse solve or pseudoinverse is used.
    """
    side = problem["side"]
    shift = float(problem["shift"])
    if not np.isfinite(shift) or shift <= 0:
        raise ValueError("shift must be finite and positive; zero requires a component gauge")
    if not isinstance(side, (int, np.integer)) or side < 3:
        raise ValueError("expected a square torus with integer side >=3")
    side = int(side)
    n = side ** 2
    edits = np.asarray(problem["changes"])
    if edits.ndim != 2 or edits.shape[1] != 3 or edits.dtype.kind not in "iu":
        raise ValueError("changes must be a (k, 3) integer array")
    a, b, weights = edits.T
    if (np.any(a < 0) or np.any(b < 0) or np.any(a >= n) or np.any(b >= n)
            or np.any(a == b) or not np.isin(weights, [-1, 1]).all()):
        raise ValueError("edits require two distinct vertex indices and a +/-1 weight")

    # The reused factors and endpoint arrays must describe the same operator
    # even if the caller later edits its array. Signed displacements matter.
    edits = edits.astype(np.intp, copy=True)
    a, b, weights = edits.T
    symbol = j.symbol_numpy(side, shift)
    symbol[0, 0] = np.inf
    inverse = 1.0 / symbol
    components = 1
    if len(edits):
        # The sparse base-plus-edits stencil is used only to identify the
        # physical components and check that deleted edges had enough weight.
        stencil = j.sparse_matrix(dict(problem, shift=0.0, changes=edits)).real
        stencil.eliminate_zeros()
        entries = stencil.tocoo(copy=False)
        if np.any(entries.data[entries.row != entries.col] > 0):
            raise ValueError("edits create a negative final edge weight")
        components, labels = connected_components(stencil, directed=False)
        sizes = np.bincount(labels)[:, None]

        # Every incidence column has zero sum. The uniform Green term would
        # cancel analytically, but including it loses low bits for tiny shifts.
        green = np.fft.ifft2(inverse).real
        ar, ac = np.divmod(a, side)
        br, bc = np.divmod(b, side)

        def lookup(row1, col1, row2, col2):
            return green[(row1[:, None] - row2) % side, (col1[:, None] - col2) % side]

        gram = (lookup(ar, ac, ar, ac) - lookup(ar, ac, br, bc)
                - lookup(br, bc, ar, ac) + lookup(br, bc, br, bc))
        gram[np.diag_indices_from(gram)] += 1.0 / weights
        with warnings.catch_warnings():
            warnings.simplefilter("error", LinAlgWarning)
            try:
                factors = lu_factor(gram.astype(np.complex128))
            except LinAlgWarning as exc:
                raise np.linalg.LinAlgError("Green-Gram factor numerically singular") from exc

    def means(values):
        if components == 1:
            return values.mean(axis=0, keepdims=True)
        sums = np.zeros((components, values.shape[1]), dtype=values.dtype)
        np.add.at(sums, labels, values)
        return (sums / sizes)[labels]

    def clean(rhs):
        grid = rhs.reshape(side, side, -1)
        spectrum = np.fft.fft2(grid, axes=(0, 1))
        return np.fft.ifft2(spectrum * inverse[..., None], axes=(0, 1)).reshape(rhs.shape)

    def solve(rhs):
        rhs = np.asarray(rhs, dtype=np.complex128)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != n or rhs.size == 0:
            raise ValueError("rhs must have shape (N,) or (N,r) with r>=1")
        if not np.isfinite(rhs).all():
            raise ValueError("rhs must be finite")
        batch = rhs.reshape(n, -1)
        constants = means(batch)
        centered = batch - constants
        x = clean(centered)
        if len(edits):
            alpha = lu_solve(factors, x[a] - x[b])
            np.add.at(centered, a, -alpha)
            np.add.at(centered, b, alpha)
            x = clean(centered)
        # The centered solution has zero mean on every edited component.
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            solution = x - means(x) + constants / shift
        if not np.isfinite(solution).all():
            raise FloatingPointError("solution exceeds finite complex128 arithmetic")
        return solution.reshape(rhs.shape)

    return solve
