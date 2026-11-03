"""Topology gates against an independently assembled physical-space stencil."""
import itertools
import unittest

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from thpu_engine.geometries import GreenGrid


CASES = (
    ("periodic", (5, 6)),
    ("periodic", (3, 4, 5)),
    ("periodic", (3, 3, 4, 3)),
    ("free", (5, 6)),
    ("dirichlet", (5, 6)),
    ("mobius", (5, 6)),
    ("klein", (5, 6)),
)


def physical_matrix(topology, shape, shift, changes):
    """Visit both physical neighbors per axis; no FFT, cover or image code."""
    vertices = int(np.prod(shape))
    lap = sparse.dok_matrix((vertices, vertices), dtype=np.float64)
    for pt in itertools.product(*map(range, shape)):
        i = np.ravel_multi_index(pt, shape)
        lap[i, i] += shift
        for ax, extent in enumerate(shape):
            for step in (-1, 1):
                q = list(pt)
                q[ax] += step
                if q[ax] < 0 or q[ax] == extent:
                    if topology == "dirichlet":
                        lap[i, i] += 1
                        continue
                    if topology == "free" or (topology == "mobius" and ax == 1):
                        continue
                    q[ax] %= extent
                    if topology in ("mobius", "klein") and ax == 0:
                        q[1] = shape[1] - 1 - q[1]
                j = np.ravel_multi_index(tuple(q), shape)
                lap[i, i] += 1
                lap[i, j] -= 1
    for i, j, w in changes:
        i, j = int(i), int(j)
        lap[i, i] += w
        lap[j, j] += w
        lap[i, j] -= w
        lap[j, i] -= w
    return lap.tocsc().astype(np.complex128)


def validate_case(topology, shape, seed, edited):
    shift = (0.1, 0.5, 2.0)[seed % 3]
    rng = np.random.default_rng(seed)
    vertices = int(np.prod(shape))
    edits = []
    if edited:
        # Remove an actual seam edge on twisted surfaces and an ordinary edge
        # elsewhere. All additions may share endpoints; the graph stays PSD.
        other = 1
        if topology in ("mobius", "klein"):
            other = np.ravel_multi_index((shape[0] - 1, shape[1] - 1), shape)
        endpoints = rng.choice(np.arange(2, vertices), size=4, replace=False)
        edits = [(0, other, -1), (0, endpoints[0], 0.25),
                 (endpoints[0], endpoints[1], 1.5), (endpoints[2], endpoints[3], 2)]
    mat = physical_matrix(topology, shape, shift, edits)
    oracle = splu(mat)
    solve = GreenGrid(shape, topology, shift).factor(edits)
    complex_rhs = rng.normal(size=(vertices, 3)) + 1j * rng.normal(size=(vertices, 3))
    error = residual = 0.0
    for rhs in (complex_rhs, complex_rhs[:, 0].real):
        x = solve(rhs)
        ref = oracle.solve(rhs)
        # Columnwise checks prevent one large RHS from hiding errors in another.
        x, ref, rhs = (np.reshape(v, (vertices, -1)) for v in (x, ref, rhs))
        e = np.linalg.norm(x - ref, axis=0) / np.linalg.norm(ref, axis=0)
        r = np.linalg.norm(mat @ x - rhs, axis=0) / np.linalg.norm(rhs, axis=0)
        if not (np.all(e < 1e-10) and np.all(r < 1e-10)):
            raise AssertionError((topology, shape, seed, edits, e, r))
        error, residual = max(error, e.max()), max(residual, r.max())
    return error, residual


class TestGeometries(unittest.TestCase):
    def test_seeded_spectral_updates_vs_sparse_lu(self):
        for (topology, shape), seed, edited in itertools.product(CASES, range(8), (False, True)):
            with self.subTest(topology=topology, shape=shape, seed=seed, edited=edited):
                validate_case(topology, shape, seed, edited)

    def test_small_axis_and_thinner_twisted_seams(self):
        for topology, shape in (("dirichlet", (1, 3)), ("free", (1, 3)),
                                ("periodic", (2, 3, 3)), ("mobius", (2, 3)),
                                ("klein", (2, 3))):
            with self.subTest(topology=topology):
                mat = physical_matrix(topology, shape, 0.75, [])
                identity = np.eye(mat.shape[0])
                solution = GreenGrid(shape, topology, 0.75).factor([])(identity)
                np.testing.assert_allclose(mat @ solution, identity, rtol=0, atol=1e-12)

    def test_boundaries_and_twists_define_distinct_operators(self):
        shape = (4, 5)
        impulse = np.eye(np.prod(shape))[:, 0]
        solutions = [GreenGrid(shape, t).solve_clean(impulse) for t in
                     ("periodic", "free", "dirichlet", "mobius", "klein")]
        for i, j in itertools.combinations(range(len(solutions)), 2):
            self.assertGreater(np.linalg.norm(solutions[i] - solutions[j]), 1e-3)

    def test_factor_reuse_and_input_ownership(self):
        changes = np.array([(0, 1, -1), (0, 7, 1)])
        grid = GreenGrid((4, 5), "klein", 0.5)
        solve = grid.factor(changes)
        rhs = np.arange(grid.vertices) + 2j
        original_rhs = rhs.copy()
        x = solve(rhs)
        changes[:] = 0
        np.testing.assert_array_equal(solve(rhs), x)
        np.testing.assert_array_equal(rhs, original_rhs)
        np.testing.assert_allclose(solve(2 * rhs), 2 * x, rtol=0, atol=1e-12)

    def test_invalid_inputs(self):
        grid = GreenGrid((4, 5))
        for edits in ([(0, 1, 0)], [(-1, 1, 1)], [(1.5, 2, 1)], [(0, 20, 1)], [(2, 2, 1)]):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                grid.factor(edits)
        for kwargs in (dict(topology="klein", shape=(3, 4, 5)),
                       dict(topology="free", shape=(3, 0)),
                       dict(topology="dirichlet", shape=(3, 4), shift=0)):
            with self.assertRaises(ValueError):
                GreenGrid(**kwargs)
        with self.assertRaises(ValueError):
            grid.solve_clean(np.zeros(10))


if __name__ == "__main__":
    unittest.main()
