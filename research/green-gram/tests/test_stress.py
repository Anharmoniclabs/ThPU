import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from thpu_engine import journal as j
from thpu_engine.conditioning import edge_product, isolated_problem, manufactured_cases
from thpu_engine.core_solver import implicit_green_solver, make_problem


GATE = 1e-10


def check_vs_sparse(problem):
    a = j.sparse_matrix(problem)
    rhs = problem["rhs"]
    ref = splu(a).solve(rhs)
    for factory in [j.cpu_green_factory, implicit_green_solver]:
        x = factory(problem)(rhs)
        error, residual = j.relative_error(x, ref), j.relative_error(a @ x, rhs)
        assert np.isfinite([error, residual]).all()
        assert error < GATE and residual < GATE, (factory.__name__, problem["seed"],
                                                   problem["k"], error, residual)


@pytest.mark.parametrize("shift", [.5, .01])
def test_isolated_node_shifted(shift):
    p = isolated_problem(shift)
    a = j.sparse_matrix(p).toarray()
    assert np.count_nonzero(a[0]) == 1 and a[0, 0] == shift
    assert np.isclose(np.linalg.eigvalsh(a)[0], shift)
    check_vs_sparse(p)
    x = implicit_green_solver(p)(p["rhs"])
    np.testing.assert_allclose(x[0], p["rhs"][0] / shift, rtol=1e-14)


@pytest.mark.parametrize("all_cuts", [False, True], ids=["split_off_plaquette", "all_vertices_isolated"])
def test_disconnected_clusters(all_cuts):
    p = make_problem(6, 0, 37, 3, .5)
    a, b = j.torus_edges(6)
    group = [0, 1, 6, 7]
    cut = np.ones(len(a), dtype=bool) if all_cuts else np.isin(a, group) ^ np.isin(b, group)
    p["changes"] = np.column_stack((a[cut], b[cut], -np.ones(cut.sum(), dtype=int)))
    p["k"] = len(p["changes"])
    count = connected_components(j.sparse_matrix(p).real, directed=False, return_labels=False)
    assert count == (36 if all_cuts else 2)
    check_vs_sparse(p)


@pytest.mark.parametrize("compatible", [True, False], ids=["component_compatible", "globally_balanced_only"])
def test_unshifted_requires_compatible_rhs_and_a_gauge(compatible, monkeypatch):
    p = isolated_problem(0.0)
    lap = j.sparse_matrix(p).toarray()
    assert np.count_nonzero(np.linalg.eigvalsh(lap) < 1e-12) == 2
    if compatible:
        rhs = lap @ p["rhs"]
    else:
        # Balanced on the whole graph, with nonzero charge on each component.
        rhs = np.zeros_like(p["rhs"])
        rhs[0], rhs[1] = 1, -1
    np.testing.assert_allclose(rhs.sum(axis=0), 0, atol=1e-12)
    # This tiny dense pseudoinverse is an independent test oracle.
    minimum_norm = np.linalg.pinv(lap, hermitian=True) @ rhs
    residual = j.relative_error(lap @ minimum_norm, rhs)
    if compatible:
        assert residual < GATE
        np.testing.assert_allclose(minimum_norm[0], 0, atol=1e-12)
        np.testing.assert_allclose(minimum_norm[1:].mean(axis=0), 0, atol=1e-12)
    else:
        assert residual > .1
    monkeypatch.setattr(j, "symbol_numpy", lambda *_: pytest.fail("unexpected FFT setup"))
    with pytest.raises(ValueError, match="zero requires a component gauge"):
        implicit_green_solver(dict(p, rhs=rhs))


@pytest.mark.parametrize("k", [0, 24, 25, 26, 50, 100])
def test_many_defects(k):
    check_vs_sparse(make_problem(5, k, 912, 2, .5))


def test_repeated_edges_cancel_and_repeated_endpoints_accumulate():
    base = make_problem(5, 0, 71, 3, .5)
    # First pair cancels, last two point to the same undirected added edge.
    records = np.array([(0, 1, -1), (1, 0, +1), (0, 12, +1), (12, 0, +1)])
    p = dict(base, changes=records, k=4)
    delta = (j.sparse_matrix(p) - j.sparse_matrix(base)).toarray()
    incidence = np.zeros(25)
    incidence[[0, 12]] = [1, -1]
    np.testing.assert_array_equal(delta, 2 * np.outer(incidence, incidence))
    check_vs_sparse(p)


@pytest.mark.parametrize("shift", [1e-4, 1e-8, 1e-10])
def test_tiny_shifts_against_known_solutions(shift):
    p = isolated_problem(shift)
    lap = j.sparse_matrix(dict(p, shift=0.0))
    a = j.sparse_matrix(p)
    solve = implicit_green_solver(p)
    for case, rhs, exact in manufactured_cases(shift, lap):
        result = solve(rhs)
        error = j.relative_error(result, exact)
        residual = j.relative_error(a @ result, rhs)
        edge_residual = j.relative_error(edge_product(lap, shift, result), rhs)
        assert np.isfinite([error, residual, edge_residual]).all()
        assert error < GATE
        if case == "component_constants" or shift == 1e-4:
            assert residual < GATE
        else:
            # Large constant offsets make computed residuals sensitive to the
            # rounding of x even when its relative forward error is near zero.
            scale = np.linalg.norm(a.toarray(), ord=2) * np.linalg.norm(result) / np.linalg.norm(rhs)
            assert max(residual, edge_residual) < 32 * np.finfo(float).eps * (scale + 1)


@pytest.mark.parametrize("shift", [-1, np.nan, np.inf])
def test_unsupported_shifts_fail_before_numerical_work(shift):
    with pytest.raises(ValueError, match="shift must be finite and positive"):
        implicit_green_solver(isolated_problem(shift))


def test_invalid_edits_are_rejected():
    p = make_problem(5, 0, 42, 1, .5)
    with pytest.raises(ValueError, match="negative final edge weight"):
        implicit_green_solver(dict(p, changes=np.array([[0, 1, -1], [0, 1, -1]])))


def test_generator_checks_capacity_before_sampling(monkeypatch):
    monkeypatch.setattr(j, "make_problem", lambda *_: pytest.fail("unexpected sampling"))
    # A 3x3 torus has 18 edges and 18 available nonedges.
    for k in [37, 38, 100]:
        with pytest.raises(ValueError, match="capacity"):
            make_problem(3, k, 0, 1, .5)
    with pytest.raises(ValueError, match="side>=3"):
        make_problem(2, 2, 0, 1, .5)
    with pytest.raises(ValueError, match="rhs_count>=1"):
        make_problem(3, 1, 0, 0, .5)


def test_generator_boundary_and_seeded_parity():
    generated = make_problem(3, 36, 123, 1, .5)
    journal = j.make_problem(3, 36, 123, 1, .5)
    np.testing.assert_array_equal(generated["changes"], journal["changes"])
    np.testing.assert_array_equal(generated["rhs"], journal["rhs"])
    check_vs_sparse(generated)


def test_unsigned_additions_and_vector_rhs():
    p = make_problem(6, 0, 912, 2, .5)
    changes = np.array([[1, 27, 1], [2, 19, 1], [1, 19, 1]], dtype=np.uint32)
    p = dict(p, changes=changes, k=3)
    rhs = p["rhs"][:, 0]
    x = implicit_green_solver(p)(rhs)
    reference = splu(j.sparse_matrix(p)).solve(rhs)
    assert x.shape == rhs.shape
    assert j.relative_error(x, reference) < GATE


def test_reused_factors_keep_their_original_endpoints():
    p = make_problem(6, 12, 1729, 2, .5)
    factor = implicit_green_solver(p)
    reference = splu(j.sparse_matrix(p))
    p["changes"][:, :2] = 0
    for rhs in [p["rhs"], p["rhs"].conj()[:, :1]]:
        rhs_before = rhs.copy()
        assert j.relative_error(factor(rhs), reference.solve(rhs)) < GATE
        np.testing.assert_array_equal(rhs, rhs_before)


def test_constant_solution_exceeding_complex128_range_fails_loudly():
    p = make_problem(3, 0, 37, 1, 1e-310)
    with pytest.raises(FloatingPointError):
        implicit_green_solver(p)(np.ones(9))
