from argparse import Namespace

import numpy as np
import pytest
from scipy.sparse.linalg import splu

from thpu_engine import journal
from thpu_engine.validation import TOLERANCE, case_for, reference_matrix, run


@pytest.mark.parametrize(("backend", "report_option"), [
    ("cpu", "--thpu-report"), ("cpu_stabilized", "--thpu-stabilized-report"),
], ids=["journal", "stabilized"])
def test_seeded_cpu_sweep(request, backend, report_option):
    config = request.config
    report = run(Namespace(start_seed=config.getoption("--thpu-start-seed"),
                           seeds=config.getoption("--thpu-seeds"), backend=backend,
                           report=config.getoption(report_option)))
    failures = [row for row in report["rows"] if not row["passed"]]
    assert report["passed"], f"{report['failed_cases']} failures. First rows: {failures[:5]}"


def test_schedule_covers_factorial_matrix():
    cases = [case_for(seed) for seed in range(300)]
    assert len({(c["side"], c["defects"], c["rhs"], c["shift"]) for c in cases}) == 300


def test_factor_reuse_on_fresh_rhs_and_zero():
    problem = journal.make_problem(7, 12, 2909, 4, 0.5)
    solve = journal.cpu_green_factory(problem)
    matrix = reference_matrix(problem)
    oracle = splu(matrix)
    for rhs in (problem["rhs"], problem["rhs"][:, :1].copy() * (2 - 1j),
                np.zeros((49, 3), dtype=np.complex128)):
        original = rhs.copy()
        actual = solve(rhs)
        np.testing.assert_array_equal(rhs, original)
        np.testing.assert_allclose(actual, oracle.solve(rhs), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(matrix @ actual, rhs, rtol=1e-11, atol=1e-12)


def test_real_cuda_small_sweep():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    report = run(Namespace(start_seed=0, seeds=6, backend="cuda", report=None))
    assert report["passed"], [r for r in report["rows"] if not r["passed"]]
    assert report["maxima"]["relative_residual"] < TOLERANCE


def test_gate_records_nonfinite_result_and_replay_case(monkeypatch, tmp_path):
    import json
    from thpu_engine import validation

    def broken_solve(problem, rhs, backend):
        return np.full_like(rhs, np.nan)

    monkeypatch.setattr(validation, "solve", broken_solve)
    path = tmp_path / "gate.json"
    report = run(Namespace(start_seed=1804, seeds=1, backend="cpu", report=path))
    assert not report["passed"]
    stored = json.loads(path.read_text())
    row = stored["rows"][0]
    assert row["relative_error"] is None
    assert all(row[key] == value for key, value in case_for(1804).items())
