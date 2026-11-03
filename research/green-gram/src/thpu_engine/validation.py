"""Seeded correctness gate for the original journal and stabilized CPU solvers."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import tempfile

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import splu

from thpu_engine import journal
from thpu_engine.core_solver import implicit_green_solver


TOLERANCE = 1e-10
DEFAULT_SEEDS = 2048
BACKENDS = ("cpu", "cpu_stabilized", "cuda")


def case_for(seed):
    # 137 is coprime to 300. Every consecutive block of 300 seeds visits
    # the full side × edit count × RHS count × shift product exactly once.
    i = (seed * 137) % 300
    return {
        "seed": seed,
        "side": (4, 5, 8, 12, 16)[i % 5],
        "defects": (0, 1, 4, 8, 16)[(i // 5) % 5],
        "rhs": (1, 2, 3, 8)[(i // 25) % 4],
        "shift": (0.05, 0.5, 2.0)[i // 100],
    }


def reference_matrix(problem):
    """Assemble the reference without the notebook's torus edge enumeration."""
    n = problem["side"]
    eye = sparse.eye(n, format="csc")
    unit = np.eye(n)
    cycle = sparse.csc_matrix(2 * unit - np.roll(unit, 1, axis=0) - np.roll(unit, -1, axis=0))
    base = sparse.kron(eye, cycle) + sparse.kron(cycle, eye)
    matrix = base + problem["shift"] * sparse.eye(n * n)
    edits = problem["changes"]
    if len(edits):
        a, b, weight = edits.T
        incidence = sparse.coo_matrix(
            (np.tile([1.0, -1.0], len(edits)),
             (np.repeat(np.arange(len(edits)), 2), np.column_stack((a, b)).ravel())),
            shape=(len(edits), n * n),
        ).tocsc()
        matrix = matrix + incidence.T @ sparse.diags(weight, dtype=np.float64) @ incidence
    return matrix.astype(np.complex128).tocsc()


def solve(problem, rhs, backend):
    if backend == "cpu":
        return journal.cpu_green_factory(problem)(rhs)
    if backend == "cpu_stabilized":
        return implicit_green_solver(problem)(rhs)
    import torch
    core = journal.torch_green_factory(problem, torch.device("cuda"), explicit=False)
    if core["info"] is not None and core["info"].item() != 0:
        raise ArithmeticError(f"CUDA LU factorization returned info={core['info'].item()}")
    x = core["solve"](torch.as_tensor(rhs, device="cuda", dtype=torch.complex128))
    return x.detach().cpu().numpy()


def relative_metrics(value, reference):
    delta = value - reference
    # Random complex RHS columns have positive norms. Return None explicitly
    # for nonfinite metrics so the report remains strict JSON on a failed run.
    by_column = np.linalg.norm(delta, axis=0) / np.linalg.norm(reference, axis=0)
    aggregate = np.linalg.norm(delta) / np.linalg.norm(reference)
    return [(float(x) if np.isfinite(x) else None) for x in (aggregate, by_column.max())]


METRICS = ("relative_error", "max_rhs_relative_error",
           "relative_residual", "max_rhs_relative_residual")


def check_case(case, backend):
    problem = journal.make_problem(
        case["side"], case["defects"], case["seed"], case["rhs"], case["shift"]
    )
    matrix = reference_matrix(problem)
    rhs = problem["rhs"]
    truth = splu(matrix).solve(rhs)
    result = solve(problem, rhs.copy(), backend)
    if result.shape != rhs.shape or result.dtype != np.complex128:
        raise AssertionError(f"unexpected solution shape/dtype {result.shape}/{result.dtype}")
    values = relative_metrics(result, truth) + relative_metrics(matrix @ result, rhs)
    return dict(zip(METRICS, values))


def write_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run(args):
    """Run the gate, returning a report even for an unavailable CUDA backend."""
    if args.start_seed < 0 or args.seeds < 1:
        raise ValueError("start_seed must be nonnegative and seeds must be positive")
    if args.backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    report = {
        "utc_started": datetime.now(timezone.utc).isoformat(),
        "backend": args.backend,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.platform()},
        "start_seed": args.start_seed, "seeds_requested": args.seeds,
        "tolerance_strict": TOLERANCE, "rows": [],
    }
    if args.backend == "cuda":
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("A CUDA device is required for --backend cuda")
            report["environment"].update(torch=torch.__version__, cuda=torch.version.cuda,
                                         device=torch.cuda.get_device_name())
        except (ImportError, OSError, RuntimeError) as exc:
            report["backend_error"] = str(exc)
    if "backend_error" not in report:
        for seed in range(args.start_seed, args.start_seed + args.seeds):
            row = case_for(seed)
            try:
                row.update(check_case(row, args.backend))
                row["passed"] = all(row[m] is not None and row[m] < TOLERANCE for m in METRICS)
            except Exception as exc:
                row.update(passed=False, error=f"{type(exc).__name__}: {exc}")
            report["rows"].append(row)

    rows = report["rows"]
    report["passed_cases"] = sum(row["passed"] for row in rows)
    report["failed_cases"] = len(rows) - report["passed_cases"]
    report["passed"] = report["passed_cases"] == args.seeds
    report["maxima"] = {
        m: max((row[m] for row in rows if row.get(m) is not None), default=None)
        for m in METRICS
    }
    if args.report is not None:
        write_report(args.report, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--backend", choices=BACKENDS, default="cpu")
    parser.add_argument("--report", type=Path, help="Path for all per-seed results (JSON)")
    args = parser.parse_args()
    report = run(args)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    for row in report["rows"]:
        if not row["passed"]:
            print("First failure:", json.dumps(row))
            break
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
