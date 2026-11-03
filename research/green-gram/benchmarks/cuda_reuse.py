"""Time complete sequences of distinct RHS batches using the journal solvers.

host_setup_and_solves includes one factor build plus every solve. On CUDA it
also includes H2D and D2H for every batch. ready_solves times only solves with
factors built and all inputs already on the target device. Both use synchronized
elapsed wall time. All outputs are checked on the host after timing.
"""
import argparse
import csv
import itertools
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from thpu_engine import journal


def batches(problem, count):
    rhs = problem["rhs"]
    rng = np.random.default_rng(np.random.SeedSequence([problem["seed"], 0xAB47]))
    return [rhs] + [rng.normal(size=rhs.shape) + 1j * rng.normal(size=rhs.shape)
                    for _ in range(count - 1)]


def factor(problem, backend):
    if backend == "cpu_sparse_lu":
        return splu(journal.sparse_matrix(problem)).solve
    if backend == "cpu_green_gram":
        return journal.cpu_green_factory(problem)
    core = journal.torch_green_factory(problem, journal.torch.device("cuda:0"))
    if core["info"] is not None and core["info"].item() != 0:
        raise ArithmeticError("CUDA Green–Gram LU failed")
    return core["solve"]


def trial(problem, backend, scope, host_inputs):
    gpu = backend == "cuda_green_gram"
    torch = journal.torch
    if scope == "ready_solves":
        solve = factor(problem, backend)
        inputs = [torch.as_tensor(b, device="cuda:0") for b in host_inputs] if gpu else host_inputs
    if gpu:
        torch.cuda.synchronize(0)
    start = time.perf_counter_ns()
    if scope == "ready_solves":
        results = [solve(b) for b in inputs]
    else:
        solve = factor(problem, backend)
        if gpu:
            results = [solve(torch.as_tensor(b, device="cuda:0")).detach().cpu().numpy()
                       for b in host_inputs]
        else:
            results = [solve(b) for b in host_inputs]
    if gpu:
        torch.cuda.synchronize(0)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    if gpu and scope == "ready_solves":
        results = [x.detach().cpu().numpy() for x in results]
    return elapsed, results


def measure(problem, backend, scope, inputs, matrix, references, repeats, warmups):
    times, err, residual = [], 0.0, 0.0
    for iteration in range(warmups + repeats):
        ms, outputs = trial(problem, backend, scope, inputs)
        for i, (x, rhs, truth) in enumerate(zip(outputs, inputs, references)):
            e = journal.relative_error(x, truth)
            r = journal.relative_error(matrix @ x, rhs)
            if not (0 <= e < 1e-10 and 0 <= r < 1e-10):
                raise ArithmeticError(f"Failed side={problem['side']}, k={problem['k']}, "
                                      f"seed={problem['seed']}, backend={backend}, scope={scope}, "
                                      f"iteration={iteration}, batch={i}: error={e}, residual={r}")
            err, residual = max(err, e), max(residual, r)
        if iteration >= warmups:
            times.append(ms)
    return {"elapsed_median_ms": statistics.median(times), "elapsed_trials_ms": json.dumps(times),
            "max_relative_error": err, "max_relative_residual": residual}


def run(args):
    if min(args.sides) < 3 or min(args.defects) < 0 or min(args.seeds) < 0:
        raise ValueError("Sides must be >= 3; defects and seeds must be nonnegative")
    if min(args.reuse + [args.rhs, args.repeats]) < 1 or args.warmups < 0:
        raise ValueError("Reuse, RHS count and repeats must be positive; warmups nonnegative")
    for side, k in itertools.product(args.sides, args.defects):
        n = side**2
        if (k + 1) // 2 > 2 * n or k // 2 > n * (n - 1) // 2 - 2 * n:
            raise ValueError(f"Impossible number of distinct torus edits at side={side}, k={k}")
    torch = journal.torch
    backends = ["cpu_green_gram", "cpu_sparse_lu"]
    device = None
    if not args.cpu_only:
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("CUDA device required. Use --cpu-only explicitly for a CPU smoke run.")
        journal.configure_journal_runtime()
        backends.append("cuda_green_gram")
        device = torch.cuda.get_device_name(0)
    rows = []
    with threadpool_limits(limits=1):
        for side, k, seed in itertools.product(args.sides, args.defects, args.seeds):
            p = journal.make_problem(side, k, seed, args.rhs, 0.5)
            matrix = journal.sparse_matrix(p)
            oracle = splu(matrix)
            inputs = batches(p, max(args.reuse))
            truth = [oracle.solve(b) for b in inputs]
            for count, backend, scope in itertools.product(
                    args.reuse, backends, ("host_setup_and_solves", "ready_solves")):
                measured = measure(p, backend, scope, inputs[:count], matrix, truth[:count],
                                   args.repeats, args.warmups)
                rows.append({"backend": backend, "scope": scope, "side": side, "vertices": side**2,
                             "defects": k, "seed": seed, "shift": p["shift"], "rhs": args.rhs,
                             "distinct_batches": count, "warmups": args.warmups,
                             "repeats": args.repeats, "dtype": "complex128", "run_cuda_device": device,
                             "torch": None if torch is None else torch.__version__,
                             "numpy": np.__version__, "scipy": scipy.__version__,
                             "platform": platform.platform(), **measured})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in (("sides", [8, 32]), ("defects", [0, 16]), ("seeds", [37, 71]),
                          ("reuse", [1, 16])):
        parser.add_argument(f"--{name}", type=int, nargs="+", default=default)
    parser.add_argument("--rhs", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = run(args)
    path = args.csv or Path("benchmarks/profiles") / (
        "reuse_cpu_only.csv" if args.cpu_only else "reuse_cuda.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", newline="", dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            writer = csv.DictWriter(tmp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise
    temp_path.replace(path)
    print(f"{len(rows)} timing rows passed the <1e-10 error and residual gates. Saved {path}")


if __name__ == "__main__":
    main()
