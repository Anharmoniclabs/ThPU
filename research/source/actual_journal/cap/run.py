"""Linux address-space cap experiment for an unmodified SciPy image-denoising solve."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time

MIB = 1 << 20
GATE = 1e-10
METHODS = ("implicit", "explicit", "jacobi")
SEED = 37


def vm_status():
    fields = ("VmSize", "VmPeak", "VmRSS", "VmHWM", "Threads")
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in fields:
            values[key] = int(value.strip().split()[0])
    return values


def set_cap(cap_mib):
    """Called in the forked child, BEFORE exec of the Python interpreter."""
    cap = cap_mib * MIB
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def image_data(side):
    import numpy as np

    row, col = np.indices((side, side), dtype=float) / side
    clean = 0.18 + 0.23 * (col >= 0.52) + 0.1 * np.sin(2 * np.pi * (row + col))
    clean += 0.37 * ((row - 0.35)**2 + (col - 0.32)**2 < 0.16**2)
    clean += 0.17 * ((row > 0.55) & (row < 0.85) & (col > 0.6) & (col < 0.8))
    noise = np.random.default_rng(691).normal(0, 0.1, clean.shape)
    observed = np.clip(clean + noise, 0, 1)
    extra = 0.05 + 0.25 * (0.5 + 0.5 * np.cos(2 * np.pi * col)) + 0.10 * (row > 0.5)
    return clean.ravel(), observed.ravel(), extra.ravel()


def oracle_matrix(p, fidelity):
    """Independent base built from Kronecker sums; incidence columns apply edits."""
    import numpy as np
    from scipy import sparse

    side = p["side"]
    n = side**2
    cycle = sparse.diags((-np.ones(side - 1), 2 * np.ones(side), -np.ones(side - 1)),
                         (-1, 0, 1), format="lil")
    cycle[0, -1] = cycle[-1, 0] = -1
    base = sparse.kronsum(cycle.tocsc(), cycle.tocsc(), format="csc")
    a, b, delta = p["changes"].T
    cols = np.arange(len(a))
    incidence = sparse.coo_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))],
                                   (np.r_[a, b], np.r_[cols, cols])), shape=(n, len(a))).tocsc()
    return (base + incidence @ sparse.diags(delta.astype(float)) @ incidence.T
            + sparse.diags(fidelity)).tocsc()


def explicit_factory(journal, p, stage):
    """Same inverse via Woodbury. Keep exactly one real N×k response table.
    
    Row-blocked setup avoids full N×k index temporaries. Real/imaginary products
    are separate so solving also avoids a full complex copy of that table.
    """
    import numpy as np
    from scipy.linalg import lu_factor, lu_solve

    side = p["side"]
    n = side**2
    a, b, weight = p["changes"].T
    clean = journal.cpu_green_factory(dict(p, changes=p["changes"][:0], k=0))
    if not len(a):
        return clean
    kernel = np.fft.ifft2(1 / journal.symbol_numpy(side, p["shift"])).real
    ar, ac = np.divmod(a, side)
    br, bc = np.divmod(b, side)
    stage[0] = "allocate explicit float64 response table"
    z = np.empty((n, len(a)), dtype=np.float64)
    stage[0] = "fill explicit response table in 64-row blocks"
    for lo in range(0, n, 64):
        hi = min(lo + 64, n)
        r, c = np.divmod(np.arange(lo, hi)[:, None], side)
        z[lo:hi] = (kernel[(r - ar) % side, (c - ac) % side]
                    - kernel[(r - br) % side, (c - bc) % side])
    stage[0] = "factor explicit correction matrix"
    gram = z[a] - z[b]
    gram[np.diag_indices_from(gram)] += 1 / weight
    lu = lu_factor(gram.astype(np.complex128))

    def solve(rhs):
        y = clean(rhs)
        alpha = lu_solve(lu, y[a] - y[b])
        return y - (z @ alpha.real + 1j * (z @ alpha.imag))

    return solve


def run_worker(args, stage, result):
    # This CPU-only comparison excludes the journal's optional CUDA/PyTorch
    # import from *all* workers' address spaces, including the oracle.
    sys.modules["torch"] = None
    import numpy as np
    import scipy
    from scipy import sparse
    from scipy.sparse.linalg import LinearOperator, cg, splu
    from thpu_engine import journal

    n = args.side**2
    p = journal.make_problem(args.side, args.defects, SEED, 1, args.shift)
    clean, observed, extra = image_data(args.side)
    fidelity = p["shift"] + extra
    b = observed * fidelity
    result.update({
        "optional_torch_import_disabled": True,
        "numpy": np.__version__, "scipy": scipy.__version__,
        "input_sha256": hashlib.sha256(observed.tobytes()).hexdigest(),
        "edits_sha256": hashlib.sha256(p["changes"].tobytes()).hexdigest(),
        "rhs_sha256": hashlib.sha256(b.tobytes()).hexdigest(),
        "journal_module_sha256": hashlib.sha256(Path(journal.__file__).read_bytes()).hexdigest(),
        "reference_pixels": "synthetic grayscale chart with fixed Gaussian noise",
    })
    if args.worker == "oracle":
        stage[0] = "independent Kronecker/incidence direct solve"
        matrix = oracle_matrix(p, fidelity)
        x = splu(matrix).solve(b)
        residual = np.linalg.norm(matrix @ x - b) / np.linalg.norm(b)
        result.update({"relative_residual": float(residual)})
    else:
        # Every strategy receives identical A and b and calls the same stock cg().
        matrix = (journal.sparse_matrix(p) + sparse.diags(extra)).tocsr()
        b = b.astype(np.complex128)
        state = {"solve": None, "calls": 0, "iterations": 0}
        diagonal = matrix.diagonal() if args.worker == "jacobi" else None

        def precondition(rhs):
            state["calls"] += 1
            if diagonal is not None:
                return rhs / diagonal
            if state["solve"] is None:
                stage[0] = "construct journal implicit Green–Gram"
                state["solve"] = (journal.cpu_green_factory(p) if args.worker == "implicit"
                                  else explicit_factory(journal, p, stage))
            stage[0] = "apply Green–Gram within SciPy CG"
            return state["solve"](rhs.reshape(n, 1)).ravel()

        def count_iteration(_):
            state["iterations"] += 1

        operator = LinearOperator((n, n), matvec=precondition, dtype=np.complex128)
        result["pre_app_proc_status_kib"] = vm_status()
        stage[0] = "SciPy CG"
        x, info = cg(matrix, b, M=operator, rtol=1e-12, atol=0.0,
                     maxiter=256, callback=count_iteration)
        residual = np.linalg.norm(matrix @ x - b) / np.linalg.norm(b)
        result.update({"cg_info": int(info), "iterations": state["iterations"],
                       "preconditioner_calls": state["calls"], "relative_residual": float(residual)})
        if info != 0:
            raise ArithmeticError(f"CG failed to converge: info={info}")
    if not (0 <= residual < GATE):
        raise ArithmeticError(f"residual {residual}")
    result["max_imaginary_pixel"] = float(np.max(np.abs(x.imag)))
    if result["max_imaginary_pixel"] > GATE:
        raise ArithmeticError("unexpected imaginary component")
    x = x.real
    stage[0] = "write numerical output"
    np.save(args.values, x, allow_pickle=False)
    result["noisy_rmse"] = float(np.sqrt(np.mean((observed-clean)**2)))
    result["output_rmse"] = float(np.sqrt(np.mean((x-clean)**2)))


def worker(args):
    stage = ["load numerical libraries"]
    start = time.perf_counter()
    result = {"method": args.worker, "pid": os.getpid(), "rlimit_as_bytes":
              list(resource.getrlimit(resource.RLIMIT_AS)), "address_unit": "bytes"}
    try:
        run_worker(args, stage, result)
        result["status"] = "pass"
    except MemoryError as error:
        result.update(status="allocation_failure", failed_stage=stage[0], error=str(error))
    except Exception as error:
        result.update(status="error", failed_stage=stage[0], error=repr(error))
    result["final_proc_status_kib"] = vm_status()
    result["elapsed_seconds"] = time.perf_counter() - start
    print(json.dumps(result, allow_nan=False))
    return {"pass": 0, "allocation_failure": 10, "error": 11}[result["status"]]


def launch(args, method, limit, values):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", MALLOC_ARENA_MAX="1")
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", method,
               "--side", str(args.side), "--defects", str(args.defects),
               "--shift", str(args.shift), "--values", str(values)]
    proc = subprocess.run(command, env=env, capture_output=True, text=True,
                          preexec_fn=lambda: set_cap(limit))
    try:
        row = json.loads(proc.stdout)
    except (ValueError, TypeError):
        row = {"method": method, "status": "process_failure"}
    row["exit_code"] = proc.returncode
    row["cap_MiB"] = limit
    if proc.stderr:
        row["stderr"] = proc.stderr[-2500:]
    return row


def write_pgm(path, side, pixels):
    import numpy as np
    raster = np.rint(255 * np.clip(pixels, 0, 1)).astype("u1")
    path.write_bytes(f"P5\n{side} {side}\n255\n".encode() + raster.tobytes())


def run(args):
    import numpy as np

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        reference_path = work / "oracle.npy"
        oracle = launch(args, "oracle", args.reference_cap, reference_path)
        if oracle["status"] != "pass":
            raise RuntimeError(f"oracle failed: {oracle}")
        reference = np.load(reference_path, allow_pickle=False)
        for repeat in range(1, args.repeats + 1):
            for limit in (args.high_cap, args.low_cap):
                for method in (METHODS if repeat % 2 else METHODS[::-1]):
                    path = work / f"out-{repeat}-{limit}-{method}.npy"
                    row = launch(args, method, limit, path)
                    expected_failure = (method == "explicit" and limit == args.low_cap)
                    valid = (row.get("rlimit_as_bytes") == [limit * MIB] * 2 and
                             all(row.get(field) == oracle[field] for field in
                                 ("edits_sha256", "rhs_sha256", "input_sha256", "journal_module_sha256")))
                    if expected_failure:
                        valid &= (row["status"] == "allocation_failure" and row["exit_code"] == 10 and
                                  row.get("failed_stage") == "allocate explicit float64 response table")
                    elif row["status"] == "pass":
                        actual = np.load(path, allow_pickle=False)
                        row["relative_error_vs_independent_oracle"] = float(
                            np.linalg.norm(actual-reference) / np.linalg.norm(reference))
                        valid &= 0 <= row["relative_error_vs_independent_oracle"] < GATE
                        if method == "implicit" and limit == args.low_cap and valid:
                            write_pgm(args.out / "denoised.pgm", args.side, actual)
                    else:
                        valid = False
                    row["repeat"] = repeat
                    row["expected_outcome_verified"] = bool(valid)
                    ok &= bool(valid)
                    rows.append(row)
                    print(f"repeat {repeat}: {method} {limit} MiB: {row['status']} "
                          f"({'verified' if valid else 'unexpected'})", flush=True)
    _, observed, _ = image_data(args.side)
    write_pgm(args.out / "input.pgm", args.side, observed)
    report = {
        "experiment": "Stock SciPy CG denoising under Linux RLIMIT_AS",
        "host": platform.platform(), "python": sys.version,
        "cpu": next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text()
                    .splitlines() if line.startswith("model name")), ""),
        "case": {"side": args.side, "vertices": args.side**2, "defects": args.defects,
                 "shift": args.shift, "seed": SEED, "cg_rtol": 1e-12, "gate": GATE},
        "limits_MiB": {"low": args.low_cap, "high": args.high_cap, "oracle": args.reference_cap},
        "oracle": oracle, "application_runs": rows, "verified": ok,
    }
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0 if ok else 1


def main():
    import math

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--side", type=int, default=192)
    p.add_argument("--defects", type=int, default=768)
    p.add_argument("--shift", type=float, default=0.5)
    p.add_argument("--low-cap", type=int, default=384)
    p.add_argument("--high-cap", type=int, default=1024)
    p.add_argument("--reference-cap", type=int, default=3072)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("--worker", choices=METHODS + ("oracle",), help=argparse.SUPPRESS)
    p.add_argument("--values", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    n = args.side**2
    if (args.side < 3 or not 0 < args.defects or (args.defects+1)//2 > 2*n
            or args.defects//2 > n*(n-1)//2 - 2*n or not math.isfinite(args.shift) or args.shift <= 0
            or args.repeats < 1 or not 0 < args.low_cap < args.high_cap or args.reference_cap < 1):
        p.error("invalid graph or address-space limits")
    if args.worker and args.values is None:
        p.error("worker requires values output path")
    return worker(args) if args.worker else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
