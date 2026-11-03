"""CUDA memory comparison for the complex128 ThPU journal on an edited 2-D torus.

Run with thpu_engine.journal importable. The default mode launches two sequential
fresh Python processes, each with its own CUDA context and allocator. --backend
implicit or explicit runs one worker directly for use by an external runner.

From the supplied workspace:
PYTHONPATH=ThPU/src python vram_probe/graph_vram.py --out graph_memory.json
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


STRATEGIES = ("implicit", "explicit")
GATE = 1e-10


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", "--strategy", choices=("both",) + STRATEGIES, default="both")
    p.add_argument("--side", type=int, default=128)
    p.add_argument("--defects", type=int, default=128)
    p.add_argument("--rhs", type=int, default=4)
    p.add_argument("--shift", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--device", type=int, default=0, help="CUDA device ordinal visible to the process")
    p.add_argument("--out", type=Path, help="write JSON only after every requested measurement passes")
    args = p.parse_args()
    if args.side < 3 or args.defects < 0 or args.rhs < 1 or args.seed < 0 or args.device < 0:
        p.error("require side >= 3, defects >= 0, rhs >= 1, seed >= 0 and device >= 0")
    n = args.side**2
    removals = (args.defects + 1) // 2
    additions = args.defects // 2
    if removals > 2*n or additions > n*(n-1)//2 - 2*n:
        p.error("defect count exceeds the distinct edge changes available to the journal generator")
    if not (math.isfinite(args.shift) and args.shift > 0):
        p.error("the journal requires a finite positive shift")
    return args


def digest(buffer):
    return hashlib.sha256(buffer).hexdigest()


def measure(args):
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise RuntimeError("CUDA probe unavailable: PyTorch is not installed.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA probe unavailable: no visible CUDA device in this PyTorch runtime.")
    if args.device >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA ordinal {args.device} is not visible.")
    try:
        from thpu_engine import journal
    except ModuleNotFoundError as exc:
        if exc.name != "thpu_engine":
            raise
        raise RuntimeError("Install the validation package or put its src directory on PYTHONPATH.") from exc
    import numpy as np
    import scipy
    from scipy.sparse.linalg import splu

    journal.configure_journal_runtime()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    problem = journal.make_problem(args.side, args.defects, args.seed, args.rhs, args.shift)
    rhs = problem["rhs"]
    changes = problem["changes"]

    def snapshot():
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        return {
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "device_used_snapshot_bytes": total - free,
            "device_total_bytes": total,
        }

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = snapshot()
    with torch.no_grad():
        b_cuda = torch.as_tensor(rhs, dtype=torch.complex128, device=device)
        rhs_resident = snapshot()
        torch.cuda.reset_peak_memory_stats(device)
        core = journal.torch_green_factory(problem, device, explicit=args.backend == "explicit")
        if core["info"] is not None and core["info"].item() != 0:
            raise ArithmeticError("journal LU reported a singular factor")
        setup = snapshot()
        torch.cuda.reset_peak_memory_stats(device)
        x_cuda = core["solve"](b_cuda)
        solve = snapshot()
        x = x_cuda.cpu().numpy()

    matrix = journal.sparse_matrix(problem)
    reference = splu(matrix).solve(rhs)
    error = journal.relative_error(x, reference)
    residual = journal.relative_error(matrix @ x, rhs)
    if not (0 <= error < GATE and 0 <= residual < GATE):
        raise ArithmeticError(f"failed accuracy gate: relative error={error}, residual={residual}")
    combined = {}
    for field in ("allocated_bytes", "reserved_bytes"):
        peak = max(setup["peak_" + field], solve["peak_" + field])
        combined["peak_" + field] = peak
        combined["peak_above_resident_rhs_" + field] = peak - rhs_resident[field]

    return {
        "schema": "thpu-graph-vram-v1", "backend": args.backend,
        "pid": os.getpid(), "gpu_name": torch.cuda.get_device_name(device),
        "cuda_ordinal": args.device, "cuda_runtime": torch.version.cuda, "torch": str(torch.__version__),
        "numpy": np.__version__, "scipy": scipy.__version__, "python": platform.python_version(),
        "journal_module_sha256": digest(Path(journal.__file__).read_bytes()),
        "case": {"side": args.side, "vertices": args.side**2, "defects": args.defects,
                 "shift": args.shift, "rhs": args.rhs, "seed": args.seed, "dtype": "complex128",
                 "rhs_sha256": digest(rhs.tobytes(order="C")),
                 "edits_sha256": digest(changes.tobytes(order="C"))},
        "phases": {"initialized": baseline, "resident_rhs": rhs_resident, "setup": setup, "solve": solve},
        "setup_plus_solve": combined,
        "correctness": {"gate": GATE, "relative_error": error, "relative_residual": residual},
        "measurement": "Synchronized PyTorch allocator byte counts. Setup and solve reset peak statistics separately; their maximum covers both intervals. Baseline precedes RHS upload. Device-used snapshots are whole-device, point-in-time readings including other processes and allocations outside PyTorch. No claim of a whole-device or per-process driver peak.",
    }


def compare(args):
    records = {}
    for backend in STRATEGIES:
        command = [sys.executable, str(Path(__file__).resolve()), "--backend", backend,
                   "--side", str(args.side), "--defects", str(args.defects), "--rhs", str(args.rhs),
                   "--shift", str(args.shift), "--seed", str(args.seed), "--device", str(args.device)]
        proc = subprocess.run(command, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{backend} worker exited {proc.returncode}: {proc.stderr.strip()}")
        records[backend] = json.loads(proc.stdout)
    implicit, explicit = records["implicit"], records["explicit"]
    for key in ("case", "journal_module_sha256", "gpu_name", "cuda_ordinal", "cuda_runtime", "torch"):
        if implicit[key] != explicit[key]:
            raise RuntimeError(f"workers disagree on {key}")
    delta = {field: explicit["setup_plus_solve"][field] - implicit["setup_plus_solve"][field]
             for field in ("peak_allocated_bytes", "peak_reserved_bytes")}
    return {"schema": "thpu-graph-vram-comparison-v1", "workers": records,
            "explicit_minus_implicit": delta}


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            file.write(payload)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    args = parse_args()
    try:
        report = compare(args) if args.backend == "both" else measure(args)
    except (RuntimeError, ArithmeticError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    payload = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if args.out:
        save(args.out, payload)
    sys.stdout.write(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
