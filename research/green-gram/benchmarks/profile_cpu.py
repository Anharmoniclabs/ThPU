"""CPU torus profile. Run from the project root (see profile_notes.md)."""
import argparse
import csv
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from unittest.mock import patch

# One BLAS thread for both CPU implementations. Honor the process affinity.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import scipy
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_info, threadpool_limits
from thpu_engine import journal as j

BACKENDS = ("green", "sparse_lu")
MEMORY_BACKENDS = BACKENDS + ("explicit_control",)
SEEDS = (37, 71, 101)
CASES = {16: (0, 4, 16, 32, 64, 128, 256, 384, 512),
         32: (0, 4, 16, 32, 64, 128, 256, 512)}
MEMORY_CASES = {16: (0, 64, 256, 512), 32: (0, 64, 256, 512)}
LIMIT = 1e-10


def explicit_control(p):
    """NumPy CPU memory control, retaining real N-by-k inverse responses."""
    side, edits = p["side"], p["changes"]
    if not len(edits):
        return j.cpu_green_factory(p)
    clean = j.cpu_green_factory(dict(p, changes=edits[:0], k=0))
    kernel = np.fft.ifft2(1 / j.symbol_numpy(side, p["shift"])).real
    r, c = np.divmod(np.arange(side**2), side)
    a, b, w = edits.T
    ar, ac = np.divmod(a, side)
    br, bc = np.divmod(b, side)
    z = kernel[(r[:, None] - ar) % side, (c[:, None] - ac) % side]
    z -= kernel[(r[:, None] - br) % side, (c[:, None] - bc) % side]
    gram = z[a] - z[b]
    gram[np.diag_indices_from(gram)] += 1 / w
    factors = lu_factor(gram.astype(np.complex128))

    def solve(rhs):
        y = clean(rhs)
        alpha = lu_solve(factors, y[a] - y[b])
        return y - z @ alpha

    return solve


def build(p, backend):
    if backend == "green":
        return j.cpu_green_factory(p)
    if backend == "sparse_lu":
        return splu(j.sparse_matrix(p)).solve
    if backend == "explicit_control":
        return explicit_control(p)
    raise ValueError(backend)


def check(x, rhs, reference, matrix):
    error = j.relative_error(x, reference)
    residual = j.relative_error(matrix @ x, rhs)
    if not (0 <= error < LIMIT and 0 <= residual < LIMIT):
        raise ArithmeticError(f"relative error={error}, relative residual={residual}")
    return error, residual


def batches(p):
    rng = np.random.default_rng(np.random.SeedSequence(p["seed"]).spawn(3)[2])
    rhs = p["rhs"]
    return [rhs] + [rng.normal(size=rhs.shape) + 1j * rng.normal(size=rhs.shape)
                    for _ in range(15)]


def factor_only_times(p, matrix, repeats):
    # Capture the exact array passed by the notebook. Construct both inputs
    # before timing, so Green assembly and sparse assembly are excluded alike.
    captured = []

    def capture(gram):
        captured.append(gram)
        return lu_factor(gram)

    if p["k"]:
        with patch("scipy.linalg.lu_factor", capture):
            j.cpu_green_factory(p)
    times = {backend: [] for backend in BACKENDS}
    for repeat in range(repeats + 1):
        for backend in (BACKENDS if repeat % 2 == 0 else BACKENDS[::-1]):
            if backend == "green" and not captured:
                continue
            t0 = time.perf_counter_ns()
            factor = lu_factor(captured[0]) if backend == "green" else splu(matrix)
            elapsed = (time.perf_counter_ns() - t0) / 1e6
            if repeat:
                times[backend].append(elapsed)
            del factor
    return {name: statistics.median(values) if values else 0.0 for name, values in times.items()}


def timing_case(side, k, seed, repeats):
    p = j.make_problem(side, k, seed, 4, 0.5)
    inputs = batches(p)
    matrix = j.sparse_matrix(p)
    sparse_reference = splu(matrix)
    truth = [sparse_reference.solve(rhs) for rhs in inputs]
    samples = {backend: [] for backend in BACKENDS}
    accuracy = {backend: (0.0, 0.0) for backend in BACKENDS}
    # One unrecorded warm-up. Reverse backend order on alternate rounds.
    for repeat in range(repeats + 1):
        for backend in (BACKENDS if repeat % 2 == 0 else BACKENDS[::-1]):
            t0 = time.perf_counter_ns()
            solve = build(p, backend)
            t1 = time.perf_counter_ns()
            outputs = [solve(inputs[0])]
            t2 = time.perf_counter_ns()
            for rhs in inputs[1:]:
                outputs.append(solve(rhs))
            t3 = time.perf_counter_ns()
            if repeat:
                samples[backend].append(tuple((v - t0) / 1e6 for v in (t1, t2, t3)))
            for x, rhs, ref in zip(outputs, inputs, truth):
                e, r = check(x, rhs, ref, matrix)
                prior = accuracy[backend]
                accuracy[backend] = (max(prior[0], e), max(prior[1], r))
            del solve, outputs
    factors = factor_only_times(p, matrix, repeats)
    for backend, times in samples.items():
        setup, one, sixteen = map(statistics.median, zip(*times))
        yield dict(vertices=side**2, side=side, defects=k, seed=seed, rhs=4,
                   shift=0.5, backend=backend, repeats=repeats,
                   median_factor_only_ms=factors[backend], median_setup_ms=setup,
                   median_actual_total1_ms=one,
                   median_actual_total16_ms=sixteen, max_error=accuracy[backend][0],
                   max_residual=accuracy[backend][1])


def memory_case(side, k, seed, backend):
    p = j.make_problem(side, k, seed, 4, 0.5)
    # Warm lazy imports/tiny FFT/LU once, before tracing; no big oracle is resident.
    small = j.make_problem(4, 2, seed, 4, 0.5)
    build(small, backend)(small["rhs"])
    base_resident = current_rss_kib()
    base_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tracemalloc.start()
    solve = build(p, backend)
    retained, build_peak = tracemalloc.get_traced_memory()
    value = solve(p["rhs"])
    _, overall_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    end_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    end_resident = current_rss_kib()
    matrix = j.sparse_matrix(p)
    error, residual = check(value, p["rhs"], splu(matrix).solve(p["rhs"]), matrix)
    return dict(vertices=side**2, side=side, defects=k, seed=seed, rhs=4, shift=0.5,
                backend=backend, traced_setup_retained_bytes=retained,
                traced_setup_peak_bytes=build_peak, traced_setup_and_solve_peak_bytes=overall_peak,
                rss_hwm_before_kib=base_rss, rss_hwm_after_kib=end_rss,
                rss_current_before_kib=base_resident, rss_current_after_solve_kib=end_resident,
                complex_k2_factor_payload_bytes=(16 * k**2 if backend != "sparse_lu" else 0),
                explicit_response_payload_bytes=(8 * side**2 * k if backend == "explicit_control" else 0),
                error=error, residual=residual)


def current_rss_kib():
    # Linux statm reports resident pages at the sample time, not peak allocations.
    pages = int(Path("/proc/self/statm").read_text().split()[1])
    return pages * os.sysconf("SC_PAGE_SIZE") // 1024


def sample_cache_workload(backend):
    """Count only repeated builds and solves; startup/reference checking occurs before enable."""
    p = j.make_problem(32, 32, 37, 4, 0.5)
    matrix = j.sparse_matrix(p)
    expected = splu(matrix).solve(p["rhs"])
    x = build(p, backend)(p["rhs"])
    check(x, p["rhs"], expected, matrix)
    ctl = int(os.environ["THPU_PERF_CTL"])
    ack = int(os.environ["THPU_PERF_ACK"])
    with os.fdopen(ack, "rb", buffering=0) as stream:
        for command in (b"enable\n", b"disable\n"):
            os.write(ctl, command)
            if stream.readline() != b"ack\n":
                raise RuntimeError("perf did not acknowledge " + command.decode().strip())
            if command == b"enable\n":
                for _ in range(150):
                    x = build(p, backend)(p["rhs"])
    check(x, p["rhs"], expected, matrix)


def perf_probe(events):
    perf = shutil.which("perf")
    output = {"events": events, "perf_executable": perf,
              "perf_event_paranoid": read_if_present("/proc/sys/kernel/perf_event_paranoid"),
              "host_event_sources": sorted(p.name for p in Path("/sys/bus/event_source/devices").glob("*")),
              "results": {}}
    if not perf:
        output["status"] = "perf executable unavailable"
        return output
    for backend in BACKENDS:
        control_read, control_write = os.pipe()
        ack_read, ack_write = os.pipe()
        cmd = [perf, "stat", "-x", ";", "-e", events, "--delay=-1",
               "--control", f"fd:{control_read},{ack_write}", "--", sys.executable,
               str(Path(__file__).resolve()), "--perf-workload", backend]
        env = dict(os.environ, THPU_PERF_CTL=str(control_write), THPU_PERF_ACK=str(ack_read))
        try:
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90,
                                 pass_fds=(control_read, control_write, ack_read, ack_write))
            output["results"][backend] = {"returncode": run.returncode, "raw_perf_stat": run.stderr}
        except subprocess.TimeoutExpired:
            output["results"][backend] = {"error": "perf did not complete within 90 seconds"}
        finally:
            for fd in (control_read, control_write, ack_read, ack_write):
                os.close(fd)
    output["status"] = "inspect each raw event count for unsupported, uncounted or multiplexed events"
    return output


def read_if_present(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "profiles")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--events", default="cycles,instructions,cache-references,cache-misses,L1-dcache-load-misses,LLC-load-misses")
    parser.add_argument("--memory-worker", nargs=4, metavar=("SIDE", "K", "SEED", "BACKEND"))
    parser.add_argument("--perf-workload", choices=BACKENDS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with threadpool_limits(limits=1):
        if args.perf_workload:
            return sample_cache_workload(args.perf_workload)
        if args.memory_worker:
            side, k, seed, backend = args.memory_worker
            print(json.dumps(memory_case(int(side), int(k), int(seed), backend)))
            return
        args.out.mkdir(parents=True, exist_ok=True)
        perf = perf_probe(args.events)
        env = {"platform": platform.platform(), "python": platform.python_version(),
               "cpu": next((line.split(":", 1)[1].strip() for line in
                            (read_if_present("/proc/cpuinfo") or "").splitlines()
                            if line.startswith("model name")), platform.machine()),
               "numpy": np.__version__, "scipy": scipy.__version__, "pools": threadpool_info(),
               "timing_seeds": SEEDS, "repeats": args.repeats,
               "cgroup_cpu_max": read_if_present("/sys/fs/cgroup/cpu.max"),
               "cgroup_memory_max": read_if_present("/sys/fs/cgroup/memory.max"),
               "cache_profiling": perf}
        (args.out / "profile_env.json").write_text(json.dumps(env, indent=2) + "\n")
        timings = []
        for side, counts in CASES.items():
            for k in counts:
                for seed in SEEDS:
                    timings.extend(timing_case(side, k, seed, args.repeats))
                print(f"profile N={side**2} k={k} timed", flush=True)
        write_csv(args.out / "profile_timing.csv", timings)
        memory = []
        for side, counts in MEMORY_CASES.items():
            for k in counts:
                for backend in MEMORY_BACKENDS:
                    cmd = [sys.executable, str(Path(__file__).resolve()), "--memory-worker",
                           str(side), str(k), str(SEEDS[0]), backend]
                    memory.append(json.loads(subprocess.check_output(cmd, text=True)))
        write_csv(args.out / "profile_memory.csv", memory)


if __name__ == "__main__":
    main()
