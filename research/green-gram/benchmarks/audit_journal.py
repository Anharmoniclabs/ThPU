"""Check a ThPU journal ZIP and recompute its comparisons using only the standard library."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from zipfile import ZipFile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(record, field):
    value = float(record[field])
    require(math.isfinite(value) and value >= 0, f"Invalid {field}: {record[field]}")
    return value


def close(actual, expected, field):
    require(math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12),
            f"{field}: recorded {actual}, computed {expected}")


def audit(path):
    path = Path(path)
    with ZipFile(path) as archive:
        env = json.loads(archive.read("environment.json"))
        summary = json.loads(archive.read("summary.json"))
        rows = list(csv.DictReader(io.StringIO(archive.read("results.csv").decode())))

    config = env["config"]
    backends = ["cpu_sparse_lu", "cpu_green_gram", "cuda_green_gram", "cuda_explicit_woodbury"]
    if config["enable_dense_cuda"]:
        backends.append("cuda_dense_lu")
    counts = config["reuse_counts"]
    require(1 in counts, "Journal summary expects a one-batch estimate")
    expected = set(itertools.product(config["sides"], config["defects"], config["seeds"], backends))
    seen = set()
    groups = defaultdict(lambda: defaultdict(list))
    for raw in rows:
        key = (int(raw["side"]), int(raw["defects"]), int(raw["seed"]), raw["backend"])
        side, defects, _, backend = key
        require(key in expected and key not in seen, f"Unexpected or duplicated case: {key}")
        seen.add(key)
        require(int(raw["vertices"]) == side**2 and int(raw["rhs"]) == config["rhs"]
                and float(raw["shift"]) == config["shift"] and raw["dtype"] == "complex128",
                f"Inconsistent workload: {key}")
        row = {field: numeric(raw, field) for field in
               ("setup_wall_ms", "batch_wall_ms", "rhs_h2d_ms", "result_d2h_ms",
                "relative_error", "relative_residual")}
        require(max(row["relative_error"], row["relative_residual"]) < 1e-10,
                f"Accuracy gate failed: {key}")
        if backend.startswith("cuda_"):
            for field in ("setup_cuda_event_ms", "batch_cuda_event_ms"):
                numeric(raw, field)
        else:
            require(row["rhs_h2d_ms"] == row["result_d2h_ms"] == 0,
                    f"Unexpected transfers for CPU case: {key}")
        for count in counts:
            field = f"total_{count}_batch_ms"
            row[field] = numeric(raw, field)
            close(row[field], row["setup_wall_ms"] + row["rhs_h2d_ms"]
                  + count * (row["batch_wall_ms"] + row["result_d2h_ms"]), f"{field} of {key}")
        groups[(side**2, defects)][backend].append(row)
    require(seen == expected and len(seen) > 0, f"Missing runs: {expected - seen}")

    cases = []
    medians = {}
    for (vertices, defects), group in sorted(groups.items()):
        methods = {backend: {field: median(row[field] for row in samples) for field in samples[0]}
                   for backend, samples in group.items()}
        medians[(vertices, defects)] = methods
        cpu, gpu = methods["cpu_green_gram"], methods["cuda_green_gram"]
        cases.append({
            "vertices": vertices, "defects": defects,
            "cuda_gg_ms_over_cpu_gg_ms_one_batch": gpu["total_1_batch_ms"] / cpu["total_1_batch_ms"],
            "cuda_gg_ms_over_cpu_gg_ms_warmed_batch": gpu["batch_wall_ms"] / cpu["batch_wall_ms"],
            "fastest_backends": {
                field: [name for name, data in methods.items() if data[field] == min(
                    values[field] for values in methods.values())]
                for field in ["batch_wall_ms"] + [f"total_{count}_batch_ms" for count in counts]
            },
        })
    summary_keys = set(itertools.product(groups, backends[1:]))
    for item in summary:
        nk = (item["vertices"], item["defects"])
        backend = item["backend"]
        require((nk, backend) in summary_keys, f"Unexpected or duplicate summary: {nk} {backend}")
        summary_keys.remove((nk, backend))
        methods = medians[nk]
        backend_ms = methods[backend]["total_1_batch_ms"]
        require(item["count"] == len(groups[nk][backend]), f"Wrong summary count: {nk} {backend}")
        close(item["median_1batch_total_ms"], backend_ms, "median_1batch_total_ms")
        close(item["speedup_vs_cpu_sparse_lu"], methods["cpu_sparse_lu"]["total_1_batch_ms"]
              / backend_ms, "speedup_vs_cpu_sparse_lu")
    require(not summary_keys, f"Missing summary records: {summary_keys}")

    return {
        "type": "audit of supplied results; no hardware replay",
        "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "cuda_device": env["cuda_device"], "torch": env["torch"],
        "config": {key: value for key, value in config.items() if key != "out_dir"},
        "rows": len(rows), "backend_row_counts": dict(Counter(row["backend"] for row in rows)),
        "max_relative_error": max(float(row["relative_error"]) for row in rows),
        "max_relative_residual": max(float(row["relative_residual"]) for row in rows),
        "transfer_model": "Setup once + H2D once + batch count times (solve + D2H). "
                          "Sum of separately timed medians. For distinct inputs supplied by the host "
                          "add (batch count - 1) additional H2D transfers.",
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--json", type=Path, help="Write verified results here instead of stdout")
    args = parser.parse_args()
    result = json.dumps(audit(args.archive), indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
