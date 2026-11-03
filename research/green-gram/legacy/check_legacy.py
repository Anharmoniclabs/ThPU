"""Validate the archived WARP driver, including its original run(args) and CSV output."""
import argparse
import csv
import json
import math
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from warp_green_implicit import run


LIMIT = 1e-10
METRICS = (
    "implicit_relative_error",
    "implicit_relative_residual",
    "explicit_relative_error",
    "implicit_gram_max_delta",
)


def check_rows(rows, config):
    expected = {(s, k, seed) for s in config.sides for k in config.defects
                for seed in config.seeds}
    maxima = {name: {"value": 0.0, "case": None} for name in METRICS}
    # The archived check uses > and does not explicitly reject NaN.
    count = 0
    for row in rows:
        side, k, seed = (int(row[col]) for col in ("side", "defects", "seed"))
        key = (side, k, seed)
        if key not in expected:
            raise AssertionError(f"duplicate or unexpected original run(args) case {key}")
        expected.remove(key)
        if (int(row["vertices"]), int(row["rhs"]), float(row["shift"])) != (
                side * side, config.rhs, config.shift):
            raise AssertionError(f"input metadata mismatch for {key}: {row}")
        for name in METRICS:
            value = float(row[name])
            if not math.isfinite(value) or not 0.0 <= value < LIMIT:
                raise AssertionError(f"side={side} k={k} seed={seed} {name}={value!r}")
            if maxima[name]["case"] is None or value > maxima[name]["value"]:
                maxima[name] = {"value": value, "case": {"side": side, "k": k, "seed": seed}}
        count += 1
    if expected:
        raise AssertionError(f"missing original run(args) rows, example {min(expected)}")
    return {"count": count, "maxima": maxima}


def validate(seed_start, seed_count, sides, defects, rhs, shift):
    if seed_start < 0 or seed_count < 1 or rhs < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("require nonnegative seed start, positive seed count, RHS and finite shift")
    if not sides or min(sides) < 3 or not defects or min(defects) < 0:
        raise ValueError("require sides >= 3 and nonnegative edit counts")
    if len(set(sides)) != len(sides) or len(set(defects)) != len(defects):
        raise ValueError("duplicate side or defect count")
    for side in sides:
        n = side * side
        if (max(defects) + 1) // 2 > 2 * n or max(defects) // 2 > n * (n - 1) // 2 - 2 * n:
            raise ValueError(f"too many distinct edits for side={side}")
    config = SimpleNamespace(sides=sides, defects=defects, seeds=range(seed_start, seed_start+seed_count),
                             rhs=rhs, shift=shift, repeat=1)
    with tempfile.TemporaryFile(mode="w+", newline="") as stream:
        with redirect_stdout(stream):
            run(config)
        stream.seek(0)
        result = check_rows(csv.DictReader(stream), config)
    result.update(seed_start=seed_start, seed_count=seed_count, sides=sides, defects=defects,
                  rhs=rhs, shift=shift, tolerance=LIMIT, entry="warp_green_implicit.run(args)")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-count", type=int, default=2048)
    parser.add_argument("--sides", type=int, nargs="+", default=[4])
    parser.add_argument("--defects", type=int, nargs="+", default=[0, 4])
    parser.add_argument("--rhs", type=int, default=2)
    parser.add_argument("--shift", type=float, default=0.5)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = validate(args.seed_start, args.seed_count, args.sides, args.defects,
                      args.rhs, args.shift)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(payload, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
