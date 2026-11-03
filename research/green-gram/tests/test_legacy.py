"""Exercise the historical run(args) in its own process and check the emitted evidence."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


LEGACY = Path(__file__).resolve().parents[1] / "legacy"


@pytest.mark.parametrize(("filename", "digest"), [
    ("warp_green_implicit.py", "d81dc2323ffaf4a460d9ff16bf906d714b012330ff6cfac804b220644ba11303"),
    ("warp_torus_defects.py", "83b0e0f4f8296fcbdb6e2328e7bb0ce2362f0201241755755d7d592abe27c53d"),
])
def test_historical_source_identity(filename, digest):
    assert hashlib.sha256((LEGACY / filename).read_bytes()).hexdigest() == digest


def test_original_run_args(tmp_path):
    output = tmp_path / "result.json"
    process = subprocess.run(
        [sys.executable, str(LEGACY / "check_legacy.py"), "--seed-start", "37",
         "--seed-count", "8", "--sides", "4", "5", "--defects", "0", "1", "8",
         "--report", str(output)], capture_output=True, text=True, check=True, timeout=120)
    result = json.loads(output.read_text())
    assert json.loads(process.stdout) == result
    assert result["entry"] == "warp_green_implicit.run(args)"
    assert result["count"] == 48
    assert all(0 <= item["value"] < 1e-10 for item in result["maxima"].values())


def test_original_seed_sweep(request):
    count = request.config.getoption("--thpu-seeds")
    start = request.config.getoption("--thpu-start-seed")
    process = subprocess.run(
        [sys.executable, str(LEGACY / "check_legacy.py"), "--seed-start", str(start),
         "--seed-count", str(count)], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert (result["seed_start"], result["seed_count"], result["count"]) == (start, count, 2 * count)
    assert all(0 <= item["value"] < result["tolerance"] for item in result["maxima"].values())
