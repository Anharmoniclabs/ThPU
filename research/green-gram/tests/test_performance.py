"""A reproducible setup-allocation regression, independent of host timing."""
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux isolated-memory profile")
def test_implicit_setup_stays_below_one_explicit_response_table():
    # Compare separate processes. On this shape a float64 N-by-k table alone
    # is 1 MiB. Validate the allocator's visibility using an explicit control.
    samples = {}
    module_path = os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])
    child_env = {**os.environ, "PYTHONPATH": module_path}
    for backend in ("green", "explicit_control"):
        cmd = [sys.executable, str(ROOT / "benchmarks" / "profile_cpu.py"),
               "--memory-worker", "64", "32", "37", backend]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True,
                                timeout=120, env=child_env)
        samples[backend] = json.loads(result.stdout)
    control = samples["explicit_control"]
    payload = control["explicit_response_payload_bytes"]
    assert payload == 8 * 4096 * 32
    assert control["traced_setup_retained_bytes"] >= payload
    assert samples["green"]["traced_setup_peak_bytes"] < payload, samples["green"]
