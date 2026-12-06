#!/usr/bin/env python3
"""One-command Codespace verification harness for all four ThPU architectural tracks."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / ".devcontainer" / "_build_verify"
EVIDENCE_OUT = ROOT / "evidence" / "bottlenecks-v2" / "summary.json"


def run_cmd(cmd, cwd=ROOT):
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()


def main() -> int:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_OUT.parent.mkdir(parents=True, exist_ok=True)

    # 1. Compile & run Track 1 (Emulator Overhead Profiler)
    bin_overhead = BUILD_DIR / "bench_overhead"
    run_cmd([
        "g++", "-O3", "-std=c++20",
        str(ROOT / "research/applications/openarena/profiler/bench_overhead.cpp"),
        "-o", str(bin_overhead),
    ])
    t1 = json.loads(run_cmd([str(bin_overhead)]))

    # 2. Compile & run Track 2 (Vulkan Tile Texture Sampling + vkd3d readiness)
    bin_tex = BUILD_DIR / "test_texture_and_vkd3d"
    run_cmd([
        "g++", "-O3", "-std=c++20",
        str(ROOT / "research/applications/vulkan/texture/test_texture_and_vkd3d.cpp"),
        "-o", str(bin_tex),
    ])
    t2 = json.loads(run_cmd([str(bin_tex)]))

    # 3. Run Track 3 (Inference Drift-vs-Latency Controller)
    t3 = json.loads(run_cmd([
        sys.executable,
        str(ROOT / "research/applications/command-r/drift_guard/drift_controller.py"),
    ]))

    # 4. Run Track 4 (AXI4-Lite Board Bring-up & Readback)
    t4 = json.loads(run_cmd([
        sys.executable,
        str(ROOT / "hardware/topogpu/board_bringup/axi_bridge_test.py"),
    ]))

    tracks = [t1, t2, t3, t4]
    all_pass = all(t.get("pass") for t in tracks)
    summary = {"all_pass": all_pass, "tracks": tracks}
    EVIDENCE_OUT.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
