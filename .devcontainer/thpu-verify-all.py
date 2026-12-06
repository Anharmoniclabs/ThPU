#!/usr/bin/env python3
"""Master Codespace verification harness for all ThPU next-level tracks."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT / ".devcontainer" / "_build_verify"
EVIDENCE_DIR = ROOT / "evidence" / "bottlenecks-v2"
SUMMARY_JSON = EVIDENCE_DIR / "summary.json"
REPORT_MD = EVIDENCE_DIR / "REPORT.md"


def run_cmd(cmd, cwd=ROOT):
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({' '.join(cmd)}):\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()


def main() -> int:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

    # Track 1: Emulator Overhead Profiler
    bin_overhead = BUILD_DIR / "bench_overhead"
    run_cmd(["g++", "-O3", "-std=c++20", str(ROOT / "research/applications/openarena/profiler/bench_overhead.cpp"), "-o", str(bin_overhead)])
    t1 = json.loads(run_cmd([str(bin_overhead)]))

    # Track 2a: Vulkan Tile Texture Sampling Parity
    bin_tex = BUILD_DIR / "test_texture_and_vkd3d"
    run_cmd(["g++", "-O3", "-std=c++20", str(ROOT / "research/applications/vulkan/texture/test_texture_and_vkd3d.cpp"), "-o", str(bin_tex)])
    t2a = json.loads(run_cmd([str(bin_tex)]))

    # Track 2b: Vulkan Textured Quad Framebuffer Perturbation
    bin_quad = BUILD_DIR / "render_textured_quad"
    run_cmd(["g++", "-O3", "-std=c++20", str(ROOT / "research/applications/vulkan/texture/render_textured_quad.cpp"), "-o", str(bin_quad)])
    t2b = json.loads(run_cmd([str(bin_quad)]))

    # Track 3: Inference Drift-vs-Latency Controller
    t3 = json.loads(run_cmd([sys.executable, str(ROOT / "research/applications/command-r/drift_guard/drift_controller.py")]))

    # Track 4: RTL / FPGA & AXI4-Lite Readback
    t4 = json.loads(run_cmd([sys.executable, str(ROOT / "hardware/topogpu/board_bringup/run_rtl_check.py")]))

    # Track 5: Flagship Toeplitz O(N log N) vs BLAS Dense O(N^2)
    t5 = json.loads(run_cmd([sys.executable, str(ROOT / "research/benchmarks/flagship_toeplitz_vs_dense.py")]))

    tracks = [t1, t2a, t2b, t3, t4, t5]
    all_pass = all(t.get("pass") for t in tracks)
    summary = {"all_pass": all_pass, "tracks": tracks}
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n")

    lines = ["# ThPU Next-Level Verification Report\n", f"- Overall pass: `{all_pass}`\n"]
    for t in tracks:
        lines.append(f"- `{t['track']}`: pass=`{t['pass']}`")
    REPORT_MD.write_text("\n".join(lines) + "\n")

    print(json.dumps(summary, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
