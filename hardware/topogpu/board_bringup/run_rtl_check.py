#!/usr/bin/env python3
"""Detect Verilator/Yosys in Codespace, inventory RTL, and run AXI4-Lite readback check."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    verilator = shutil.which("verilator")
    yosys = shutil.which("yosys")
    rtl_files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "hardware").rglob("*.v"))
    sv_files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "hardware").rglob("*.sv"))

    axi_proc = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("axi_bridge_test.py"))],
        capture_output=True, text=True, check=True,
    )
    axi_report = json.loads(axi_proc.stdout)

    report = {
        "track": "rtl_and_fpga_readiness",
        "tools_detected": {"verilator": bool(verilator), "yosys": bool(yosys)},
        "verilog_file_count": len(rtl_files),
        "systemverilog_file_count": len(sv_files),
        "axi_bridge": axi_report,
        "pass": bool(axi_report.get("pass")),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
