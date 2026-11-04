"""Specialize and compare the two fixed STENCIL4 routing schedules."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

RTL = Path(__file__).resolve().parent / "rtl"
sys.path.insert(0, str(RTL))
from test_mesh import DIGESTS, oracle, pack


def fixed_rtl(original, mode):
    # Constant wiring alone leaves a reset-to-zero route register, and older
    # synthesis tools can retain structurally unreachable FSM/transport paths.
    # Remove only the unreachable case arms for each fixed operating schedule.
    code = original.replace("logic [1:0] route_mode;", f"wire [1:0] route_mode=2'd{mode};")
    code = code.replace("route_mode<=0;", "").replace("route_mode<=mode;", "")
    code = code.replace("stalled<=stress;", "stalled<=0;").replace("fault<=mode>2;", "fault<=0;")
    first = code.index("       SEND: begin")
    shared = code.index("       PUBLISH: begin", first)
    common = code.index("       COMPUTE:", shared)
    code = code[:first] + (code[first:shared] if mode == 1 else code[shared:common]) + code[common:]
    # Equivalent Verilog function-result syntax for Yosys's built-in reader.
    return (code.replace("return i ^", "peer = i ^").replace("return v ?", "portid = v ?")
            .replace("state inside {SEND,LINK,EJECT,PUBLISH,FETCH}",
                     "(state==SEND || state==LINK || state==EJECT || state==PUBLISH || state==FETCH)"))


def run(mode, work, samples, files):
    sv = work / "matched_mesh.sv"
    sv.write_text(fixed_rtl((RTL / sv.name).read_text(), mode))
    bench = work / "simulation"
    with (work / "verilator.log").open("w") as log:
        subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", "2", "-Wno-fatal",
                        "--top-module", "matched_mesh", "--Mdir", str(bench),
                        *files, sv, RTL / "bench.cpp"], stdout=log, stderr=subprocess.STDOUT, check=True)
    request = "".join(f"{pack(grid):x} {mode} 0\n" for grid in samples)
    lines = subprocess.check_output([bench/"Vmatched_mesh"], input=request, text=True).splitlines()
    if len(lines) != len(samples):
        raise ValueError("Missing simulation transactions")
    cycles = 15 if mode == 1 else 22
    for grid, line in zip(samples, lines):
        value, saturated, clocks, *_ = line.split()
        if (int(value, 16), int(saturated)) != oracle(grid) or int(clocks) != cycles:
            raise ValueError("Specialization changed outputs or timing")
    # Identical observable ports for both routes; omit test-only counters.
    top = work / "route_top.v"
    top.write_text(f"""module route_top(input clk,rst_n,start,input [63:0] pixels,
       output [63:0] result,output [3:0] saturated,output done,fault);
       matched_mesh dut(.clk(clk), .rst_n(rst_n), .start(start), .mode(2'd{mode}),
       .stress(1'b0), .pixels(pixels), .result(result), .saturated(saturated),
       .done(done), .fault(fault)); endmodule\n""")
    # Run Yosys from an isolated folder; script paths are fixed simple names.
    for f in files:
        shutil.copyfile(f, work/f.name)
    commands = ("read_verilog -sv " + " ".join([f.name for f in files] + [sv.name, top.name]) +
                "\nsynth_xilinx -family xc7 -flatten -noiopad -noclkbuf -top route_top" +
                "\ntee -o stat.json stat -json\n")
    (work / "map.ys").write_text(commands)
    with (work/"synthesis.log").open("w") as log:
        subprocess.run(["yosys", "-s", "map.ys"], cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)
    cells = json.loads((work/"stat.json").read_text())["modules"]["\\route_top"]["num_cells_by_type"]
    return {"grids_checked": len(samples), "rtl_cycles": cycles, "cells": cells,
            "LUT1_to_LUT6":sum(cells.get(f"LUT{i}",0) for i in range(1,7)),
            "flip_flops":sum(n for k,n in cells.items() if k.startswith("FD")),
            "DSP48E1":cells.get("DSP48E1",0), "RAMB18E1":cells.get("RAMB18E1",0),
            "RAMB36E1":cells.get("RAMB36E1",0),
            "fixed_wrapper_sha256":hashlib.sha256(sv.read_bytes()).hexdigest()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="new/empty directory for results and build logs")
    args=p.parse_args()
    out=args.output.resolve()
    if out.is_dir() and any(out.iterdir()):
        p.error("output directory must be empty")
    out.mkdir(parents=True,exist_ok=True)
    files=[]
    for name,expected in DIGESTS.items():
        f=RTL / Path(name).name
        if hashlib.sha256(f.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"RTL source changed: {f}")
        files.append(f)
    rng=random.Random(1709)
    samples=[[0]*4,[-32768,32767,32767,-32768],[1,-1,0,2]]+[
        [rng.randint(-32768,32767) for _ in range(4)] for _ in range(61)]
    results={"target":"Xilinx 7 series (xc7 family mapping; core only)",
             "timing":"No clock constraint or place and route; no board Fmax or power measurement.",
             "tools":{n:subprocess.check_output([n,opt],text=True).strip() for n,opt in
                      (("verilator","--version"),("yosys","-V"))}}
    for mode,name in ((1,"overlapped_direct"),(2,"pipelined_shared")):
        work=out/name
        work.mkdir()
        results[name]=run(mode,work,samples,files)
        print(name,json.dumps(results[name]),flush=True)
    (out/"results.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
