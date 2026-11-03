"""Compare the existing routed fabric with a single-ported shared-SRAM baseline."""
import json
import random
import subprocess
from pathlib import Path


def _packed(words):
    return sum((word & 65535) << (16*i) for i,word in enumerate(words))


def _expected(grid):
    result=[]; mask=0
    for i,center in enumerate(grid):
        x,y=i%2,i//2; total=0
        for dx,dy,w in [(0,-1,-32768),(0,1,24576),(1,0,32767),(-1,0,-16384)]:
            xx,yy=x+dx,y+dy
            neighbor=grid[2*yy+xx] if 0<=xx<2 and 0<=yy<2 else center
            product=(center-neighbor)*w
            total += ((abs(product)+16384)//32768)*(-1 if product<0 else 1)
        mask |= int(not -32768<=total<=32767)<<i
        result.append(max(-32768,min(32767,total)))
    return _packed(result),mask


def _compile(verilator,rtl,support,out,top,bench,extra,env=None):
    obj=out/top
    sources=[rtl/f"tgpu_{stem}.sv" for stem in ("alu","decoder","graph_accum","compute_tile")]
    sources += [support/n for n in extra]
    args=[verilator,"--cc","--exe","--build","-j","2","-Wno-fatal",
          "--top-module",top,"--Mdir",obj,*sources,support/bench]
    log_path=out/f"compile_{top}.log"
    with log_path.open("w") as log:
        result=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,env=env)
    if result.returncode:
        detail=log_path.read_text(errors="replace")[-4000:]
        raise RuntimeError(f"{top} compiler exited with {result.returncode}. {log_path}\n{detail}")
    return obj/f"V{top}"


def run_compare(rtl,out,env=None):
    rtl=Path(rtl).resolve(); out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    support=Path(__file__).resolve().parent
    direct=_compile("verilator",rtl,support,out,"fabric4","bench.cpp",
                    ["tgpu_noc_router.sv","tgpu_sram.sv","fabric4.sv"],env)
    shared=_compile("verilator",rtl,support,out,"fabric_shared4","bench_shared.cpp",
                    ["tgpu_sram.sv","fabric_shared4.sv"],env)
    rng=random.Random(1709)
    grids=[[0]*4,[-32768,32767,32767,-32768],[1,-1,0,2]]
    grids += [[rng.randint(-32768,32767) for _ in range(4)] for _ in range(61)]
    direct_rows=subprocess.run([direct],input="".join(f"{_packed(g):x} 0\n" for g in grids),
                               text=True,check=True,stdout=subprocess.PIPE,timeout=60).stdout.splitlines()
    shared_rows=subprocess.run([shared],input="".join(f"{_packed(g):x}\n" for g in grids),
                               text=True,check=True,stdout=subprocess.PIPE,timeout=60).stdout.splitlines()
    if len(direct_rows)!=len(grids) or len(shared_rows)!=len(grids):
        raise RuntimeError("Incomplete fabric output")
    cases=[]
    for grid,drow,srow in zip(grids,direct_rows,shared_rows):
        dd,*dv=drow.split(); dsat,dinject,dhops,ddeliver,dblocked,dcycles=map(int,dv)
        sd,*sv=srow.split(); ssat,sreads,swrites,sbytes,scycles=map(int,sv)
        expected,sat=_expected(grid)
        if int(dd,16)!=expected or int(sd,16)!=expected or dsat!=sat or ssat!=sat:
            raise RuntimeError(f"Output mismatch for {grid}: {drow} / {srow}")
        if (dinject,dhops,ddeliver,dblocked)!=(8,8,8,0) or (sreads,swrites,sbytes)!=(12,8,40):
            raise RuntimeError("Unexpected transport counters")
        cases.append({"input":grid,"output_hex":f"{expected:016x}","direct_cycles":dcycles,
                      "shared_cycles":scycles,"direct_packets":ddeliver,
                      "direct_interconnect_bytes":ddeliver*4,
                      "shared_total_data_bytes":sbytes,"shared_neighbor_read_bytes":16,
                      "shared_reads":sreads,"shared_writes":swrites})
    dc={c["direct_cycles"] for c in cases};sc={c["shared_cycles"] for c in cases}
    if len(dc)!=1 or len(sc)!=1: raise RuntimeError("Data-dependent cycle count")
    dcy,scy=dc.pop(),sc.pop()
    report={"passed":True,"cases":len(cases),"pixels_compared":4*len(cases),
            "all_outputs_identical":True,"arithmetic":"identical STENCIL4 Q1.15",
            "direct":{"cycles_per_2x2_image":dcy,"neighbor_packets":8,"interconnect_bytes":32,
                      "shared_neighbor_reads":0,"shared_neighbor_bytes":0,
                      "implementation":"four real RTL routers, four local SRAMs, four compute tiles, serialized schedule"},
            "shared":{"cycles_per_2x2_image":scy,"shared_reads_total":12,"shared_writes_total":8,
                      "shared_data_bytes_total":40,"neighbor_read_bytes":16,
                      "implementation":"one single-ported RTL SRAM, four identical compute tiles"},
            "cycle_difference_shared_minus_direct":scy-dcy,
            "direct_cycle_reduction_percent":100.0*(scy-dcy)/scy,
            "topology_advantage_observed":dcy<scy,
            "interpretation":"A positive cycle difference favors direct neighbor routing. A nonpositive value means this serialized router schedule did not beat the shared-memory baseline.",
            "cases_file":"fabric_cases.json"}
    (out/"fabric_cases.json").write_text(json.dumps(cases,indent=2))
    (out/"fabric_comparison.json").write_text(json.dumps(report,indent=2))
    return report
