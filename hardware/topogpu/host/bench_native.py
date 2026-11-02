"""Measure Python-to-native boundary overhead, not GPU architecture performance."""
import json
import random
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from host.driver import TgpuTile, WireInputs
from tgpu_reference import OPS, encode

rng=random.Random(1708)
n=12000
inputs=[
    WireInputs(instruction=encode(OPS["QADD"]),
               a=rng.randrange(-32768,32768),
               b=rng.randrange(-32768,32768))
    for _ in range(n)
]
with TgpuTile() as tile:
    start=time.perf_counter()
    serial=[tile.step(w) for w in inputs]
    serial_sec=time.perf_counter()-start
    tile.reset()
    start=time.perf_counter()
    batched=tile.step_many(inputs)
    batch_sec=time.perf_counter()-start
    if batched!=serial:
        raise RuntimeError("Native batching changed RTL outputs")
report={
    "benchmark":"python_ffi_vs_batched_c_api",
    "hardware_claim":False,
    "operator":"QADD",
    "ops":n,
    "single_call_seconds":serial_sec,
    "batch_call_seconds":batch_sec,
    "speedup_python_api_only":serial_sec/batch_sec,
    "all_results_identical":True,
    "warning":"This measures Python/ctypes overhead and RTL software simulation; not real GPU performance.",
}
folder=ROOT/"build"
folder.mkdir(exist_ok=True)
(folder/"host_batch_bench.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report,indent=2))
