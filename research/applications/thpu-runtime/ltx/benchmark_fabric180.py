"""Compare the actual LTX GGML callback with deterministic packed data. No models."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(trials):
    return {key: statistics.median(sample for trial in trials for sample in trial[key])
            for key in ("warmed_graph_wall_ns", "warmed_callback_ns")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True, type=Path, help="built thpu-ltx-matrix-test")
    parser.add_argument("--out", required=True, type=Path, help="new report JSON file")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new evidence path")
    binary = args.bin.resolve(strict=True)
    results = []
    suites = []
    golden = {}
    fault_control = None
    with tempfile.TemporaryDirectory() as temp:
        for layout in (8, 180):
            owners = 144 if layout == 180 else 8
            env = {**os.environ, "LD_LIBRARY_PATH": str(binary.parent),
                   "THPU_FABRIC": str(layout), "THPU_WORKERS": "3",
                   "THPU_COMPACT_QMUL": "1", "THPU_LTX_ROUTE": "1"}
            env.pop("THPU_LTX_FAULT_TILE", None)
            cwd = Path(temp) / f"suite-{layout}"
            cwd.mkdir()
            subprocess.run([binary], cwd=cwd, env=env, stdout=subprocess.DEVNULL, check=True)
            cases = json.loads((cwd/"matrix-tests.json").read_text())
            if len(cases) != (7 if layout == 180 else 6):
                raise ValueError("Missing matrix cases")
            for case in cases:
                if case["owners"] != owners or case["active_owners"] != min(case["m"], owners):
                    raise ValueError("Wrong owner coverage in suite")
            suites.append({"layout":layout, "cases":cases})
        for workers in (1, 3):
            # Fresh processes in balanced order. Within each process warm up once,
            # audit once, then time 11 synchronous GGML graph evaluations.
            for layout in (8, 180, 180, 8):
                owners = 144 if layout == 180 else 8
                cwd = Path(temp) / str(len(results))
                cwd.mkdir()
                env.update(THPU_FABRIC=str(layout), THPU_WORKERS=str(workers))
                subprocess.run([binary,"--fabric-probe"], cwd=cwd, env=env, stdout=subprocess.DEVNULL, check=True)
                case, = json.loads((cwd/"matrix-tests.json").read_text())
                native, actual = sha(cwd/"native.f32"), sha(cwd/"actual.f32")
                if native != actual:
                    raise ValueError("The 257-row fixture differs from the pinned native GGML output")
                previous = golden.setdefault(workers, actual)
                if previous != actual:
                    raise ValueError("Output differs across tile layouts")
                if case["qmul"] != 394752 or case["owners"] != owners or case["workers"] != workers:
                    raise ValueError("Wrong work or worker configuration")
                events = [json.loads(line) for line in (cwd/case["trace"]).read_text().splitlines()]
                matrices = [e for e in events if e["type"] == "matrix"]
                if len(matrices) != 13 or len(case["warmed_graph_wall_ns"]) != 11:
                    raise ValueError("Incomplete timing recording")
                for idx, row in enumerate(matrices):
                    if row["profile"] != layout or row["workers"] != workers or row["call"] != idx + 1:
                        raise ValueError("Trace does not belong to this profile")
                    if len(row["tiles"]) != owners or sum(row["tiles"]) != 394752 or min(row["tiles"]) == 0:
                        raise ValueError("Trace does not cover every assigned row")
                    if layout == 180:
                        expected=[(144+2*i,145+2*i,8,8,1) for i in range(18)]
                        observed=[tuple(g[k] for k in ("dispatch_id","completion_id","dispatched","completed","published"))
                                  for g in row["groups"]]
                        if observed != expected or row["command_id"] != idx+1:
                            raise ValueError("Incomplete native controller receipt")
                if layout == 180:
                    if case["fault_tile"] != 143 or case["fault_changed"] != 6:
                        raise ValueError("Wrong fault ownership")
                    fault_control = {"owner":143,"rows":[255,256],"inputs":3,"changed":6,"outside_rows":0}
                cold = matrices[0]
                results.append({**case, "layout":layout, "output_bytes":(cwd/"actual.f32").stat().st_size,
                                "output_sha256":actual,"native_sha256":native,
                                "warmed_callback_ns":[row["elapsed_ns"] for row in matrices[1:-1]],
                                "packed_weight_buffer_bytes":cold["packed_weight_buffer_bytes"],
                                "packed_weight_bytes_copied":cold["packed_weight_bytes_copied"],
                                "quantized_activation_bytes_written":cold["quantized_activation_bytes_written"],
                                "output_bytes_written":cold["output_bytes_written"]})
                if layout == 180 and workers == 3:
                    command = cold
    report = {"test":"deterministic Q5_K LTX query projection, synthetic inputs, native CPU",
              "platform":platform.machine(), "cpu":next((l.split(":",1)[1].strip() for l in
                       Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name")), "unknown"),
              "binary_sha256":sha(binary), "native_library_sha256":sha(binary.parent/"libstable-diffusion.so"),
              "timing":"Graph wall includes GGML scheduling, native matrix callback and receipt logging. Callback includes activation quantization, dispatched products/reduction and publication; elapsed before receipt formatting. Warm command samples exclude setup, first audit, fault run and full model.",
              "bytes":"Packed weights referenced directly by the callback. Counts are input footprint, activation block writes and returned F32 bytes, not bus/cache/SIMD traffic.",
              "suites":suites, "comparison":results,"owner_fault":fault_control,
              "example_native_command":command,
              "medians":{f"{w}workers-{layout}layout":summarize([t for t in results if t["workers"]==w and t["layout"]==layout])
                         for w in (1,3) for layout in (8,180)}}
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x") as f:
        json.dump(report,f,indent=2); f.write("\n")
    print(json.dumps(report["medians"],indent=2))


if __name__ == "__main__":
    main()
