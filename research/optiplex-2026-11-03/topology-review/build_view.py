"""Generate a standalone source-derived ThPU architecture visualization."""
import csv
import hashlib
import itertools
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SOURCE = ROOT.parents[2]
sys.path.insert(0, str(SOURCE / "hardware/topogpu"))
from host.fabric import Topology


def read(relative):
    return json.loads((PROJECT / relative).read_text(encoding="utf-8"))


def main():
    latest = read("windows-gfx/latest.json")
    run = (PROJECT / "windows-gfx" / latest["run"]).resolve()
    graphics = json.loads((run / "report.json").read_text())
    blender = json.loads((run / "blender-report.json").read_text())
    mesh_path = "research/evidence/routing-rope/evidence/mesh/mesh_summary.json"
    mesh = json.loads((SOURCE / mesh_path).read_text())
    cases = json.loads((SOURCE / mesh_path.replace("summary", "cases")).read_text())
    assert len(cases) == 320
    for i in range(64):
        group = [r for r in cases if r["case"] == i]
        assert len(group) == 5
        assert len({(r["output"], r["sat_mask"]) for r in group}) == 1
    profiles = SOURCE / "research/green-gram/benchmarks/profiles"
    with (profiles / "profile_timing.csv").open(newline="") as f:
        timing = list(csv.DictReader(f))
    solver = []
    for k in (128, 256, 512):
        med = {b: statistics.median(float(r["median_actual_total1_ms"]) for r in timing
               if r["vertices"] == "1024" and r["defects"] == str(k) and r["backend"] == b)
               for b in ("green", "sparse_lu")}
        solver.append({"vertices": 1024, "defects": k, "setup_plus_one_batch_ms": med})
    sources = ["hardware/topogpu/host/fabric.py", "hardware/topogpu/host/demo.py",
               "research/applications/openarena/emulator/isa.cpp",
               "research/applications/vulkan/tiles/thpu_raster.cpp",
               "research/source/next_ab/mesh/matched_mesh.sv",
               "research/source/next_test/src/fabric/tgpu_noc_router.sv",
               "research/source/next_test/src/fabric/tgpu_sram.sv", mesh_path]
    torus, planar = Topology(8, 8), Topology(8, 8, torus=False)
    edges = sorted({tuple(sorted((n, v))) for n in range(64) for v in torus.neighbors(n).values()})
    assert len(edges) == 128
    routes = {label: [[topo.route(a, b) for b in range(64)] for a in range(64)]
              for label, topo in (("torus", torus), ("mesh", planar))}
    assert routes["torus"][0][63] == [0, 7, 63]
    data = {
        "neighbors": [torus.neighbors(n) for n in range(64)], "edges": edges,
        "routes": routes, "schedules": mesh["schedule_per_image"],
        "graphics": {"trials": graphics["mapping_trials"], "paths": graphics["topology"]["paths_checked"],
                     "current_map": blender["frames"][0]["map"],
                     "logical_stats": next(t["tiles"] for t in graphics["trials"]
                         if t["gain"] == "normal" and t["map"] == [0, 1, 2, 3]),
                     "blender_rgb_delta": max(f["render_rgb_max_delta"] for f in blender["frames"])},
        "matrix_ratios": [r["thpu_over_numpy_time_ratio"] for r in read("metrics/matrix-benchmark.json")["results"]],
        "solver": solver,
        "source_hashes": {p: hashlib.sha256((SOURCE / p).read_bytes()).hexdigest() for p in sources},
        "scope": "Logical structures from source, not a physical die photograph or placed-and-routed layout",
    }
    (ROOT / "evidence.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    template = (ROOT / "view.template.html").read_text(encoding="utf-8")
    (ROOT / "ThPU-structure.html").write_text(template.replace("__EVIDENCE__", json.dumps(data)), encoding="utf-8")
    print(ROOT / "ThPU-structure.html")


if __name__ == "__main__":
    main()
