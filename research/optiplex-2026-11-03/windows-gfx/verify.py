"""Verify functional topology, Windows tile rasterization, and tile remapping.

Run after build.py: python -B verify.py
References are the preserved Linux RTL-backed raster outputs, not generated
by the Windows implementation. This does not run a Windows Vulkan ICD.
"""
import ctypes as C
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from gfx import ROOT, Raster, Stats, Vertex, save_png

SOURCE = ROOT.parents[2]
EVIDENCE = SOURCE / "research/applications/vulkan/evidence"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def topology_check():
    sys.path.insert(0, str(SOURCE / "hardware/topogpu"))
    from host.fabric import Topology
    cases = 0
    for w, h in ((1, 1), (1, 7), (7, 1), (3, 5), (8, 8)):
        for wrap in (False, True):
            topo = Topology(w, h, torus=wrap)
            # Independently enumerate legal grid edges, then BFS shortest paths.
            edges = {}
            for n in range(w*h):
                x, y = n % w, n // w
                adjacent = []
                for xx, yy in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                    if wrap:
                        adjacent.append((yy % h)*w + xx % w)
                    elif 0 <= xx < w and 0 <= yy < h:
                        adjacent.append(yy*w + xx)
                edges[n] = set(adjacent)
                require(set(topo.neighbors(n).values()) == edges[n], "Incorrect neighbors")
            for start in range(w*h):
                distance, pending = {start: 0}, deque([start])
                while pending:
                    node = pending.popleft()
                    for other in edges[node]:
                        if other not in distance:
                            distance[other] = distance[node] + 1
                            pending.append(other)
                for target in range(w*h):
                    path = topo.route(start, target)
                    require(path[0] == start and path[-1] == target, "Route endpoints")
                    require(len(path)-1 == distance[target], "Route is not shortest")
                    require(all(b in edges[a] for a, b in zip(path, path[1:])), "Non-neighbor hop")
                    cases += 1
    return {"status": "PASS", "paths_checked": cases,
            "example_8x8_torus_0_to_63": Topology(8, 8).route(0, 63),
            "scope": "Functional route descriptors; no RTL or packet transport executed"}


def invalid_draws(raster):
    checks = []
    for name, mapping, gains, vertices in (
        ("duplicate_tile", (0, 0, 2, 3), (1, 1, 1), []),
        ("gain_out_of_range", (0, 1, 2, 3), (2, 1, 1), []),
        ("nontriangle_count", (0, 1, 2, 3), (1, 1, 1), [(0, 0, 1, 1, 1)]),
    ):
        buffer = (C.c_uint8 * 16)(*([0xA5]*16))
        stats = Stats()
        C.memset(C.byref(stats), 0x5A, C.sizeof(stats))
        before = bytes(stats)
        packed = (Vertex * len(vertices))(*(Vertex(*v) for v in vertices))
        rc = raster.lib.thpu_draw_rgba8(buffer, 2, 2, packed, len(vertices),
            (C.c_float * 3)(*gains), (C.c_uint8 * 4)(*mapping), C.byref(stats))
        require(rc != 0 and bytes(buffer) == bytes([0xA5]*16) and bytes(stats) == before,
                "Invalid draw committed output: " + name)
        checks.append(name)
    # The software endpoint refuses a physical UIO selection. Verify no fallback.
    code = "from gfx import Raster; Raster().draw()"
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT,
        env={**os.environ, "THPU_FABRIC_UIO": "unavailable-test-device"},
        capture_output=True, text=True, timeout=20)
    require(result.returncode != 0 and "could not create four-tile fabric" in result.stderr,
            "Unavailable backend unexpectedly produced a frame")
    checks.append("unavailable_backend_rejected")
    return checks


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = ROOT / "runs" / stamp
    out.mkdir(parents=True)
    report = {"status": "RUNNING", "created_utc": stamp,
              "backend": "CPU functional ThPU ISA, four sequential addressed endpoints",
              "scope": "Windows C ABI rasterizer and functional topology; no physical GPU/FPGA/SSD execution"}
    try:
        report["topology"] = topology_check()
        raster = Raster()
        report["dll_sha256"] = hashlib.sha256(raster.library.read_bytes()).hexdigest()
        archived = json.loads((EVIDENCE / "report.json").read_text(encoding="utf-8"))
        refs = [("normal", (.75, .5, .875), "thpu_0.rgba", archived["runs"][0]["rgba_sha256"],
                 archived["runs"][0]["tiles"]),
                ("alternate", (.25, .75, .5), "thpu_alt.rgba", archived["alternate_shader"]["rgba_sha256"],
                 archived["alternate_shader"]["tiles"])]
        images, trials = {}, []
        for label, gains, name, expected_hash, logical_stats in refs:
            reference = (EVIDENCE / name).read_bytes()
            require(hashlib.sha256(reference).hexdigest() == expected_hash, "Archived reference hash mismatch")
            for mapping in itertools.permutations(range(4)):
                start = time.perf_counter()
                pixels, stats = raster.draw(mapping=mapping, gain=gains)
                elapsed = time.perf_counter() - start
                require(pixels == reference, "Raster/reference mismatch: " + str((label, mapping)))
                for quadrant, tile in enumerate(mapping):
                    require(stats[tile] == logical_stats[quadrant], "Work did not follow tile assignment")
                trials.append({"gain": label, "map": mapping, "seconds": elapsed,
                               "rgba_sha256": expected_hash, "tiles": stats})
                if mapping == (0, 1, 2, 3):
                    images[label] = pixels
                    (out / (label + ".rgba")).write_bytes(pixels)
                    save_png(out / (label + ".png"), pixels, 64, 64)
        changed = sum(images["normal"][i:i+4] != images["alternate"][i:i+4]
                      for i in range(0, len(images["normal"]), 4))
        require(changed > 0, "Gain changes did not affect returned pixels")
        report.update(status="PASS", width=64, height=64, triangles=7,
            mapping_trials=len(trials), reference="Archived Linux RTL-backed raster bytes; both SHA-256 verified",
            changed_pixels_with_alternate_gain=changed, negative_checks=invalid_draws(raster), trials=trials)
        print("PASS:", report["topology"]["paths_checked"], "functional routes,", len(trials),
              "raster remaps,", changed, "pixels changed by alternate gains")
    except Exception as error:
        report.update(status="FAIL", error=str(error))
        raise
    finally:
        target = out / "report.json"
        target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (ROOT / "latest.json").write_text(json.dumps({"run": out.relative_to(ROOT).as_posix(), "status": report["status"]}) + "\n",
                                         encoding="utf-8")
        print(target)


if __name__ == "__main__":
    main()
