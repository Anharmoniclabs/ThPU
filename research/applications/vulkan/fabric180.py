"""Build a process-local functional-ISA Vulkan ICD and verify its two layouts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="Fresh build and result directory")
    ap.add_argument("--vk-include", type=Path, default=Path("/usr/include"))
    args = ap.parse_args()
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=False)
    gfx = HERE.parent / "thpu-runtime/gfx/src"
    shared = HERE.parent / "thpu-runtime/fabric180"
    icd, client, manifest = work / "libthpu_vk180.so", work / "draw", work / "thpu180.json"
    flags = ["g++", "-O2", "-std=c++17", "-I", args.vk_include]
    subprocess.run([*flags, "-DTHPU_VK180", "-pthread", "-fPIC", "-shared", "-Wl,-Bsymbolic",
                    "-I", HERE/"fabric", "-I", HERE/"tiles", "-I", HERE/"shader", "-I", gfx, "-I", shared,
                    HERE/"front/icd.cpp", HERE/"shader/lower.cpp", HERE/"tiles/thpu_raster.cpp",
                    gfx/"isa.cpp", "-o", icd], check=True)
    subprocess.run([*flags, HERE/"client/draw.cpp", "-l:libvulkan.so.1", "-o", client], check=True)
    manifest.write_text(json.dumps({"file_format_version": "1.0.0",
                                    "ICD": {"api_version": "1.0.0", "library_path": str(icd)}}))
    env = dict(os.environ, VK_DRIVER_FILES=str(manifest), VK_ICD_FILENAMES=str(manifest))
    for name in ("VK_ADD_DRIVER_FILES", "THPU_FABRIC_UIO", "THPU_TILE_MAP"):
        env.pop(name, None)
    report = []
    for layout in ("4", "180"):
        for shader, baseline in (("triangle", "thpu_0.rgba"), ("triangle_alt", "thpu_alt.rgba"),
                                 ("unsupported", None)):
            raw = work / f"{layout}-{shader}.rgba"
            args = [client, HERE/"shader/triangle.vert.spv", HERE/f"shader/{shader}.frag.spv", raw]
            if baseline is None: args.append("--expect-reject")
            run = subprocess.run(args, env=dict(env, THPU_VK_LAYOUT=layout), text=True, capture_output=True)
            (work / f"{layout}-{shader}.stderr").write_text(run.stderr)
            if run.returncode: raise RuntimeError(f"{layout}-{shader}: {run.stderr[-2000:]}")
            result = json.loads(run.stdout.strip())
            traces = [json.loads(line[11:]) for line in run.stderr.splitlines() if line.startswith("THPU_TRACE ")]
            if baseline is None:
                assert result["rejected"] and not traces and not raw.exists()
            else:
                pixels = raw.read_bytes()
                assert len(pixels) == result["width"] * result["height"] * 4
                assert pixels == (HERE/"evidence"/baseline).read_bytes()
                assert len(traces) == result["draw_calls"] == 1
                draw = traces[0]
                assert draw["transport"] == "functional-isa-" + layout
                lanes = draw["tiles"]
                assert len(lanes) == (144 if layout == "180" else 4)
                result["rgba_sha256"] = hashlib.sha256(pixels).hexdigest()
                result["active_owners"] = sum(t["edge_qmuls"] + t["shade_qmuls"] > 0 for t in lanes)
                result["qmuls"] = sum(t["edge_qmuls"] + t["shade_qmuls"] for t in lanes)
                if layout == "180":
                    assert len(draw["groups"]) == 18 and all(
                        (g["dispatch_id"],g["completion_id"],g["dispatched"],g["completed"],g["published"])
                        == (144+2*i,145+2*i,8,8,1) for i,g in enumerate(draw["groups"]))
                    assert all(t["id"]==i and t["edge_qmuls"]+t["shade_qmuls"]==t["completed"]
                               for i,t in enumerate(lanes))
                    result["bin_entries"] = draw["bin_entries"]
                    result["published_groups"] = sum(g["published"] for g in draw["groups"])
                    result["framebuffer_copy_bytes"] = draw["framebuffer_copy_bytes"]
                    result["unpacked_vertex_bytes"] = draw["unpacked_vertex_bytes"]
            report.append({"layout": layout, "shader": shader, **result})
    (work/"report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))
    print("Verified; set VK_DRIVER_FILES to", manifest, "and THPU_VK_LAYOUT=180 to use this ICD.")


if __name__ == "__main__":
    main()
