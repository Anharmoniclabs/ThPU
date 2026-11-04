"""Exercise the grouped rasterizer; optionally compare a real Blender camera render."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def check_receipt(stats, width, height):
    assert stats["mode"] == "grouped_tile_isa"
    assert len(stats["tiles"]) == stats["owners"]
    assert len(stats["groups"]) == 18
    if stats["owners"] == 144:
        for group in stats["groups"]:
            assert (group["dispatched"], group["completed"], group["published"]) == (8, 8, 1)
    assert stats["bin_index_bytes"] == 4 * stats["bin_references"]
    writes = sum(tile["color_writes"] for tile in stats["tiles"])
    assert stats["framebuffer_write_bytes"] == 8 * (width * height + writes)
    for tile in stats["tiles"]:
        assert tile["completed"] == tile["edge_qmuls"] + tile["shade_qmuls"]


def compare(rgba, depth, expected):
    np.testing.assert_array_equal(rgba, expected[0])
    np.testing.assert_array_equal(depth.view(np.uint32), expected[1].view(np.uint32))


def summarize(stats):
    receipt = {key:value for key,value in stats.items() if key not in ("tiles","groups")}
    receipt["owner_completions"] = [t["completed"] for t in stats["tiles"]]
    receipt["tile_totals"] = {field:sum(t[field] for t in stats["tiles"]) for field in stats["tiles"][0]}
    if "groups" in stats:
        receipt["group_dispatches"] = [g["dispatched"] for g in stats["groups"]]
        receipt["group_completions"] = [g["completed"] for g in stats["groups"]]
        receipt["group_publications"] = [g["published"] for g in stats["groups"]]
    return receipt


def fixtures():
    from thpu_raster_api import render
    corners = [[-1,-1,.75,1], [1,-1,.75,1], [1,1,.75,1], [-1,1,.75,1]]
    faces = [[0,1,2], [0,2,3]]
    colors = [[1,.5,.25]] * 2
    rows = []
    for width, height in [(1,1), (3,7), (17,13), (97,73)]:
        v1 = render(corners, faces, colors, width, height)
        for owners in (4, 8, 144):
            rgba, z, stats = render(corners, faces, colors, width, height, owners=owners)
            compare(rgba, z, v1)
            check_receipt(stats, width, height)
            assert sum(t["color_writes"] for t in stats["tiles"]) == width * height
            rows.append({"size":[width,height], "owners":owners,
                         "regions_with_color":sum(t["color_writes"] > 0 for t in stats["tiles"])})
    w, h = 97, 73
    v1 = render(corners, faces, colors, w, h)
    faulted, z, _ = render(corners, faces, colors, w, h, owners=144, perturb_tile=143)
    yy, xx = np.indices((h,w))
    region = (12 * xx // w + 12 * (12 * yy // h)) == 143
    np.testing.assert_array_equal(np.any(faulted != v1[0], axis=2), region)
    np.testing.assert_array_equal(z.view(np.uint32), v1[1].view(np.uint32))
    # Two equal-depth, clipped triangles with distinct materials: the first must win.
    v = corners + [[-1.5,-1,.1,1], [1.25,-.75,.1,1], [0,1.5,.1,1]]
    tri = faces + [[4,5,6]] * 2
    rgb = np.asarray(colors + [[1,1,1], [1,0,0]])
    texture = np.array([[[0,1,0],[0,0,1]],[[0,1,1],[1,0,1]]], dtype=np.float32)
    uv = np.tile([[[-.4,1.2],[1.3,-.6],[.5,.8]]], (4,1,1))
    earlier = None
    for order in (np.array([0,1,2,3]), np.array([0,1,3,2])):
        params = dict(textures=[texture], uv=uv[order], texture_indices=np.array([-1,-1,0,-1])[order])
        args = (v, np.asarray(tri)[order], rgb[order], w, h)
        base = render(*args, **params)
        rgba, z, stats = render(*args, **params, owners=144)
        compare(rgba, z, base)
        check_receipt(stats, w, h)
        if earlier is not None:
            assert np.any(rgba != earlier), "Equal-depth draw order was lost"
        earlier = rgba
    for owners in (4, 8, 144):
        rgba, z, stats = render([], [], [], 17, 13, owners=owners)
        compare(rgba, z, render([], [], [], 17, 13))
        check_receipt(stats, 17, 13)
    return {"status":"PASS", "cases":rows, "fault_owner":143,
            "changed_pixels":int(np.sum(region)), "outside_changes":0,
            "legacy_rgba_depth_match":True, "empty_and_equal_depth_texture_orders_match":True}


def camera(out, trials):
    import bpy
    sys.path.insert(0, str(HERE.parent / "blender"))
    import thpu_engine as engine
    engine.register()
    scene = bpy.context.scene
    scene.render.engine = engine.ENGINE_ID
    graph = bpy.context.evaluated_depsgraph_get()
    cam = scene.camera.evaluated_get(graph)
    settings = scene.render
    w = settings.resolution_x * settings.resolution_percentage // 100
    h = settings.resolution_y * settings.resolution_percentage // 100
    projection = cam.calc_matrix_camera(graph, x=w, y=h, scale_x=settings.pixel_aspect_x,
                                        scale_y=settings.pixel_aspect_y)
    mvp = projection @ cam.matrix_world.normalized().inverted()
    v, t, rgb, lights, projection_stats, tex, _ = engine.scene_arrays(graph, np.asarray(mvp, np.float32))
    draw = engine.backend().render
    expected = draw(v, t, rgb, w, h, light=lights, **tex)
    variants = {"legacy4":{}}
    for workers in (1,3):
        for owners in (4,8,144):
            variants[f"group{owners}_w{workers}"] = {"owners":owners, "workers":workers}
    native_ns = {name:[] for name in variants}
    summaries = {}
    rng = random.Random(180)
    for workers in (1,3):
        sequence = [name for name,cfg in variants.items() if cfg.get("workers",1) == workers]
        for rep in range(trials + 1):
            rng.shuffle(sequence)
            for name in sequence:
                start = time.perf_counter_ns()
                rgba, z, stats = draw(v, t, rgb, w, h, light=lights, **tex, **variants[name])
                ns = time.perf_counter_ns() - start
                if rep:
                    native_ns[name].append(ns)
                compare(rgba, z, expected)
                if variants[name]:
                    check_receipt(stats, w, h)
                if not rep:
                    summaries[name] = summarize(stats)
    os.environ["THPU_FRAME_HASH"] = "1"
    frames = {}
    for mode in ("classic", "180"):
        # Check both the default startup path and actual Blender layout selector.
        os.environ["THPU_FABRIC"] = "classic"
        scene.thpu_fabric_layout = "INHERIT" if mode == "classic" else mode
        os.environ["THPU_WORKERS"] = "3"
        settings.image_settings.file_format = "PNG"
        settings.filepath = str(out / (mode + ".png"))
        start = time.perf_counter_ns()
        bpy.ops.render.render(write_still=True)
        ns = time.perf_counter_ns() - start
        rec = engine.LAST_FRAME
        assert rec["kind"] == "final" and rec["rgba_sha256"] == sha(expected[0].tobytes())
        assert rec["native"]["mode"] == ("four_tile_isa" if mode == "classic" else "grouped_tile_isa")
        frames[mode] = {"bpy_render_and_png_ns":ns, "rgba_sha256":rec["rgba_sha256"],
                        "native_mode":rec["native"]["mode"]}
    save(out / "camera.json", {"status":"PASS","blender":bpy.app.version_string,
         "platform":platform.system() + " " + platform.machine(),
         "scene_sha256":sha(Path(bpy.data.filepath).read_bytes()),
         "size":[w,h], "triangles":len(t), "projection":projection_stats, "frames":frames,
         "depth_f32_sha256":sha(expected[1].tobytes()), "rgba_depth_bit_identical":True,
         "timing_scope":"Raster API through RGBA/depth arrays and counters; excludes scene extraction, projection and file export.",
         "timing_order":"Seed 180, shuffled layouts within fixed 1- and 3-worker cohorts; one warmup per variant",
         "raster_ns":native_ns, "raster_median_ms":{k:float(np.median(v))/1e6 for k,v in native_ns.items()},
         "metrics_scope":"bin_index_bytes counts uint32 references in bins; framebuffer_write_bytes counts RGBA8 + f32 depth clears and winning writes, no physical bus measurement",
         "native_receipts":summaries})


def main():
    inside = "--" in sys.argv and "--inside-blender" in sys.argv[sys.argv.index("--")+1:]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--inside-blender", action="store_true", help=argparse.SUPPRESS)
    opts = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if inside else None)
    out = opts.out.resolve()
    if opts.trials < 1:
        parser.error("--trials must be positive")
    if opts.inside_blender:
        camera(out, opts.trials)
        return
    if any((opts.blender, opts.scene, opts.golden)) and not all((opts.blender, opts.scene, opts.golden)):
        parser.error("supply --blender, --scene, and --golden together for camera verification")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "fixtures.json", fixtures())
    if opts.blender:
        subprocess.run([opts.blender, "--background", "--factory-startup", "--disable-autoexec",
                        opts.scene.resolve(), "--python-exit-code", "1", "--python", Path(__file__),
                        "--", "--inside-blender", "--out", out, "--trials", str(opts.trials)], check=True)
        def decode(path):
            return subprocess.check_output(["ffmpeg","-v","error","-i",path,"-frames:v","1",
                                            "-f","rawvideo","-pix_fmt","rgb24","-threads","1","-"])
        reference = decode(opts.golden.resolve())
        for mode in ("classic","180"):
            assert decode(out / (mode + ".png")) == reference, f"{mode} differs from archived image"
        save(out / "png.json", {"status":"PASS", "reference_name":opts.golden.name,
             "decoded_rgb_pixels":len(reference)//3, "different_pixels":0,
             "decoded_rgb_sha256":sha(reference)})
    print("PASS: grouped raster verification in", out)


if __name__ == "__main__":
    main()
