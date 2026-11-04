"""Interactive two-pose check in a fresh Blender GUI process, with OS pixel readback."""

import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time
import traceback
import zlib

import bpy
import gpu
from mathutils import Euler
import numpy as np


QA = Path(__file__).resolve().parent
sys.path[:0] = [str(QA.parent), str(QA)]
import thpu_engine

if sys.platform == "win32":
    from win_capture import screenshot
else:
    from x11_capture import screenshot

OUT = Path(os.environ["THPU_SMOKE_OUT"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
report = {"status": "STARTED", "blender": bpy.app.version_string, "os": sys.platform,
          "kind": "custom RENDERED interactive viewport", "frames": []}
state = {"start": time.monotonic(), "area": None, "previous": None, "samples": 0,
         "sampled": 0, "first": None, "first_red": None, "last_issue": ""}


def write_report():
    temp = OUT / "viewport.tmp"
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    temp.replace(OUT / "viewport.json")


def write_png(path, pixels):
    def chunk(key, payload):
        return (struct.pack(">I", len(payload)) + key + payload +
                struct.pack(">I", zlib.crc32(key + payload)))
    height, width, _ = pixels.shape
    scanlines = b"".join(b"\x00" + row.tobytes() for row in pixels)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" +
                     chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
                     chunk(b"IDAT", zlib.compress(scanlines, 6)) + chunk(b"IEND", b""))


def draw_record():
    if bpy.context.area.as_pointer() != state["area"].as_pointer():
        return
    region = bpy.context.region
    state["crop"] = (region.x, region.y, region.width, region.height)
    state["samples"] += 1
    report["presentation"] = {"renderer": gpu.platform.renderer_get(),
                              "backend": gpu.platform.backend_type_get(),
                              "version": gpu.platform.version_get()}


def setup():
    if bpy.app.background:
        raise RuntimeError("This probe requires the visible GUI; omit --background.")
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    space = area.spaces.active
    scene = bpy.context.scene
    red = scene.objects.get("Cube")
    if red is None:
        raise RuntimeError("Expected a separate --factory-startup Blender instance.")
    # Ensure the normal project() code actually multiplies non-unit inputs.
    for vertex in red.data.vertices:
        vertex.co.x *= 1.125
    red.data.update()
    red.data.materials.clear()
    blue = red.copy()
    blue.data = red.data.copy()
    scene.collection.objects.link(blue)
    for obj, name, rgb in [(red, "ThPU red", (1.0,.01,.01)), (blue, "ThPU blue", (.01,.02,1.0))]:
        obj.name = name
        obj.color = (*rgb, 1.)
        material = bpy.data.materials.new(name)
        material.diffuse_color = (*rgb, 1.)
        material.use_nodes = True
        principled = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
        if principled is not None:
            principled.inputs["Base Color"].default_value = (*rgb, 1.)
        obj.data.materials.append(material)
    red.location = (-.75,-.45,.05)
    red.scale = (1.15,.75,1.2)
    blue.location = (.95,.55,-.2)
    blue.scale = (1.,1.,.8)
    view = space.region_3d
    view.view_perspective = "ORTHO"
    view.view_rotation = Euler((1.12,0.,-.27)).to_quaternion()
    view.view_distance = 10.
    view.view_location = (0.,0.,0.)
    scene.view_settings.view_transform = "Standard"
    space.overlay.show_overlays = False
    space.show_gizmo = False
    thpu_engine.register()
    scene.render.engine = "THPU_RASTER"
    scene.thpu_view_limit = 0
    space.shading.type = "RENDERED"
    if scene.render.engine != "THPU_RASTER" or space.shading.type != "RENDERED":
        raise RuntimeError("The custom engine could not be selected for the viewport.")
    state.update(area=area, window=window, scene=scene, red=red)
    state["handler"] = bpy.types.SpaceView3D.draw_handler_add(draw_record, (), "WINDOW", "POST_PIXEL")
    bpy.context.view_layer.update()
    area.tag_redraw()


def accept(pixels):
    red = pixels[:,:,0].astype("i2")
    blue = pixels[:,:,2].astype("i2")
    green = pixels[:,:,1].astype("i2")
    red_mask = (red > 100) & (red-green > 60) & (red-blue > 60)
    blue_mask = (blue > 100) & (blue-green > 60) & (blue-red > 60)
    minimum = max(50, pixels.shape[0]*pixels.shape[1]//500)
    counts = [int(red_mask.sum()), int(blue_mask.sum())]
    if min(counts) < minimum:
        state["last_issue"] = f"Waiting for both rendered materials: {counts}"
        return False
    idx = len(report["frames"])
    if idx == 1:
        changed = int((abs(state["first"].astype("i2") - pixels.astype("i2")).max(axis=2) >= 16).sum())
        red_shift = int((red_mask != state["first_red"]).sum())
        if min(changed, red_shift) < minimum:
            state["last_issue"] = f"Waiting for a new rendered pose: {changed} / {red_shift}"
            return False
        report.update(changed_pixels_ge16=changed, red_mask_shift_pixels=red_shift)
    if idx == 2:
        expected = state["second"]
        altered = (abs(expected.astype("i2") - pixels.astype("i2")).max(axis=2) >= 16)
        height, width = altered.shape
        # Readback is top-down. Tile zero owns the upper-left quadrant.
        expected_tile = np.zeros_like(altered)
        expected_tile[:(height+1)//2, :(width+1)//2] = True
        changed = int((altered & expected_tile).sum())
        outside = int((altered & ~expected_tile).sum())
        if changed < 50:
            state["last_issue"] = f"Waiting for controlled tile pixel perturbation: {changed}"
            return False
        if outside > 8:
            raise RuntimeError(f"Perturbation changed {outside} pixels outside tile zero.")
        report.update(same_pose_perturbed_pixels_ge16=changed, perturb_pixels_outside_tile=outside)
    if idx == 3:
        if not np.array_equal(state["second"], pixels):
            state["last_issue"] = "Waiting for restoration of the exact pixels from pose B."
            return False
        report["restored_pixels_match_pose_b"] = True
    name = f"viewport-{idx}.png"
    write_png(OUT / name, pixels)
    stats = dict(thpu_engine.LAST_FRAME)
    if not stats or stats.get("kind") != "viewport" or stats.get("triangles", 0) < 24:
        raise RuntimeError("No tile renderer statistics recorded for the displayed frame.")
    tiles = stats["native"]["tiles"]
    if len(tiles) != 4 or any(t["edge_qmuls"] <= 0 or t["shade_qmuls"] <= 0 for t in tiles):
        raise RuntimeError("The displayed scene did not exercise real coverage and shading on all four tiles.")
    report["frames"].append({"file": name, "width": pixels.shape[1], "height": pixels.shape[0],
                             "background_pixel_100_100": pixels[100,100].tolist(),
                             "rgb_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
                             "red_pixels": counts[0], "blue_pixels": counts[1], "render_stats": stats})
    if idx == 0:
        state.update(first=pixels, first_red=red_mask, previous=None)
        state["red"].location = (-.20,-1.10,.40)
        state["red"].rotation_euler = (.24,-.16,.65)
        bpy.context.view_layer.update()
    if idx == 1:
        state.update(second=pixels, previous=None)
        state["scene"].thpu_perturb_tile = 0
        bpy.context.view_layer.update()
    if idx == 2:
        state.update(previous=None)
        state["scene"].thpu_perturb_tile = -1
        bpy.context.view_layer.update()
    write_report()
    return idx == 3


def tick():
    try:
        if state["area"] is None:
            setup()
        if time.monotonic()-state["start"] > 65:
            raise RuntimeError("Timed out checking the displayed frames. " + state["last_issue"])
        area = state["area"]
        if state["samples"] > state["sampled"]:
            state["sampled"] = state["samples"]
            win = state["window"]
            try:
                pixels = screenshot(state["crop"], window_size=(win.width, win.height))
            except RuntimeError as exc:
                state["last_issue"] = str(exc)
                area.tag_redraw()
                return .35
            digest = hashlib.sha256(pixels.tobytes()).hexdigest()
            if os.environ.get("THPU_SMOKE_DIAGNOSTIC") and state["samples"] % 8 <= 2:
                write_png(OUT / "debug.png", pixels)
                print("probe", state["samples"], state["last_issue"], thpu_engine.LAST_FRAME, flush=True)
            if state["previous"] == digest and accept(pixels):
                report.update(status="PASS", scene_engine=state["scene"].render.engine,
                              shading=area.spaces.active.shading.type, capture="OS viewport client pixels")
                write_report()
                bpy.ops.wm.quit_blender()
                return None
            state["previous"] = digest
        area.tag_redraw()
        return .35
    except Exception:
        report.update(status="ERROR", error=traceback.format_exc())
        write_report()
        bpy.ops.wm.quit_blender()
        return None


os.environ["THPU_FRAME_HASH"] = "1"
bpy.context.preferences.view.show_splash = False
write_report()
bpy.app.timers.register(tick, first_interval=1.)
