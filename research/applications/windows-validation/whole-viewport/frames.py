"""Read back two draws of Blender's ordinary 3D viewport in a private session."""

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import gpu
import numpy as np
from mathutils import Euler

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path(os.environ["THPU_VIEW_RUN"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
report = {"status": "STARTED", "blender": bpy.app.version_string, "os": sys.platform,
          "mode": "Workbench solid viewport", "frames": []}
state = {"phase": "setup", "start": time.monotonic(), "area": None, "handler": None,
         "previous": None, "draws": 0, "sampled_draw": 0, "first": None, "capture_index": 0}


def save():
    tmp = OUT / "frames.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT / "frames.json")


def fail(reason):
    state["phase"] = "finished"
    report.update(status="ERROR", error=reason)
    save()


def setup():
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    space = area.spaces.active
    space.shading.type = "SOLID"
    space.shading.light = "FLAT"
    space.shading.color_type = "OBJECT"
    space.shading.background_type = "VIEWPORT"
    space.shading.background_color = (0.025, 0.025, 0.025)
    space.shading.show_shadows = False
    space.shading.show_cavity = False
    space.overlay.show_overlays = False
    space.show_gizmo = False
    view = space.region_3d
    view.view_perspective = "ORTHO"
    view.view_rotation = Euler((1.12, 0.0, -0.27)).to_quaternion()
    view.view_distance = 10.0
    view.view_location = (0.0, 0.0, 0.0)
    bpy.context.preferences.view.show_splash = False
    scene = bpy.context.scene
    red = scene.objects.get("Cube")
    if red is None or red.type != "MESH":
        raise RuntimeError("Expected a fresh Blender factory scene.")
    red.color = (1.0, 0.018, 0.012, 1.0)
    red.scale = (1.15, 0.75, 1.2)
    red.location = (-0.75, -0.45, 0.05)
    blue = red.copy()
    blue.data = red.data
    scene.collection.objects.link(blue)
    blue.color = (0.014, 0.055, 1.0, 1.0)
    blue.scale = (1.0, 1.0, 0.8)
    blue.location = (0.95, 0.55, -0.2)
    state.update(phase="capture", area=area.as_pointer(), red=red, scene=scene)
    bpy.context.view_layer.update()
    state["handler"] = bpy.types.SpaceView3D.draw_handler_add(draw, (), "WINDOW", "POST_PIXEL")


def draw():
    try:
        if (state["phase"] != "capture" or bpy.context.area.as_pointer() != state["area"]
                or bpy.context.region.type != "WINDOW"):
            return
        p = gpu.platform
        report.update(renderer=p.renderer_get(), vendor=p.vendor_get(),
                      backend=p.backend_type_get(), version=p.version_get())
        if "provider" not in report:
            from provenance import provider
            report["provider"] = provider()
        region = bpy.context.region
        state["crop"] = (region.x, region.y, region.width, region.height)
        state["draws"] += 1
    except Exception:
        fail(traceback.format_exc())


def read_drawn_pixels():
    # Read presented pixels. POST_PIXEL can see a transparent overlay
    # framebuffer in Workbench even though the final viewport is visible.
    if sys.platform == "win32":
        from win_capture import screenshot
        report["capture"] = "Windows GDI viewport readback"
    else:
        from x11_capture import screenshot
        report["capture"] = "X11 client viewport readback"
    window = bpy.context.window_manager.windows[0]
    return screenshot(state["crop"], window_size=(window.width,window.height))

def accept(pixels):
    height, width = pixels.shape[:2]
    rgb = pixels.astype(np.int16)
    red_mask = (rgb[:,:,0] >= 175) & (rgb[:,:,1] <= 115) & (rgb[:,:,2] <= 115)
    blue_mask = (rgb[:,:,2] >= 175) & (rgb[:,:,0] <= 115) & (rgb[:,:,1] <= 115)
    red_count, blue_count = int(red_mask.sum()), int(blue_mask.sum())
    minimum = max(48, width * height // 500)
    if min(red_count, blue_count) < minimum:
        state["last_issue"] = f"Waiting for both meshes. Red pixels={red_count}, blue pixels={blue_count}"
        return
    if state["capture_index"] == 1:
        if state["first"].shape != pixels.shape:
            raise RuntimeError("Window size changed during capture.")
        changed = int((np.abs(state["first"].astype(np.int16)-rgb).max(axis=2) >= 16).sum())
        red_shift = int((state["first_red_mask"] != red_mask).sum())
        if min(changed, red_shift) < minimum:
            state["last_issue"] = f"Moved mesh still unconfirmed. Changed pixels={changed}, red mask shift={red_shift}."
            return  # Swap or scene updates may take several ticks.
        report.update(changed_pixels_ge16=changed, red_mask_shift_pixels=red_shift)
    name = f"view-{state['capture_index']}.ppm"
    body = pixels.tobytes()
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    (OUT / name).write_bytes(header + body)
    report["frames"].append({"file": name, "width": width, "height": height,
                             "sha256": hashlib.sha256(header + body).hexdigest(),
                             "red_pixels": red_count, "blue_pixels": blue_count})
    if state["capture_index"] == 0:
        state.update(first=pixels, first_red_mask=red_mask, capture_index=1, previous=None)
        state["red"].location = (-0.20, -1.10, 0.40)
        state["red"].rotation_euler = (0.24, -0.16, 0.65)
        bpy.context.view_layer.update()
    else:
        state["phase"] = "finished"
        report["status"] = "COMPLETE"
    save()


def tick():
    try:
        if state["phase"] == "setup":
            if bpy.app.background or bpy.app.version[:2] != (5, 2):
                raise RuntimeError("Interactive Blender 5.2.x required")
            setup()
        if state["phase"] == "capture":
            if time.monotonic()-state["start"] > 100:
                raise RuntimeError("Timed out waiting for stable live viewport draws. "
                                   + state.get("last_issue", ""))
            if state["draws"] > state["sampled_draw"]:
                state["sampled_draw"] = state["draws"]
                try:
                    pixels = read_drawn_pixels()
                except RuntimeError as exc:
                    if sys.platform != "win32":
                        raise
                    # Give the user time to bring this dedicated test window
                    # into view. Never accept an occluded frame.
                    state["last_issue"] = str(exc)
                    state["previous"] = None
                    for area in bpy.context.window_manager.windows[0].screen.areas:
                        if area.as_pointer() == state["area"]:
                            area.tag_redraw()
                    return 0.5
                digest = hashlib.sha256(pixels.tobytes()).hexdigest()
                if state["previous"] == digest:
                    accept(pixels)
                else:
                    state["previous"] = digest
            for window in bpy.context.window_manager.windows:
                for area in window.screen.areas:
                    if area.as_pointer() == state["area"]:
                        area.tag_redraw()
    except Exception:
        fail(traceback.format_exc())
    if state["phase"] == "finished":
        if state["handler"] is not None:
            bpy.types.SpaceView3D.draw_handler_remove(state["handler"], "WINDOW")
        bpy.ops.wm.quit_blender()
        return None
    return 0.20


bpy.context.preferences.view.show_splash = False
save()
bpy.app.timers.register(tick, first_interval=1.0)
