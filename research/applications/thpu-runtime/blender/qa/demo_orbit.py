"""Exercise the saved 20k-triangle demo in a dedicated Blender 5.2 GUI.

Register thpu_engine before loading demo/thpu-lab-demo.blend and run this
script after loading the file. Set THPU_SMOKE_OUT to a fresh output folder.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import bpy
import numpy as np
from mathutils import Euler

QA = Path(__file__).resolve().parent
sys.path[:0] = [str(QA.parent), str(QA)]
import thpu_engine
if sys.platform == "win32":
    from win_capture import screenshot
else:
    from x11_capture import screenshot

OUT = Path(os.environ["THPU_SMOKE_OUT"])
OUT.mkdir(parents=True, exist_ok=True)
os.environ["THPU_FRAME_HASH"] = "1"
report = {"status": "STARTED", "blender": bpy.app.version_string, "os": sys.platform, "poses": []}
state = {"start": time.monotonic(), "area": None, "previous": None}


def save():
    (OUT/"orbit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")


def tick():
    try:
        win = bpy.context.window_manager.windows[0]
        scene = bpy.context.scene
        if state["area"] is None:
            area = next(x for x in win.screen.areas if x.type == "VIEW_3D")
            space = area.spaces.active
            if scene.render.engine != "THPU_RASTER":
                raise RuntimeError(f"Saved scene engine was not restored: {scene.render.engine}.")
            space.shading.type = "RENDERED"
            space.region_3d.view_perspective = "ORTHO"
            space.region_3d.view_rotation = scene.camera.rotation_euler.to_quaternion()
            space.region_3d.view_distance = 10.3
            scene.thpu_view_limit = 640
            state.update(area=area, view=space.region_3d)
            area.tag_redraw()
            return .4
        area = state["area"]
        reg = next(r for r in area.regions if r.type == "WINDOW")
        stats = dict(thpu_engine.LAST_FRAME)
        if time.monotonic() - state["start"] > 90:
            raise RuntimeError("Timed out waiting for the saved scene to render and move.")
        if stats.get("triangles", 0) < 20000:
            area.tag_redraw()
            return .4
        image = screenshot((reg.x,reg.y,reg.width,reg.height),(win.width,win.height))
        screen_sha = hashlib.sha256(image.tobytes()).hexdigest()
        pair = (stats["rgba_sha256"], screen_sha)
        if state["previous"] == pair:
            rgb = image.astype("i2")
            cyan = int(((rgb[:,:,1] > rgb[:,:,0]+38) & (rgb[:,:,2] > rgb[:,:,0]+38)).sum())
            if cyan > 1000 and (not report["poses"] or
                                all((report["poses"][0]["screen_sha256"] != pair[1],
                                     report["poses"][0]["render_stats"]["rgba_sha256"] != pair[0]))):
                idx = len(report["poses"])
                filename=f"orbit-{idx}.ppm"
                (OUT/filename).write_bytes(f"P6\n{reg.width} {reg.height}\n255\n".encode()+image.tobytes())
                report["poses"].append({"filename":filename, "width":reg.width, "height":reg.height,
                                        "cyan_pixels":cyan, "screen_sha256":screen_sha, "render_stats":stats})
                if idx==1:
                    report.update(status="PASS",changed_pixels_ge16=int(
                        (abs(image.astype("i2")-state["first"].astype("i2")).max(axis=2)>=16).sum()))
                    save()
                    bpy.ops.wm.quit_blender()
                    return None
                state["first"]=image
                view=state["view"]
                # Rotate only the viewport; mesh objects and pose stay fixed.
                view.view_rotation=Euler((0.,0.,.45)).to_quaternion() @ view.view_rotation
                save()
        state["previous"]=pair
        area.tag_redraw()
    except Exception:
        report.update(status="ERROR", error=traceback.format_exc())
        save()
        bpy.ops.wm.quit_blender()
        return None
    return .4


bpy.context.preferences.view.show_splash=False
save()
bpy.app.timers.register(tick,first_interval=1.)
