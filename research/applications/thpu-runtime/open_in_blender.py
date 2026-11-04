"""Entry point run by Blender, either interactively or for a still render."""
import json
import os
from pathlib import Path
import sys

import bpy

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "blender")]
import thpu_engine

thpu_engine.register()
is_demo = os.environ["THPU_DEMO_SCENE"] == "1"
if is_demo:
    import showcase
    scene = showcase.build()
else:
    scene = bpy.context.scene
scene.render.engine = thpu_engine.ENGINE_ID
scene.thpu_perturb_tile = -1
bpy.context.preferences.view.show_splash = False
if is_demo:
    scene.view_settings.view_transform = "Standard"
if bpy.app.background:
    output = Path(os.environ["THPU_STILL_OUT"])
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)
    if thpu_engine.LAST_FRAME.get("kind") != "final" or not output.is_file():
        raise RuntimeError("Blender returned without a ThPU camera frame.")
    (output.parent / (output.name+".json")).write_text(
        json.dumps(thpu_engine.LAST_FRAME, indent=2) + "\n", encoding="utf-8")
    print("ThPU rendered", output, flush=True)
else:
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                if is_demo:
                    space.region_3d.view_perspective = "CAMERA"
                space.overlay.show_overlays = False
                space.shading.type = "RENDERED"
                area.tag_redraw()
