"""Run Blender -b --factory-startup --python-exit-code 1 --python this.py -- OUTPUT_DIR."""

import json
import os
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import thpu_engine

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
out.mkdir(parents=True, exist_ok=True)
os.environ["THPU_FRAME_HASH"] = "1"
thpu_engine.register()
scene = bpy.context.scene
scene.render.engine = thpu_engine.ENGINE_ID
scene.render.resolution_x, scene.render.resolution_y = 320, 240
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
cube = scene.objects["Cube"]
for vertex in cube.data.vertices:
    vertex.co.x *= 1.125
red = bpy.data.materials.new("Ruby")
red.diffuse_color = (0.95, 0.045, 0.075, 1.0)
if red.node_tree:
    red.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = red.diffuse_color
cube.data.materials.clear()
cube.data.materials.append(red)
cube.location = (-0.65, -0.45, 0.2)
blue = cube.copy()
blue.data = cube.data.copy()
blue.data.materials.clear()
mat = bpy.data.materials.new("Azure")
mat.diffuse_color = (0.045, 0.13, 0.95, 1.0)
if mat.node_tree:
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = mat.diffuse_color
blue.data.materials.append(mat)
blue.location = (0.72, 0.64, -0.1)
blue.rotation_euler = (0.15, 0.2, -0.35)
scene.collection.objects.link(blue)


def snapshot(name):
    scene.render.filepath = str(out / (name + ".png"))
    result = bpy.ops.render.render(write_still=True)
    assert result == {"FINISHED"} and thpu_engine.LAST_FRAME["kind"] == "final"
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    length = image.size[0] * image.size[1] * 4
    decoded = np.empty(length, dtype=np.float32)
    image.pixels.foreach_get(decoded)
    # Blender image pixels are bottom-up. We compare in the backend's
    # top-down convention after decoding the actual F12 PNGs.
    rgb = decoded.reshape(image.size[1], image.size[0], 4)[::-1, :, :3].copy()
    bpy.data.images.remove(image)
    return rgb, dict(thpu_engine.LAST_FRAME)


a, a_report = snapshot("final-baseline")
stats = a_report["native"]["tiles"]
assert all(s["color_writes"] and s["shade_qmuls"] for s in stats)
assert min(a_report["projection"]["tile_qmuls"]) > 0
target = max(range(4), key=lambda i: stats[i]["color_writes"])
scene.thpu_perturb_tile = target
b, b_report = snapshot("final-perturb")
diff = np.any(a != b, axis=2)
h, w = diff.shape
y, x = np.nonzero(diff)
assert len(x) > 0
assert np.all((x >= (w+1)//2).astype(int) + 2*(y >= (h+1)//2).astype(int) == target)
red_pixels = int(((a[:, :, 0] > a[:, :, 1] + 0.1) & (a[:, :, 0] > a[:, :, 2] + 0.1)).sum())
blue_pixels = int(((a[:, :, 2] > a[:, :, 1] + 0.1) & (a[:, :, 2] > a[:, :, 0] + 0.1)).sum())
assert min(red_pixels, blue_pixels) > 20
data = {"status": "PASS", "engine": scene.render.engine, "blender": bpy.app.version_string,
        "platform": sys.platform, "tested_entry_point": "bpy.ops.render.render(write_still=True)",
        "baseline": a_report, "perturb": b_report, "changed_pixels": len(x),
        "red_pixels": red_pixels, "blue_pixels": blue_pixels}
(out / "final.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: data[k] for k in ("status","engine","changed_pixels","red_pixels","blue_pixels")}))
