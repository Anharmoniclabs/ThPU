"""Consume live ThPU raster results as a Blender texture and render on CPU.

blender.exe --background --factory-startup --python-exit-code 11 --python blender_check.py
Uses the last passing verify.py run. Writes only into that run directory.
"""
import hashlib
import json
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from gfx import Raster

latest = json.loads((ROOT / "latest.json").read_text())
OUT = (ROOT / latest["run"]).resolve()
report = {"status": "STARTED", "blender": bpy.app.version_string,
          "execution": "CPU ThPU rasterizer, followed by Cycles CPU texture rendering",
          "interactive_viewport_tested": False}


def main():
    verified = json.loads((OUT / "report.json").read_text())
    if latest["status"] != "PASS" or verified["status"] != "PASS":
        raise RuntimeError("Run verify.py successfully first")
    raster = Raster()
    if hashlib.sha256(raster.library.read_bytes()).hexdigest() != verified["dll_sha256"]:
        raise RuntimeError("DLL changed after verification")
    scene = bpy.context.scene
    # Factory startup is required; existing user scenes are never opened.
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.resolution_x = scene.render.resolution_y = 64
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    scene.render.dither_intensity = 0
    bpy.ops.mesh.primitive_plane_add(size=2)
    plane = bpy.context.object
    plane.name = "ThPU raster output"
    material = bpy.data.materials.new("ThPU pixels")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    texture = nodes.new("ShaderNodeTexImage")
    texture.interpolation = "Closest"
    emission = nodes.new("ShaderNodeEmission")
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(texture.outputs["Color"], emission.inputs["Color"])
    material.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
    plane.data.materials.append(material)
    bpy.ops.object.camera_add(location=(0, 0, 3))
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2
    scene.camera = camera
    arrays, images, frames = {}, {}, []
    for label, gains in (("normal", (.75, .5, .875)), ("alternate", (.25, .75, .5))):
        pixels, stats = raster.draw(mapping=(2, 0, 3, 1), gain=gains)
        if pixels != (OUT / (label + ".rgba")).read_bytes():
            raise RuntimeError("Blender process produced different ThPU pixels")
        # Raster row zero is the top; Blender's image buffer starts at the bottom.
        values = np.frombuffer(pixels, dtype=np.uint8).reshape(64, 64, 4)[::-1].astype(np.float32) / 255
        image = bpy.data.images.new("ThPU " + label, width=64, height=64, alpha=True, float_buffer=True)
        # Keep the alternate control image even when only normal is material-bound.
        image.use_fake_user = True
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(values.reshape(-1))
        image.update()
        readback = np.empty(64*64*4, dtype=np.float32)
        image.pixels.foreach_get(readback)
        if not np.array_equal(readback, values.reshape(-1)):
            raise RuntimeError("Blender image buffer readback mismatch")
        image.pack()
        texture.image = image
        target = OUT / ("blender-" + label + ".png")
        scene.render.filepath = str(target)
        bpy.ops.render.render(write_still=True)
        loaded = bpy.data.images.load(str(target), check_existing=False)
        loaded.colorspace_settings.name = "Non-Color"
        rgba = np.array(loaded.pixels[:], dtype=np.float32).reshape(64, 64, 4)
        actual = np.rint(rgba * 255).astype(np.int16)
        expected = np.rint(values * 255).astype(np.int16)
        delta = int(np.max(np.abs(actual[:, :, :3] - expected[:, :, :3])))
        if delta > 1:
            raise RuntimeError("Blender rendered RGB differs by more than one level: " + str(delta))
        arrays[label], images[label] = actual, image
        frames.append({"name": label, "map": [2, 0, 3, 1], "tile_stats": stats,
                       "image_buffer_exact": True, "render_rgb_max_delta": delta,
                       "output": str(target)})
        bpy.data.images.remove(loaded)
    changed = int(np.count_nonzero(np.any(arrays["normal"][:, :, :3] != arrays["alternate"][:, :, :3], axis=2)))
    if changed == 0:
        raise RuntimeError("Changed tile output had no effect on Blender render")
    texture.image = images["normal"]
    scene.render.filepath = str(OUT / "blender-normal.png")
    blend = OUT / "ThPU-GFX.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend))
    report.update(status="PASS", frames=frames, changed_render_pixels=changed,
                  blend_file=str(blend), packed_thpu_images=True)
    print("THPU_BLENDER_GFX_PASS", changed, "changed render pixels", flush=True)


try:
    main()
except Exception:
    report.update(status="FAIL", error=traceback.format_exc())
    raise
finally:
    (OUT / "blender-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
