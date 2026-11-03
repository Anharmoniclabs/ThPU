"""Image texture causality check through F12 or a dedicated interactive viewport.

Use --factory-startup and THPU_SMOKE_OUT=<fresh directory>. With --background
it tests three F12 results; with a GUI it captures the three visible poses.
"""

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
from mathutils import Vector
import numpy as np

QA = Path(__file__).resolve().parent
sys.path[:0] = [str(QA.parent), str(QA)]
import thpu_engine

OUT = Path(os.environ["THPU_SMOKE_OUT"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
os.environ["THPU_FRAME_HASH"] = "1"
mode = "final" if bpy.app.background else "viewport"
report = {"status": "STARTED", "blender": bpy.app.version_string, "os": sys.platform,
          "mode": mode, "scene": "Fixed camera, single cube with repeated per-face UVs",
          "frames": []}
state = {"start": time.monotonic(), "previous": None, "issue": ""}


def png(path, pixels):
    def chunk(key, payload):
        return struct.pack(">I",len(payload)) +key+payload+struct.pack(">I",zlib.crc32(key+payload))
    h,w,_ = pixels.shape
    body = b"".join(b"\0"+row.tobytes() for row in pixels)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0)) +
                     chunk(b"IDAT",zlib.compress(body,6))+chunk(b"IEND",b""))


def save():
    (OUT/(mode+".json")).write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")


def checker(name, invert):
    image = bpy.data.images.new(name, width=8, height=8, alpha=True, float_buffer=False)
    image.colorspace_settings.name = "Non-Color"
    mask = ((np.indices((8,8)).sum(axis=0) % 2) == int(invert))
    pixels = np.where(mask[:,:,None], np.float32((1.,.01,.015,1.)),
                      np.float32((.015,.015,1.,1.)))
    image.pixels.foreach_set(pixels.ravel())
    image.update()
    return image


def setup():
    scene = bpy.context.scene
    cube = scene.objects["Cube"]
    cube.rotation_euler = (.14,-.20,.19)
    cube.data.materials.clear()
    material = bpy.data.materials.new("QA image Base Color; gray fallback")
    material.diffuse_color = (.4,.4,.4,1.)
    if not material.node_tree:
        material.use_nodes = True
    tree = material.node_tree
    principled = next(n for n in tree.nodes if n.type=="BSDF_PRINCIPLED")
    tex = tree.nodes.new("ShaderNodeTexImage")
    images = (checker("Checker",False), checker("Inverted Checker",True))
    tex.interpolation, tex.extension, tex.image = "Closest","REPEAT",images[0]
    tree.links.new(tex.outputs["Color"],principled.inputs["Base Color"])
    cube.data.materials.append(material)
    uv = cube.data.uv_layers.active
    if uv is None:
        uv = cube.data.uv_layers.new(name="UVMap")
    for face in cube.data.polygons:
        offset = .125*(face.index%3)
        for loop, (u,v) in zip(face.loop_indices, ((0,0),(1.5,0),(1.5,1.5),(0,1.5))):
            uv.data[loop].uv = (u+offset,v+.0625)
    cube.data.update()
    cam = scene.camera
    cam.location = (3.1,-5.4,3.)
    cam.rotation_euler = (Vector((0,0,0))-cam.location).to_track_quat('-Z','Y').to_euler()
    cam.data.type = 'PERSP'
    cam.data.lens = 48
    thpu_engine.register()
    scene.render.engine = "THPU_RASTER"
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = 400, 300
    scene.render.resolution_percentage = 100
    scene.render.dither_intensity = 0
    scene.thpu_view_limit = 0
    state.update(scene=scene, tex=tex, images=images)
    if not bpy.app.background:
        win = bpy.context.window_manager.windows[0]
        area = next(a for a in win.screen.areas if a.type=="VIEW_3D")
        space = area.spaces.active
        space.overlay.show_overlays = False
        space.show_gizmo = False
        space.region_3d.view_perspective = "PERSP"
        space.region_3d.view_rotation = cam.rotation_euler.to_quaternion()
        space.region_3d.view_location = (0,0,0)
        space.region_3d.view_distance = 6.3
        space.shading.type = "RENDERED"
        state.update(area=area, win=win)
    bpy.context.view_layer.update()


def set_phase():
    i = len(report["frames"])
    state["tex"].image = state["images"][int(i==1)]
    bpy.context.view_layer.update()
    if not bpy.app.background:
        state["area"].tag_redraw()


def accept(pixels):
    i = len(report["frames"])
    rgb = pixels.astype("i2")
    red = (rgb[:,:,0] > rgb[:,:,2]+60) & (rgb[:,:,0] > rgb[:,:,1]+60)
    blue = (rgb[:,:,2] > rgb[:,:,0]+60) & (rgb[:,:,2] > rgb[:,:,1]+60)
    counts = int(red.sum()), int(blue.sum())
    if min(counts) < pixels.shape[0]*pixels.shape[1]//40:
        state["issue"] = f"Two distinct checker colors missing: {counts}"
        return False
    if i==1:
        # Almost all previously red and blue pixels should trade categories.
        # Viewport UI overlay pixels can remain constant.
        swap = ((state["red"] & blue) | (state["blue"] & red))
        ratio = float(swap.sum()) / float((state["red"]|state["blue"]).sum())
        if ratio < .92:
            state["issue"] = f"Too few red/blue samples switched at fixed geometry: {ratio:.5f}"
            return False
        report.update(color_swapped_pixels=int(swap.sum()), color_swapped_fraction=ratio,
                      changed_pixels=int((pixels!=state["first"]).any(axis=2).sum()))
    if i==2:
        if not np.array_equal(pixels,state["first"]):
            state["issue"] = "Restored image has not matched the first pose."
            return False
        report["restored_exact"]=True
    if i==0:
        state.update(red=red,blue=blue,first=pixels)
    record = dict(thpu_engine.LAST_FRAME)
    if record.get("kind")!=mode or record.get("triangles")!=12:
        raise RuntimeError("Wrong active raster workload.")
    if record["surfaces"] != {"textured_triangles":12, "images":1, "display_fallback_triangles":0}:
        raise RuntimeError(f"Expected twelve image-textured triangles: {record['surfaces']}")
    if any(tile["texture_samples"] <= 0 for tile in record["native"]["tiles"]):
        raise RuntimeError("The sampler was not active in every tile.")
    name=f"{mode}-{i}.png"
    if mode=="viewport":
        png(OUT/name,pixels)
    report["frames"].append({"file":name,"texture":state["tex"].image.name,
                             "red":counts[0],"blue":counts[1],"width":pixels.shape[1],"height":pixels.shape[0],
                             "rgb_sha256":hashlib.sha256(pixels.tobytes()).hexdigest(),"stats":record})
    save()
    return True


def render_finals():
    setup()
    for i in range(3):
        set_phase()
        scene = state["scene"]
        path=OUT / f"final-{i}.png"
        scene.render.filepath=str(path)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(path),check_existing=False)
        try:
            image.colorspace_settings.name="Non-Color"
            w,h=image.size
            rgba=np.empty(w*h*4,dtype="f4")
            image.pixels.foreach_get(rgba)
            rgb=np.rint(np.clip(rgba.reshape(h,w,4)[::-1,:,:3],0,1)*255).astype("u1")
            if not accept(rgb):
                raise RuntimeError(state["issue"])
        finally:
            bpy.data.images.remove(image)
    report["status"]="PASS"
    save()


def tick():
    try:
        if "area" not in state:
            setup()
        if time.monotonic()-state["start"] > 90:
            raise RuntimeError("Timed out. "+state["issue"])
        if thpu_engine.LAST_FRAME.get("kind")=="viewport":
            if sys.platform=="win32":
                from win_capture import screenshot
            else:
                from x11_capture import screenshot
            win,area=state["win"],state["area"]
            r=next(region for region in area.regions if region.type=="WINDOW")
            try:
                rgb=screenshot((r.x,r.y,r.width,r.height),(win.width,win.height))
            except RuntimeError as exc:
                state["issue"]=str(exc)
                area.tag_redraw()
                return .3
            digest=hashlib.sha256(rgb.tobytes()).digest()
            if state["previous"]==digest and accept(rgb):
                if len(report["frames"])==3:
                    report["status"]="PASS"
                    save()
                    bpy.ops.wm.quit_blender()
                    return None
                set_phase()
            state["previous"]=digest
        state["area"].tag_redraw()
        return .3
    except Exception:
        report.update(status="ERROR",error=traceback.format_exc())
        save()
        bpy.ops.wm.quit_blender()
        return None


bpy.context.preferences.view.show_splash=False
save()
if bpy.app.background:
    try:
        render_finals()
    except Exception:
        report.update(status="ERROR",error=traceback.format_exc())
        save()
        raise
else:
    bpy.app.timers.register(tick,first_interval=1.)
