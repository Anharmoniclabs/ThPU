"""Create a portable four-chip Blender scene and render it through THPU_RASTER.

Invoke in a disposable Blender process with factory defaults and THPU_DEMO_OUT
pointing to a fresh writable directory.
"""

import json
import math
import os
from pathlib import Path
import sys
import time

import bpy
from mathutils import Vector


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import thpu_engine

OUT = Path(os.environ["THPU_DEMO_OUT"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
os.environ["THPU_FRAME_HASH"] = "1"


def mat(name, rgb):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1.)
    if m.node_tree:
        p = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if p:
            p.inputs["Base Color"].default_value = (*rgb, 1.)
    return m


def finish_object(name, material):
    obj = bpy.context.object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(material)
    obj.color = material.diffuse_color
    return obj


def block(name, center, size, material, bevel=0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = finish_object(name, material)
    for vertex in obj.data.vertices:
        for i in range(3):
            vertex.co[i] *= size[i]
    if bevel:
        mod = obj.modifiers.new("Rounded edges", "BEVEL")
        mod.width, mod.segments = bevel, 3
    return obj


def tube(name, a, b, radius, material):
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=radius, depth=(b-a).length,
                                        location=(a+b)*.5)
    obj = finish_object(name, material)
    obj.rotation_euler = (b-a).to_track_quat('Z', 'Y').to_euler()


def ring(name, z, radius, section, material):
    bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=8,
                                     location=(0, 0, z), major_radius=radius, minor_radius=section)
    return finish_object(name, material)


def label(text, pos, size, material):
    bpy.ops.object.text_add(location=pos)
    text_obj = bpy.context.object
    text_obj.data.body = text
    text_obj.data.size = size
    text_obj.data.space_character = 1.15
    text_obj.data.align_x = "CENTER"
    text_obj.data.extrude = .003
    text_obj.data.resolution_u = 3
    bpy.ops.object.convert(target="MESH")
    finish_object(text, material)


if bpy.data.filepath or "Cube" not in bpy.context.scene.objects:
    raise RuntimeError("Start the generator in a fresh --factory-startup process.")
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
thpu_engine.register()
ink = mat("Carbon blue", (.013,.032,.052))
case = mat("Satin alloy", (.068,.127,.172))
gold = mat("Amber copper", (1.,.58,.07))
cyan = mat("Aqua", (.046,.72,.69))
warm = mat("Vermilion", (.975,.18,.057))
bone = mat("Ivory", (.86,.93,.83))
floor = mat("Studio", (.044,.071,.098))
block("Studio floor", (0,0,-.37), (200.,200.,.2), floor)
block("Base / dark band", (0,0,-.02), (7.,5.8,.45), ink, .17)
block("Base / perimeter copper", (0,0,.16), (6.95,5.75,.12), gold, .054)
block("Controller substrate", (0,0,.248), (6.88,5.68,.13), case, .055)
block("Top field", (0,0,.328), (6.52,5.3,.06), ink, .025)

for i,(x,y) in enumerate(((-2.16,-1.38),(2.16,-1.38),(-2.16,1.38),(2.16,1.38))):
    signx, signy = int(math.copysign(1,x)), int(math.copysign(1,y))
    block(f"Tile {i:02d} / carrier", (x,y,.45), (1.25,.99,.18), case, .075)
    block(f"Tile {i:02d} / core", (x,y,.56), (1.01,.75,.12), cyan if i%2==0 else warm,.04)
    label(f"T{i:02d}", (x,y-.12,.628), .23, ink)
    for j in range(5):
        for sy in (-1,1):
            block(f"Pin {i}-{j}-{sy}", (x+(j-2)*.2,y+sy*.53,.389), (.075,.13,.05), gold,.008)
    for j in range(3):
        start=(x-signx*.58,y-signy*j*.114,.375)
        elbow=(x-signx*(.90+.07*j),start[1],.375)
        end=(elbow[0]-signx*.45,elbow[1]-signy*.45,.375)
        tube("Copper route",start,elbow,.023,gold)
        tube("Copper route / diagonal",elbow,end,.023,gold)

bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=1.28, depth=.20, location=(0,0,.47))
finish_object("Display plinth", case)
ring("Lower halo", .56, 1.22, .035, gold)
ring("Light well", .60, 1.08, .025, cyan)
ring("Emitter orbit", .69, .91, .018, gold)
bpy.ops.mesh.primitive_monkey_add(location=(0,0,1.66))
subject = finish_object("Raster test object / Suzanne", cyan)
subject.scale=(1.01,1.01,1.01)
subject.rotation_euler[2] = .45
mod=subject.modifiers.new("Evaluated topology", "SUBSURF")
mod.levels=1
mod.render_levels=1
label("THPU  /  04", (0,-2.32,.366), .28,bone)
for j in range(7):
    block("Signal trace",(-.54+j*.18,2.30,.37),(.12,.065,.04), gold if j%3 else cyan, .012)

scene=bpy.context.scene
bpy.ops.object.camera_add(location=(6.,-11.,7.5))
camera=bpy.context.object
center=Vector((0.,-.12,.75))
camera.rotation_euler=(center-camera.location).to_track_quat('-Z','Y').to_euler()
camera.data.type='ORTHO'
camera.data.ortho_scale=10.1
scene.camera=camera
scene.render.engine="THPU_RASTER"
scene.thpu_view_limit=640
scene.render.resolution_x=960
scene.render.resolution_y=640
scene.render.resolution_percentage=100
scene.render.image_settings.file_format="PNG"
scene.view_settings.view_transform="Standard"
for area in bpy.context.screen.areas:
    if area.type=="VIEW_3D":
        area.spaces.active.overlay.show_overlays=False
        area.spaces.active.show_gizmo=False
        view=area.spaces.active.region_3d
        view.view_rotation=camera.rotation_euler.to_quaternion()
        view.view_distance=10.8
        view.view_location=center
        view.view_perspective="CAMERA"
        area.spaces.active.shading.type="RENDERED"
bpy.ops.object.select_all(action="DESELECT")
bpy.context.view_layer.objects.active=subject
scene.render.filepath="//thpu-lab-demo.png"
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/"thpu-lab-demo.blend"),compress=True)
start=time.perf_counter()
bpy.ops.render.render(write_still=True)
if not (OUT/"thpu-lab-demo.png").is_file() or thpu_engine.LAST_FRAME.get("kind")!="final":
    raise RuntimeError("ThPU Render Result missing")
report={"scene":"ThPU lab / four tile package", "render_engine":scene.render.engine,
        "blender":bpy.app.version_string, "os":sys.platform,
        "render_and_write_seconds":round(time.perf_counter()-start,5),
        "stats":dict(thpu_engine.LAST_FRAME)}
(OUT/"thpu-lab-demo.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
