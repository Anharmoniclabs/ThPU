"""Generate a non-personal second mesh fixture in THPU_REVIEW_OUT."""
import os
from pathlib import Path
import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
out = Path(os.environ['THPU_REVIEW_OUT'])
out.mkdir(parents=True, exist_ok=True)
for name, color in [('Coral', (.8,.12,.08,1)), ('Teal', (.06,.65,.5,1)), ('Gold', (.8,.5,.05,1))]:
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
bpy.ops.mesh.primitive_cube_add(location=(-1.4,0,0))
bpy.context.object.data.materials.append(bpy.data.materials['Coral'])
mod = bpy.context.object.modifiers.new('Rounded edges','BEVEL')
mod.width, mod.segments = .18, 3
bpy.ops.mesh.primitive_torus_add(location=(1.2,0,.2), major_segments=48, minor_segments=16)
bpy.context.object.rotation_euler = (.7,.2,0)
bpy.context.object.data.materials.append(bpy.data.materials['Teal'])
bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=.65, location=(0,1.5,1.3))
bpy.context.object.data.materials.append(bpy.data.materials['Gold'])
bpy.ops.object.camera_add(location=(6,-9,6))
camera = bpy.context.object
camera.rotation_euler = (Vector((0,0,.5))-camera.location).to_track_quat('-Z','Y').to_euler()
bpy.context.scene.camera = camera
scene = bpy.context.scene
scene.render.resolution_x, scene.render.resolution_y = 640,480
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = '//second-mesh.png'
scene.view_settings.view_transform = 'Standard'
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == 'VIEW_3D':
            region = area.spaces.active.region_3d
            region.view_location = (0,0,.5)
            region.view_distance = 9
bpy.ops.wm.save_as_mainfile(filepath=str(out/'second-mesh.blend'))
