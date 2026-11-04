"""Create a small mesh-only four-tile lab scene in a fresh Blender session."""
import bpy
from mathutils import Vector


def build():
    scene = bpy.context.scene
    materials = {}
    palette = {
        "board": (.018, .12, .14), "solder": (.045, .22, .22),
        "ink": (.012, .024, .042), "slate": (.068, .10, .135),
        "gold": (.94, .54, .135), "copper": (.45, .20, .07),
        "aqua": (.06, .80, .66), "ceramic": (.46, .65, .64),
        "blue": (.035, .30, .51), "floor": (.025, .034, .063),
    }
    for key, color in palette.items():
        mat = bpy.data.materials.new("ThPU | " + key)
        mat.diffuse_color = (*color, 1)
        if mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    node.inputs["Base Color"].default_value = (*color, 1)
        materials[key] = mat
    geometry = {name: ([], []) for name in palette}

    def slab(name, x, y, z, w, h, height, bevel=0.04):
        vs, fs = geometry[name]
        b = min(bevel, w*.25, h*.25)
        a, c = w*.5, h*.5
        ring = [(-a+b,-c),(a-b,-c),(a,-c+b),(a,c-b),
                (a-b,c),(-a+b,c),(-a,c-b),(-a,-c+b)]
        n = len(vs)
        vs.extend((x+dx, y+dy, z+dz) for dz in (0,height) for dx,dy in ring)
        fs.append(tuple(n+i for i in reversed(range(8))))
        fs.append(tuple(n+8+i for i in range(8)))
        fs.extend((n+i,n+(i+1)%8,n+8+(i+1)%8,n+8+i) for i in range(8))

    # One object per material keeps scene evaluation cheap while preserving
    # all triangles in the actual indexed mesh submitted to the renderer.
    slab("floor",0,0,-.64,65,65,.04)
    slab("ink",0,0,-.44,13,9.6,.35,.45)
    slab("board",0,0,-.095,12.9,9.5,.14,.4)
    centers = [(-2.35,-1.75),(2.35,-1.75),(-2.35,1.75),(2.35,1.75)]
    for y in (-1.75,1.75):
        for i in range(5):
            slab("aqua" if i==2 else "copper",0,y+(i-2)*.115,.055,2.1,.055,.045)
    for x in (-2.35,2.35):
        for i in range(5):
            slab("aqua" if i==2 else "copper",x+(i-2)*.12,0,.055,.055,1.25,.045)
    for i,(x,y) in enumerate(centers):
        slab("solder",x,y,.05,3.5,2.84,.07,.16)
        slab("ink",x,y,.18,2.75,2.15,.24,.13)
        slab("slate",x,y,.42,2.39,1.8,.08,.09)
        # Inscribed die block and local lanes.
        slab(("blue","aqua","gold","ceramic")[i],x-.52,y,.50,.74,1.22,.065)
        for j in range(5):
            slab("solder",x+.36,y+(j-2)*.233,.50,.77,.13,.045)
        for k in range(10):
            for s in (-1,1):
                slab("gold",x+(k-4.5)*.24,y+s*1.15,.15,.10,.38,.10)
        for k in range(7):
            for s in (-1,1):
                slab("gold",x+s*1.43,y+(k-3)*.236,.15,.34,.11,.10)
    for x in (-5.35,5.35):
        for j in range(5):
            y=(j-2)*1.25
            slab("ink",x,y,.06,.72,.79,.25)
            for s in (-1,1):
                slab("ceramic",x+s*.37,y,.06,.16,.60,.14)
    for j in range(25):
        slab("gold",(j-12)*.34,-4.47,.055,.21,.49,.035)
    for x in (-5.96,5.96):
        for y in (-4.18,4.18):
            slab("gold",x,y,.055,.43,.43,.04,.16)
            slab("ink",x,y,.10,.22,.22,.01,.085)
    for obj in list(scene.objects):
        if obj.type == "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)
    for name,(vertices, faces) in geometry.items():
        mesh=bpy.data.meshes.new("ThPU | " + name)
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj=bpy.data.objects.new("ThPU | " + name, mesh)
        scene.collection.objects.link(obj)
        mesh.materials.append(materials[name])
    camera = scene.camera
    camera.location = (7.0,-12.5,12.4)
    camera.rotation_euler = (Vector((0,0,.15))-camera.location).to_track_quat("-Z","Y").to_euler()
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 17.6
    scene.render.resolution_x = 900
    scene.render.resolution_y = 620
    scene.render.resolution_percentage = 100
    return scene
