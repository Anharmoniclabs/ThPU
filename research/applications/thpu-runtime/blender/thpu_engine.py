"""Blender 5.2 engine for the classic and grouped ThPU opaque mesh rasterizers."""

from functools import lru_cache
import hashlib
import importlib.util
import os
from pathlib import Path

import bpy
import gpu
import numpy as np
from gpu_extras.presets import draw_texture_2d
from mathutils import Matrix


ENGINE_ID = "THPU_RASTER"
LAST_FRAME = {}
_backend = None


def backend():
    global _backend
    if _backend is None:
        root = Path(__file__).resolve().parent
        paths = (root / "native" / "thpu_raster_api.py",
                 root.parent / "gfx" / "thpu_raster_api.py")
        api = next((p for p in paths if p.is_file()), None)
        if api is None:
            raise RuntimeError("ThPU native raster package is missing. Use the complete ThPU runtime folder.")
        spec = importlib.util.spec_from_file_location("_anharmonic_thpu_raster", api)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _backend = module
    return _backend


def material_surface(material, uv_layer):
    if material is None:
        return (0.64, 0.64, 0.64), None, False
    nt = material.node_tree if material.use_nodes else None
    fallback = tuple(material.diffuse_color[:3])
    if nt:
        output = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        surface = output.inputs.get("Surface") if output else None
        if surface and surface.is_linked:
            node = surface.links[0].from_node
            base = node.inputs.get("Base Color") if node.type == "BSDF_PRINCIPLED" else None
            if base and not base.is_linked:
                return tuple(base.default_value[:3]), None, False
            if base and base.is_linked and uv_layer is not None:
                link = base.links[0]
                tex = link.from_node
                if (tex.type == "TEX_IMAGE" and link.from_socket.name == "Color"
                        and tex.projection == "FLAT" and tex.extension == "REPEAT"
                        and tex.image and tex.image.source in {"FILE", "GENERATED"}):
                    vec = tex.inputs["Vector"]
                    if not vec.is_linked:
                        return (1., 1., 1.), tex.image.original, False
                    v = vec.links[0]
                    if (v.from_node.type == "TEX_COORD" and v.from_socket.name == "UV" or
                        v.from_node.type == "UVMAP" and v.from_node.uv_map in {"", uv_layer.name}):
                        return (1., 1., 1.), tex.image.original, False
        return fallback, None, True
    return fallback, None, False


def image_texture(image):
    w, h = image.size
    space = image.colorspace_settings.name
    if (not (0 < w <= 4096 and 0 < h <= 4096)
            or len(image.pixels) != w*h*4 or
            space not in {"sRGB", "Linear Rec.709", "Linear", "Non-Color", "Raw"}):
        return None
    # Blender's byte-backed Image.pixels exposes normalized stored sRGB.
    # Convert it to linear light before the tile's RGB x texel x light path.
    p = np.empty(w*h*4, dtype=np.float32)
    image.pixels.foreach_get(p)
    rgb = np.clip(p.reshape(h,w,4)[::-1, :, :3], 0., 1.)
    if not image.is_float and space == "sRGB":
        rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4)
    return np.ascontiguousarray(rgb, dtype=np.float32)


def scene_arrays(depsgraph, view_projection, local_space=None):
    """Return evaluated triangles and tile-projected clip coordinates for each instance."""
    clips, indices, colors, lights = [], [], [], []
    projection = {"vertices": 0, "tile_qmuls": [0]*4, "nontrivial_products": 0}
    tex_ids, tex_uv, textures, cache = [], [], [], {}
    surfaces = {"textured_triangles": 0, "display_fallback_triangles": 0, "images": 0}
    offset = 0
    for instance in depsgraph.object_instances:
        obj = instance.object
        if not instance.show_self or obj.type != "MESH":
            continue
        if local_space and local_space.local_view and not instance.is_instance:
            if not obj.original.local_view_get(local_space):
                continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        n, t = len(mesh.vertices), len(mesh.loop_triangles)
        if not n or not t:
            continue
        xyz = np.empty((n, 3), dtype=np.float32)
        tri = np.empty((t, 3), dtype=np.int32)
        mat_id = np.empty(t, dtype=np.int32)
        mesh.vertices.foreach_get("co", xyz.ravel())
        mesh.loop_triangles.foreach_get("vertices", tri.ravel())
        mesh.loop_triangles.foreach_get("material_index", mat_id)
        world = np.asarray(instance.matrix_world, dtype=np.float32)
        mvp = view_projection @ world
        homogeneous = np.ones((n, 4), dtype=np.float32)
        homogeneous[:, :3] = xyz
        projected, work = backend().project(homogeneous, mvp)
        clips.append(projected)
        projection["vertices"] += n
        projection["nontrivial_products"] += work["nontrivial_products"]
        for i, q in enumerate(work["tile_qmuls"]):
            projection["tile_qmuls"][i] += q
        indices.append(tri.astype(np.uint32) + offset)
        offset += n
        uv_layer = next((layer for layer in mesh.uv_layers if layer.active_render), None)
        materials = [slot.material for slot in obj.material_slots] + [None]
        palette, image_ids, fallbacks = [], [], []
        for material in materials:
            color, image, fallback = material_surface(material, uv_layer)
            tex_id = -1
            if image is not None:
                img_key = image.as_pointer()
                if img_key not in cache:
                    texels = image_texture(image)
                    if texels is None:
                        cache[img_key] = -1
                    else:
                        cache[img_key] = len(textures)
                        textures.append(texels)
                tex_id = cache[img_key]
                if tex_id < 0:
                    color, fallback = tuple(material.diffuse_color[:3]), True
            palette.append(color)
            image_ids.append(tex_id)
            fallbacks.append(fallback)
        mat_id[(mat_id < 0) | (mat_id >= len(palette)-1)] = len(palette)-1
        colors.append(np.clip(np.asarray(palette, dtype=np.float32)[mat_id], 0., 1.))
        per_face = np.asarray(image_ids, dtype=np.int32)[mat_id]
        tex_ids.append(per_face)
        surfaces["display_fallback_triangles"] += int(np.count_nonzero(np.asarray(fallbacks)[mat_id]))
        textured = int(np.count_nonzero(per_face >= 0))
        surfaces["textured_triangles"] += textured
        uv = None
        if textured:
            # UVs live on loops, not vertices. Vertices on seams may have
            # different texture coordinates in each adjacent triangle.
            loops = np.empty((t, 3), dtype=np.int32)
            mesh.loop_triangles.foreach_get("loops", loops.ravel())
            per_loop = np.empty((len(mesh.loops), 2), dtype=np.float32)
            uv_layer.uv.foreach_get("vector", per_loop.ravel())
            uv = per_loop[loops]
        tex_uv.append(uv)
        # Two-sided flat studio light, fixed in world space. The tile backend
        # applies each resulting intensity to the visible fragment color.
        edges1 = (xyz[tri[:, 1]] - xyz[tri[:, 0]]) @ world[:3, :3].T
        edges2 = (xyz[tri[:, 2]] - xyz[tri[:, 0]]) @ world[:3, :3].T
        normals = np.cross(edges1, edges2)
        lengths = np.maximum(np.linalg.norm(normals, axis=1), 1.e-20)
        sun = np.asarray((1.0, -2.0, 3.0), dtype=np.float32)
        cosine = np.abs(normals @ sun) / (lengths * np.linalg.norm(sun))
        lights.append(0.32 + 0.68 * np.clip(cosine, 0., 1.))

    tex_args = {}
    if surfaces["textured_triangles"]:
        surfaces["images"] = len(textures)
        uv = np.concatenate([u if u is not None else np.zeros((len(ids),3,2), np.float32)
                             for u, ids in zip(tex_uv, tex_ids)], axis=0)
        tex_args = {"uv": uv, "texture_indices": np.concatenate(tex_ids), "textures": textures}
    if clips:
        return (*[np.concatenate(a, axis=0) for a in (clips, indices, colors, lights)], projection, tex_args, surfaces)
    return (np.empty((0, 4), dtype=np.float32), np.empty((0, 3), dtype=np.uint32),
            np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=np.float32), projection, tex_args, surfaces)


@lru_cache(maxsize=1)
def light_backend():
    path = Path(__file__).with_name("structured_light.py")
    spec = importlib.util.spec_from_file_location("_thpu_structured_light", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.apply


def raster_layout(scene):
    choice = scene.thpu_fabric_layout
    return os.getenv("THPU_FABRIC", "classic") if choice == "INHERIT" else choice


def draw_scene(depsgraph, projection, w, h, kind, local_space=None):
    scene = depsgraph.scene_eval.original
    clip, tris, rgb, light, transform, tex_args, surfaces = scene_arrays(
        depsgraph, np.asarray(projection, dtype=np.float32), local_space)
    fabric = raster_layout(scene)
    if fabric == "180":
        tex_args.update(owners=144, workers=int(os.getenv("THPU_WORKERS", "3")))
    elif fabric not in ("", "classic"):
        raise ValueError(f"Unknown THPU_FABRIC: {fabric}")
    rgba, _, native = backend().render(clip, tris, rgb, w, h, light=light,
                                       perturb_tile=scene.thpu_perturb_tile, **tex_args)
    record = {"kind": kind, "sequence": LAST_FRAME.get("sequence", 0) + 1,
              "width": w, "height": h, "vertices": len(clip), "triangles": len(tris),
              "perturb_tile": scene.thpu_perturb_tile, "projection": transform, "surfaces": surfaces, "native": native}
    light_mode = scene.thpu_structured_light
    if light_mode == "inherit":
        light_mode = os.getenv("THPU_GRAPHICS_LIGHT", "off")
    if light_mode != "off":
        rgba, record["structured_light"] = light_backend()(rgba, light_mode)
    if os.getenv("THPU_FRAME_HASH") == "1":
        record["rgba_sha256"] = hashlib.sha256(rgba.tobytes()).hexdigest()
    LAST_FRAME.clear()
    LAST_FRAME.update(record)
    return rgba


class ThPURenderEngine(bpy.types.RenderEngine):
    bl_idname = ENGINE_ID
    bl_label = "AnharmonicLabs ThPU"
    bl_use_preview = False

    def render(self, depsgraph):
        scene = depsgraph.scene_eval
        settings = scene.render
        w = max(1, settings.resolution_x * settings.resolution_percentage // 100)
        h = max(1, settings.resolution_y * settings.resolution_percentage // 100)
        camera = self.camera_override or scene.camera
        if camera is None or camera.data.type not in {"ORTHO", "PERSP"}:
            self.report({"ERROR"}, "ThPU needs a perspective or orthographic scene camera.")
            return
        cam = camera.evaluated_get(depsgraph)
        projection = cam.calc_matrix_camera(depsgraph, x=w, y=h,
                                            scale_x=settings.pixel_aspect_x, scale_y=settings.pixel_aspect_y)
        try:
            rgba = draw_scene(depsgraph, projection @ cam.matrix_world.normalized().inverted(), w, h, "final")
            result = self.begin_result(0, 0, w, h)
            try:
                linear = rgba[::-1].astype(np.float32) / 255.0
                # Use Blender's contiguous float buffer path. Assigning an Nx4
                # NumPy sequence boxes every scalar at the RNA boundary.
                result.layers[0].passes["Combined"].rect.foreach_set(linear.ravel())
            except Exception:
                self.end_result(result, cancel=True)
                raise
            self.end_result(result)
        except Exception as error:
            self.report({"ERROR"}, f"ThPU render failed: {error}")
            raise

    def view_update(self, context, depsgraph):
        self._scene_changed = True
        self.tag_redraw()

    def view_draw(self, context, depsgraph):
        region = context.region
        w, h = region.width, region.height
        if w < 1 or h < 1:
            return
        cap = context.scene.thpu_view_limit
        scale = min(1.0, (cap or 4096) / max(w, h))
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        matrix = context.region_data.perspective_matrix
        key = (rw, rh, np.asarray(matrix, dtype=np.float32).tobytes(),
               context.scene.thpu_perturb_tile, context.scene.thpu_structured_light, raster_layout(context.scene))
        if getattr(self, "_scene_changed", True) or getattr(self, "_view_key", None) != key:
            pixels = draw_scene(depsgraph, matrix, rw, rh, "viewport", context.space_data)
            # Blender textures have their origin at lower left. Only this copy
            # and textured rectangle use Blender's existing display backend.
            rgba = np.ascontiguousarray(pixels[::-1], dtype=np.float32) / 255.0
            buf = gpu.types.Buffer("FLOAT", rgba.size, rgba.ravel())
            self._texture = gpu.types.GPUTexture((rw, rh), format="RGBA8", data=buf)
            self._view_key = key
            self._scene_changed = False
        depth = gpu.state.depth_test_get()
        blend = gpu.state.blend_get()
        gpu.state.depth_test_set("NONE")
        gpu.state.blend_set("NONE")
        try:
            with gpu.matrix.push_pop(), gpu.matrix.push_pop_projection():
                gpu.matrix.load_identity()
                gpu.matrix.load_projection_matrix(Matrix.Identity(4))
                draw_texture_2d(self._texture, (-1., -1.), 2., 2.)
        finally:
            gpu.state.blend_set(blend)
            gpu.state.depth_test_set(depth)


class THPU_PT_settings(bpy.types.Panel):
    bl_label = "ThPU Raster"
    bl_idname = "THPU_PT_raster"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "render"

    @classmethod
    def poll(cls, context):
        return context.engine == ENGINE_ID

    def draw(self, context):
        self.layout.prop(context.scene, "thpu_view_limit")
        self.layout.prop(context.scene, "thpu_fabric_layout")
        self.layout.prop(context.scene, "thpu_structured_light")
        self.layout.label(text="Opaque meshes / nearest UV textures / studio light")
        receipt = LAST_FRAME.get("native", {})
        if raster_layout(context.scene) == "180" and receipt.get("mode") == "grouped_tile_isa":
            active = sum(tile["completed"] > 0 for tile in receipt["tiles"])
            published = sum(g["published"] for g in receipt["groups"])
            self.layout.label(text=f"Last frame: {active}/144 owners active, {published}/18 groups published")


def settings_changed(scene, context):
    scene.update_tag()
    for window in context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def register():
    bpy.types.Scene.thpu_structured_light = bpy.props.EnumProperty(
        name="Highlight diffusion", default="inherit", update=settings_changed,
        items=[("inherit", "Session default", "Use THPU_GRAPHICS_LIGHT"),
               ("off", "Disabled", "Return original framebuffer"),
               ("green", "Toeplitz + Green–Gram", "Native CPU FFTW with edge correction"),
               ("green2d", "Structured 2D scatter", "Toeplitz streak followed by the research GreenGrid solver"),
               ("native2d", "CPU 2D control", "Tridiagonal streak followed by a stencil solve"),
               ("native", "CPU tridiagonal", "Solve the same lighting equations directly")])
    bpy.types.Scene.thpu_fabric_layout = bpy.props.EnumProperty(
        name="Raster layout", default="INHERIT", update=settings_changed,
        items=[("INHERIT", "Session default", "Use the layout selected at startup"),
               ("classic", "Classic (4 compute tiles)", "Original quadrant renderer"),
               ("180", "Grouped (144 compute + 36 control)", "Rasterize into 12 by 12 owned regions")])
    bpy.types.Scene.thpu_view_limit = bpy.props.IntProperty(
        name="Viewport longest edge (0 = native)", default=640, min=0, max=4096,
        description="Cap the raster resolution to keep CPU emulation responsive", update=settings_changed)
    bpy.types.Scene.thpu_perturb_tile = bpy.props.IntProperty(
        name="QA tile perturbation", default=-1, min=-1, max=143,
        description="Perturb one tile's color for causal validation; -1 is normal", update=settings_changed)
    bpy.utils.register_class(ThPURenderEngine)
    bpy.utils.register_class(THPU_PT_settings)


def unregister():
    bpy.utils.unregister_class(THPU_PT_settings)
    bpy.utils.unregister_class(ThPURenderEngine)
    del bpy.types.Scene.thpu_view_limit
    del bpy.types.Scene.thpu_perturb_tile
    del bpy.types.Scene.thpu_structured_light
    del bpy.types.Scene.thpu_fabric_layout
