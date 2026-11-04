"""Render triangles through the classic four-tile rasterizer or versioned grouped fabric."""

import ctypes as C
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np


class _Tile(C.Structure):
    _fields_ = [(s, C.c_uint64) for s in (
        "edge_qmuls", "shade_qmuls", "candidate_samples", "covered_samples",
        "depth_rejects", "color_writes", "completed")]


class _Stats(C.Structure):
    _fields_ = [(s, C.c_uint64) for s in (
        "input_triangles", "raster_triangles", "clipped_out", "degenerate")] + [("tiles", _Tile * 4)]


class _Group(C.Structure):
    _fields_ = [(key, C.c_uint64) for key in ("dispatched", "completed", "published")]


class _StatsV2(C.Structure):
    _fields_ = [(key, C.c_uint64) for key in (
        "input_triangles", "raster_triangles", "clipped_out", "degenerate",
        "bin_references", "bin_index_bytes", "framebuffer_write_bytes",
    )] + [("tiles", _Tile * 144), ("texture_samples", C.c_uint64 * 144), ("groups", _Group * 18)]


class _Texture(C.Structure):
    _fields_ = [("width", C.c_uint32), ("height", C.c_uint32), ("rgb", C.POINTER(C.c_float))]


class _TextureSet(C.Structure):
    _fields_ = [("corner_uv", C.POINTER(C.c_float)), ("face_images", C.POINTER(C.c_int32)),
                ("images", C.POINTER(_Texture)), ("count", C.c_uint32),
                ("samples_per_tile", C.POINTER(C.c_uint64))]


@lru_cache(maxsize=1)
def _library():
    name = "thpu_scene.dll" if sys.platform == "win32" else "libthpu_scene.so"
    lib = C.CDLL(str(Path(__file__).resolve().parent / "bin" / name))
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    u32 = np.ctypeslib.ndpointer(dtype=np.uint32, flags=("C_CONTIGUOUS", "ALIGNED"))
    u8 = np.ctypeslib.ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.thpu_scene_frame.argtypes = [
        f32, C.c_uint32, u32, f32, f32, C.c_uint32, C.c_uint32, C.c_uint32,
        u8, C.c_int, C.c_int, u8, f32, C.POINTER(_Stats)]
    lib.thpu_scene_frame.restype = C.c_int
    lib.thpu_scene_frame_textured.argtypes = lib.thpu_scene_frame.argtypes + [C.POINTER(_TextureSet)]
    lib.thpu_scene_frame_textured.restype = C.c_int
    if hasattr(lib, "thpu_scene_frame_textured_v2"):
        lib.thpu_scene_frame_textured_v2.argtypes = lib.thpu_scene_frame.argtypes[:-1] + [
            C.POINTER(_StatsV2), C.POINTER(_TextureSet), C.c_uint32, C.c_uint32, C.c_uint32]
        lib.thpu_scene_frame_textured_v2.restype = C.c_int
    lib.thpu_scene_project.argtypes = [
        f32, f32, C.c_uint32, f32, C.POINTER(C.c_uint64), C.POINTER(C.c_uint64)]
    lib.thpu_scene_project.restype = C.c_int
    lib.thpu_scene_error.argtypes = []
    lib.thpu_scene_error.restype = C.c_char_p
    return lib


def _rows(value, columns, dtype, label):
    data = np.asarray(value)
    if data.size == 0:
        data = np.empty((0, columns), dtype=dtype)
    if data.ndim != 2 or data.shape[1] != columns or len(data) >= 2**32:
        raise ValueError(f"{label} must be an N x {columns} array")
    return np.ascontiguousarray(data, dtype=dtype)


def project(vertices_xyzw, matrix_4x4):
    """Transform mesh vertices using the original matrix fabric, preserving binary32 rounding.

    matrix_4x4 follows normal mathematical row,col indexing, as in Blender.
    Work with zero or power-of-two factors is an exact host exponent shortcut.
    """
    vertices = _rows(vertices_xyzw, 4, np.float32, "vertices_xyzw")
    matrix = np.asarray(matrix_4x4, dtype=np.float32)
    if matrix.shape != (4,4):
        raise ValueError("matrix_4x4 must be 4 x 4")
    transformed = np.empty_like(vertices)
    counts = (C.c_uint64*4)()
    products = C.c_uint64()
    status = _library().thpu_scene_project(np.ascontiguousarray(matrix.T), vertices,
                                           len(vertices), transformed, counts, C.byref(products))
    if status:
        raise RuntimeError(f"ThPU vertex transform failed: {status}")
    return transformed, {"vertices": len(vertices), "tile_qmuls": list(counts),
                          "nontrivial_products": int(products.value)}


def render(clip_vertices, triangles, colors, width, height, *, background=(20, 24, 31, 255),
           perturb_tile=-1, reference=False, light=0.875, textures=None, uv=None, texture_indices=None,
           owners=None, workers=3):
    """Return top-down RGBA8, float32 depth in [0,1] (+inf for background), stats.

    Clip vertices are OpenGL homogeneous XYZW (+Y up). Colors are flat, linear,
    per-triangle RGB in [0,1]. The light parameter is one scalar or one per face.
    By default use the legacy four-quadrant ABI. Select owners=4, 8 or 144
    for the grouped rasterizer, with 1..4 host workers. perturb_tile halves
    the selected owner's gain before fragment QMUL.
    Selecting reference uses native host multiplication with the same raster rules.
    Textures are top-down linear RGB(A) float images. Sampling uses nearest/repeat,
    normalized UV with V up, supplied per face corner [T,3,2]. The signed texture
    index per face is -1 for a flat face. Materials are opaque.
    """
    from operator import index
    width, height, perturb_tile = map(index, (width, height, perturb_tile))
    if not 1 <= width <= 4096 or not 1 <= height <= 4096:
        raise ValueError("render size must be between 1 and 4096 in both dimensions")
    if owners is not None:
        owners, workers = index(owners), index(workers)
        if owners not in (4, 8, 144) or not 1 <= workers <= 4:
            raise ValueError("grouped raster needs 4, 8 or 144 owners and 1..4 workers")
        if reference:
            raise ValueError("use the legacy host reference without owners")
    if not -1 <= perturb_tile < (owners or 4):
        raise ValueError("perturb_tile must be -1 or a configured compute owner")
    v = _rows(clip_vertices, 4, np.float32, "clip_vertices")
    tri = np.asarray(triangles)
    if tri.size and (tri.dtype.kind not in "iu" or int(tri.min()) < 0 or int(tri.max()) >= len(v)):
        raise ValueError("triangle indices must be integers within vertex bounds")
    t = _rows(tri, 3, np.uint32, "triangles")
    rgb = _rows(colors, 3, np.float32, "colors")
    if len(t) != len(rgb):
        raise ValueError("supply one RGB per triangle")
    l = np.asarray(light, dtype=np.float32)
    if l.ndim == 0:
        l = np.full(len(t), l, dtype=np.float32)
    if l.shape != (len(t),):
        raise ValueError("light must be a scalar or a 1D per-triangle array")
    l = np.ascontiguousarray(l)
    bg = np.asarray(background)
    if bg.shape != (4,) or bg.dtype.kind not in "iu" or bg.min() < 0 or bg.max() > 255:
        raise ValueError("background must be four integer RGBA values in [0,255]")
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    depth = np.empty((height, width), dtype=np.float32)
    lib = _library()
    totals = _Stats() if owners is None else _StatsV2()
    args = (v, len(v), t, rgb, l, len(t), width, height,
            np.ascontiguousarray(bg, dtype=np.uint8), perturb_tile,
            bool(reference), rgba, depth, C.byref(totals))
    counts = (C.c_uint64 * 4)() if owners is None else totals.texture_samples
    settings = None
    if any(value is not None for value in (textures, uv, texture_indices)):
        if textures is None or uv is None or texture_indices is None:
            raise ValueError("provide textures, texture_indices, and per-corner uv together")
        ids = np.asarray(texture_indices)
        if (ids.shape != (len(t),) or ids.dtype.kind not in "iu" or
                (ids.size and (int(ids.min()) < -1 or int(ids.max()) >= len(textures)))):
            raise ValueError("invalid per-triangle texture indices")
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        coords = np.ascontiguousarray(uv, dtype=np.float32)
        if coords.shape != (len(t),3,2):
            raise ValueError("uv must be [triangles,3,2]")
        images = []
        descriptors = (_Texture * len(textures))()
        for i, image in enumerate(textures):
            arr = np.asarray(image)
            if arr.ndim != 3 or arr.shape[2] not in (3,4):
                raise ValueError("texture must be a top-down H x W x RGB(A) array")
            data = np.ascontiguousarray(arr[:,:,:3], dtype=np.float32)
            images.append(data)  # Keep the native array alive until the frame returns.
            descriptors[i] = _Texture(data.shape[1], data.shape[0], data.ctypes.data_as(C.POINTER(C.c_float)))
        settings = _TextureSet(coords.ctypes.data_as(C.POINTER(C.c_float)),
                               ids.ctypes.data_as(C.POINTER(C.c_int32)), descriptors, len(images), counts)
    if owners is not None:
        if not hasattr(lib, "thpu_scene_frame_textured_v2"):
            raise RuntimeError("Fabric 180 requires the v2 graphics library. Rebuild gfx/build.py.")
        code = lib.thpu_scene_frame_textured_v2(
            *args, None if settings is None else C.byref(settings), C.sizeof(totals), owners, workers)
    elif settings is not None:
        code = lib.thpu_scene_frame_textured(*args, C.byref(settings))
    else:
        code = lib.thpu_scene_frame(*args)
    if code:
        raise RuntimeError(lib.thpu_scene_error().decode("ascii", errors="replace"))
    stats = {key: getattr(totals, key) for key, _ in totals._fields_
             if key not in ("tiles", "texture_samples", "groups")}
    stats["tiles"] = [{key: getattr(tile, key) for key, _ in tile._fields_}
                      for tile in totals.tiles[:owners or 4]]
    for tile, samples in zip(stats["tiles"], counts):
        tile["texture_samples"] = int(samples)
    stats["mode"] = "host_reference" if reference else "four_tile_isa"
    if owners is not None:
        stats.update(mode="grouped_tile_isa", owners=owners, workers=workers,
                     groups=[{key: getattr(g, key) for key, _ in g._fields_} for g in totals.groups])
    return rgba, depth, stats
