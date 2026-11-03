"""Live Blender 5.2 startup check. Run from Start.cmd in a factory scene."""

import ctypes as C
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import bpy
import gpu


ROOT = Path(os.environ["THPU_OPTIPLEX_ROOT"]).resolve()
OUT = Path(os.environ["THPU_OPTIPLEX_OUTPUT"]).resolve()
OUT.mkdir(parents=True, exist_ok=True)
started = time.monotonic()
report = {"status": "STARTED", "blender": bpy.app.version_string,
          "os": sys.platform, "stage": "probe entered"}
handler = None
drawn = False
target_mesh = None


def save():
    report["seconds_since_probe_entry"] = round(time.monotonic() - started, 3)
    tmp = OUT / "report.tmp"
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUT / "report.json")


def fail(error):
    report.update(status="FAIL", error=str(error))
    save()
    print("ThPU startup test failed:", error, flush=True)


def transform_cube():
    cube = bpy.context.scene.objects.get("Cube")
    if cube is None or cube.type != "MESH" or len(cube.data.vertices) != 8:
        raise RuntimeError("Expected the eight vertices of the factory cube.")
    lib_path = ROOT / ("thpu_matrix.dll" if sys.platform == "win32" else "libthpu_matrix.so")
    lib = C.CDLL(str(lib_path))
    handle = C.c_void_p
    ptr = C.POINTER(C.c_float)
    lib.otc_matrix_create.restype = handle
    lib.otc_matrix_destroy.argtypes = [handle]
    lib.otc_matrix_destroy.restype = None
    lib.otc_matrix_transform.argtypes = [handle, ptr, ptr, C.c_size_t, ptr]
    lib.otc_matrix_transform.restype = C.c_int
    lib.otc_matrix_qmuls.argtypes = [handle, C.c_uint]
    lib.otc_matrix_qmuls.restype = C.c_uint64
    lib.otc_matrix_products.argtypes = [handle]
    lib.otc_matrix_products.restype = C.c_uint64

    # Dyadic inputs keep the independent CPU reference exact. Magnitudes
    # with multi-bit significands exercise the emulator's QMUL instructions.
    rows = ((1.125, -0.375, 0.25, 0.25), (0.625, 0.875, 0, 0),
            (0, 0.375, 1.25, 0.125), (0, 0, 0, 1))
    xyz = [tuple(v.co) for v in cube.data.vertices]
    inputs = [(1.375*x, 0.875*y, 1.125*z, 1.0) for x,y,z in xyz]
    matrix = (C.c_float * 16)(*(rows[r][c] for c in range(4) for r in range(4)))
    array = C.c_float * (4 * len(inputs))
    coordinates = array(*(v for point in inputs for v in point))
    expected = [sum(a*b for a,b in zip(row, point)) for point in inputs for row in rows]
    result = array()
    engine = lib.otc_matrix_create()
    if not engine:
        raise RuntimeError("ThPU engine creation failed.")
    try:
        rc = lib.otc_matrix_transform(engine, matrix, coordinates, len(inputs), result)
        if rc:
            raise RuntimeError(f"ThPU matrix transform returned {rc}")
        counts = [lib.otc_matrix_qmuls(engine, tile) for tile in range(4)]
        products = lib.otc_matrix_products(engine)
    finally:
        lib.otc_matrix_destroy(engine)
    if list(result) != expected or min(counts) <= 0 or products <= 0:
        raise RuntimeError(f"Transform parity or tile activity failed: {counts}, {products}")
    actual = [result[i*4+j] for i in range(len(inputs)) for j in range(3)]
    cube.data.vertices.foreach_set("co", actual)
    cube.data.update()
    bpy.context.view_layer.update()
    evaluated = cube.evaluated_get(bpy.context.evaluated_depsgraph_get())
    readback = [v for vertex in evaluated.data.vertices for v in vertex.co]
    if readback != actual or actual == [v for point in xyz for v in point]:
        raise RuntimeError("Evaluated Blender geometry failed the ThPU output check.")
    cube.name = "ThPU - four tiles"
    report.update(vertices=len(inputs), tile_qmuls=counts, nontrivial_products=products,
                  reference_max_error=0.0, evaluated_mesh_matches=True,
                  tile_library_sha256=hashlib.sha256(lib_path.read_bytes()).hexdigest())
    return cube


def after_draw():
    global drawn
    if drawn or report["status"] != "WAITING_FOR_VIEWPORT":
        return
    try:
        if (bpy.context.area.type != "VIEW_3D" or bpy.context.region.type != "WINDOW"
                or not target_mesh.visible_get(view_layer=bpy.context.view_layer)):
            return
        platform = gpu.platform
        report.update(renderer=platform.renderer_get(), gl_version=platform.version_get(),
                      backend=platform.backend_type_get(), viewport_draw_observed=True,
                      viewport_px=[bpy.context.region.width, bpy.context.region.height])
        match = re.search(r"(\d+)\.(\d+)", report["gl_version"])
        version = tuple(map(int, match.groups())) if match else ()
        if (str(report["backend"]).upper() != "OPENGL"
                or "llvmpipe" not in report["renderer"].lower() or version < (4, 3)):
            raise RuntimeError("Viewport did not report llvmpipe with OpenGL 4.3 or higher.")
        drawn = True
    except Exception:
        fail(traceback.format_exc())


def finish():
    global handler
    if report["status"] == "WAITING_FOR_VIEWPORT" and not drawn:
        if time.monotonic() - started < 150:
            for window in bpy.context.window_manager.windows:
                for area in window.screen.areas:
                    if area.type == "VIEW_3D":
                        area.tag_redraw()
            return 0.5
        fail("Timed out waiting for a visible 3D viewport to draw.")
    if handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(handler, "WINDOW")
        handler = None
    if drawn:
        report.update(status="PASS", stage="visible 3D viewport drew with ThPU mesh")
        save()
        print("ThPU viewport PASS. Evidence:", OUT / "report.json", flush=True)
    return None


try:
    save()
    if bpy.app.background or bpy.app.version[:2] != (5, 2):
        raise RuntimeError("This test requires the interactive Blender 5.2.x desktop.")
    bpy.context.preferences.view.show_splash = False
    target_mesh = transform_cube()
    report.update(status="WAITING_FOR_VIEWPORT", stage="tile mesh ready")
    save()
    handler = bpy.types.SpaceView3D.draw_handler_add(after_draw, (), "WINDOW", "POST_PIXEL")
    bpy.app.timers.register(finish, first_interval=0.5)
except Exception:
    fail(traceback.format_exc())
    raise
