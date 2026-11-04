"""One small CPU Cycles render of the ThPU-computed cube in background Blender."""
import ctypes as C
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import bpy

OUT = Path(__file__).resolve().parent
lib = C.CDLL(str(OUT.parent / 'windows-build' / 'thpu_matrix.dll'))
ptr = C.POINTER(C.c_float)
lib.otc_matrix_create.restype = C.c_void_p
lib.otc_matrix_destroy.argtypes = [C.c_void_p]
lib.otc_matrix_destroy.restype = None
lib.otc_matrix_transform.argtypes = [C.c_void_p, ptr, ptr, C.c_size_t, ptr]
lib.otc_matrix_transform.restype = C.c_int
lib.otc_matrix_qmuls.argtypes = [C.c_void_p, C.c_uint]
lib.otc_matrix_qmuls.restype = C.c_uint64
cube = bpy.context.scene.objects['Cube']
rows = ((1.125, -0.375, 0.25, 0.25), (0.625, 0.875, 0, 0),
        (0, 0.375, 1.25, 0.125), (0, 0, 0, 1))
points = [(1.375*v.co.x, 0.875*v.co.y, 1.125*v.co.z, 1.0) for v in cube.data.vertices]
matrix = (C.c_float * 16)(*(rows[r][c] for c in range(4) for r in range(4)))
coords = (C.c_float * 32)(*(v for p in points for v in p))
result = (C.c_float * 32)()
engine = lib.otc_matrix_create()
if not engine:
    raise RuntimeError('Engine creation failed')
try:
    if lib.otc_matrix_transform(engine, matrix, coords, 8, result):
        raise RuntimeError('Transform failed')
    counts = [lib.otc_matrix_qmuls(engine, i) for i in range(4)]
finally:
    lib.otc_matrix_destroy(engine)
expected = [sum(a*b for a,b in zip(row, point)) for point in points for row in rows]
if list(result) != expected or min(counts) <= 0:
    raise RuntimeError('Transform or tile activity check failed')
cube.data.vertices.foreach_set('co', [result[i*4+j] for i in range(8) for j in range(3)])
cube.data.update()
cube.name = 'ThPU - four tiles'
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.samples = 16
scene.cycles.use_denoising = False
scene.render.threads_mode = 'FIXED'
scene.render.threads = 2
scene.render.resolution_x = 256
scene.render.resolution_y = 256
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = str(OUT / 'cycles-cpu-256.png')
start = time.perf_counter()
status = bpy.ops.render.render(write_still=True)
elapsed = time.perf_counter() - start
if 'FINISHED' not in status or not (OUT / 'cycles-cpu-256.png').is_file():
    raise RuntimeError('Render did not finish')
report = {
    'status': 'PASS', 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    'blender': bpy.app.version_string, 'engine': 'CYCLES', 'device': 'CPU',
    'threads': 2, 'resolution': [256, 256], 'samples': 16,
    'render_operator_seconds': elapsed, 'tile_qmuls': counts,
    'vertices': 8, 'coordinate_error': 0.0,
    'output': str(OUT / 'cycles-cpu-256.png'),
    'scope': 'One factory-scene cube transformed by ThPU; Cycles performs CPU path tracing. One cold render; no claim of ThPU rendering acceleration or interactive FPS.',
}
(OUT / 'cycles-cpu-report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print('THPU_CPU_RENDER ' + json.dumps(report))
