"""Bounded Windows matrix benchmark, separate from Blender's open sessions."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import ctypes as C
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time
import numpy as np

OUT = Path(__file__).resolve().parent
DLL = OUT.parent / 'windows-build' / 'thpu_matrix.dll'
lib = C.CDLL(str(DLL))
ptr = C.POINTER(C.c_float)
lib.otc_matrix_create.restype = C.c_void_p
lib.otc_matrix_destroy.argtypes = [C.c_void_p]
lib.otc_matrix_destroy.restype = None
lib.otc_matrix_transform.argtypes = [C.c_void_p, ptr, ptr, C.c_size_t, ptr]
lib.otc_matrix_transform.restype = C.c_int
lib.otc_matrix_qmuls.argtypes = [C.c_void_p, C.c_uint]
lib.otc_matrix_qmuls.restype = C.c_uint64
lib.otc_matrix_products.argtypes = [C.c_void_p]
lib.otc_matrix_products.restype = C.c_uint64
rng = np.random.default_rng(7040)
rows = []

for count in (1024, 16384, 65536):
    matrix = rng.normal(size=(4, 4)).astype(np.float32)
    packed = np.ascontiguousarray(matrix.T)
    vertices = rng.uniform(-2048, 2048, size=(count, 4)).astype(np.float32)
    vertices[:, 3] = 1
    actual = np.empty_like(vertices)
    reference = np.empty_like(vertices)
    scratch = np.empty_like(vertices)
    engine = lib.otc_matrix_create()
    if not engine:
        raise RuntimeError('Engine creation failed')

    def native_reference():
        np.multiply(vertices[:, 0, None], matrix[:, 0], out=reference)
        for col in (1, 2, 3):
            np.multiply(vertices[:, col, None], matrix[:, col], out=scratch)
            np.add(reference, scratch, out=reference)

    def tile():
        result = lib.otc_matrix_transform(engine, packed.ctypes.data_as(ptr),
                                         vertices.ctypes.data_as(ptr), count,
                                         actual.ctypes.data_as(ptr))
        if result:
            raise RuntimeError(f'Transform failed: {result}')

    try:
        native_reference()
        tile()
        before = [lib.otc_matrix_qmuls(engine, i) for i in range(4)]
        before_products = lib.otc_matrix_products(engine)
        tile_ms, native_ms = [], []
        for sample in range(7):
            order = ((tile, tile_ms), (native_reference, native_ms))
            if sample % 2:
                order = order[::-1]
            for func, samples in order:
                start = time.perf_counter_ns()
                func()
                samples.append((time.perf_counter_ns() - start) / 1e6)
        if not np.array_equal(actual.view(np.uint32), reference.view(np.uint32)):
            raise RuntimeError('Output does not match the staged binary32 reference')
        counts = [(lib.otc_matrix_qmuls(engine, i) - before[i]) // 7 for i in range(4)]
        if min(counts) <= 0:
            raise RuntimeError('A tile was inactive')
        tile_median = statistics.median(tile_ms)
        native_median = statistics.median(native_ms)
        rows.append({
            'vertices_per_call': count, 'samples': 7,
            'thpu_ms': tile_ms, 'thpu_median_ms': tile_median,
            'thpu_vertices_per_second': count * 1000 / tile_median,
            'numpy_reference_ms': native_ms, 'numpy_reference_median_ms': native_median,
            'thpu_over_numpy_time_ratio': tile_median / native_median,
            'tile_qmuls_per_call': counts,
            'nontrivial_products_per_call': (lib.otc_matrix_products(engine) - before_products) // 7,
            'bitwise_equal': True, 'max_absolute_error': 0.0,
        })
    finally:
        lib.otc_matrix_destroy(engine)

report = {
    'status': 'PASS', 'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    'dll_sha256': hashlib.sha256(DLL.read_bytes()).hexdigest(),
    'numpy_version': np.__version__, 'seed': 7040,
    'scope': 'General binary32 4x4 transforms; seven warm samples per size; preallocated output; one caller thread; separate NumPy multiply/add reference; no graphics rendering.',
    'conditions': 'Existing Blender sessions kept open; background system activity was not controlled. NumPy reference is not a tuned native C++ baseline.',
    'results': rows,
}
(OUT / 'matrix-benchmark.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
