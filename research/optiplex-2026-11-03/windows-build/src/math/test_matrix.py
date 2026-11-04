"""Compare the submitted vertex transform to explicit binary32 multiply/add steps."""
import ctypes as C
from pathlib import Path
import sys
import time

import numpy as np


def check(library):
    lib = C.CDLL(str(Path(library).resolve()))
    fptr = C.POINTER(C.c_float)
    def ptr(a):
        return a.ctypes.data_as(fptr)
    lib.otc_matrix_create.restype = C.c_void_p
    lib.otc_matrix_destroy.argtypes = [C.c_void_p]
    lib.otc_matrix_transform.argtypes = [C.c_void_p, fptr, fptr, C.c_size_t, fptr]
    lib.otc_matrix_qmuls.argtypes = [C.c_void_p, C.c_uint]
    lib.otc_matrix_qmuls.restype = C.c_uint64
    lib.otc_matrix_products.argtypes = [C.c_void_p]
    lib.otc_matrix_products.restype = C.c_uint64
    e = lib.otc_matrix_create()
    assert e
    rng = np.random.default_rng(174)
    vertices = 0
    start = time.perf_counter()
    try:
        def run(matrix, inputs):
            nonlocal vertices
            flat = np.asarray(matrix.T, dtype=np.float32, order='C').reshape(-1)
            inputs = np.ascontiguousarray(inputs, dtype=np.float32)
            # Deliberately separate rounding at every scalar multiply and add.
            with np.errstate(all='ignore'):
                terms = inputs[:, :, None] * flat.reshape((4, 4))
                expected = ((terms[:, 0] + terms[:, 1]) + terms[:, 2]) + terms[:, 3]
            actual = inputs.copy()  # legal in-place use
            assert lib.otc_matrix_transform(e, ptr(flat), ptr(actual), len(inputs), ptr(actual)) == 0
            same = (expected.view('u4') == actual.view('u4')) | (np.isnan(expected) & np.isnan(actual))
            assert same.all(), (np.where(~same), expected[~same], actual[~same])
            vertices += len(inputs)

        eye = np.eye(4, dtype='f4')
        run(eye, np.array([[0, -0., 1., -1.]], dtype='f4'))
        assert lib.otc_matrix_products(e) == 0
        # Realistic modelview coefficients together with map-scale vertices.
        for _ in range(5):
            m = rng.normal(size=(4, 4)).astype('f4')
            m[3] = [0., 0., 0., 1.]
            m[:3, 3] *= 110
            x = rng.uniform(-2048, 2048, (64, 4)).astype('f4')
            x[:, 3] = 1
            run(m, x)
        # Sample all finite exponent regimes, including subnormals.
        for _ in range(4):
            def bits(shape):
                a = rng.integers(0, 2**32, size=shape, dtype='u4')
                a[(a & 0x7f800000) == 0x7f800000] ^= 0x00800000
                return a.view('f4')
            run(bits((4, 4)), bits((40, 4)))
        m = np.zeros((4,4),dtype='f4')
        m[0, 0] = np.nextafter(np.float32(1), np.float32(2))
        x = np.zeros((128,4),dtype='f4'); x[:,0]=rng.integers(1, 0x800000,128,dtype='u4').view('f4')
        run(m, x)
        calls = [lib.otc_matrix_qmuls(e, i) for i in range(4)]
        print(f"{vertices} vertices; {4*vertices} binary32 outputs match native reference; "
              f"{lib.otc_matrix_products(e)} nontrivial products; actual QMUL {calls}; "
              f"{time.perf_counter()-start:.3f} seconds")
        assert min(calls)>0
        invalid = np.full((4,4), np.nan, dtype='f4')
        assert lib.otc_matrix_transform(e,ptr(invalid),ptr(x),1,ptr(x)) < 0
    finally:
        lib.otc_matrix_destroy(e)


if __name__ == '__main__':
    check(sys.argv[1])
