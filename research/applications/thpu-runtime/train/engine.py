"""Causal token mixing through ThPU's native structured ABI. CPU tensors only."""
import ctypes as C
import numpy as np


class Receipt(C.Structure):
    _fields_ = [(key, C.c_uint64) for key in
                ('active_owners', 'published_groups', 'applications', 'fft_executions',
                 'preparations', 'corrected_edges')] + [('rows', C.c_uint64 * 144)] + [
                     (key, C.c_uint64) for key in ('serial_applications', 'factor_reuses', 'avx2_elements')]


class Engine:
    def __init__(self, path, workers=3):
        self.workers = workers
        self.lib = dll = C.CDLL(str(path))
        ptr = C.c_void_p
        dll.thpu_structured_create.argtypes = [C.c_int, ptr, ptr, C.c_int]
        dll.thpu_structured_create.restype = ptr
        dll.thpu_structured_apply.argtypes = [ptr, C.c_int, ptr, ptr, ptr, ptr, C.c_int, C.POINTER(Receipt)]
        dll.thpu_structured_destroy.argtypes = [ptr]
        dll.thpu_structured_destroy.restype = None
        dll.thpu_structured_error.restype = C.c_char_p
        self.calls = 0
        self.max_owners = 0

    def apply(self, x, taps, transpose=False):
        # x has one contiguous time series per (example, channel).
        x = np.ascontiguousarray(x, dtype=np.float64)
        col = np.ascontiguousarray(taps, dtype=np.float64)
        if x.ndim != 2 or col.shape != (x.shape[1],):
            raise ValueError("Toeplitz dimensions disagree")
        row = np.zeros_like(col)
        row[0] = col[0]
        if transpose:
            col, row = row, col
        plan = self.lib.thpu_structured_create(len(col), col.ctypes.data, row.ctypes.data, self.workers)
        if not plan:
            raise RuntimeError(self.lib.thpu_structured_error())
        y = np.empty_like(x)
        receipt = Receipt()
        try:
            rc = self.lib.thpu_structured_apply(plan, len(x), x.ctypes.data, y.ctypes.data,
                                                None, None, 0, C.byref(receipt))
            if rc:
                raise RuntimeError(self.lib.thpu_structured_error())
        finally:
            self.lib.thpu_structured_destroy(plan)
        self.calls += 1
        self.max_owners = max(self.max_owners, receipt.active_owners)
        return y


def tap_gradient(x, dy):
    # Sum input/adjoint correlations over channels. Zero pad for linear correlation.
    n = x.shape[-1]
    product = (np.fft.rfft(dy, n=2*n) * np.fft.rfft(x, n=2*n).conj()).sum(axis=0)
    return np.fft.irfft(product, n=2*n)[:n].copy()


def verify(engine):
    rng = np.random.default_rng(123)
    n = 32
    x, dy = rng.normal(size=(2, 600, n))
    taps = rng.normal(size=n)
    offsets = np.arange(n)[:, None] - np.arange(n)
    dense = np.where(offsets >= 0, taps[offsets], 0)
    np.testing.assert_allclose(engine.apply(x, taps), x @ dense.T, atol=1e-10)
    np.testing.assert_allclose(engine.apply(dy, taps, True), dy @ dense, atol=1e-10)
    expected = np.array([np.sum(x[:, :n-i] * dy[:, i:]) for i in range(n)])
    np.testing.assert_allclose(tap_gradient(x, dy), expected, atol=1e-10)
