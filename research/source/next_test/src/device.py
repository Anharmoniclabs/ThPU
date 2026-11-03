"""One host-visible QMUL queue shared by both applications."""
import ctypes as ct
import hashlib
import time
import numpy as np
from host.driver import TgpuTile, _Input, _Output


class QmulQueue:
    def __init__(self):
        self.tile = TgpuTile()
        self.tile.reset()
        self.cycles = 0
        self.submissions = 0
        self.seconds = 0.0
        self.saturations = 0
        self.library_sha256 = hashlib.sha256(self.tile.library_path.read_bytes()).hexdigest()

    def __call__(self, a, b):
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != np.int16 or b.dtype != np.int16:
            raise ValueError("QMUL expects matching signed Q1.15 arrays")
        plaintext_shape = a.shape
        a, b = a.ravel(), b.ravel()
        result = np.empty_like(a)
        start = time.perf_counter()
        for offset in range(0, a.size, 32768):
            stop = min(a.size, offset+32768)
            n = stop-offset
            commands = np.zeros(n, dtype=np.dtype(_Input))
            results = np.zeros(n, dtype=np.dtype(_Output))
            commands["instruction"] = 3 << 26
            commands["valid"] = 1
            commands["a"], commands["b"] = a[offset:stop], b[offset:stop]
            status = self.tile._lib.tgpu_step_batch(
                self.tile._handle, commands.ctypes.data_as(ct.POINTER(_Input)),
                results.ctypes.data_as(ct.POINTER(_Output)), n)
            if status or not np.all(results["out_valid"]==1) or np.any(results["illegal"]):
                raise RuntimeError("RTL completion or opcode failure")
            if not np.array_equal(results["cycle"], np.arange(self.cycles+1,self.cycles+n+1,dtype=np.uint64)):
                raise RuntimeError("RTL cycle sequence mismatch")
            result[offset:stop] = results["result"]
            self.cycles += n
            self.saturations += int(np.sum(results["saturation"]))
            self.submissions += 1
        self.seconds += time.perf_counter()-start
        return result.reshape(plaintext_shape)

    def counters(self):
        return dict(simulated_cycles=self.cycles, batches=self.submissions,
                    saturated=self.saturations, host_dispatch_seconds=self.seconds)

    def close(self):
        self.tile.close()
