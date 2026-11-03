"""Periodic clean CPU FFT timings and independently applied stencil residuals."""
import numpy as np

from thpu_engine.geometries import GreenGrid


def periodic_sweep():
    """Time clean CPU solves; verify each result with an independent stencil."""
    import statistics
    import time

    print("dim,side,vertices,median_solve_ms,ns_per_N_log2_N,relative_residual")
    for dim, sides in ((3, (8, 16, 32, 64)), (4, (4, 8, 16, 24))):
        for side in sides:
            shape = (side,) * dim
            n = side ** dim
            solve = GreenGrid(shape, shift=0.5).factor([])
            rng = np.random.default_rng(123)
            rhs = rng.normal(size=n) + 1j * rng.normal(size=n)
            solve(rhs)
            timings = []
            for _ in range(7):
                start = time.perf_counter_ns()
                x = solve(rhs)
                timings.append(time.perf_counter_ns() - start)
            grid = x.reshape(shape)
            applied = (0.5 + 2 * dim) * grid
            for ax in range(dim):
                applied -= np.roll(grid, 1, axis=ax) + np.roll(grid, -1, axis=ax)
            residual = np.linalg.norm(applied.ravel() - rhs) / np.linalg.norm(rhs)
            if not residual < 1e-10:
                raise AssertionError((shape, residual))
            ns = statistics.median(timings)
            print(f"{dim},{side},{n},{ns/1e6:.4f},{ns/(n*np.log2(n)):.3f},{residual:.3e}")


if __name__ == "__main__":
    periodic_sweep()
