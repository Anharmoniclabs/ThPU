"""CPU Green kernels from periodic covers of rectangular grids.

The physical operator is the unit-weight nearest-neighbor graph Laplacian,
plus a positive shift. Dirichlet additionally grounds each missing neighbor.
"""
import itertools
import math
import operator
import warnings

import numpy as np



class GreenGrid:
    """A shifted clean-grid inverse and an implicit factorization of edge edits.

    Vertex IDs are C-order flat indices. In the twisted grids, crossing the
    first-axis seam reverses the second coordinate, y -> ny - 1 - y.
    """

    def __init__(self, shape, topology="periodic", shift=0.5):
        self.shape = tuple(operator.index(n) for n in shape)
        if not 1 <= len(self.shape) <= 4 or min(self.shape) < 1:
            raise ValueError("expected one through four positive grid extents")
        if topology not in ("periodic", "free", "dirichlet", "mobius", "klein"):
            raise ValueError("unknown topology")
        if topology in ("mobius", "klein") and len(self.shape) != 2:
            raise ValueError("the twisted strip and bottle require two dimensions")
        if not np.isfinite(shift) or shift <= 0:
            raise ValueError("GreenGrid requires a strictly positive finite shift")
        self.topology = topology
        self.vertices = math.prod(self.shape)
        self.axes = tuple(range(len(self.shape)))
        phys = np.unravel_index(np.arange(self.vertices), self.shape)

        if topology == "periodic":
            self.cover_shape = self.shape
            self._images = [(1, phys)]
        elif topology in ("free", "dirichlet"):
            grounded = topology == "dirichlet"
            self.cover_shape = tuple(2 * (n + grounded) for n in self.shape)
            center = tuple(q + int(grounded) for q in phys)
            images = []
            for reflect in itertools.product((False, True), repeat=len(self.shape)):
                # Free: even about the half-cell face. Dirichlet: odd about the wall.
                coords = tuple(((-q if grounded else -q - 1) % p) if flip else q
                               for q, flip, p in zip(center, reflect, self.cover_shape))
                sign = -1 if grounded and sum(reflect) % 2 else 1
                images.append((sign, coords))
            self._images = images
        else:
            nx, ny = self.shape
            x, y = phys
            strip = topology == "mobius"
            self.cover_shape = (2 * nx, (2 if strip else 1) * ny)
            self._images = [(1, (x, y)), (1, (x + nx, ny - 1 - y))]
            if strip:
                self._images += [(1, (u, 2 * ny - 1 - v)) for _, (u, v) in self._images]

        symbol = np.full(self.cover_shape, float(shift))
        for axis, n in enumerate(self.cover_shape):
            dims = [1] * len(self.shape)
            dims[axis] = n
            symbol += (4 * np.sin(np.pi * np.arange(n) / n) ** 2).reshape(dims)
        self._inverse_symbol = 1 / symbol
        self._kernel = None

    def solve_clean(self, rhs):
        """Solve for one vector or a column batch on the physical grid."""
        rhs = np.asarray(rhs, dtype=np.complex128)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.vertices:
            raise ValueError("RHS must have shape (vertices,) or (vertices, batch)")
        batch = rhs.reshape(self.vertices, -1)
        extended = np.zeros((*self.cover_shape, batch.shape[1]), dtype=np.complex128)
        for sign, coords in self._images:
            extended[coords] = sign * batch
        spectrum = np.fft.fftn(extended, axes=self.axes)
        spectrum *= self._inverse_symbol[..., None]
        solution = np.fft.ifftn(spectrum, axes=self.axes)
        return solution[self._images[0][1]].reshape(rhs.shape)

    def _entries(self, rows, cols):
        """G on requested vertex pairs, summed over signed source images."""
        if self._kernel is None:
            self._kernel = np.fft.ifftn(self._inverse_symbol, axes=self.axes).real
        physical = self._images[0][1]
        block = np.zeros((len(rows), len(cols)))
        for sign, image in self._images:
            distances = tuple((u[rows, None] - v[None, cols]) % period
                              for u, v, period in zip(physical, image, self.cover_shape))
            block += sign * self._kernel[distances]
        return block

    def factor(self, changes, *, solve_small=None):
        """Factor signed edge updates (u, v, delta) once; return a reusable solve."""
        changes = np.asarray(changes)
        if changes.shape in ((0,), (0, 3)):
            return self.solve_clean
        if (changes.ndim != 2 or changes.shape[1] != 3 or np.iscomplexobj(changes)
                or not np.isfinite(changes).all()):
            raise ValueError("expected finite real (u, v, delta) rows")
        ends = changes[:, :2]
        if np.any(ends != np.floor(ends)) or np.any(ends < 0) or np.any(ends >= self.vertices):
            raise ValueError("edge endpoint outside grid or non-integer endpoint")
        a, b = ends.astype(np.intp).T
        delta = changes[:, 2].astype(float)
        if np.any(a == b) or np.any(delta == 0):
            raise ValueError("edits require distinct endpoints and nonzero weights")
        small = self._entries(a, a) - self._entries(a, b)
        small -= self._entries(b, a)
        small += self._entries(b, b)
        small[np.diag_indices_from(small)] += 1 / delta
        # Embedders such as Blender can provide a small dense solver using
        # bundled NumPy. Ordinary callers retain reusable SciPy LU factors.
        if solve_small is None:
            from scipy.linalg import LinAlgWarning, lu_factor, lu_solve
            with warnings.catch_warnings():
                warnings.simplefilter("error", LinAlgWarning)
                try:
                    factors = lu_factor(small.astype(np.complex128), overwrite_a=True)
                except LinAlgWarning as exc:
                    raise np.linalg.LinAlgError("singular Green-Gram update") from exc

            def correction(v):
                return lu_solve(factors, v)
        else:
            def correction(v):
                return solve_small(small, v)

        def solve(rhs):
            y = self.solve_clean(rhs)
            alpha = correction(y[a] - y[b])
            corrected = np.array(rhs, dtype=np.complex128, copy=True)
            np.add.at(corrected, a, -alpha)
            np.add.at(corrected, b, alpha)
            return self.solve_clean(corrected)

        return solve
