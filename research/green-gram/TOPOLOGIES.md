# Green–Gram on five rectangular grid geometries

`GreenGrid(shape, topology, shift).factor(edits)` returns a CPU solver for vectors or column batches of right-hand sides. An edit `(u, v, w)` adds a signed undirected edge of weight `w` between two C-order vertex IDs. Removing an existing unit edge uses `w=-1`. The clean operator is the nearest-neighbor Laplacian plus the positive diagonal shift. This implementation extends the journal’s periodic solver to the following discrete geometries.

| Topology | Physical boundary or seam | Periodic FFT cover |
|---|---|---|
| `periodic` | Wrap each coordinate | Original extents |
| `free` | At a box face, omit the missing graph edge | Double each extent and extend evenly about each half-cell face |
| `dirichlet` | Every missing neighbor connects to a fixed zero value | For extent n use period 2(n+1). Put interior points at 1 through n and extend oddly about the walls |
| `mobius` | Crossing the x seam reverses y. The two horizontal edges have free boundary conditions | Size (2nx, 2ny), with a reflected copy across the seam and an even extension across the free faces |
| `klein` | Crossing the x seam reverses y. The y coordinate wraps periodically | Size (2nx, ny), with a reflected copy across the x seam |

On the double cover the seam copy of (x, y) sits at (x+nx, ny−1−y). Each cover Laplacian preserves the extended data’s reflection or shift symmetry. Applying its shifted FFT inverse and restricting to the physical vertices therefore gives the clean physical inverse. For Dirichlet, odd reflection keeps the omitted boundary rows at zero.

The same symmetry gives the physical inverse entry at (u, v) as a signed sum of periodic Green kernel values between u and the images of v. Four such entries produce each edge-pair term in the small Gram matrix. The edited solve uses the usual Woodbury update and two clean inverses. A dense LU factors the k-by-k update. The implementation requires positive finite shift, and the edited operator must remain nonsingular. The tested shifts on edited grids are 0.1, 0.5 and 2. Arbitrarily small shifts and unrestricted negative weights can lose numerical accuracy.

## Cost

Let P denote the number of vertices on the cover, m the number of images per physical vertex, r the number of right-hand sides and k the number of edited edges. The clean batched inverse costs O(r P log P). Constructing the scalar Green kernel once costs O(P log P). For fixed dimension, the Gram assembly costs O(m k²), then dense factorization costs O(k³). Each edited solve also performs O(r k²) triangular work. Arrays include cover FFT workspaces O(r P), orbit coordinates O(m d N), factors O(k²) and small RHS data O(k r). The solver never forms the N-by-k response matrix. For periodic tori P=N. Cover overhead for reflected boxes grows with dimension. The API supports box dimensions 1 through 4 and the two specified 2D seam rules.

## Verification

```sh
PYTHONPATH=src python -m pytest -q tests/test_geometries.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python benchmarks/geometry_scaling.py
```

The sparse oracle visits both neighbors on each physical axis. It applies the free face, grounded face and twisted seam directly, without using any kernel or cover code. The randomized checks used eight seeds per shape, a clean and an edited graph, and both a three-column complex batch and a real vector on each of the 112 settings. Both solution error and residual are evaluated per column.

| Physical grid | Vertices | Largest relative solution error | Largest relative residual |
|---|---:|---:|---:|
| Periodic 5 × 6 | 30 | 3.78e−15 | 1.78e−15 |
| Periodic 3 × 4 × 5 | 60 | 5.10e−15 | 1.78e−15 |
| Periodic 3 × 3 × 4 × 3 | 108 | 5.07e−15 | 1.54e−15 |
| Free 5 × 6 | 30 | 3.08e−15 | 1.84e−15 |
| Dirichlet 5 × 6 | 30 | 1.28e−15 | 9.11e−16 |
| Möbius 5 × 6 | 30 | 3.59e−15 | 2.03e−15 |
| Klein 5 × 6 | 30 | 5.05e−15 | 2.31e−15 |

The separate scaling CSV records one warmup and the median of seven solves of one complex RHS on each clean grid, with setup excluded. Each residual comes from direct periodic stencil application. The sweep reaches 262,144 vertices in 3D and 331,776 in 4D. Its largest residual is 7.84e−16. The normalization by N log₂ N makes overhead visible. Finite timings characterize this CPU implementation on the sampled sizes, while the asymptotic operation count follows from the FFT algorithm.
