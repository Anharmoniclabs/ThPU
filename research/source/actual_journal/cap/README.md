# Stock SciPy denoising under a real Linux process limit

Run on a Linux CPU using the ThPU validation package and a NumPy/SciPy environment. From the workspace containing the supplied package, run

```bash
PYTHONPATH=ThPU/src python actual_journal/cap/run.py
```

All workers hide the optional PyTorch import before loading the journal; every method is CPU-only. The address-space size of Python, shared libraries and allocator arenas depends on the installation. The default 384 and 1024 MiB limits reproduce this host's experiment. The JSON reports actual soft and hard `RLIMIT_AS` observed by each child, before/after status when available, process exit, error text, independent-oracle relative error, residual and iteration count. `VmPeak` and `VmHWM` in the process snapshots are virtual and resident high-water marks respectively, in KiB. `Threads` is a count. Absolute address-space limits cover existing executable mappings, heap, stacks and shared libraries. This experiment runs on a CPU, so these figures describe host process memory.

## Application and dispatch

The stock public entry point is `scipy.sparse.linalg.cg(A, b, M=LinearOperator(...))`. This is a new graph-denoising client of SciPy's documented preconditioner interface. It applies the same grayscale image, sparse matrix, solver tolerances and maximum iterations to each strategy. No SciPy source modifications are required.

The image equation is `(L + W)x = W y`. Here `y` is a noisy synthetic image, `L` is the edge-edited torus Laplacian, and `W` is positive spatially varying data fidelity. The two Green preconditioners implement the inverse of `L + 0.5 I`. The spatial weight differs from the constant base shift, so CG iterates even with the Green inverse. The implicit preconditioner calls the journal's CPU factory. The explicit equivalent stores one real `N × k` response table and builds it in 64-row blocks to bound index temporaries. The ordinary control uses a diagonal Jacobi preconditioner. The first call to SciPy's preconditioner constructs the selected backend. A separate direct oracle independently constructs the base grid by Kronecker sums and the edge edits by incidence matrices, then factors the resulting sparse matrix with SuperLU.

The controller launches a fresh process per method, limit and repeat. It sets both Linux `RLIMIT_AS` values in the child before exec of the Python interpreter. All reference comparisons use full-precision arrays before output quantization. `input.pgm` and `denoised.pgm` are the actual input and tight-cap implicit result encoded as 8-bit grayscale images for inspection.

## Measured run

The 192 × 192 grid has 36,864 vertices and 768 edits. Two fresh runs per entry produced the following results.

| Preconditioner | 1024 MiB limit | 384 MiB limit | CG iterations when successful |
|---|---|---|---:|
| Implicit Green–Gram | Passed twice | Passed twice | 15 |
| Explicit Green–Gram | Passed twice | Allocation failed twice | 15 |
| Ordinary Jacobi | Passed twice | Passed twice | 53 |

Both tight-cap explicit workers reported a 216 MiB float64 allocation failure at creation of the `(36864, 768)` response table. The implicit result had relative error `1.073e-13` against the independently assembled direct oracle. The largest relative error among all successful methods was `3.179e-13`. Image error relative to the clean test chart fell from RMSE `0.09708` to `0.03251`.

The controlled result demonstrates that this explicit representation excludes this workload at this enforced host address-space limit; the implicit route and an ordinary sparse route both complete it. The application intentionally chooses a preconditioner through a public library API. This directly tests that integration contract, with no implication of automatic interception of arbitrary applications, additional physical RAM or GPU VRAM behavior.
