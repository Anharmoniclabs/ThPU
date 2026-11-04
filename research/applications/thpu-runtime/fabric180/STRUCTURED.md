# Native structured tile operations

The C ABI in [structured.h](structured.h) exposes a prepared FP64 operator to native clients. Its implementation is in the fabric layer, beneath application adapters. Linux x86-64 builds produce `libthpu_structured_tiles.so` alongside `libthpu_compute.so`. C, C++ and System V assembly callers can submit a batch of right-hand sides without a renderer, model, or Python runtime.

## Accepted operations

- A real Toeplitz product accepts the actual first column and first row of G. Each output is G times one contiguous input vector. It uses the existing native FFTW Toeplitz engine.
- An edited solve accepts the first row and column of a symmetric Toeplitz G representing the positive-definite clean inverse, plus per-RHS edges (a,b,delta). For incidence vectors b and diagonal D of negative edge changes, the returned vector solves (G⁻¹ + B D Bᵀ)x = rhs. The backend computes G·rhs, factors the negated small Green–Gram system by Cholesky and applies the correction. It rejects invalid indices, unsupported edit signs and nonpositive correction pivots. The caller supplies a valid clean inverse. The ABI does not infer or prove that an arbitrary dense matrix fits this representation.

On each eligible parallel submission the existing scheduler spreads independent RHS ranges over 144 compute addresses and requires 18 group publications. Each worker owns its FFT plan and scratch. A persistent handle can reuse these across submissions. Short, lightly edited batches (at most 16,384 input values and five edits per RHS on average), one-worker configurations and single RHS calls execute directly. The receipt distinguishes this shortcut from actual group dispatch. The crossover policy is a starting heuristic.

Identical ordered edits reuse the last Cholesky factor on that worker. Repeated correction columns may be cached up to 1 MiB per worker. On supported Linux x86-64 CPUs a handwritten AVX2 multiply/subtract routine applies those columns, preserving scalar rounding order and handling tails. Other CPUs use the portable C++ update. Returned statistics distinguish task ownership, FFT library applications, factorizations reused and elements updated by the ASM routine. Native arithmetic does not increment logical tile-ISA QMUL instruction counts.

## Native calling sequence

1. Call `thpu_structured_create(n, column, row, workers)` for an immutable operator. The engine copies coefficients. Check for a null result.
2. Call `thpu_structured_apply(plan, batch, rhs, result, offsets, edits, count, &receipt)`. Buffers contain contiguous batch-major doubles and must be disjoint. For plain products pass null edit arrays and zero count. Edited batches use offsets of length batch+1, at most 256 edits per RHS. On failure, discard the output and read `thpu_structured_error()` on the calling thread.
3. Reuse the plan for subsequent data. Concurrent submissions to a handle serialize. After callers have finished, release it with `thpu_structured_destroy(plan)`.

The Blender lighting adapter is the first production caller of this new ABI. It supplies the scanline coefficients and edge edits. Its existing external entry point and numerical controls remain available. The RFT daemon already calls the lower-level complex Toeplitz library and keeps its own accumulation path. Grok and LTX packed learned-weight matrix products, general rasterization and independent tile instructions continue to use their current kernels. There is no measured full-model or whole-render gain attributable to this revision.

## Build and verify without a model

In a Fabric180 Codespace checkout, use the installed FFTW library identified by your runtime status. From the repository root:

```bash
S=research/applications/thpu-runtime
COMPUTE=/absolute/path/to/installed/rft/libthpu_compute.so
OUT=$(mktemp -d)
ln -s "$(realpath "$COMPUTE")" "$OUT/libthpu_compute.so"
python3 "$S/fabric180/build_structured.py" --compute "$COMPUTE" --out "$OUT/libthpu_structured_tiles.so"
OPENBLAS_NUM_THREADS=1 python3 "$S/fabric180/test_structured.py" "$OUT/libthpu_structured_tiles.so"
```

The existing `compute/graphics/run.py` command builds and links the same library in its private overlay. A fresh 180-profile startup builds the library and runs the general fabric tests. Archived binary releases retain their original implementations.

## Evidence

[Native tests and raw timings](../../../evidence/shared-structured/benchmark.json) cover asymmetric unedited products, symmetric edited systems, independent dense oracles, concurrent submissions, changed edit lists, failed downdates followed by recovery, small-batch bypass, high owner IDs, and previous-vs-current graphics ABI comparisons. Times refer to synthetic input batches. The matched assembly comparison uses the same shared C++ source and three workers on both sides; build the portable control without THPU_GREEN_AVX2 and without the .S file, with the same -O2 and -ffp-contract=off flags. Use `test_structured.py LIB --scalar-engine PORTABLE` to repeat it. Comparing against the former serial adapter also changes the scheduling and setup costs. Neither comparison predicts speed for unrelated instructions.
