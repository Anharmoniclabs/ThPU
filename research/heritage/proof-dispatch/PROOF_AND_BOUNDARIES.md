# AnharmonicLabs WARP — Structural solver proof gate

## Claim 1 — Exact computation (mathematical proof)

Let the `m × m` unit-weight periodic grid have `N=m²` vertices, let `L0` be its combinatorial Laplacian and let `μ>0`. Put `A0=L0+μI`. For `k` edited edges, form `U=[e_u-e_v]` and diagonal `C=diag(δ_j)` with nonzero signed weights. Let `A=A0+U C Uᵀ` be nonsingular (for the tested edge deletions/additions, all final weights are nonnegative and `μ>0`, so it is positive definite). Then:

`A^{-1} b = R b − R U (C^{-1}+Uᵀ R U)^{-1} Uᵀ R b`, with `R=A0^{-1}`.

**Proof:** Multiply the right-hand side by `A0+UCUᵀ`, expand and use `(C^{-1}+UᵀRU)` to cancel the U-space correction. This is exactly the Woodbury identity. There is no approximation in exact arithmetic.

`L0` is translation-invariant on the torus, so `R_{uv}=G((u-v) mod m)` for the inverse Fourier transform `G` of `1/(μ+4 sin²(π p/m)+4 sin²(π q/m))`. Therefore the entries of `H=Uᵀ R U` are exactly:

`H_ij = G(u_i-u_j)-G(u_i-v_j)-G(v_i-u_j)+G(v_i-v_j)`.

The solver first calculates `y=R b`, then `α=(C^{-1}+H)^{-1} Uᵀ y`, then returns `x=R(b-Uα)`. This is algebraically identical to the Woodbury expression, without allocating an `N×k` response array. FFTs introduce floating-point error, measured by the residual and sparse-LU cross-check.

## Claim 2 — Operation/memory upper bounds for this implementation

For fixed RHS count `s`, constructing the torus Green function takes `O(N log N)` arithmetic and `O(N)` memory. Constructing `H` via four lookups per pair takes `O(k²)` arithmetic and memory. Factoring the dense k-by-k correction costs `O(k³)` operations. Applying the inverse on `s` right-hand sides costs `O(s N log N + s k² + s k)` arithmetic (two FFT-based inverse applications and one triangular solve). Explicit Woodbury also stores `Z=R U`, requiring `Θ(Nk)` additional scalars; the implicit method does not. Total working storage for the implicit solver is `O(N + k² + Ns + ks)`. These are **algorithm-family bounds**, not a new complexity class and not a universal lower bound for arbitrary sparse solvers.

When `k` is fixed independently of `N`, this gives `O(N log N)` FFT-based computation for the *specified periodic-grid-with-edits problem*. Sparse direct solvers can also exploit the same structure or reorder the graph; **do not claim a universal asymptotic lower bound on sparse LU from these measurements.**

## Claim 3 — Held-out empirical comparative performance

The executable benchmark `dispatch_proof.py` uses the same positive-shifted complex Laplacian and four identical complex RHS for both methods. It calibrates the choice for each `(N,k)` using seeds 37 and 71, and tests the choice on **unseen seeds** 113 and 177. For each sample it records the median of three complete **setup + one batch solve** measurements. The test grid uses N in {256,1024} and k in {0,4,16,64,128}. This is a narrow, honest validation of one dispatcher, not a general learned policy.

The measured aggregate in this environment (20 held-out cases):

- always sparse LU: 71.539668 ms
- always implicit Green-Gram: 18.817096 ms
- calibration-selected strategy: 17.708234 ms
- dispatcher speedup versus always LU: 4.03991×
- dispatcher speedup versus always Green-Gram: 1.06262×
- maximum relative solution error (all calibration and held-out): 7.784e-16
- maximum relative residual: 6.744e-16

**Limitations:** Calibration cost is **not** included in the held-out totals. Reported total is a sum of independently timed cases; it does not measure Python dispatch overhead, repeated graph reuse, or cross-hardware portability. The tested `k` values are discrete rather than continuous. The calibration is a lookup keyed on **known** vertex count and edit count and therefore cannot infer unknown geometry. The calculations run on a single-thread CPU; no CUDA hardware is available in this runtime. Solver performance will vary with BLAS, compiler, load, and graph instances.

## What is not proven

- Faster than optimized cuSOLVER or GPU sparse/direct solvers, or a complete CUDA-backed workload.
- Faster on *all* graphs or *all* values of N,k,s, especially when k grows proportionally to N.
- Superiority of Topological GPU RTL, silicon area, watts, or clocks (this implementation is CPU Python/SciPy).
- Any increase in the mathematical complexity of the problem or a separation of complexity classes.
- A universally faster processor: even theoretically no physical machine can be faster on every possible program under arbitrary choices of workload and latency definition.

## Reproduce

`OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python dispatch_proof.py --repeats 3`

Outputs `all_cases.csv`, `heldout.csv`, `summary.json`. For CUDA claims, add an *independently executed* matched-GPU implementation on available NVIDIA hardware with synchronized timing, data transfer separately reported, and numerical correctness checks. The present CPU-only experiment cannot answer that question.
