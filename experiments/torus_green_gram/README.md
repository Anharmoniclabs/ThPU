# AnharmonicLabs · WARP Green-Gram Woodbury Experiment (November 2, 2026)

## What this tests

This reproduces the user's periodic-grid defect benchmark using their supplied original Python script, and compares the original **explicit Green-response Woodbury** method with an independent **implicit Green-Gram Woodbury** variant and sparse LU. It is a CPU research experiment, **not** a hardware benchmark or a novel theorem.

The method solves `(L0 + U diag(delta) U.T + mu I)x = b` on unit-weight square periodic graphs with known coordinates. Edits alternate removing one existing grid edge and adding one non-edge, with nested random seeded defect sets. All solves use four complex right-hand sides and `mu=0.5`.

## Mathematical algorithm

1. `R = (L0 + mu I)^(-1)` is evaluated with a 2D FFT. Its point-impulse response `G = ifft2(1 / symbol)` is a periodic Green function.
2. For edit columns `u_i = e_ai-e_bi`, compute the Gram matrix `K_ij` from four lookups:
   
   `G(ai-aj) - G(ai-bj) - G(bi-aj) + G(bi-bj)` (periodic coordinate differences).
3. Factor the `k x k` matrix `diag(1/delta) + K` once.
4. Per batch, calculate `y = R b`, solve `alpha = (diag(1/delta)+K)^(-1) U.T y`, then calculate `x = R(b-U alpha)`.

The original method already computes one Green function, then builds/stores `Z=RU` by rolling `G` across the *entire grid* for every edited edge. The new method avoids the `N x k` response array and its `k` rolled full-grid columns, at the cost of an additional FFT-based solve per batch. It does **not** save `k` FFTs (the original never performed them).

**Asymptotic setup:** original `O(N log N + Nk + k^3)` and new `O(N log N + k^2 + k^3)` (ignoring small factors). **Memory:** original `O(Nk+k^2)`, new `O(N+k^2)` for fixed RHS count. The dense `k^3` factorization still eventually dominates, so sparse LU can win at large `k`.

## Reproduce

Requires NumPy, SciPy, Python 3.12+; no CUDA needed. The script itself sets standard BLAS thread environment variables to one before importing NumPy and SciPy.

```bash
python -m pip install 'numpy>=2.0' 'scipy>=1.14'
python warp_green_implicit.py --repeat 5 > green_results.csv
python validate_geometry.py
```

The original source is included as `warp_torus_defects.py` and is used to share identical edit generation and sparse/explicit baselines. To reproduce original output on your machine, run `python warp_torus_defects.py > rerun_original.csv`.

More exhaustive defect sweeps can use `--defects 64 96 112 128 --seeds 37 71 101 113 177 --repeat 5` with `--sides 16` or `--sides 32` as needed. **Do not use different-run absolute milliseconds as comparable samples.** Use paired methods *within the same run*, as hardware load was observed to vary.

## Key observed results (our CPU; medians of per-seed setup plus 4-RHS batch)

### Same 3-seed / 5-repeat run

| Nodes | k edits | Explicit Green response | New implicit Green-Gram | Sparse LU |
|---:|---:|---:|---:|---:|
|256|16|0.537 ms|0.409 ms|1.315 ms|
|256|64|3.392 ms|0.957 ms|1.696 ms|
|1024|16|0.821 ms|0.526 ms|5.484 ms|
|1024|64|3.674 ms|1.266 ms|6.367 ms|

In this matched run, the new implementation was ~3.54x faster than original at 256/k64, and ~2.90x at 1024/k64. These results differ from the user-reported original CPU totals because the execution environment differs.

### Additional five-seed boundary tests (5 repeats)

| Nodes | k edits | Implicit | Sparse LU | Cases where implicit wins |
|---:|---:|---:|---:|---:|
|256|64|1.037 ms|2.501 ms|5/5|
|256|96|2.432 ms|3.544 ms|5/5|
|256|112|3.154 ms|3.088 ms|2/5|
|256|128|5.157 ms|3.306 ms|1/5|
|1024|128|2.660 ms|7.365 ms|5/5|
|1024|192|4.837 ms|8.251 ms|5/5|
|1024|256|18.195 ms|14.521 ms|2/5|
|1024|320|33.826 ms|20.670 ms|0/5|

The crossover region is **hardware- and workload-dependent**, with a noisy region around 256/112 edits and 1024/256 edits on this CPU. A separate 3-seed test at 1024/256 showed the implicit method *slightly faster*, illustrating the instability of small margins. This is evidence for **measurement-based dispatch**, not a universal k threshold.

Numerics: Across 110 timed cases, the largest measured relative solution error against sparse LU was on the order of `1e-15`; all asserted error/residual tolerances were `<=1e-10`. Green-Gram entries matched explicit response extraction within floating-point rounding. Known coordinate-map permutation tests matched sparse LU around 1e-15; deliberately forgetting the coordinate map produced order-one errors.

## Architecture implications

- Keep the direct `Lz = L0 z + U C U.T z` as a stencil-plus-edge-scatter operation. **No Woodbury required** for direct graph multiplication.
- Reserve Green-Gram Woodbury for inverse or smoothing operations with a **known periodic coordinate map** and a relatively small edit set.
- A host solver dispatcher should choose among `explicit`, `implicit`, and `sparse LU` from calibrated `(N, k, #RHS, solve reuse, hardware)` measurements. Native Q1.15 graph RTL cannot currently implement FP64/complex Woodbury just because the mathematical algorithm exists.
- For repeated solves against the same graph, consider retaining the original explicit `Z` to save the second FFT per solve if memory permits.
- Improving the linear solver does not by itself establish faster graph coloring or an improved lower-bound certificate.

## Files

- `warp_torus_defects.py` and `results.csv`: user-supplied original reference.
- `warp_green_implicit.py`: new solver and 3-way timed comparison.
- `green_results.csv`, `green_high_defect_results.csv`, `green_mid_*.csv`: first independent sweeps.
- `crossover_*.csv`: five-seed boundary and stability checks. Run configurations differ; don't pool runtimes blindly.
- `validate_geometry.py`, `geometry_results.json`: permutation-map positive/negative controls.
- `environment.json`: this independent execution environment.
- `summary.json`: aggregate accuracy and data inventory.
## Codespaces and automated regression

This experiment is stored under `experiments/torus_green_gram/` in Anharmoniclabs/warp,
separately from the Q1.15 Topological GPU RTL. These CPU complex-valued solvers
are not yet implemented in the GPU ISA or RTL.

~~~bash
cd /workspaces/warp/experiments/torus_green_gram
bash run_codespace.sh
# Build outputs: build/green_smoke.csv and build/geometry_smoke.json
# Full benchmark (heavier):
.venv/bin/python warp_green_implicit.py --repeat 5 > build/green_results_full.csv
# 256-vertex crossover sweep (heavier):
.venv/bin/python warp_green_implicit.py --sides 16 --defects 64 96 112 128 --seeds 37 71 101 113 177 --repeat 5 > build/crossover_256_rerun.csv
~~~

The correctness gate uses 16 deterministic paired solves and permutation controls.
The CI timing smoke is informative; CPU speed thresholds are not pass/fail checks.
All nine source benchmark CSVs and environment metadata are version-controlled
under `evidence/`. The geometry validator was adjusted to accept CLI arguments
and portable output paths; the original numerical benchmark and new solver
are otherwise retained as separate files for reproducibility.

## ThPU CUDA validation (Google Colab)

Open [ThPU_CUDA_GreenGram_Journal.ipynb](../../notebooks/ThPU_CUDA_GreenGram_Journal.ipynb) in Google Colab (for private GitHub repositories, sign in and grant Colab repository access, or upload the notebook manually). Select **Runtime → Change runtime type → GPU** and run all cells.

The journal is self-contained: it embeds the verified source so no token or private repo clone is needed after the notebook opens. By default it uses a small quick test; change `QUICK = False` to run the full 256/1024-vertex sweep. Results include `results.csv`, `summary.json`, and `environment.json`. The computational backends use **complex128**, synchronization, explicit CPU↔GPU transfers and numerical residual checks. It will fail when CUDA is missing, rather than silently substituting CPU.

The tested CLI source can be inspected with:

```bash
python experiments/torus_green_gram/thpu_cuda_benchmark.py --print-source > /tmp/thpu_cuda_full_source.py
python experiments/torus_green_gram/thpu_cuda_benchmark.py --smoke-cpu
```

The GPU dense-LU baseline is a generic CUDA library reference, not a tuned CUDA sparse-direct implementation. This benchmark does not measure a physical ThPU processor.
