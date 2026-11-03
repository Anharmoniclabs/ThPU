# AnharmonicLabs ThPU validation

This package tests Green–Gram solvers for shifted, edge-edited grid Laplacians. The central regression compares the solution and the equation residual to an independently assembled sparse reference. Both must be finite and strictly below `1e-10`, including each right-hand side separately in the randomized journal sweep.

## Run the tests

From this folder on Linux, WSL or Colab, with Python 3.10 or newer:

```sh
python -m pip install -e '.[test]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q \
  --thpu-report reports/journal_cpu.json \
  --thpu-stabilized-report reports/stabilized_cpu.json
```

The default runs 2,048 seeds on each CPU implementation and exercises the archived WARP `run(args)` on the same seed range. For a short check, append `--thpu-seeds 24`. Replay an individual case with `--thpu-start-seed 123 --thpu-seeds 1`. The supplied GitHub Actions workflow runs the suite on pushes and pull requests when this package is the repository root. It uploads both per-seed reports. For Colab, upload the ZIP, run `!unzip -qo /content/AnharmonicLabs_ThPU_Validation.zip -d /content`, then `%cd /content/ThPU` and prefix the two shell commands above with `!`.

## Reproduced CPU results

The full installed-package run finished with 43 pytest tests passed, 122 unittest subtests passed, and one CUDA test skipped. This host had no CUDA device or PyTorch package. The exact output is in `benchmarks/profiles/pytest_run.txt`.

| Path | Cases | Largest relative solution error | Largest relative residual |
|---|---:|---:|---:|
| Journal CPU Green–Gram, worst individual right-hand side | 2,048 | 7.99e−15 | 7.54e−15 |
| Stabilized CPU Green–Gram, same cases and metric | 2,048 | 6.91e−15 | 6.27e−15 |
| Original WARP `run(args)`, batch norm | 4,096 | 6.24e−16 | 7.82e−16 |
| Five grid geometries, worst individual right-hand side | 112 | 5.10e−15 | 2.31e−15 |

Seeds 0–2047 each generate a graph and RHS on one of 300 parameter combinations. Each consecutive block of 300 seeds spans sides 4, 5, 8, 12 and 16, edit counts 0, 1, 4, 8 and 16, RHS counts 1, 2, 3 and 8, and shifts 0.05, 0.5 and 2. The independent oracle builds the clean cycle Laplacians with Kronecker sums and applies edge-incidence updates. The original driver uses 16 vertices, zero or four defects, two RHS and shift 0.5. Its two settings reuse each seed. All three seeded runs cover the same 2,048 seed IDs.

The rectangular-grid extension handles periodic, free-edge and grounded Dirichlet boundaries, plus discrete Möbius and Klein seams. Its independent oracle assembles the stencil on the physical mesh. Clean periodic scaling was also measured through 262,144 vertices in 3D and 331,776 vertices in 4D. See `TOPOLOGIES.md` for definitions and cost by problem dimension.

## A reproducible failure at small shift

On a 6 × 6 grid, remove all four edges at vertex zero. There are two connected components. At positive shift μ, each component's constant mode has eigenvalue μ, so the matrix has a unique solution even after the cut. At μ = 0, there are two unconstrained constants. A solution then requires zero-sum forcing separately on each component and a choice of gauge. The stabilized CPU wrapper rejects μ = 0 before FFT setup. Tiny tests use a pseudoinverse solely to verify compatibility and nonuniqueness.

For μ = 1e−8 the shifted matrix has measured condition number 7.88e8. Forcing with componentwise constants plus known fluctuations gives an exact manufactured solution against which both solvers can be checked.

| CPU method | Relative solution error | Relative residual |
|---|---:|---:|
| Original notebook | 0.23777 | 0.25586 |
| Stabilized CPU variant | 2.35e−18 | 3.39e−9 |
| Sparse LU | 9.59e−10 | 1.82e−8 |

The variant removes the uniform Fourier mode from the four Green differences and solves for each component's constant analytically. This fixes the all-constant example exactly at this shift. The mixed case still exceeds the strict residual threshold. The conditioning CSV preserves these failed accuracy gates. Passing pytest here means the suite detected the limitation as designed. The variant's connectivity analysis adds setup work, and the archive has no timings for this variant.

## What the T4 archive measured

The supplied ZIP contains 30 rows from PyTorch 2.11.0+cu130 on a Tesla T4. All five backends solved the same complex128 systems. The grid has 64 or 256 vertices, four complex RHS, shift 0.5, and a single seed, 37. The audit checks rows, totals, summary and source identity. The largest archived solution error was 8.05e−16 and the largest residual was 8.16e−16.

CPU Green–Gram was fastest in all six modeled setup-plus-one-batch cases. The CUDA Green–Gram totals were 2.56–5.50 times the CPU Green–Gram totals. CPU sparse LU was fastest in five of the six modeled 16-batch cases. At 256 vertices and zero defects the warmed CUDA Green–Gram batch alone took 0.209 ms against 0.287 ms on CPU Green–Gram. That row illustrates how removing setup and transfers can change the result.

The journal computes total time as setup + one host-to-device input transfer + batches × (solve + device-to-host output transfer), using separately timed medians. The 16-batch totals therefore model reuse of one uploaded RHS. Directly timed fresh-batch and resident CUDA runs require a CUDA machine. The archive’s generic GPU baseline is dense LU. An optimized GPU sparse comparison remains open.

## Defect scaling and memory

On the local AMD EPYC CPU (one BLAS thread, three graph seeds), the dense correction's LU alone overtook sparse factorization between sampled edit counts 128 and 256 at N=256 and between 256 and 512 at N=1024. At N=256 the total for setup and one batch favored sparse LU earlier, between 64 and 128 edits. These brackets describe the measured grids and machine. Timings change with graph fill-in, factor reuse, hardware and implementation.

The journal's implicit path stores the FFT grid and dense k × k correction. Avoiding an N × k response table leaves O(N + k²) storage for fixed batch size. For r right-hand sides, include O(Nr + kr) temporary storage. The legacy driver deliberately materializes the response table for its explicit comparison. Memory measurements therefore isolate each solver in its own process. At N=1024, k=512 the traced setup-and-solve peak was 10.04 MiB for implicit and 16.17 MiB for the explicit control. Some native allocations sit outside Python tracing. The Linux host exposed no usable cache-miss counters for this run. The profiler includes a perf workflow for hosts with access to hardware counters.

See `benchmarks/profiles/profile_notes.md` for factor-only and solve timing details, trace scope and all sampled crossover brackets.

## Sources and reproduction

| File or command | Purpose |
|---|---|
| `evidence/ThPU_CUDA_GreenGram_Journal.ipynb`, `evidence/thpu_cuda_journal_quick.zip` | Unchanged inputs. A source test matches every extracted Python definition to notebook cell index 3. |
| `src/thpu_engine/journal.py` | Original CPU and CUDA definitions with optional PyTorch import. The notebook remains the original T4 benchmark entry point. |
| `src/thpu_engine/core_solver.py` | Checked torus problem generator and separate stabilized CPU solver. |
| `python -m thpu_engine.validation --backend cpu --seeds 2048 --report reports/cpu.json` | Run the independent seed gate without pytest. Use `--backend cpu_stabilized` to test the variant. |
| `python legacy/check_legacy.py --report reports/legacy.json` | Call the historical driver directly and verify its emitted metrics. See `legacy/README.md` for source hashes. |
| `python -m thpu_engine.conditioning reports/conditioning.csv` | Recreate the 48 measurements for the isolated-vertex stress test. |
| `python benchmarks/audit_journal.py evidence/thpu_cuda_journal_quick.zip --json reports/audit.json` | Recompute the T4 archive comparisons. |
| `python benchmarks/profile_cpu.py --out reports/cpu_profile` | Run Linux factor, assembly, wall-clock, memory and hardware-counter measurements on this host. |
| `python benchmarks/geometry_scaling.py` | Print the periodic 3D/4D scaling sweep as CSV. |

### Run the CUDA accuracy gate in Colab

Select a GPU runtime and use its CUDA-enabled PyTorch installation. After installing the package as above, run:

```sh
python -m thpu_engine.validation --backend cuda --seeds 2048 --report reports/cuda.json
```

This checks the original implicit CUDA solver against the CPU sparse reference on every seed. The command exits unsuccessfully if it cannot access CUDA. The local CPU measurements and the uploaded T4 measurements are separate datasets.

For actual reuse timings on the same CUDA device, run:

```sh
python benchmarks/cuda_reuse.py --csv reports/reuse_cuda.csv
```

This uses distinct batches for 1 and 16 solves at 64 and 1,024 vertices, two edit counts and two seeds. One scope times building the factors and copying every input and result. The second scope starts with inputs and factors on the device and stops before copying results back. It measures CPU Green–Gram and CPU sparse LU on the same inputs. The shipped `benchmarks/profiles/reuse_cpu_only.csv` covers the 64 CPU-only timing rows. A real GPU run of this new benchmark remains outstanding.
