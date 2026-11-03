# CPU setup, reuse and memory profile

From the project root on Linux, after installing the project dependencies, run

```bash
PYTHONPATH=src python benchmarks/profile_cpu.py
```

The script invokes the notebook's CPU factory and compares it against SciPy SuperLU on the same shifted, edited torus, using complex128 and one BLAS thread. See `profile_env.json` for the CPU, software, registered thread pools and cache counter status.

## Timing protocol

`profile_timing.csv` records one row per method, graph size, defect count and seed. Each timed trial builds a fresh solver for one prepared graph and solves sixteen different batches of four complex right-hand sides. Factor reuse applies within a trial. One warm-up precedes five timed trials with alternating backend order. The values for one and sixteen batches come from checkpoints in the actual wall-clock trace. Input generation, reference solves and correctness checks are outside those clocks. Sparse setup includes assembling CSC and factoring it. Green setup includes its spectral and correction work. Both methods retain result arrays through the sixteenth solve. Every returned batch is checked against the SciPy reference and the original system with the strict relative error and residual gate of `1e-10`.

The separate factor-only clock covers SciPy's dense LU of the exact matrix passed by Green–Gram or SuperLU of a preassembled CSC matrix. The matrix construction and the substitution phases are outside this clock. Zero denotes the absence of a dense correction factor at zero defects. Trends depend on ordering, edit placement, reuse, hardware and software.

## Memory protocol

`profile_memory.csv` records separate Linux processes per method and case on seed 37. Each starts tracing after importing libraries, creating the problem and warming a tiny example. The retained figure is read just after setup. The two peaks cover setup alone and setup plus one batch respectively. The independent sparse reference is created after tracing. Tracemalloc observes allocations registered with Python, including many NumPy buffers. It misses some native library allocations and is especially incomplete for SuperLU. Linux RSS at the beginning and end gives process-wide resident snapshots. A high-water RSS baseline can exceed the current process size. Subtracting these high-water readings can therefore underestimate peak growth.

The implicit factory makes four pairwise endpoint lookups of shape `k × k`, plus the Fourier symbol of size `N`. Its dense complex LU alone has a `16k²`-byte payload. Matrices and index temporaries during setup add further terms of the same order. For `r` right-hand sides the live asymptotic storage is `O(N + k² + Nr + kr)`. For fixed `r` this is `O(N + k²)`. The `explicit_control` column is an independently implemented NumPy reference that keeps the real `N × k` edge-response table, a further `8Nk`-byte payload. Its output is separately checked against SuperLU. These measured peaks do not establish physical memory bounds for every library or allocator.

## Hardware counters

When Linux perf and a CPU PMU are available, the script attempts `perf stat` on one warm, checked workload per method at `N=1024, k=32`. It enables counters only around 150 repetitions of build plus one solve and stores the raw counters. For L2 misses, supply the host-specific supported event with `--events` alongside the desired generic events. Compare identical scopes, inspect unsupported or multiplexed counters in `profile_env.json`, and do not infer cache behavior from elapsed time.

On this run the perf executable was absent and sysfs listed only breakpoint, MSR and software event sources. No L1, L2 or LLC miss counts were obtained.

## Results on this host

These values are the medians across seeds of each seed's five-trial median. Lower times are faster.

| Vertices | Defects | Green factor (ms) | Sparse factor (ms) | Green setup + one batch (ms) | Sparse setup + one batch (ms) |
|---:|---:|---:|---:|---:|---:|
| 256 | 64 | 0.083 | 0.676 | 0.744 | 1.315 |
| 256 | 128 | 0.282 | 0.776 | 1.964 | 1.619 |
| 256 | 256 | 1.864 | 0.955 | 6.072 | 1.904 |
| 1024 | 128 | 0.349 | 4.231 | 2.052 | 5.460 |
| 1024 | 256 | 1.943 | 6.066 | 7.088 | 7.025 |
| 1024 | 512 | 13.417 | 10.082 | 31.366 | 13.071 |

At 256 vertices the sampled factor-only winner changed between 128 and 256 defects. With setup and one solve, it changed earlier, between 64 and 128. At 1024 vertices the factor-only winner changed between 256 and 512 defects. One-batch times were close at 256 defects. Sparse LU was faster there by less than 1% and was clearly faster at 512. With sixteen batches, the first sampled sparse win occurred at four defects for 256 vertices and at 256 defects for 1024 vertices. Unmeasured counts, different edit seeds, library implementations and machine load can move these boundaries.

At 1024 vertices, peak traced bytes for setup plus a solve grew as follows.

| Defects | Implicit journal (MiB) | Explicit NumPy control (MiB) |
|---:|---:|---:|
| 0 | 0.198 | 0.198 |
| 64 | 0.391 | 2.046 |
| 256 | 2.535 | 8.052 |
| 512 | 10.044 | 16.169 |

There are 102 timing rows (51 paired graph instances) and 24 isolated memory runs. Maximum relative solution error across the timing rows was `8.51e-16` and maximum relative residual was `9.47e-16`.
