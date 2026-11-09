# Native ThPU runtime repair and opt-in real FFT benchmark

Executed November 9, 2026 on a hosted AMD EPYC 9V74 CPU. **No user-machine or physical CUDA benchmark was executed.** The provided CUDA runner fails explicitly when CUDA is unavailable; it never substitutes CPU timings.

## Runtime changes

Starting point: `100aefa0a61e953a6877114b4ac97db2e1765ba7`.

- An explicit real-input FFTW backend computes the same Toeplitz operator with persistent in-place real storage and the nonredundant spectrum. Shared Green-Gram correction equations, AVX2 update leaf, Fabric180 scheduler and ownership/completion rules are unchanged.
- `thpu_structured_create_real` opts in; compile with `THPU_STRUCTURED_REAL_FFT` and the updated compute code. The benchmark compiles a private monolithic library to ensure matching dependencies. `thpu_structured_create` retains the complex path. A default build still links and executes against the old compute ABI; real-path requests fail explicitly in that build.
- Partially overlapping RHS/output ranges are rejected before execution. Previously only identical pointers were rejected.
- Every failure clears the complete receipt, including validation failures. Previously a failed call could leave old application/completion counts. Callers must still check the return code and discard output on errors; numerical failures can leave partial internal output writes.
- Backend identity and tracked owned-array capacity can be queried. Capacity excludes opaque FFTW plans, allocator overhead, worker stacks, caller buffers and process/library memory.

The complex RFTMW consumer is not redirected and original complex compute routines are unchanged. No arbitrary weight approximation, retraining, model download or production installation is performed.

## Execute on the host being measured

Requirements: Linux x86-64/WSL2, g++ C++17, FFTW double runtime, NumPy, SciPy and threadpoolctl. CUDA comparisons additionally need an existing CUDA-enabled PyTorch installation. Prefer system `fftw3.h`; the fallback header contains only the narrow public declarations used here, not an FFT implementation. Both builds link to real FFTW.

From this branch, use a NEW output directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/experiments/runtime-real-fft/run.py --out /tmp/thpu-rfft-check --origin user_local
```

For actual NVIDIA GPU comparators in the same session:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/experiments/runtime-real-fft/run.py --cuda --out /tmp/thpu-rfft-cuda-check --origin user_colab
```

The runner reads original source from the pinned Git commit, checks seven Git blob hashes, copies current candidate source into a private output tree, rebuilds both native libraries, executes unchanged upstream fabric tests, runs independent numerical/regression tests, and measures two shuffled timing studies. It does not alter your checkout or installed libraries. A shallow checkout must contain the pinned base commit.

`gpu_benchmark.py` is a separate PyTorch CUDA comparison of dense, prepared complex FFT and prepared real FFT implementations of the SAME real Toeplitz operator. It is NOT a CUDA port of Fabric180, the tile ISA, edited Green-Gram solving, or full inference. Resident event timing, synchronized host timing and transfer-inclusive timing are separate. Incremental GPU workspace is not total per-method VRAM because controls are co-resident. No performance claims are made from its CPU-only algebra self-test.

## Executed correctness

66 independent dense-reference configurations, three native routes each = 198 evaluations. Sizes 1..128; 1/3/17 RHS; asymmetric unedited and symmetric edited operators. Largest real-path relative error 6.050689e-16; largest edited-equation relative residual 1.668787e-15. Both are below the fixed 1e-10 gate. Patched legacy is bit-identical to the original in all 66 cases. Five additional complex-valued cases remain bit-identical and match dense references. The new real path is numerically equivalent on these tests, not universally bit-identical.

Concurrent submissions, 144-owner publication, edit-cache changes, failed-downdate recovery, NaN rejection and both repaired validation defects passed. The original partial-overlap reproducer returned success and modified its backing buffer; both patched routes reject it without writing. Original invalid-call receipt retained 999 old calls; both patches clear it.

The unchanged Fabric180 suite passed with 1/3/18 workers. A separate ASan/UBSan harness passed 24 lifecycle/correction/error cases; leak detection was disabled for third-party library lifetime. No leak-proof, thread-sanitizer, full RFT-consumer or complete application validation is claimed.

## Final packaged-replay CPU measurements

Three native workers; matched -O2 -ffp-contract=off and identical AVX2 correction leaf. Five warmups, five independently shuffled repetitions of eleven complete ABI calls per route. Each pair is primary/confirmation from separate processes on the SAME hosted machine. Median of repetition medians; setup/loading excluded, preallocated I/O; scheduling/corrections/completion/ctypes crossing included. Original comparator is the pinned native ThPU implementation, not every optimized library or GPU. Inputs are synthetic eligible operators, not a new Blender or LLM run.

| Width | RHS | Edits/RHS | Original ms | Real FFT ms | Speedup |
|---:|---:|---:|---:|---:|---:|
| 17 | 1 | 0 | 0.003946 / 0.003856 | 0.003535 / 0.003496 | 1.116x / 1.103x |
| 64 | 32 | 0 | 0.032749 / 0.031728 | 0.020191 / 0.020782 | 1.622x / 1.527x |
| 480 | 270 | 0 | 0.958252 / 0.955443 | 0.537504 / 0.645651 | 1.783x / 1.480x |
| 1024 | 288 | 0 | 2.439506 / 1.929243 | 1.252555 / 1.192154 | 1.948x / 1.618x |
| 4096 | 144 | 0 | 7.436380 / 7.918466 | 3.471489 / 3.171227 | 2.142x / 2.497x |
| 65536 | 1 | 0 | 2.572542 / 2.119179 | 1.308499 / 1.116600 | 1.966x / 1.898x |
| 65 | 257 | 1 | 0.198599 / 0.195714 | 0.153932 / 0.153681 | 1.290x / 1.274x |
| 480 | 270 | 4 | 1.128163 / 0.851522 | 0.697850 / 0.624039 | 1.617x / 1.365x |
| 1024 | 288 | 12 | 2.641491 / 2.331203 | 1.571514 / 1.609432 | 1.681x / 1.448x |

At width 4096/no edits tracked owned arrays fell from 1,310,720 to 524,384 bytes (~60%). At width 1024/12 edits they fell from 626,912 to 430,400 bytes (~31%). This is not process RAM or GPU VRAM. The separately delivered source/evidence archive retains all raw timing arrays, original source, sanitizer logs and earlier measurements; `run.py` produces new machine-specific evidence.

## Interpretation

A useful component optimization and two reproducible validation repairs are demonstrated. Real FFT symmetry is established mathematics, not a new transform. No full-application speedup, broad GPU compatibility, physical ThPU, remote deployment, or universal speedup is implied. Leave this route opt-in until the intended application and device pass their own matched correctness/performance checks.
