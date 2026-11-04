# Native ThPU QMUL optimization, 2026-11-04 UTC

The new [compact C++/AVX2 backend](../applications/thpu-runtime/llm300/matrix/fast/README.md) executes the matrix QMUL domain through native SIMD instructions. It retains the topological row ownership, eight logical matrix addresses, three worker threads, returned integer values and logical completion accounting. The floating-point reconstruction is unchanged.

The [ISA test](isa-test.json) exhaustively checks all 65,536 signed-byte operand pairs. Including all addresses and tail lengths, 280,772 results matched the reference implementation along with validity, saturation, illegal flags and logical cycles. The [generated header](generated-packed-backend.hpp) records how the matrix backend consumes the compact returns. [Disassembly](simd-instructions.txt) confirms native `vpmovsxbw`, `vpmullw` and vector stores in the built worker.

Six paired/alternating operator trials passed all 72 configurations, including bit equality to native GGML, tile fault controls, cache reuse/eviction and invalid expert rejection. At eight addresses and three workers, median warm timings were:

| Fixture | Earlier ThPU path | Compact ThPU path | Speedup over earlier ThPU |
|---|---:|---:|---:|
| Full Q4_K value projection | 89.040 ms | 26.547 ms | 3.35x |
| IQ2_XXS gate slices | 27.658 ms | 8.277 ms | 3.34x |
| Q2_K down slices | 145.790 ms | 41.186 ms | 3.54x |

[summary.json](summary.json) contains every raw trial and its reference values. Native GGML remained faster in these operator checks. Its reported `native_ms` is the initial graph call; ThPU columns are warm calls, so this is not a matched warm native-vs-ThPU benchmark. Trials occurred while a user inference request was active. No whole-model speedup is claimed from these measurements.

The [read-only live profile](live-profile.json) observed a 20-token prefill for 30.014 seconds: 11.55 CPU-seconds, 7,862 major faults, and the main thread blocked in 25 of 31 samples. This identifies substantial paging stalls in addition to the matrix interpreter overhead. The profile records no prompt or response text. Moving a second full checkpoint into the current WSL filesystem would exceed the approximately 10 GiB free on its Windows backing drive, so no copy or WSL change was attempted. Microsoft's [WSL filesystem guidance](https://learn.microsoft.com/en-us/windows/wsl/filesystems#file-storage-and-performance-across-file-systems) describes the general cost of crossing the Windows/Linux filesystem boundary; the local measurements remain the evidence for this machine.

The user's intended ThPU can be a native CPU execution engine; separate accelerator hardware is not a prerequisite for software speedups. The topology must earn its advantage through work scheduling, locality, packing, fusion and transfers. This result measures a SIMD/representation improvement to the ThPU engine, not a demonstrated topology advantage over optimized GGML.

**State at the original operator measurement:** candidate built and operator-tested; installed frontend unchanged on resident-v2. A 32-token user reply was active, and permission to stop it for an end-to-end comparison remained pending. The reply was not cancelled. Full-model accuracy/timing comparison and deployment remain outstanding. The original reference runtimes and source are intact.

`python verify_evidence.py` checks source/artifact hashes, operand-test counts and all recorded zero-error operator comparisons without loading the model.

The subsequent authorized [live-model comparison](../optiplex-compact-live-2026-11-04/README.md) records the completed model accuracy/timing test and final runtime choice. The original source hashes above are verified against their published commit when current documentation has advanced.
