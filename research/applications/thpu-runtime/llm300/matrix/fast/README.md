# Native compact QMUL backend

This is a native CPU execution path for the ThPU tile ISA. It compiles a uniform batch of matrix QMUL operations into AVX2 integer instructions while keeping the original tile ownership, logical completion counters and exact numerical results. An independent physical accelerator is not required for this software optimization. It still consumes the host CPU's execution resources.

The supported compact encoding is deliberately narrow: valid QMUL instructions with signed-byte operands represented on the wire as `a*256` and `b*128`. Their rounded Q15 product is exactly `a*b`, in [-16256,16384], with no saturation. The SIMD path computes 16 such results at once. The caller consumes the returned integers, valid count, saturation/illegal flags and first/last logical cycle counters. Other instructions keep the reference implementation. Fault injection remains available.

The build creates a derivative of the preserved matrix header. It changes the product transport and result access; the proven floating-point reduction/FMA order is unchanged. `THPU_COMPACT_QMUL=0` selects the original wire-record path in the new executable; the default selects compact batches. The original matrix and resident runtimes remain intact.

## Build and bounded tests

```sh
python3 build.py --runtime /path/to/resident-v2/runtime \
  --matrix-build /path/to/matrix-v5 \
  --llama /path/to/pinned/llama.cpp --out /path/to/new-compact-build
LD_LIBRARY_PATH=/path/to/new-compact-build/runtime/lib \
  /path/to/new-compact-build/runtime/packed-isa-test
python3 bench.py --runtime /path/to/new-compact-build/runtime \
  --fixtures /path/to/matrix-fixtures --out /path/to/fresh-results
```

The native build requires the generated `resident_backend.inc` beside the parent runtime and the generated `generate_matrix.cpp` in the matrix build tree. The existing build instructions produce those files. The `generate` binary retained in this candidate is the older one-shot reference; `resident-worker` and `matrix-test` use the new compact path.

The ISA test checks every one of the 65,536 signed-byte input pairs, across all four fabric addresses, along with zero length, SIMD tails, error handling, logical cycle counts and fault control. The matrix benchmark runs six alternating reference/compact trials against real Q4_K, IQ2_XXS and Q2_K fixtures. All 72 operator configurations require bit equality to pinned native GGML, cache reuse/eviction correctness and tile-return perturbation checks.

The initial OptiPlex medians at eight logical addresses / three workers were:

| Fixture | Reference ThPU warm | Compact ThPU warm | Ratio |
|---|---:|---:|---:|
| Complete value projection | 89.040 ms | 26.547 ms | 3.35x |
| Gate expert slices | 27.658 ms | 8.277 ms | 3.34x |
| Down expert slices | 145.790 ms | 41.186 ms | 3.54x |

These are operator timings during an active model request, not a whole-model speedup. Native GGML was still faster in the recorded reference calls. The improvement establishes that a native ThPU kernel can outperform the earlier ThPU instruction interpreter; it does not yet establish that the topology outperforms optimized GGML. That needs further kernel fusion, packing, locality and transfer work measured against a matching native baseline.

`profile_live.py` reads process fault counters and CPU time without recording prompts or generated text. An active 20-token prefill incurred 7,862 major faults in 30 seconds; its main thread was blocked in 25 of 31 samples. SSD paging remains a separate bottleneck. The system drive had about 10 GiB free, insufficient for another approximately 78 GiB checkpoint copy in its WSL filesystem. No model copy or WSL configuration change was made.

**Live-model validation:** four requests passed all 1,048,576 saved logits exactly. Median request wall time was 472.401 s for reference and 451.594 s for compact; matrix callback time was 28.159 s and 5.094 s. The installed service now selects the native compact AVX2 runtime. See the [full comparison and limits](../../../../../optiplex-compact-live-2026-11-04/README.md).
