# Earlier WARP experiments

Historical observations below are transcribed from run outputs. The original raw files for several exploratory phases were unavailable.

| Experiment | Finding and limit |
|---|---|
| Diffusion (N=512, K=32, 600 steps) | Fourier and graph modes met 2× speed and 1% error on smooth input. Canonical RFT truncation had 13.44% relative error despite near-unitarity of the full transform. Rough inputs defeated all three truncations. |
| CUDA trace | Synthetic A100 matrix multiplication took 166 µs and attention 50.7 µs. Wrapper and kernel times cannot be added. Dense FP32 CPU/GPU times at N=1024 were 5.59/0.234 ms; transferring both input matrices took 2.076 ms. |
| Structured and incremental controls | Circulant, Toeplitz, Kronecker and random dense controls. With fixed X and supplied factors, a change UVᵀ in M changes Y by U(VᵀX). This shortcut assumes cheap access to update factors. |
| Phase 3–4 | [Phase 3 transcript](../evidence/phase3.txt). CUDA graphs eliminated clear CPU wins across Phase 4. One RHS/rank one/all outputs: CPU 0.669 vs GPU 0.653 ms. |
| Phase 5 regrouping | With known independent updates, final-only output can collapse the last reset segment into a packed factor product. All outputs require prefixes. At 512 RHS and rank one, CPU all-output time worsened from 6.52 to 34.96 ms, while final-only improved from 3.80 to 0.635 ms. GPU benefited from the same algebra. |
| Spatial hierarchy | Softened scalar potential, 8192 unit masses, 512 queries. Far clustered quadrupoles at tolerance 1e−6 evaluated 8.19% of direct pairs; 10.04 ms reused vs 15.11 ms direct. Build cost erased the one-shot gain. Uniform near queries required all pairs. A later dual-tree test reported 9.46× against its own direct baseline, but direct time regressed from ~15 to ~283 ms. Cross-run speedup remains unresolved. The [local tree experiment](../exploratory/tree.cpp) is distinct from the Colab dual-tree harness. |
| Blocking | N=4096, B=512: block 128 reduced estimated explicit scratch from 96 to 24 MiB; held-out 41.38 vs 50.96 ms unblocked. A 2 MiB workspace target was slower. Cache misses were not measured. |
| Scheduling | Six outer workers with block 16 reached 18.91 ms vs 41.57 ms with six inner FFT workers at block 128. At fixed block 16: 18.91 vs 49.01 ms. Native work stealing was not used. |
| CUDA-free service | In a CPU-only Colab environment all 12 CPU requests passed. In A100 runs the CPU worker hid CUDA. |
| Quantum chemistry transfer | Direct Toeplitz projection of a 496×384 competition weight matrix had relative residual 0.998. Pair rotations preserved the augmented Gram matrix within 2.27e−13 but changed a projected portfolio score by only +0.00000553. No official candidate verification or rank improvement established. |

## Scheduler draft

The [draft header](../exploratory/scheduler-draft.hpp) lacks the class declaration for remaining_predecessors() and the Task:: qualifier on State in submit. A temporary compile-fixed copy passed 1,000 diamond joins, but failure did not propagate from ancestor to terminal. Idle workers can spin, local enqueue does not wake thieves, and outstanding work can transiently reach zero before successors are published. This header was not used for the reported performance measurements.
