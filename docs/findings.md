# Mathematical findings and evidence

## Exact Toeplitz product

Let a real square Toeplitz matrix have first column c and first row r, with r[0]=c[0]. Set L=2N and h=(c[0],…,c[N−1],0,r[N−1],…,r[1]). For 0 ≤ i,j < N, h[(i−j) mod L]=T[i,j]. Consequently the first N entries of the circular convolution of h and the zero-padded x equal Tx. Compute the convolution with a real FFT, pointwise multiplication, and an inverse real FFT. Independent input columns reuse the prepared spectrum. This is the classical circulant embedding, also documented by [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.matmul_toeplitz.html).

For B columns, the arithmetic changes from Θ(BN²) to Θ(BL log L). In FP64, the dense matrix uses 8N² bytes and the complex half spectrum uses 16(L/2+1) bytes. At N=4096, those are 134,217,728 and 65,552 bytes respectively: a 2,047.5× operator storage ratio. The I/O arrays alone occupy another 32 MiB at B=512. The storage ratio does not predict peak process memory.

## Operator replication

Three seeded nonsymmetric operators, two independent inputs per width, FP64, eleven timed rounds per case, randomized method order. Small basis-vector tests validate the diagonal orientation. All 90 accuracy rows passed the 1e−10 relative Frobenius gate. The worst observed error was 1.61e−15. The archive contains 990 timing records from one session; repeated timings are not independent machine replications. Setup is reported separately.

| Median of six paired speed ratios | B=1 | B=512 |
|---|---:|---:|
| CPU dense / CPU candidate | 7.72 | 3.07 |
| CPU prepared baseline / CPU candidate | 1 (same path) | 2.28 |
| GPU dense / GPU FFT, resident | 0.49 | 1.90 |
| GPU dense / GPU FFT, pinned host round trip | 0.54 | 1.22 |

At B=512, the candidate processes blocks of 16 on six outer workers, each using one FFT worker. The prepared baseline uses blocks of 128 with six FFT workers. The comparison changes both blocking and thread placement. Median candidate latency across input/operator medians was 19.12 ms on CPU and 0.75 ms for resident GPU FFT. At B=1 the GPU preferred dense multiplication. The crossover width was not measured.

## Service memory

Each backend ran in its own subprocess. Two FP64 inputs alternated over twelve measured localhost requests per backend after warm-up. The client sends and receives 16 MiB each way. On the reconstructed v2 A100 run all 72 outputs passed. Compared with GPU dense, block-64 FFT saved 66.65% of peak allocated memory, at 1.01465× median client latency. P90 was 63.61 vs 59.24 ms. Processing all 512 columns at once used 224.08 MiB, exceeding dense. Block 16 reduced the peak to 38.06 MiB at higher median latency. Blocking limits scratch by reusing buffers across column groups. These counters measure PyTorch allocations, not total device memory. CPU service with CUDA hidden returned correct results at a 72.87 ms median.

The original pilot recorded the same allocation reduction with 56.64 vs 56.73 ms client medians. Its harness and v2 were not verified byte-identical. Only the v2 service archive is available here. No additional same-version A100 replication is claimed.

## CUDA ABI experiment

A purpose-built Linux client selects a provider with dlopen and resolves six CUDA runtime/cuBLAS symbols. It asks for unit-stride FP32 SAXPY, y ← 0.375x+y. The replacement maps allocation/copy/free to host operations and uses AVX/FMA with a scalar tail. On the reported A100 Colab run the same executable (SHA-256 fd430319f40794971070bffa4df5502b4b31737ccccf64895d9523df2126565f) passed both providers at lengths 1, 7, 8, 9, 4099 and 1048579 with zero observed max error. This is a user-reported transcript, separate from the service and Toeplitz raw CSV archives. No performance timing, arbitrary device-code execution, implicit interception of third-party binaries, or production driver compatibility was tested.

## Representative workload

Synthetic 48 kHz audio, 512 tracks of 4096 samples, identity plus three echoes delayed 10, 23 and 40 ms. Both independent input batches used the same causal filter, with output trimmed to input length. CPU median milliseconds: sparse taps 6.59, WARP 23.35, SciPy FFT 37.42, overlap-add 38.68, dense 108.24. WARP worst relative error 2.87e−16. Ten timed calls per method in one local run; computation and serialization included. The four-tap filter favors direct shift-and-add. This finding motivates choosing algorithms by structure. Persistent streaming state and full application timings were not measured.
