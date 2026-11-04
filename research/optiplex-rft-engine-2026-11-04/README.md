# Native canonical RFT through ThPU compute — 2026-11-04

The live **`rftmwd RFT.FORWARD` engine call** now routes the canonical Gram
operation through the shared native **`thpu_cpu_toeplitz_fftw`** backend.
On the preselected 1,024-sample case, median complete socket-call time fell
from **12.626 ms to 10.113 ms**: **19.90% less time, 1.249×**. The actual engine
forward computation fell from **10.161 ms to 7.759 ms**, or **23.64% less time**.
This comparison uses the existing optimized FFTW canonical engine as baseline.
It does not compare against dense multiplication or claim an inference speedup.

The backend integration alone did not establish a gain at this size. Most of
the measured improvement comes from a mathematically equivalent accumulation
inside the canonical inverse-square-root operation. Both contributions are
measured separately below.

## Run the installed engine

From `Documents\AnharmonicLabs\ThPU-AlwaysOn`, choose a new output directory:

```powershell
& .\research\applications\thpu-runtime\compute\rft\Run-RFT.ps1 Forward `
  -InputPath .\research\optiplex-rft-engine-2026-11-04\input-1024.json `
  -OutputDirectory .\my-rft-result
& .\research\applications\thpu-runtime\compute\rft\Run-RFT.ps1 Status
```

The [actual coefficient file](installed-repeat/coefficients.json) and
[installed receipt](installed-repeat/result.json) were produced through that
PowerShell entry point. Input is 1,024 real samples from channel zero of the
existing robot clip's decoded audio, used as data for a canonical transform.
This consumer computes a transform inside the native engine; it does not
apply an echo or modify the video.

The same native PID served repeated requests. Each forward call consumed
**116 Gram products**, with **one prepared Gram spectrum** retained across
requests. The first two outputs have identical SHA-256 hashes. First-use setup
in the installed process took **1.8449 ms**; its second plan lookup took
**0.0005 ms**. The backend performs two 2,048-point complex FFTs per Gram apply.
Its FFT counters cover the Gram backend, not every FFT in the full transform.

The Windows entry point starts the private resident daemon when needed; it
retains the native plans between calls. The complete Windows/WSL launcher
invocation was also timed separately at **894.758 ms** (`windows-repeat.json`).
That includes process startup, path conversion and runtime checksum validation.
The paired caller measurements above are the resident Unix-socket API calls;
they include request/response transport and JSON handling, and exclude Windows
launcher startup and plan preparation. Applications can reuse the socket API.

## Consumer, structure and native implementation

The preserved source is QuantoniumOS commit
[`09ad18e9081bac7223184c5256a9e70ca68bf16e`](https://github.com/Anharmoniclabs/quantoniumoslinux/tree/09ad18e9081bac7223184c5256a9e70ca68bf16e).
Its `linux/rftmwd/src/rftmwd.cpp` implements `RFT.FORWARD`, which calls
`RFTMWEngine::forward_fast_canonical`, then
`Plan::forward -> apply_inverse_sqrt(phi_adjoint(input))`.
The iterative inverse-square-root operation consumes `gram_matvec` results.
That call now uses `thpu_toeplitz_apply` from the installed shared library.
`process-observer.json` verifies the actual executable and mapped library hashes.

For the canonical basis,

```text
Phi[s,k] = exp(2*pi*i*phi*s*(k+1)) / sqrt(N)
G[j,k]   = (1/N) sum_s exp(2*pi*i*phi*s*(k-j))
```

`G[j,k]` depends only on `k-j`, which establishes its Hermitian Toeplitz
structure. The adapter passes the original engine's actual coefficients;
it does not approximate a dense matrix by retaining only its first row/column.
The preserved native test independently forms a small dense Gram matrix from
the basis and compares its product against the FFT result. At N=16 its maximum
absolute Gram-product error is **9.47965e-14**.

The original engine already used a cached FFT spectrum and FFTW plans. The new
shared backend retains that algorithm and improves data handling: persistent
aligned work storage, direct input loading, and copying only the required
N outputs. It removes the original per-apply padded input allocation and full
2N output allocation/copy. Fixed Bluestein phase factors are also cached.

The principal additional improvement uses linearity of the existing rational
sum. Originally each of 64 shifted CG systems accumulated a separate solution
vector, and a final weighted pass combined them. The new engine adds each
weighted solution increment directly into one output accumulator. This removes
63 N-element complex solution buffers and the final 64-vector reduction—about
**1.032 MB less solution storage at N=1,024**. The shifted directions remain.
The rational poles, weights, 64 terms, iteration cap and stopping tolerance
are unchanged. Floating-point accumulation order changes; measured output drift
is reported rather than described as bit identity.

The optional real-spectrum shortcut was **not** selected in these canonical
runs (`real_spectrum: 0`), so no gain is attributed to it. This is native CPU
FFTW/C++ work. The job executes no tile ISA instructions and reports no QMUL
counts. The earlier audio echo route remains separately documented in
[the audio report](../optiplex-toeplitz-audio-2026-11-04/README.md).

## Matched complete-engine measurements

`benchmark.py` sends actual requests to isolated original, Gram-routed, and
fused native daemons. All use the same compiler flags, one CPU thread, identical
inputs and CPU affinity, and 31 warmed trials with randomized variant order.
Sizes **64, 256, 512, 1,024** and primary size **1,024** were selected before
the run. Three consecutive real-audio input blocks cycle through the trials.
Both daemon variants receive the same timing/fallback observations and
17-digit coefficient serialization; the baseline's numerical engine is
unchanged. The original source snapshot remains byte-for-byte preserved.
No dense baseline, reduced solver accuracy, result memoization or weight
approximation is used. Raw trials are in `final-benchmark/benchmark.json`.

| N | Original caller ms | Gram route + cached phases ms | Fused engine caller ms |
|---:|---:|---:|---:|
| 64 | 0.424 | 0.419 | 0.386 |
| 256 | 2.281 | 2.199 | 1.775 |
| 512 | 5.736 | 6.073 | 4.364 |
| 1,024 | **12.626** | **12.717** | **10.113** |

The Gram route alone slightly regressed the 512/1,024 caller measurements.
The fused accumulation supplies the meaningful whole-engine improvement.
This distinction prevents attributing the entire speedup to moving an already
optimized FFT into a different library.

At N=1,024, complete forward **plus inverse** computation measured through
the existing `RFT.SELFTEST` consumer fell from **19.2498 ms to 16.5854 ms**,
or **13.84% less time**. The worst absolute roundtrip error was **2.3591e-8**
for all three variants on that test. The original solver's finite-precision
and rational-approximation accuracy limits remain in force.

Across the matched forward trials at N=1,024, the largest relative L2 difference
against the original engine was **4.162005820133278e-15**, and the largest
absolute coefficient difference was **2.706211191024312e-16**. No dense fallback
occurred. An isolated fault that scaled returned Gram products by 1.01 changed
the consumed forward output by **0.004962809789107384 relative L2**, demonstrating
that the backend's returned values affect the engine result. That fault was
never enabled in the installed daemon.

First-plan setup times for each variant/size are separate in the benchmark.
Those sizes are initialized sequentially, so they are not fresh-process startup
comparisons. Installed first-use and subsequent lookup timings are given above.
The exploratory `first-benchmark` used expensive FFTW_MEASURE planning and
the Gram-only route. It showed small gains with hundreds of milliseconds of
setup; its receipts and generated header are retained. The deployed version
uses FFTW_ESTIMATE, like the original baseline, with the fused accumulation.

## Grok and LTX profiling and substitution decision

The archived **real inference** receipts identify repeatedly executed costly
operators: Grok's selected gate/down expert callbacks took **1.750 s / 1.611 s**
across two evaluations, and LTX's selected attention query projection took
**21.174 s across eight denoising steps**. Those are historical live timings,
with original receipt hashes recorded in `live-model-stage-context.json`.
They are not new full-model timing claims.

Fresh bounded profiles read the current checkpoints and use each deployed
engine's GGML libraries. Each profiles 128 actual output rows at the original
input width, with deterministic synthetic activations and three CPU threads:

| Actual tensor | Profile shape / tokens | Native median ms | Toeplitz result |
|---|---|---:|---|
| Grok `blk.0.ffn_gate_exps.weight`, expert 0 | 128×6144 / 2 | 0.0849 | Rejected |
| Grok `blk.0.ffn_down_exps.weight`, expert 0 | 128×32768 / 2 | 0.1265 | Rejected |
| LTX `transformer_blocks.0.attn1.to_q.weight` | 128×4096 / 192 | 1.5986 | Rejected |

These bounded timings are not scaled up as estimates for the whole tensors.
The Grok slices also match their previously verified fixtures byte for byte.
For each matrix, `[0,0]` differs from `[1,1]`, already disproving ordinary
Toeplitz structure. For example, the LTX values are **-0.004426717758178711**
and **-0.006913185119628906**. The full scan of adjacent row diagonals and exact
counterexamples are recorded in `model-profiles.json`. No trained weights were
modified and no projection was substituted. Other possible structured
factorizations are not established by this test; no approximate-weight
experiment or model-quality claim is included.

The previously verified LTX audio-vocoder 12-tap lowpass is mathematically
eligible after its explicit replicated padding, but the earlier short-filter
probe favored the native operator. Its [separate audit](../optiplex-toeplitz-audio-2026-11-04/inference-audit.json)
remains valid. It is not evidence that expensive transformer projections can
use this route, and it remains unchanged inside inference.

## Deployment, tests and source publication

The [full source and C ABI](../applications/thpu-runtime/compute/README.md),
pinned upstream source snapshot, build/package scripts, native tests, raw
measurements, output coefficient files and [restorable engine archive](../distributions/rft-native-runtime/README.md)
are included. **No heavy model weights are included.** The original
`quantoniumoslinux` working tree remains clean at its original HEAD.

The archive restored successfully; all 19 manifest entries matched before use.
Twelve generic complex Toeplitz cases passed against independent dense products,
including nonsymmetric/Hermitian matrices and non-power-of-two sizes. The
preserved canonical forward/inverse test passed all seven sizes for original,
Gram-only and fused builds. The Windows integration test exercises actual
output generation, paths with spaces, invalid input rejection and protection
of existing output directories. The installed daemon remains available.

Grok and LTX server/worker PIDs and the existing graphics dispatcher PID stayed
unchanged. Their Studio sessions were preserved. This consumer starts on demand
and remains resident; no new sign-in shortcut was installed and no normal
Windows sign-in was forced or observed.

Verify the published evidence without loading either model:

```powershell
python -B research/optiplex-rft-engine-2026-11-04/verify_evidence.py
```
