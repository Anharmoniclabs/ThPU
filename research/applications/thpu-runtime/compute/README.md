# ThPU native structured compute

`libthpu_compute.so` exposes a prepared complex Toeplitz multiply through a C
ABI. The first live consumer is the existing Fast Canonical RFT engine's Gram
operation, reached by the real `rftmwd RFT.FORWARD` protocol. It is **CPU FFTW
execution**, with no tile instruction or GPU-execution claim.

From the ThPU repository root on the configured OptiPlex:

```powershell
& .\research\applications\thpu-runtime\compute\rft\Run-RFT.ps1 Forward `
  -InputPath .\research\optiplex-rft-engine-2026-11-04\input-1024.json `
  -OutputDirectory .\my-rft-result
& .\research\applications\thpu-runtime\compute\rft\Run-RFT.ps1 Status
```

Choose a new output directory each time, or omit `-OutputDirectory` to create
a unique directory in the per-user runtime state. `coefficients.json` contains
the actual complex forward-transform result; `result.json` identifies the
backend, consumed Gram calls, FFT count, setup/caller timing and hashes.
`Forward` and `Start` bring up the installed daemon if needed. It stays resident
between requests, retaining one canonical plan and Gram spectrum per input
size. `Status` is read-only. This adds no forced logout or Studio restart.
It does not add a new sign-in shortcut; a new Windows session can use the same
command to start this consumer when needed.

## Computation and contract

The canonical basis has
`Phi[s,k] = exp(2*pi*i*phi*s*(k+1))/sqrt(N)`. Therefore
`G[j,k] = sum_s exp(2*pi*i*phi*s*(k-j))/N` depends only on `k-j`.
The existing native engine constructs those exact Gram coefficients. The
adapter supplies them to `thpu_toeplitz_prepare`; it does not fit or approximate
an arbitrary matrix as Toeplitz.

`thpu_compute.h` declares prepare/apply/stats/destroy. Callers pass actual first
column and row coefficients, with matching origins. Apply accepts interleaved
complex doubles and writes the N-element product. The FFT uses the same
`[column, 0, reversed(row[1:])]` embedding as the archived WARP implementation.
The prepared spectrum and aligned work buffer are retained across calls.
The apply operation allocates no temporary FFT arrays or full 2N output vector;
its caller owns the N-element output. The original code allocated and copied those
buffers during each Gram product.

The generic C ABI supports N=1..65,536. The preserved canonical solver retains
its original **N=1..1,024** limit, 64 rational terms, 256-iteration cap and
`1e-12` solve tolerance. It uses single-thread FFTW. The per-plan work mutex
serializes simultaneous applies to the same scratch buffer. Plans should be
destroyed only after their calls complete. The default RFT build uses
`FFTW_ESTIMATE`; expensive `FFTW_MEASURE` planning is an explicit build option.

The RFT integration also caches fixed Bluestein phase factors and uses the
linearity of the existing rational sum to accumulate weighted CG updates
directly. This replaces 64 solution vectors and their final reduction with one
accumulator. It changes floating-point accumulation order, but introduces no
new approximation, learned-weight modification, solver tolerance or truncated
term count. Tests compare the complete engine outputs at matched accuracy.
The `thpu-gram` build disables that accumulation optimization for attribution.

The Hermitian-real-spectrum shortcut requires every computed imaginary
spectrum component to be **exactly zero**. It was not selected for the measured
canonical Gram spectra; no speedup is attributed to it. `THPU_TEST_GRAM_SCALE`
is an isolated fault-test control. The installed launcher removes it from a
new daemon's environment; production requests do not set it.

## Build and validate

The `rft/vendor` files preserve the pinned upstream source and license byte for
byte. `rft/build.py` verifies their manifest, creates isolated original,
Gram-routed and fused builds, and leaves the source checkout intact. It records
the compilation commands and generated binaries. Both original and routed
engines use the same `-O3 -mavx2 -mfma` flags; no `-ffast-math` is used.

On Linux/WSL, install FFTW development headers and NASM, or extract their Debian
packages under `<installation>/dependencies/extracted` as done on this PC:

```sh
mkdir -p /home/anharoniclabs/.local/share/thpu-rft-v1/dependencies
cd /home/anharoniclabs/.local/share/thpu-rft-v1/dependencies
apt-get download libfftw3-dev nasm
for package in *.deb; do dpkg-deb -x "$package" extracted; done
```

From the checkout:

```sh
python3 research/applications/thpu-runtime/compute/rft/build.py \
  --out /home/anharoniclabs/.local/share/thpu-rft-v1/build
/home/anharoniclabs/.local/share/thpu-rft-v1/build/test_compute
/home/anharoniclabs/.local/share/thpu-rft-v1/build/thpu/test_fast_canonical
python3 research/applications/thpu-runtime/compute/rft/benchmark.py \
  --build /home/anharoniclabs/.local/share/thpu-rft-v1/build \
  --input research/optiplex-rft-engine-2026-11-04/input.json --out new-rft-benchmark
```

The build script expects the extracted headers/NASM under the build directory's
parent `dependencies/extracted/usr`. FFTW's double runtime is supplied by the
system. `profile_models.py` performs bounded, read-only probes against existing
Grok/LTX checkpoints and their deployed GGML libraries; it exports no weight
arrays and enables no inference substitutions.

See the [actual engine evidence](../../../optiplex-rft-engine-2026-11-04/README.md)
and [offline engine package](../../../distributions/rft-native-runtime/README.md).
The existing [audio echo job](../toeplitz/README.md) remains a separate
after-inference application of Toeplitz; it is not this engine integration.
