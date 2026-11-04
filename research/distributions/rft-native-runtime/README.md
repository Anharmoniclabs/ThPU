# Native canonical RFT engine

`thpu-rft-v1.tar.gz` contains the measured original, routed-Gram ablation, and
fused canonical RFT daemons, the shared ThPU compute library, tests, generated
engine headers and daemon sources, license, and checksum manifest. It contains
no model weights. This Linux x86-64 build requires AVX2/FMA and the FFTW3 double
runtime (`libfftw3.so.3`). The measured OptiPlex's Ubuntu WSL already supplies it.

The preserved original sources and complete build/package scripts are in
[`compute/rft`](../../applications/thpu-runtime/compute/rft). The source
snapshot is pinned to QuantoniumOS commit
`09ad18e9081bac7223184c5256a9e70ca68bf16e`; the original checkout is unchanged.
The package retains that source's license. Dependencies are installed locally,
outside Git. The prepared spectra are built from actual coefficients at runtime.

The archive is 578,672 bytes, SHA-256
`b24046b47c47462bfd0e660b88452db77f0669a708bc56720d0651f6376aacc9`.
It was restored into a fresh directory and every included runtime file matched
its manifest before the installed PowerShell calls were run.

To restore elsewhere under Linux, choose a new directory:

```sh
mkdir /path/to/new-rft-runtime
tar -xzf thpu-rft-v1.tar.gz -C /path/to/new-rft-runtime
/path/to/new-rft-runtime/test_compute
/path/to/new-rft-runtime/thpu/test_fast_canonical
python3 /path/to/checkout/research/applications/thpu-runtime/compute/rft/client.py \
  forward --runtime /path/to/new-rft-runtime --input signal.json --out result
```

[`runtime.json`](../../optiplex-rft-engine-2026-11-04/runtime.json) records each
installed file's hash. The [measurement report](../../optiplex-rft-engine-2026-11-04/README.md)
separates setup, transform work, socket-call time, ablation results and model
structure checks. No Grok or LTX inference speedup is attributed to this package.
