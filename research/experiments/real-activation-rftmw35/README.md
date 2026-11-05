# Command-R 35B actual-activation RFTMW calibration (experimental)

This captures **real layer-zero attention-K inputs** during original unmodified llama.cpp CPU inference, not synthetic activations. An LD_PRELOAD hook intercepts `ggml_mul_mat` on the *original* `blk.0.attn_k.weight`, inserts a byte-preserving GGML activation-copy operation, and then invokes the **original native GGML matrix multiplication**. The callback writes all token input vectors to a self-framing binary file. A no-hook reference run must match the hooked logits (rel-L2 <=1e-5, same top-token). If no call occurs, the program **fails** rather than claiming activations were collected.

The read-only Python stage extracts a 64x256 Q2_K patch from the same GGUF, transforms it with the genuine canonical RFTMW `forward_fast_canonical` via the already-verified native bridge, then fits coefficients with regularized least squares to original patch matmul outputs from calibration text. The test uses an entirely separate prompt for held-out evaluation, with FP16 serialized coefficients and uint16 shared indices, and matched FFT/DCT controls. It measures the actual local patch rather than claiming whole-model compression.

## From the private ThPU feature branch, Codespace

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 research/experiments/real-activation-rftmw35/run.py --self-test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 research/experiments/real-activation-rftmw35/run.py --model thpu35_cache/c4ai-command-r-v01-Q2_K.gguf --tokens 48 --out /tmp/thpu35-rftmw-real-activations
```

The pinned llama.cpp CPU libraries and 13.8 GB checkpoint must already be available, as in the earlier 35B experiment. `fftw3.h` and `-lfftw3` must be available. This does not download weights. Default two full CPU prefill processes plus two short parity processes can be slow on an 8 GiB RAM Codespace with no swap. Set `--tokens 24` for a smaller pilot, or `--no-parity` only for debugging (that removes the strongest instrumentation-control check). The driver is CPU only, not a 144-owner inference benchmark. Reports include actual prompt-prefill tokens/s, not generated decode tokens/s.

This experiment neither overwrites the GGUF nor modifies the existing ThPU runtime, nor trains the full model. The calibrated spectral operator is a local 64x256 patch approximation to one learned matrix, with 256-column partial outputs—not full 8192-element-row outputs. Full-model logit/quality and 144-owner benchmarks are further gates.
