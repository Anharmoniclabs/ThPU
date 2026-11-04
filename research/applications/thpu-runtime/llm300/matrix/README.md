# Packed ThPU matrix backend

For interactive use with the model kept loaded, use [ThPU Local Studio](resident/README.md). It provides a browser frontend, per-user sign-in startup and automatic worker recovery. The one-shot launcher below remains available after stopping the resident service.

This opt-in backend extends Grok beyond rotary multiplication. It implements the layer-zero Q4_K value projection and selected experts' IQ2_XXS/Q2_K matrix products using the existing functional QMUL ISA. The initial live configuration selects **one complete expert layer**: gate, up and down matrices. CPU llama.cpp owns the other operators. The original RoPE-only runtime and Windows graphics dispatcher remain available separately.

The supplied [tile-growth experiments](growth-experiments/README.md) are preserved unchanged. Their archived timings came from an EPYC host. The OptiPlex reruns and live graph evidence are separate. The Q4_K packing/reconstruction here follows that supplied experiment; IQ2_XXS and Q2_K follow the pinned GGML layouts. No full floating-point model copy or weight requantization is used.

## Ownership and execution

```mermaid
flowchart LR
    H[CPU: graph orchestration and expert selection] --> B[ThPU backend: selected matrix requests]
    W[Packed model weights] --> C[Bounded backend weight cache]
    C --> B
    B --> Q[Host: Q8 activation quantization and block unpacking]
    Q --> T[Persistent workers: four or eight logical tile addresses]
    T --> R[Returned QMUL integers]
    R --> S[Host: reduction, scales, offsets and rounding]
    S --> G[Live model activation tensors]
    G --> H
```

The backend groups token/expert requests to reuse each packed expert matrix within a batch. It retains selected immutable packed matrices in an LRU cache, keyed by canonical model tensor name and expert ID. Temporary GGML copy-buffer addresses are not identities. The cache lifetime is one model session; its default budget is 512 MiB. Oversized entries fail explicitly. Eviction and copies are reported. GGML can also copy whole source tensors at a backend boundary; that scheduler transfer is outside the backend's own cache-copy counter and remains an optimization target.

Four logical matrix addresses use one original four-address fabric; eight use two independent instances. Each address owns a contiguous range of output rows with one writer. A persistent pool schedules these addresses across up to four CPU threads; the default is three. There are no physical eight-tile links. The rotation path still uses its separate four-address fabric.

Each packed coefficient and Q8 activation enters a QMUL with inputs scaled by 256 and 128. Its returned integer supplies their exact product. Tile results, validity, illegal-instruction and saturation flags are consumed. Host code performs activation quantization, unpacking, reductions, quantization scales/minimum corrections and floating-point rounding. The final implementation reproduces the pinned AVX2 GGML kernel's eight-lane FMA reduction order; the bounded operator test requires bit-identical outputs. An earlier scalar floating-point reduction passed a small relative-error check but produced substantial full-model logit drift, so matching reduction order is part of the contract. The model runner additionally rejects nonfinite logits and missing requested matrix operations.

This is CPU-emulated heterogeneous dispatch. Increasing logical tile count does not add CPU cores, RAM or independent accelerator bandwidth. Scalar ISA matrix emulation is substantially slower than the pinned optimized GGML kernel on this OptiPlex. The work establishes a consumed matrix backend and a measurable path to wider coverage, not a whole-model speedup.

## Build and validate

Keep the upstream archive and existing verified runtime pinned as in the parent README. Use a fresh destination:

```sh
python3 build.py --runtime /path/to/grok314-v3/runtime \
  --llama /path/to/llama_cpp_python-0.3.36/vendor/llama.cpp \
  --out /path/to/new-matrix-build
```

The builder verifies the parent runtime, then adds matrix dispatch to an isolated copy of the pinned generator. It leaves the parent source and binaries unchanged. `build.json` records source, generated-runner and binary hashes. This build uses x86-64 FMA support to reproduce the pinned native reduction. GGML's existing weight-offload API selects accepted matrix operators; the previous explicit RoPE routing remains in place.

On Windows, extract only the bounded real-weight fixtures from the already verified converted checkpoint:

```powershell
python prepare_fixtures.py --directory E:\AI-Models\GGUF\LLM\ThPU-Grok-1-314B-IQ2_XXS-modern --out E:\AI-Models\GGUF\LLM\new-matrix-fixtures
```

The fixture contains the complete layer-zero value matrix, and 128 output rows from each of the eight gate/down experts. It uses full input widths of 6144 and 32768. Fixture weights remain outside Git. In WSL:

```sh
python3 test.py --runtime /path/to/new-matrix-build/runtime \
  --fixtures /mnt/e/AI-Models/GGUF/LLM/new-matrix-fixtures \
  --llama /path/to/llama_cpp_python-0.3.36/vendor/llama.cpp --out /path/to/new-test-results
```

This validates three real-weight operators across four/eight addresses and one/three workers, including multi-token and top-two-expert inputs, partition equality, cache hits, eviction, invalid expert IDs and a tile-return perturbation. It also reruns the owner's original packed benchmark unchanged. All CPU comparisons are bounded operator tests; there is no full-model CPU baseline.

## Run

```powershell
.\Run-Matrix.ps1 -Prompt 'Hello' -NewTokens 2 -Tiles 8 -Workers 3 -ExpertLayers 1 -CacheMiB 512
```

The launcher defaults to the versioned local matrix build and the verified converted checkpoint on E:. Model execution uses the existing lock, checkpoint receipts, runtime hash checks and demand paging. It creates a fresh result directory. `matrix.tsv` records each accepted matrix, input tokens, output values, cache activity, wall time and per-address instruction counts. `matrix-config.json` records the selected scope.

`-AuditMatrices` additionally executes only the routed matrix operators through the native CPU graph on their actual live inputs, and records differences in `matrix-audit.jsonl`. It does not run a full CPU-model baseline. The final validation run uses this audit; ordinary launches omit it. This is separate from the small tile-fault controls in `test.py`.

`-ExpertLayers 0` routes only the value matrix plus existing rotations. Larger values request consecutive expert layers starting at zero; **one complete expert layer is the initial validation scope**. Unsupported formats or missing routing fail the requested-coverage check. Higher layer counts can increase time sharply and have no completed inference claim in the initial report. A complete model-owning ThPU still needs the remaining matrix formats, dense projections, attention and other graph operations, plus an efficient execution substrate. CPU orchestration alone does not make those operations execute on the tiles.
