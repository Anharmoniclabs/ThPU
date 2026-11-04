# Grok-1 314B through the ThPU rotation backend

For the local browser interface and a model that stays loaded between requests, see [ThPU Local Studio](matrix/resident/README.md). It uses the expanded matrix runtime and registers per-user sign-in startup.

This separate adapter ports the released four-tile functional ISA bridge to the real Grok-1 314B model. The existing Command-R 35B calibration stays pinned and unchanged. Grok's IQ2_XXS checkpoint occupies 83,943,910,400 bytes across nine GGUF shards. Weights remain outside Git.

The [completed OptiPlex test](../../../optiplex-grok314-2026-11-04/README.md) generated ` World!` from `Hello` in 429.5 seconds, with complete Q/K coverage on all 64 layers and all four tiles. No full-model CPU baseline was run. The evidence includes full logit vectors and a verifier that does not load the model.

The opt-in [packed matrix extension](matrix/README.md) adds layer-zero value projection and selected expert gate/up/down matrix products, persistent workers and a bounded weight cache. It has its own versioned runtime and launcher. This parent launcher retains the original rotation-only scope.

**Execution boundary:** the ThPU functional ISA is emulated on the CPU. Its returned QMUL values supply the binary32 significand products for Q/K rotary position embeddings. This is neither an SSD-controller program nor physical GPU execution. CPU llama.cpp still performs embedding lookup, expert selection, expert/dense matrix operations, attention, normalization, activation functions, and token selection. The host also computes trigonometric coefficients and reconstructs/rounds the tile limb products.

Grok uses 64 layers, 48 query heads, eight key heads, 128 values per head, NeoX half-head pairing, and a frequency base of 10,000. Eight experts exist per layer; two are selected per token. The bridge rejects other rotation layouts, scaled angles, frequency-factor tensors, and unsupported types. Each decode step must account for 3,072 Q pairs and 512 K pairs per layer per input token. Head `h` uses tile `h % 4`; the host executes these four tile addresses serially.

```mermaid
flowchart LR
    P[Prompt] --> CPU[CPU: embeddings and Q/K projections]
    CPU --> R[64 layers: Q and K NeoX rotations]
    R --> H[Host: trig and limb packing]
    H --> T[ThPU ISA: four tile addresses, QMUL]
    T --> F[Host: exact reconstruction and rounding]
    F --> M[CPU: attention and MoE expert networks]
    M --> L[CPU: logits and token selection]
```

The target is a heavily quantized **base completion model**, without an instruction/chat template. There is no promise of useful response quality, interactive latency, or speedup on a four-core OptiPlex. Its mapped weights exceed both physical RAM available to this process and WSL's default 32 GiB limit, so storage paging is expected.

## Sources and checkpoint

- Original model and Apache-2.0 license: [xai-org/grok-1](https://github.com/xai-org/grok-1).
- Third-party quantization: [Arki05/Grok-1-GGUF](https://huggingface.co/Arki05/Grok-1-GGUF/tree/d4359f592cfb45165813558f2cb33ca042ae9403/IQ2_XXS), immutable revision `d4359f592cfb45165813558f2cb33ca042ae9403`.
- [checkpoint.json](checkpoint.json) records all nine byte counts and SHA-256 values from repository LFS metadata.
- The llama.cpp headers and shipped scheduler libraries match the released `llama_cpp_python-0.3.36.tar.gz` source archive, SHA-256 `832db0699007f1be95a7e41ef12e88926b02ba836461e36a36372db2760c1a2e`. In that archive, `vendor/llama.cpp/src/models/grok.cpp` builds the Q/K graph; `src/llama-model.cpp` selects NeoX pairing; `ggml/src/ggml-cpu/ops.cpp` supplies the CPU reference operator. The existing release routes accepted RoPE tensors to the backend named `ThPU` in `src/llama-context.cpp`.

## Run on this OptiPlex

Download/resume into a dedicated ordinary data directory. This does not modify drive firmware, partitions, or other files:

```powershell
python download.py --directory E:\AI-Models\GGUF\LLM\ThPU-Grok-1-314B-IQ2_XXS --workers 4
python convert_experts.py --source E:\AI-Models\GGUF\LLM\ThPU-Grok-1-314B-IQ2_XXS --out E:\AI-Models\GGUF\LLM\ThPU-Grok-1-314B-IQ2_XXS-modern --verified-download
.\Run-Grok314.ps1 -Prompt 'The meaning of life is' -NewTokens 2
```

`Run-Grok314.ps1` calls WSL Ubuntu with argument arrays. Its defaults point to the versioned local build and E: checkpoint. It does not restart WSL, alter its memory settings, or stop the graphics dispatcher. Each run uses a fresh result directory and records the prompt locally. Default compute uses three CPU threads. Increase `-NewTokens` for a longer completion after reviewing the first run's latency. `-Compare` runs a normal tile completion, a CPU control, and a separate one-token tile-0 perturbation control.

The pinned 2024 GGUF stores expert matrices individually. Current llama.cpp expects three-dimensional grouped expert tensors. `convert_experts.py` writes a separate, lossless copy: it concatenates the eight expert payloads in index order and changes their descriptors, without dequantizing or requantizing. It preserves the original shards, checks every written shard against the copied-byte digest, and records all tensor payload hashes. Plan for approximately **168 GB** to retain both copies. Windows Python performs this copy directly on E: to avoid slow WSL file transfers. Use `--converted` with `run.py` for the new directory; the PowerShell launcher detects its conversion receipt automatically.

`run.py` verifies full checkpoint SHA-256 hashes by default. `--verified-download` instead reuses trusted local download/conversion receipts after checking their revision, expected hashes, file sizes, and exact modification times. The Windows launcher uses those receipts by default; `-FullVerify` forces another full scan. Receipt reuse is for the task-owned local files, not an authenticity check on a receipt supplied by an untrusted party. Runtime binary hashes are always verified. The runner sets the library search path for its child only, so the transitive GGML CPU library resolves independently of the working directory.

Only one model session runs at a time. Outputs are `status.json`, `metadata.json`, per-run `generation.txt`, `runner.log`, `summary.json`, `steps.tsv`, `coverage.tsv`, and complete `scores.f32` logit vectors. Optional comparison uses the first shared prompt vector; it does not compare later free-generation positions after a token divergence. A completed fault control must change the logits. The owner requested omitting the full-model CPU comparison for the OptiPlex run.

Version 3 uses `demand_mmap.c` for the model child only. The pinned loader normally sets Linux `MAP_POPULATE` and issues `WILLNEED` advice for entire GGUF files. That caused lengthy eager loading of an 84 GB checkpoint into a 32 GiB WSL memory budget. This library removes those optional eager-read hints for tracked `.gguf` mappings, preserving protection flags, data, and other advice. Inference then faults in the weights it actually touches. It does not change Windows or WSL configuration. `demand_mmap_test.c` checks both mapping APIs, preserved bytes, error forwarding, and unmapping. Model setup time with this policy does not include the later demand reads during generation.

## Build and operator validation

In Linux/WSL, using the restored immutable offline runtime and the pinned source archive:

```sh
python3 build.py --archive /path/to/llama_cpp_python-0.3.36.tar.gz \
  --release /path/to/ThPU-Runtime --out /path/to/new-versioned-build
/path/to/new-versioned-build/runtime/operator-test
THPU_TEST_ZERO_TILE=0 /path/to/new-versioned-build/runtime/operator-test
```

The build verifies the archive and released library checksums. It does not change the release. The operator test executes the actual GGML CPU operator and this bridge on both head counts at positions 0, 1, 7, 4095, and 8191; it also rejects wrong layout and scaling. On this OptiPlex, 35,840 binary32 values matched exactly, with tile instruction counts `[220237, 220210, 220148, 220371]`. Zeroing tile 0 changed 8,960 values. This operator result is distinct from a completed full-checkpoint generation; consult the dated run evidence for the latter.
