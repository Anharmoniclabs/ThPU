# OptiPlex Grok-1 314B inference, 2026-11-04

**The real quantized Grok-1 checkpoint completed two generated tokens through the ThPU rotation bridge: `Hello` -> ` World!`, exit code 0.** The saved checkpoint has 315,684,820,992 parameter entries, 64 layers, eight experts per layer and two selected experts per token. This is the 314B-class base model. A full-model CPU baseline and full-model fault run were omitted at the owner's request.

| Measurement | Recorded result |
|---|---:|
| Child process elapsed time, including setup and shutdown | 429.4845 s |
| Runner interval, setup through generation, before shutdown | 424.5228 s |
| First decode, two prompt tokens | 311.6674 s |
| Second decode, one generated input token | 112.1915 s |
| Peak child resident memory | 30.34695 GiB |
| Tile instructions, both steps | 27,640,586 |
| Saved finite logits | 262,144 |
| Q/K coverage | All 64 layers on both steps |

The first selected token is 2528 (` World`); the second is 130166 (`!`). Both equal the argmax of their saved full-vocabulary logit vectors. Per-tile instruction totals, in address order 0, 1, 2, 3, are **6,907,842; 6,910,992; 6,913,033; 6,908,719**. Per-step values and every layer's Q/K pair counts are in [steps.tsv](thpu/steps.tsv) and [coverage.tsv](thpu/coverage.tsv). See [status.json](status.json), [inference-summary.json](inference-summary.json), [runner.log](thpu/runner.log) and [generation.txt](thpu/generation.txt). This two-token smoke test establishes execution and routing; it does not establish long-context reliability, answer quality or interactive performance.

The four tile addresses execute in a **CPU functional ISA emulator**. Returned QMUL results supply binary32 significand products for Q/K rotary embeddings across the model's layers. Host code supplies trigonometric coefficients, packing, recombination and rounding. CPU llama.cpp performs embedding lookup, expert selection, expert/dense matrix operations, attention, normalization, activation functions, logits and token selection. These results do not establish SSD-controller execution, physical ThPU acceleration, full-model offload or a speedup over CPU inference. The four tile addresses execute serially on the host.

## Checkpoint and loader

All nine original shards, totaling 83,943,910,400 bytes, passed native Windows SHA-256 verification against the pinned [Arki05 checkpoint revision](https://huggingface.co/Arki05/Grok-1-GGUF/tree/d4359f592cfb45165813558f2cb33ca042ae9403/IQ2_XXS). [Source verification](source-download-verification.json) retains these receipts. [The original model](https://github.com/xai-org/grok-1) is Apache-2.0 licensed. This IQ2_XXS quantization is a base completion model, without a chat template.

The old checkpoint stored expert matrices individually, while the pinned runtime expects grouped tensors. The converter wrote a separate ten-shard copy, grouping each layer's eight expert payloads in index order. It preserved quantized bytes and all parameter entries, without dequantizing or requantizing. Five groups crossed original shard boundaries. All ten output shards passed full post-write SHA-256 verification. [conversion.json](conversion.json) records source and destination manifests plus all 770 tensor payload hashes and mappings; [converted verification](converted-download-verification.json) records the completed output shards. The originals remain intact. Three conversion tests passed: exact bytes/order across shard boundaries, missing-expert rejection and mixed-quantization rejection.

The completed run reuses trusted local SHA-256 receipts after checking revision, expected hashes, byte counts and exact modification times. This avoids repeating an 84 GB read through WSL; full scans remain available with `-FullVerify`. The original download's stat snapshots were attached after its completed native hash pass, as recorded in that receipt. Receipt reuse assumes the task-owned local files and receipts are trusted.

Version 3 removes optional eager `MAP_POPULATE` and `WILLNEED` hints only for this child's GGUF mappings. Inference reads pages as it needs them. Its reported **0.6500 s setup interval covers metadata, mappings and context creation; it excludes later demand reads during decoding**. The eager-loading attempt was deliberately stopped before inference after 445.3 seconds. It is an incomplete setup attempt, not a completed before/after benchmark. There is no measured whole-model speedup claim.

Earlier setup failures remain in [setup-attempts.json](setup-attempts.json): transitive shared-library lookup, incompatible legacy expert descriptors, a deliberately superseded redundant pre-scan, and interrupted eager loading. A Windows sharing error also interrupted conversion progress after four verified shards. Bounded permission-error retries and resume completed the conversion; verified output was retained and the interrupted partial was preserved separately.

## Operator and offline-runtime validation

[operator-validation.json](operator-validation.json) records **35,840 bit-identical binary32 values** against the actual pinned GGML CPU operator, using both head counts and positions 0, 1, 7, 4095 and 8191. In a separate small operator control, zeroing tile 0 changed 8,960 consumed values. This control did not run the full model.

The [source and Windows launcher](../applications/thpu-runtime/llm300/README.md) implement Grok's NeoX half-head pairing and layer coverage checks. The 35B calibration is unchanged. The [offline runtime](../distributions/grok314-runtime/README.md) was restored to a fresh directory and verified; the restored operator test with demand paging and the mapping test passed. [runtime-build.json](runtime-build.json) pins executed binaries and libraries. [runtime-release.json](runtime-release.json) pins their C/C++ sources and the v3 archive, SHA-256 `80c55c57487706b119d61530b8935c6406fa9e7137531ce18cbc795b410bdf6d`.

From this evidence directory, `python verify_evidence.py` checks all published file hashes, complete layer coverage, nonzero tile work, finite logits and both token choices without loading the model. Raw weights are kept locally on E: as ordinary files and are excluded from Git.

The [machine record](machine.json) omits serial numbers and account identifiers. No partition, drive firmware, Windows sign-in session or WSL memory configuration was changed. [dispatcher-followup.json](dispatcher-followup.json) confirms that the independent always-on graphics dispatcher remained running. Its next-normal-sign-in test is still pending. The [Blender selection investigation](../optiplex-selection-2026-11-04/README.md) has passing isolated selection tests; the original physical-mouse crash remains unresolved. The [completed graphics profile](../optiplex-always-on-2026-11-04/README.md) records the separate 5.70x warm render improvement with identical pixels.
