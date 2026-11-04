# OptiPlex packed-matrix integration, 2026-11-04 UTC

The real 314B-class Grok checkpoint completed two generated tokens with **layer zero's value projection and all three selected-expert matrices routed through ThPU**. Prompt `Hello` produced ` World!`, exit code 0, in **471.595 seconds**. The eight matrix callbacks returned **3,642,753,024 QMUL results** across eight nonempty logical addresses. The existing four-address rotation backend still covered Q/K rotations in all 64 layers.

This is one complete expert layer of 64, plus the layer-zero value projection. It is not a completed all-model offload. Other expert layers, dense projections, attention and remaining graph operators still execute in CPU llama.cpp. All tile instructions also execute on the CPU in this functional emulator. The code supports requesting additional consecutive expert layers with an explicit coverage check; the initial full-model validation used one.

The owner supplied `ThPU_Grok_Tile_Growth_Experiments`. Its 12 files are [preserved unchanged](../applications/thpu-runtime/llm300/matrix/growth-experiments/README.md), with byte hashes in [supplied-experiments.json](supplied-experiments.json). Its earlier measurements came from an EPYC host. The packed value-matrix experiment was rerun unchanged on this OptiPlex; the original small-model Q14 and eight-address RoPE results remain separately attributed archival evidence.

## Model result and cache

[summary.json](summary.json), [status.json](status.json), [matrix.tsv](thpu/matrix.tsv), [steps.tsv](thpu/steps.tsv) and [coverage.tsv](thpu/coverage.tsv) record the actual run. Peak child RSS was 30.297 GiB. Matrix callback time totaled **27.825 seconds** across both steps; this includes the backend's activation quantization, cache copies, tile arithmetic and reconstruction, but excludes GGML scheduler transfers outside those callbacks.

The backend cache budget was 512 MiB. It reached 502.875 MiB and recorded **4 hits, 16 misses and 6 evictions**. On the second decoding step, selected up/down experts reused cached packed weights. The cache holds immutable packed matrices, keyed by model tensor name and expert ID. It does not expand the model into floating-point weights or keep the entire 78 GiB checkpoint resident.

The eight matrix-address totals were `[455344128, 455344128, 455344128, 455344128, 455344128, 455344128, 455344128, 455344128]`. They are distinct from the four rotation-address counts in `steps.tsv`. Matrix work uses two original four-address ISA fabrics and three persistent worker threads. Each logical address owns an output-row range with one writer; there are no physical eight-tile links.

Full saved vocabulary logits are finite and their argmax matches the generated token IDs. [The comparison](summary.json) uses the already archived RoPE-only run at matching prompt/generated-token histories. **No new full-model CPU baseline or full-model fault run was performed.** The prior process took 429.485 seconds, but cache state, paging and run order were not controlled; these elapsed times are not a controlled performance comparison.

| Decode step | Different logits from archived RoPE-only run | Maximum absolute difference | Relative L2 |
|---|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 |

The final run also audited each routed matrix against the native CPU graph on its actual live activations: **433,152 matrix output values, zero differences**. These are bounded operator audits for the one selected layer, not a whole CPU-model run. Their total measured audit interval was 0.126 seconds and is included in process time but excluded from matrix callback timing. Raw comparisons are in [matrix-audit.jsonl](thpu/matrix-audit.jsonl).

## Bounded operator validation

Twelve configurations exercised real checkpoint weights: the complete 1024-by-6144 Q4_K value matrix, 128 output rows per IQ2_XXS gate expert at width 6144, and 128 rows per Q2_K down expert at width 32768. Expert fixtures include all eight expert IDs; test inputs select two experts per token and exercise a repeated expert across tokens. Each case ran four/eight logical addresses and one/three workers. Every partition produced identical outputs to the other partitions and **bit-identical values to the pinned GGML CPU operator**.

| Operator | GGML graph, 3 threads (ms) | Four addresses, 1 worker, warm (ms) | Eight addresses, 3 workers, warm (ms) | Relative L2 |
|---|---:|---:|---:|---:|
| `blk.0.attn_v.weight` | 0.608 | 150.372 | 79.652 | 0 |
| `blk.0.ffn_gate_exps.weight` | 0.297 | 39.087 | 25.253 | 0 |
| `blk.0.ffn_down_exps.weight` | 0.462 | 201.587 | 115.174 | 0 |

These are individual bounded samples, not repeated statistical estimates. GGML timing is the first graph call; the tile warm call follows a populated cache. They establish that the scalar ISA matrix path is substantially slower than the optimized native operator even after parallel scheduling. The owner's separate [unchanged packed benchmark](original-packed-optiplex.json) uses one warmup and five timed repetitions per partition, with a single-thread GGML row-dot reference. Its timings exclude paging, model loading and activation quantization. No whole-model acceleration is claimed.

Zeroing the final tile's returned contributions changed only its assigned rows, in every tested partition. Repeated calls reused cached weights; an undersized cache stayed within its budget and evicted entries; an out-of-range expert ID was rejected. The checks also exercised GGML's prefixed copied-weight names. Quantized coefficient/activation products consume real returned QMUL integers. CPU code still quantizes activations, unpacks blocks, reduces results, applies quantization scales/minimum offsets and rounds floats. Reconstruction matches the pinned AVX2 eight-lane FMA order exactly. Native quantized payloads are unchanged.

## Integration and reproduction

Two initial live attempts stopped before generating a token because the scheduler renamed copied tensors to `ThPU#...#0`. [Both attempts](setup-attempts.json) are retained. Canonical-name handling fixed dispatch. The cache uses canonical identity instead of temporary buffer addresses so graph copies cannot collide by address alone.

The next candidate completed inference and generated the same two tokens, but its scalar floating-point reduction produced 7.61% and 3.57% relative-L2 logit differences. Its small matrix tests had passed the initial tolerance. Live operator audits then found small nonzero differences on actual activations. This candidate was not accepted as numerically equivalent: [its source and results](initial-candidate/summary.json) are preserved. The final code changes the reconstruction order to match native FMA reductions, and the final bounded tests require bit equality. The original candidate archive is retained for provenance; the release manifest selects the corrected build.

The [source and launcher](../applications/thpu-runtime/llm300/matrix/README.md) build into a separate versioned directory. The [offline archive](../distributions/grok314-matrix-runtime/README.md) contains the tested executable/libraries and upstream license, with no model weights. Its archive and restored binary hashes were verified. [distribution-validation.json](distribution-validation.json) confirms that the v6 published executable/library bytes are identical to the v5 bytes used for inference; v6 adds wrapper audit metadata and packaging labels. The parent RoPE runtime and original experiment files were preserved. Windows launcher syntax passed.

Run `python verify_evidence.py` here to check published hashes, all eight matrix callbacks, eight matrix addresses, complete rotation coverage, finite logits and selected tokens without running a model. Model weights and fixture payloads stay on E:. No SSD firmware, partitions, WSL settings or Blender windows were modified.

The next performance work is a faster batched implementation of the same tile instruction semantics and a scheduler transfer path that avoids copying whole expert banks when only selected experts are required. Simply enabling every layer with this scalar kernel would sharply increase inference cost.
