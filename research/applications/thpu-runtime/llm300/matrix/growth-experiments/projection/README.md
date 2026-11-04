# Grok layer-zero value projection

This isolated feasibility test uses the actual `blk.0.attn_v.weight` from the pinned public GGUF and a synthetic 6,144-element activation. The activation is generated with NumPy PCG64 seed 314. Row assignment is the existing four-address round-robin implementation. All 1,024 output rows are calculated. This tests a candidate operator for a later live graph integration.

On x86-64 Linux (including compatible WSL) use the extracted ThPU graphics and language runtime, Python 3 and NumPy. Run without Python optimization flags so the assertions remain enabled.

```bash
OPENBLAS_NUM_THREADS=1 python3 check_projection.py /path/to/ThPU-Runtime
```

Only a 3,538,944-byte HTTP range is requested. The harness checks the exact response range and validates the tensor SHA-256 against the recorded payload digest. Pass `--tensor /path/to/extracted-value-matrix.q4k` for an offline run using just the packed tensor. The upstream shard is from `Arki05/Grok-1-GGUF`, revision `d4359f592cfb45165813558f2cb33ca042ae9403`. Its `IQ2_XXS` filename describes the overall checkpoint. This specific matrix uses GGML type 12, Q4_K.

The standalone application expands this one tensor using the shipped GGML dequantizer. The existing ThPU small-language-model Q14 implementation requantizes each row and the activation, splits each signed product into four base-128 limb QMULs on a tile, and reconstructs and scales each sum on the host. Mode 1 is a host reference using identical Q14 integers. Mode 2 consumes the emulator's returned terms. Mode 3 zeros the completed sum on tile 0. The coverage report records each of these controls. The two other numerical comparisons use the shipped GGML CPU Q4_K × Q8_K native dot product and float64 accumulation over the dequantized weights and unquantized input. They are different arithmetic pipelines. The test does not measure throughput or final Grok logits. The single-matrix expanded representation here should not be applied to the entire 314B model.
