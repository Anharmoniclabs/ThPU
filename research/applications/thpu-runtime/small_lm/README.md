# Offline ThPU story completion

This is an actual pretrained, approximately 260,000-parameter text model. From an arbitrary short story opening, it tokenizes the prompt, runs five transformer layers repeatedly, chooses the most likely next token and decodes its choices. The weights, tokenizer and x64 binaries are included. The model was trained on simple English children's stories and generates continuations. It has a 512-token context, including the prompt.

Run inside this directory with 64-bit Python 3.9+ on Linux or Windows:

```sh
python run.py --prompt "Once upon a time, a little dog" --tokens 32
python run.py --prompt "The little girl found a red" --tokens 32 --verify --json results.json
python run.py --prompt "Once upon a time, a little dog" --tokens 48 --verify --tile-attention
```

Use `--bits 8` for one QMUL per scalar product. The default `--bits 14` uses magnitudes up to 16,383 in two signed base-128 limbs per operand, requiring four QMULs per product. Both paths quantize weights per output row and activations per input vector. The optional `--mode fp32` runs the original FP32 projections; `--mode integer` runs the matched host integer reference. The precision flag applies to the quantized modes.

## Where ThPU runs

The output rows of every dense projection are assigned round-robin to four tile addresses. At every input position, the five layers dispatch their Q, K, V, attention output, two FFN input/gate and one FFN output projections. The final vocabulary projection uses the same path. This gives 36 matrix-vector calls per processed token position. The full computation remains CPU-hosted. There is no requirement or performance assumption of parallel execution of the four addresses.

Each signed limb product uses opcode 3 in the same `thpu_fabric_batch` implementation used for the Blender geometry test. Input shifts of 8 and 7 make the existing Q1.15 multiply return the exact integer limb product. The kernel checks validity, saturation and illegal flags, collects the actual returned values, reconstructs the wide products and accumulates each dot product in an int64 host accumulator. The four counters come from retired emulator instructions and include prompt prefill.

The default mode leaves attention scores and weighted-value aggregation on the host. Add `--tile-attention` to dispatch every causal query/key dot product and attention/value dot product to the same four tiles. Per-head KV cache entries and per-channel value columns have independent scales. The option verifies the exact expected number of executed products in both attention families. A second fault control discards returns from tile zero only in attention while preserving all dense products. Host work in both modes includes float rescaling, the dot-product reductions, KV-cache management, RoPE, softmax, normalization, nonlinearities, embedding lookup and token selection.

## Verified Linux x64 results

Three prompt openings produced 112 greedy next-token decisions in total. Each verification fed the chosen prefix to four independent model states. Every decision compared 512 logits. The FP32 baseline uses the stock projection loop in llama2.c. The knockout runs the parallel computation and drops contributions returned by tile zero before they reach the model.

| Tested metric | One-limb, ±127 | Two-limb, ±16,383 (default) |
|---|---:|---:|
| Full logit vectors bit-exact against matched integer host arithmetic | 112/112 | 112/112 |
| Next-token choices matching original FP32 on each mode's prefixes | 110/112 | 112/112 |
| Mean relative L2 vs FP32 | 1.3429% | 0.01057% |
| Worst relative L2 vs FP32 | 4.8616% | 0.03474% |
| Retired QMULs including prompt prefill | 36,305,920 | 145,223,680 |
| Tile-forward time summed over prompts | 0.342 s | 0.851 s |
| Original FP32 forward time in the corresponding verification | 0.030 s | 0.031 s |

The table is from the JSON files in `evidence/`. Times are observations on this Linux host during interleaved verification; they include first-use weight quantization and exclude model loading, token selection and the relative-error checks. The same-precision host integer path was also faster. A fault injection on tile zero changed logits on every tested prompt (default precision, maximum absolute change 17.77 to 21.73 by prompt). The default met the 0.1% score-drift goal for these 112 small-model comparisons. The two precision settings each use their own generated prefix, which can diverge. These results cover this checkpoint and do not establish the same drift for Command-R.

With the first example prompt, the default tiles generated: “named Max was very excited. He loved to play with his toys and run around the house.” The FP32 driver also reproduced the upstream standalone greedy completion for that prompt.

With `--tile-attention` and default precision, those three prompts produced 112/112 FP32 next-token matches and 112/112 bit-exact integer-reference vectors. Relative L2 against FP32 was 0.01428% mean and 0.04408% worst. The run executed 145,223,680 projection QMULs, 4,376,320 attention-score QMULs and 4,376,320 attention/value QMULs. The separate attention-only fault changed logits by up to 11.29. Timed model forwards took 0.946 s in total on the tiled path versus 0.0323 s for the FP32 control. See `evidence/*_attention14.json` for per-tile, per-prompt results.

## Build and provenance

`python build.py` rebuilds the Linux x64 library with GCC/G++. `python build.py --windows --zig /path/to/zig` cross-builds Windows x64 using Zig 0.13.0. The Windows binary was cross-compiled with verified PE export symbols and system DLL imports. Live numerical and performance measurements in this directory were performed under Linux x64.

- Model: [Andrej Karpathy's tinyllamas](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K), pinned revision `0bd21da7698eaf29a0d7de3992de8a46ef624add`. The author declares the checkpoint series MIT in `weights/MODEL_CARD.md`. Both assets are original unmodified bytes and the driver verifies their SHA-256 values at startup.
- CPU model and BPE tokenizer implementation: [Karpathy, llama2.c](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb), revision `350e04fe35433e6d2941dce5a1f53308f87058eb`, MIT license in `vendor/LICENSE`. Local adaptations add optional projection/attention dispatch hooks to `run.c` and a Windows type correction to `win.c`.
- Emulator and wire ABI: original `research/applications/openarena/emulator/isa.cpp`, `include/fabric.h` and `include/tgpu_host.h` from [AnharmonicLabs/ThPU](https://github.com/Anharmoniclabs/ThPU/tree/f21135922a7c0e3bd935ef95088b727478083e31/research/applications/openarena). Original provenance retained under `src/TILE_ORIGIN.json`. The dense kernel, C binding, CLI, tests and verified build are the integration delivered here.
