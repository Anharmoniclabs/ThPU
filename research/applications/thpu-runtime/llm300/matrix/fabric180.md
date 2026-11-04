# Grok matrix routing on the 180-endpoint fabric

Set `THPU_FABRIC=180 THPU_WORKERS=3` on the source-built Grok resident server, or use `matrix/run.py --tiles 144 --workers 3` with the source-built one-shot matrix runtime. The Windows launcher accepts `-Tiles 144 -Workers 3 -Runtime <new-WSL-matrix-runtime>`. The immutable eight-tile distributions predate this profile. The launchers check the build receipt before starting a 144-compute-tile request.

Use the existing pinned RoPE build and llama.cpp checkout from the matrix build instructions. With `M` set to the absolute `llm300/matrix` source directory, `ROPE` to the RoPE runtime directory, `LLAMA` to the pinned llama.cpp tree, and `OUT` to a writable directory, run these commands. Each build step creates a new directory.

```sh
python3 "$M/build.py" --runtime "$ROPE" --llama "$LLAMA" --out "$OUT/matrix"
python3 "$M/resident/build.py" --runtime "$OUT/matrix/runtime" --llama "$LLAMA" --out "$OUT/resident"
python3 "$M/fast/build.py" --runtime "$OUT/resident/runtime" --matrix-build "$OUT/matrix" --llama "$LLAMA" --out "$OUT/compact"
mkdir -p "$OUT/probe"
(cd "$OUT/probe" && LD_LIBRARY_PATH="$OUT/compact/runtime/lib" "$OUT/compact/runtime/matrix-test" --fabric180-probe > grok.json)
```

The probe generates packed Q4_K, IQ2_XXS and Q2_K weights locally and checks real GGML value and expert graphs. It runs eight and 144 compute addresses with one and three CPU workers, checks every output against the pinned GGML CPU kernel, tests cache reuse and perturbs the last tile. The value projection has its full 6,144 × 1,024 input/output width. Expert tests use smaller 512 × 257 matrices and eight experts. Their 257 rows exercise uneven tile ranges. These are operator tests with synthetic weights.

The live path uses one shared packed-weight cache and the existing dot product reduction. Each dispatched matrix or selected expert sends a command to 18 groups. Every group dispatches its eight compute endpoints, waits for their returns and publishes completion. Each tile owns the half-open row interval from `floor(rows * tile / 144)` to `floor(rows * (tile + 1) / 144)`. Zero-row endpoints can retire a command with zero QMULs. The `matrix.tsv` receipt records per-address QMUL counts, 18 group publication counts, measured cache-copy bytes and elapsed time per matrix. Q/K rotation keeps its four-address path. The 314B checkpoint and full-model inference are separate from the weight-free probe.
