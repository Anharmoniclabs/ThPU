# Offline packed-matrix ThPU bridge

This distribution adds packed Q4_K, IQ2_XXS and Q2_K matrix execution to the separate Grok runtime. The default experiment routes layer zero's value projection and its gate/up/down expert matrices; RoPE remains routed across all 64 layers. Model weights are separate and are not included.

In Linux/WSL:

```sh
python3 restore.py --out ~/.local/share/thpu-grok314-matrix-v6
```

The destination must be new. Existing installations and the previous RoPE-only runtime are preserved. Archive and executable/library checksums are verified before reporting success. The archive contains the upstream llama.cpp MIT license. Rebuild and reproduce the bounded operator tests with the [matrix backend instructions](../../applications/thpu-runtime/llm300/matrix/README.md).

Eight logical matrix addresses use two four-address CPU ISA fabrics, scheduled across three workers by default. This is a software execution backend. The initial validated matrix scope is one complete expert layer, not the whole model. Its scalar matrix kernel is slower than optimized native GGML; no whole-model acceleration is claimed.

The current release matches the pinned AVX2/FMA reduction order. The older v3 archive is retained for the initial-candidate investigation: it generated the same two tokens but had substantial logit drift. Its original matrix source and results are recorded with the dated evidence; `release.json` selects the corrected v6 bundle.
