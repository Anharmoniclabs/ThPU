# Native compact ThPU runtime

This archive adds the native AVX2 compact QMUL path to the persistent Grok worker. It includes native binaries, pinned libraries and the upstream license; model weights and conversations are separate.

Restore in WSL into a fresh directory:

```sh
python3 restore.py --out ~/.local/share/thpu-grok314-compact-v1
```

Archive and runtime SHA-256 checks are mandatory. Existing destinations are preserved. For a new local frontend installation, use the [resident manager](../../applications/thpu-runtime/llm300/matrix/resident/README.md) and pass this restored `runtime` directory with `Install -Runtime`. An existing running service must be idle before switching its configuration and restarting it.

`resident-worker` uses compact matrix batches by default. `THPU_COMPACT_QMUL=0` selects its original wire-record path for comparisons. The retained `generate` executable is the earlier one-shot reference. Logical tile work remains CPU-hosted; this distribution does not add a physical GPU or offload every model operator.

See the [native-kernel tests](../../optiplex-compact-2026-11-04/README.md) for the exhaustive ISA checks and bounded matrix comparisons. The corresponding live-model comparison records actual output logits, operator work and end-to-end timing separately from the operator-only speedup.

Completed [live-model ABBA evidence](../../optiplex-compact-live-2026-11-04/README.md) records the actual runtime choice, exact logits and response times.
