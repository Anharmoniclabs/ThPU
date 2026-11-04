# Offline Grok-1 ThPU bridge

This small archive restores the Linux x86-64 Grok-1 NeoX adapter, operator test, and the already released llama.cpp libraries. It contains **no model weights**. It can run under WSL Ubuntu on the OptiPlex. The executable uses the CPU-emulated four-address ThPU ISA for rotary products; it is not an SSD firmware image.

From WSL, in this directory:

```sh
python3 restore.py --out ~/.local/share/thpu-grok314-v3
~/.local/share/thpu-grok314-v3/runtime/operator-test
```

Restoration verifies the archive and every executable/library hash and requires a new destination. Use another versioned destination if this installation already exists, and pass it to the runner's `--runtime` / `-Runtime` option. See [the adapter instructions](../../applications/thpu-runtime/llm300/README.md) for the separate 84 GB checkpoint and generation command.

`release.json` records the archive checksum and the C/C++ source hashes. `build.json` inside the archive records binary/library checksums. Rebuild using the adapter's `build.py`, the pinned source archive, and the restored immutable original runtime. The upstream llama.cpp MIT license is included in the archive. This bundle extends the existing offline runtime without modifying its release parts.

Version 3 adds a process-local demand-paging library. `run.py` loads it only into the model child to remove eager population and prefetch hints for mapped `.gguf` files. It preserves read access, tensor bytes, and other mapping/advice behavior. The original v2 archive remains for provenance; `release.json` selects v3.
