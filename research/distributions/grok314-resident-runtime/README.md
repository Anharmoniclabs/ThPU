# Offline resident Grok / ThPU runtime

This archive contains the resident model worker, pinned native libraries, retained one-shot tools and upstream license. Model weights are separate. The app source and Windows manager are in [ThPU Local Studio](../../applications/thpu-runtime/llm300/matrix/resident/README.md).

In WSL, restore into a fresh destination:

```sh
python3 restore.py --out ~/.local/share/thpu-grok314-resident-v2
```

Restore checks the archive and every runtime file against its SHA-256 receipt. If the destination already exists, use another path and pass its `runtime` subdirectory to `Manage-Chat.ps1 Install -Runtime`. Install from a stable full checkout. The runtime requires Linux x86-64 with AVX2/FMA and uses CPU-emulated tile instructions.

The v2 worker adds Linux parent-death signaling to v1's persistent model loop. Its packed matrix and rotation arithmetic remain unchanged from the validated matrix runtime. The release manifest records the native worker and current app-source hashes; build.json also records the sources present at native compilation time. App source is loaded from the installed checkout, not embedded in the executable.
