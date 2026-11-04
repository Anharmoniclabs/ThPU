# 180-endpoint execution evidence

These runs used CPU-hosted native code on Linux x86-64. No model weights are included or required for these checks. [Architecture, setup and exact test scope](../../applications/thpu-runtime/fabric180/README.md)

| Evidence | What to inspect |
| --- | --- |
| [Suzanne](gfx/suzanne-180.png) · [camera results](gfx/camera.json) · [archived pixel comparison](gfx/png.json) | Actual Blender 5.2.3 camera output, RGBA and depth digests, raw warm timings and logical byte counts. |
| [Raster controls](gfx/fixtures.json) | Pixel ownership on odd-sized frames and an isolated fault in tile 143. |
| [LTX projection](ltx/benchmark.json) | 8- and 144-owner native graph outputs, error bounds, fault locality, group receipts and timing samples. |
| [Grok operators](grok/operators.json) · [native trace](grok/trace.tsv) | Value and expert graphs using synthetic quantized weights, last-tile faults, cache reuse, owner and controller counters. |
| [Vulkan draws](../../applications/vulkan/evidence/fabric180-vulkan.json) | Two supported offscreen shaders checked against archived RTL pixels, plus a rejected shader. |
| [OpenArena replay](openarena/replay.mp4) · [matched-frame report](openarena/replay.json) | Twelve real game frames from the official demo, 144-owner vertex work and the host/Mesa share. Every checked submitted coordinate matched. Across separate launches, 2,876 of 921,600 RGB pixels differed between stock and grouped, 2,832 between repetitions of stock, and 887,849 after deliberately changing the returned geometry. |

The 960×640 camera frame is a lossless PNG of the actual Blender render. The gameplay MP4 is a viewing copy. The report hashes the original RGBA game frames before video encoding.
