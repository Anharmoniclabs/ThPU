# ThPU 180-endpoint runtime

This opt-in CPU-hosted fabric runs work from Blender, LTX, Grok and two graphics adapters. An endpoint is an address with an assigned role. Three host workers can execute commands for all 180 endpoints. Each application uses the same scheduler implementation inside its own process.

| Endpoints | Ownership | Work performed |
| --- | --- | --- |
| 0–143 | Eight compute owners per group | Each owns a row range, screen region or vertex range and writes the result consumed by the caller. |
| 144, 146, …, 178 | One dispatch controller per group | Accepts a command into the group inbox and enqueues eight owner descriptors. |
| 145, 147, …, 179 | One completion controller per group | Collects returned owner IDs, checks the eight-bit completion mask and publishes the group result. |

Compute owner `i` belongs to group `i / 8` using integer division. For backends using the four-address primitive, its bank is `i / 4` and its local address is `i % 4`. Owner 143 lands in group 17, bank 35, address 3. The last group's controllers are 178 and 179. A group can complete an empty screen bin or row range. Per-owner arithmetic and write counters distinguish useful work from an empty return.

Each command shares read-only input buffers. The host publishes the application result after all 18 completions. A failing callback suppresses that group's publication, drains the command and returns an error. Callers must discard partial output on failure. The next submission can reuse the fabric. There are no per-endpoint OS threads or GPU hardware dependencies in the scheduler.

## Start in the ThPU Codespace

From this branch's repository root, run:

```sh
python3 .devcontainer/thpu-cloud.py start --fabric 180
python3 .devcontainer/thpu-cloud.py status --fabric 180
```

Startup builds the native graphics and LTX components for the selected profile, checks them, and submits a Suzanne render through the headless Blender dispatcher. It prints the path to the rendered frame. Both model workers stay parked. Supply the same profile flag for subsequent jobs. Use `--fabric classic` for the previous graphics configuration. In desktop Blender with the development runtime installed, the ThPU Render Properties panel also exposes the raster layout.

## Applications and measured scope

| Path | What uses the fabric | Result |
| --- | --- | --- |
| [Blender graphics](../gfx/verify_fabric180.py) | Screen-space triangle bounds feed overlapping bins in a 12×12 grid. Each bin has one color/depth writer and retains primitive order. Projection uses the existing four-tile path. | The 960×640 Suzanne camera frame matched every archived RGB pixel. Float depth matched classic rendering bit-for-bit. All 144 raster owners performed work. A separate fault fixture confined the change to tile 143's 48 pixels. |
| [LTX](../ltx/README.md) | The source-built first video-block query projection divides matrix rows among the owners. Inputs and weights are shared. | On the 257×512 Q5_K fixture with three vectors, 394,752 QMULs produced 771 floats bit-identical to GGML. Perturbing tile 143 changed only six outputs. The [larger and smaller shapes](../../../evidence/fabric180/ltx/benchmark.json) were also checked against the native tolerance. |
| [Grok](../llm300/matrix/fabric180.md) | The source-built layer-zero value projection and selected experts' gate/up/down path share the packed-weight cache. RoPE retains its existing routing. | Twelve operator configurations using synthetic weights matched pinned GGML bit-for-bit. Tests covered 8/144 compute owners and 1/3 workers. The distributed model archives and the earlier 314B inference evidence describe the prior layout. |
| [Vulkan](../../vulkan/README.md) | The opt-in Vulkan driver runs supported offscreen draws on the functional tile ISA using the shared scheduler. | Two 64×64 shader outputs matched archived RTL RGBA. In each draw, 103 owners performed 25,206 QMULs in total and all 18 groups published. Unsupported shaders are rejected during pipeline creation. |
| [OpenArena](../../openarena/run.py) | The OpenGL adapter intercepts eligible vertex transforms from the stock game. Mesa llvmpipe rasterizes and presents the transformed draws. | Twelve matched gameplay frames exercised all 144 owners, 3,307 transformed draws and 59,526 group publications. Each of the 1,125,048 submitted coordinate components matched the adapter's native arithmetic control. Whole-frame differences and repeat-run variability are recorded separately. |

The graphics adapters retain their own command translation and supported API subsets. The common component is the CPU scheduler and its completion protocol. The resident FFTW/Toeplitz transform retains its independent execution path.

## Performance and evidence

Seven shuffled warm raster trials per layout, three CPU workers, same Suzanne scene: medians were **146.33 ms with four owners, 126.41 ms with eight, and 161.15 ms with 144**. These times cover the raster call and output buffers. The 144-owner draw used 30,777 bin references (123,108 index bytes) and 22,763,704 logical framebuffer-write bytes. These count software payloads and writes. Hardware memory-bus traffic was not instrumented.

On the three-worker LTX uneven-row fixture, whole-graph medians were **0.6315 ms with eight owners and 0.6236 ms with 144**. Both wrote 1,752 packed activation bytes and 3,084 output bytes, sharing a 90,464-byte weight buffer without copying it. The measured differences do not establish an application speedup. The build and evidence are from Linux x86-64. The Windows graphics DLL was cross-compiled. Native Windows execution and full-model inference on this profile remain open.

[Rendered Suzanne PNG](../../../evidence/fabric180/gfx/suzanne-180.png) · [Raw measurements and controls](../../../evidence/fabric180/README.md)

## Reproduce individual paths

From the repository root:

```sh
c++ -std=c++17 -O2 -pthread research/applications/thpu-runtime/fabric180/test_fabric.cpp -o /tmp/thpu-fabric-test
/tmp/thpu-fabric-test

# Requires a C++ compiler, Vulkan development headers and the Vulkan loader.
python3 research/applications/vulkan/fabric180.py --out "$(mktemp -d)/vulkan"

# Requires stock OpenArena 0.8.8, Mesa, FFmpeg, NumPy and Pillow on Linux.
THPU_FABRIC=180 THPU_WORKERS=3 python3 research/applications/openarena/run.py --action replay --frames 12
```

For Blender, LTX and Grok use the verifiers linked above. Grok's 144-owner one-shot or resident mode requires rebuilding its matrix runtime from source. The model-free Codespace startup leaves the archived Grok runtime parked.
