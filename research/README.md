# ThPU research and applications

Start with the [claim-to-evidence guide](AUDIT.md) for current structured lighting, the 180-endpoint runtime, large-model and video results, and archived verification commands. The application catalog below also covers earlier four-tile deployments.

AnharmonicLabs is developing a CPU-hosted, software-defined accelerator. Applications can submit work to addressed tile instances, consume their results, and leave other operations with the host. The stock OpenArena test uses a native instruction emulator. The Vulkan and Command-R studies retain the earlier Verilator-backed implementation. The physical design is a separate optional research track.

## Graphics and language runtime

The [four-tile application runtime](applications/thpu-runtime/README.md) adds a Blender mesh/texture render engine, a bundled small-model path, and free-running Command-R 35B inference with checked tile rotary arithmetic. See the [actual topology figure and measured advantages](applications/thpu-runtime/topology/ADVANTAGES.md), [mapped FPGA resources](applications/thpu-runtime/topology/results.json), and [Command-R score comparisons](applications/thpu-runtime/llm/evidence/command-r-report.json).

## Windows OptiPlex deployment

The [managed Blender dispatcher](applications/always-on-thpu/README.md) queues camera renders and opens a persistent ThPU-rendered viewport. The [local deployment handoff](applications/always-on-thpu/LOCAL-CODEX.md) includes file-load checks, sign-in verification and profiling instructions for the next heavy operator. The [binary distribution](distributions/runtime-offline/README.md) restores the complete offline kit. The [earlier Windows probes](applications/windows-validation/README.md) and [OptiPlex research record](notes/OPTIPLEX.md) cover the original geometry, OpenGL and storage-controller investigations.

## Run an application

| Entry point | What actually executes | Verification and boundary |
|---|---|---|
| [OpenArena on the functional emulator](applications/openarena/AnharmonicLabs_ThPU_OpenArena.ipynb) · [Linux setup and source](applications/openarena/README.md) | A stock OpenGL 3D game. Eligible modelview multiplications run on four software tiles. Mesa's llvmpipe handles the remaining graphics pipeline on the CPU. The software-only path runs without a physical GPU or Verilator. | The full stock demo finished 3,398 frames. The hybrid path measured 39.2 fps versus 126.3 fps for the instrumented CPU Mesa path in one headless run at 320×240. [Benchmark](applications/openarena/evidence/full_timedemo.json) · [Matched capture](applications/openarena/evidence/comparison/report.json) · [Gameplay](applications/openarena/evidence/comparison/replay.mp4) |
| [Vulkan four-tile draw](applications/vulkan/AnharmonicLabs_ThPU_Vulkan.ipynb) · [Driver, supported shader shapes and commands](applications/vulkan/README.md) | The standard OS Vulkan loader selects the experimental ICD. Four addressed tiles perform the products used in triangle coverage and RGB shading. The CPU interpolates and assembles results. | Seven triangles, 1,431 covered pixels, exact coverage. Three of 4,096 pixels differ from Mesa by one color step. Reassigning the screen regions preserves every output byte and moves the work counters. [Report](applications/vulkan/evidence/report.json) · [Independent Colab output](applications/vulkan/evidence/colab-comparison.png) |
| [Freedoom Phase 2](applications/freedoom/AnharmonicLabs_ThPU_Freedoom.ipynb) | A DoomGeneric build routes 16.16 products used for walls, planes and sprites, plus frame sharpening, through the existing tile. The CPU continues game logic and the remainder of rendering. | 210 out of 210 frames matched the identically sharpened CPU reference, including player position, angle and ammunition. 401,594 geometry products on the comparison interval. [Report](applications/freedoom/evidence/report.json) · [Captured game](applications/freedoom/evidence/MAP01.mp4) |
| [Quantized Command-R 35B](applications/command-r/ThPU_CommandR_Heterogeneous_Inference.ipynb) | Host memory stores the model. The tile computes the products and four-term partial sums of selected attention and MLP projections. Host code handles weight unpacking, rescaling, final accumulation and other operators. | Seven linear projections in one decoder block contributed 822,083,584 products for one token. The top token agreed; score drift was 0.2545%, above the 0.1% target. CPU 3.48 s versus hybrid 50.78 s. The separate RoPE study covered all 40 layers. [Scores and timing](applications/command-r/evidence/report.json) · [Two-token generation](applications/command-r/evidence/generation/trace.log) |
| [CPU vs tile image filter](applications/image-filter/ThPU_CPU_App_Cell.py) | Native integer filter versus one emulated tile on the same input. | 4,194,304 pixels matched. Across eight Colab pairs, median time was 82.56 ms CPU and 1,366.33 ms hybrid. Peak RSS medians were 3,496 KiB and 4,608 KiB. [Trials](applications/image-filter/evidence/measurements.json) |

In the OpenArena notebook, select **Replay official demo** for the comparison or **Play live in Colab** to play against a bot. The game and engine packages come from the distribution. Executed local tests used the packaged executable and its original renderer. Live Colab keyboard-to-screen latency was not measured. The time and pixel-comparison experiments are separate. A repeated native render also differed slightly, so the image differences cannot all be attributed to the emulator. The coordinate checker and the shifted-return control are recorded alongside the matched frames.

## Read the research in order

1. [Origins and audit](heritage/README.md). The original design, nomenclature, WARP lineage, learned mixer and baselines, prior evidence audit, CPU and GPU comparisons, ISA v0.1 and visual concept.
2. [Experimental record](notes/FINDINGS.md). Green–Gram solvers, CUDA/VRAM and placement, failure isolation, model parity, routing, matched controls, RoPE scaling, accuracy and negative results.
3. [Journal catalog](journals/README.md). Historical notebook and cell entrypoints, prerequisites and cache expectations. The [source snapshots](source/) preserve the corresponding original harnesses.
4. [Application directory](applications/). Source, executable notebooks, generated frames and measured results for each application. Application-specific `development/` scripts are historical packaging tools. Use the distributed entrypoints above for replay.
5. [Project direction](notes/PROJECT_DIRECTION.md). Stated software-emulation target, optional board work, and open engineering goals.
6. [Evidence archive and restoration](archive_index/README.md). Member names, original hashes, deduplication, deliberate exclusions and exact recovery of the retained raw data. The [readable per-run extracts](evidence/) are convenient for reviewing a claim without restoring arrays.

## Status and scope

“Ran” means the recorded process completed. A cloned repository does not start a background service. The project currently demonstrates selected numerical, inference and graphics workloads on software tiles. Its dated benchmark reports list the machine, inputs and baseline. No universal CUDA speedup, independent device memory, full Vulkan/D3D12 implementation, Cyberpunk compatibility, or physical GPU performance has been demonstrated.

The [four-tile RTL and optional board path](applications/vulkan/fabric/BOARD.md) have AXI4-Lite tests and out-of-context Xilinx 7-series synthesis. See the [hardware design report](applications/vulkan/evidence/hardware.json). No placed-and-routed board measurement is part of this evidence.

Raw archives retain first-party experiment data, timings, logits, traces and related source. Third-party model and game distributions are obtained by their runners. Historical filenames retain WARP, TGPU and legacy project names where needed for provenance. Numbers describing different experiments or different routing schedules should be compared only under the conditions in the corresponding reports.

For OpenArena’s exact pixel captures, the [separate frame archive](applications/openarena-captures/README.md) preserves the 120-frame reference, tile and diagnostic runs, the independent 48-frame comparison, and the full timedemo records. It restores 840 original RGBA frames. The game packages remain independent downloads.

After cloning, check the two lossless archives from the repository root:

```bash
python3 research/archive_index/restore.py verify
python3 research/applications/openarena-captures/restore_frames.py verify
```
