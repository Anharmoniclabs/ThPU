# AnharmonicLabs ThPU application runtime

The [native structured compute backend](compute/README.md) now serves the
canonical RFT engine's Toeplitz Gram operation through its resident native
consumer. Its [matched engine measurements](../../optiplex-rft-engine-2026-11-04/README.md)
separate setup, repeated transforms, caller time and the Grok/LTX structure audit.

The source checkout also exposes the [CPU Toeplitz FFT backend](toeplitz/README.md)
for causal audio filtering through the installed per-user dispatcher. It uses
the archived WARP embedding and executes no tile ISA instructions.

Run a Blender scene rasterizer and autoregressive language inference on a CPU-hosted, four-address ThPU. Live executions and numerical comparisons are included under each component's evidence folder. The offline kit includes Windows and Linux x64 native libraries, the small story model, a Windows software display provider and a Linux x64 Command-R runner. Large Command-R weights and Blender are separate.

## Open it on the OptiPlex

Extract the complete ZIP. Double-click **Start-Blender.cmd** for an interactive Blender 5.2 session, or **Start-Story.cmd** for an offline text completion. Use an ordinary Windows account with Python 3.12 and the existing Blender installation. The graphics launcher stages Blender privately, verifies the bundled llvmpipe DLL, and selects the ThPU Rendered view. The launcher stays open with this separate session. An existing unsaved project can stay open in its current window.

From PowerShell in the extracted folder:

```powershell
py -3 thpu.py viewport
py -3 thpu.py viewport --scene ".\blender\demo\thpu-lab-demo.blend"
py -3 thpu.py render --scene ".\blender\demo\thpu-lab-demo.blend" --out ".\my-first-frame.png"
py -3 thpu.py story --prompt "Once upon a time, a little dog" --tokens 48 --tile-attention --verify
```

You can replace the demo path with your own mesh-based .blend file. For a nonstandard Blender installation pass `--blender "C:\path\to\blender.exe"`. Pick a new output filename for every camera render. With no project argument the launcher creates the lightweight procedural four-tile demo. Blender's own Python includes NumPy. The standalone story launcher needs only Python and the shipped native library.

For integration into your already working Blender/Mesa installation, the separate installable add-on is `blender/AnharmonicLabs_ThPU_Blender_Addon.zip`. See `blender/README.md` for install instructions. The included engine renders evaluated meshes for F12 and Rendered shading. Workbench, overlays, menus and window presentation remain Blender/display-provider functions.

## Run it on Linux

```sh
python3 thpu.py story --prompt "Once upon a time, a little dog" --tokens 48 --tile-attention --verify
python3 thpu.py render --scene blender/demo/thpu-lab-demo.blend --out my-frame.png
python3 thpu.py chat35 --model /path/to/c4ai-command-r-v01-Q2_K.gguf --prompt "What is the capital of France?" --max-tokens 16 --compare
```

For Linux graphics set `BLENDER_BIN` to the Blender 5.2 executable if it is absent from PATH. Headless camera rendering works on the tested Linux host. Interactive mode requires a working display. Run Command-R on x86-64 Linux or Ubuntu under WSL2. Supply the pinned 13,817,386,816-byte GGUF or explicitly opt into the download documented in `llm/README.md`. Plan for about 14 GB of disk space for the checkpoint and preferably at least 16 GiB of memory available to the Linux environment. The Windows double-click story demo uses no network or 35B checkpoint.

## What executes where

| Path | Four emulated tiles | Host responsibilities |
|---|---|---|
| Blender custom scene renderer | Vertex matrix-product partials, edge-product partials, and material/lighting color products; optional texture modulation | Blender scene evaluation, setup, clipping, UV interpolation/sampling, depth test, assembly and display |
| TinyStories, 5 layers, 260K-class | All 36 dense projections per position; `--tile-attention` also executes query/key and attention/value products | Scheduling, integer accumulation/dequantization, cache, norms, nonlinearities, softmax and token selection |
| Command-R, 34,980,831,232 parameters | Query/key rotary products in all 40 layers; default base-128 limb mode uses the functional ISA, Q15 option exercises Verilated RTL | llama.cpp model loading, dense projections, attention and other model operators |
| Linux stock Workbench display experiment | Final X11 presented color-channel products | Mesa executes stock shaders and rasterization. See `driver/README.md` for the specific path tested. |
| Linux stock Workbench fragment experiment | Selected f32 ×255 operations inside LLVM-generated fragment code | Mesa retains the remaining fragment instructions, depth, rasterization and presentation. See `driver/fragment/`. |

Token scores are compared on identical histories and the same checkpoint. For the small model the original native FP32 computation is the accuracy reference. For Command-R the reference is native llama.cpp on the same Q2_K weights, not an unquantized 35B model. Measured times and score agreement apply to the reported prompts and host. Inspect `llm/evidence/command-r-report.json` for case-by-case drift, hashes, timings and stopping conditions. A token-budget stop may cut a sentence short.

## Sources, results and hardware research

- `blender/` contains the add-on, live viewport/F12 checks, camera-orbit captures and a reusable .blend scene.
- `gfx/` contains the native raster kernel, its build commands, independent reference comparison and tile fault checks.
- `small_lm/` and `llm/` contain the prompt runners, build sources, attribution and numerical comparisons.
- `topology/` contains the two matched RTL schedules, independent arithmetic oracle, synthesis recipe and XC7-family resource results. This is a hardware design experiment; it is separate from the CPU timing of the application runners.
- `topology/ThPU_Topology.png` and its scalable SVG distinguish tile addresses in the software image, actual neighbor links in the RTL mesh, and wraparound edges in the logical torus. `topology/ADVANTAGES.md` separates costs, distances and measured application results.
- `driver/` contains the additional Linux-specific stock graphics experiment.
- `evidence/four_tiles.png` and its sidecar are actual camera output and tile counters from the unified launcher.
- `display/mesa/` in the downloadable kit contains the unmodified, hash-pinned Windows llvmpipe driver and its notices.

The runnable ZIP is the complete binary distribution for the tested configurations. The Git research snapshot emphasizes sources, results and build recipes. Compile each native component or use the release ZIP for ready-to-run binaries. The prior Windows startup probe and original reports remain independent baselines. This custom renderer and these model operators do not register a general DirectX/OpenGL/CUDA device with the operating system.
