# Structured lighting in the ThPU renderer

A real, opt-in image-space lighting pass consumes the linear RGBA returned by the camera or viewport rasterizer. It adds an edge-aware highlight spread. An illuminated pixel contributes to its neighbors. Repeated, distance-dependent coupling gives the FFT a legitimate input; a few selected contrast boundaries enter the small correction system. This is an artistic screen-space effect with an explicit numerical model.

## Run in the existing 180-profile Linux Codespace

From this branch in the repository root:

```bash
python3 research/applications/thpu-runtime/compute/graphics/run.py
```

The command finds the successful profile, uses its Blender and verified FFTW library, and runs the real default camera under three lighting settings. It also checks dense independent numerical oracles, alpha preservation, partial image blocks and an injected native-return fault. The output directory contains three images, receipts and wall, CPU, solve and pass clocks. It uses no model weights. For a normal custom scene, supply `--scene /path/to/project.blend`. For the identical three-pass jungle benchmark, use the previously distributed extracted HQ kit:

```bash
python3 research/applications/thpu-runtime/compute/graphics/run.py --hq-kit /workspaces/warp/ThPU-Jungle-HQ --width 3840
```

The HQ probe rebuilds the kit's own native raster library and uses the original camera, shadow, and reflected-water passes. The portable lighting implementation and tests are the same as for the ordinary Blender path. The matched control changes only the light solver; all raster work in these tests runs on ThPU. Pass `--streak-only` for the one-dimensional ablation.

Normal installation: `python3 .devcontainer/thpu-cloud.py start --fabric 180` builds the compositor beside the existing RFT compute library. In the ThPU Render Properties choose **Highlight diffusion → Structured 2D scatter**, or select the CPU control for the same equations. Session-default scenes may instead use `THPU_GRAPHICS_LIGHT=green2d` in the Blender process environment. The base raster remains the default. The portable overlay command above also works on an already installed Fabric180 without rebuilding any model engine. Linux x86-64 was tested.

## Exact equations and execution split

* Common host preparation averages linear luminance over 8×8 pixel blocks (including partial border blocks), thresholds highlights, and later bilinearly upsamples and blends the solved field into RGB. Alpha is preserved.
* **Pass 1, horizontal streak.** Each row solves a screened 1D path Laplacian, shift 0.12. The periodic clean inverse has a symmetric Toeplitz kernel. The renderer passes its true first row and column to the project's existing native `thpu_toeplitz_prepare/apply` FFTW ABI. A small Green–Gram/Woodbury solve removes the wrap edge and weakens up to four interior neighbor edges per row to 0.125, selected by strongest luminance discontinuity above 0.075. A direct tridiagonal factor-and-solve is the independent CPU control.
* **Pass 2, spatial scatter.** The streak field supplies the right-hand side of a screened two-dimensional free-boundary grid solve. Up to 16 strongest eligible horizontal/vertical contrast edges receive the same weight reduction. Structured mode calls the original research `GreenGrid(..., topology="free").factor(edits)`. Its reflected periodic cover supplies the clean inverse. In Blender, NumPy solves the small dense correction. Existing SciPy callers retain their cached LU. The control applies the same five-point stencil and signed edits in unpreconditioned conjugate gradient. Both check the original equations' relative residual. The purpose of the sparse edits is selective edge protection; the scheme does not segment every object boundary.
* The 144 compute owners and 36 controllers continue to dispatch the supported raster workload. FFTW, NumPy, the small correction solve and the reference solvers run on the CPU. The structured pass reports zero tile ISA instructions. Native counters report actual FFT applications and preparations.
* A free-grid solve, dense model weight matrix, irregular visibility query and arbitrary shader have different mathematical contracts. This hook accepts only its own defined lighting operator. Blender still evaluates the scene and the existing adapters retain their supported command sets. There is no operating-system-wide graphics driver in this change.

The current horizontal structured stage delegates its returned products and edge correction to the [shared fabric ABI](../../fabric180/STRUCTURED.md). Parallel runs can prepare multiple worker-local spectra. The figures below describe the original measured integration.

## Results

On the 336,611-triangle, 3840×2160 Limestone Falls HQ frame, 6,233,763 displayed RGB pixels changed when enabling the effect. The two implementations gave byte-identical final RGBA and identical camera depth. The structured route made 270 native Toeplitz applications (541 FFT executions, one preparation), corrected 1,060 interior horizontal edges across scanlines, and adjusted 16 edges in the 480×270 two-dimensional grid. Its 2D relative residual was 6.28e-15. The CPU control took 115 CG iterations and reached 9.94e-13.

| Median, 4K HQ camera | Lighting off | Structured 2D | Matched CPU 2D |
| --- | ---: | ---: | ---: |
| Structured/direct solve stages including residual (ms) | — | 52.44 | 99.40 |
| Complete lighting pass including conversion and composite (ms) | — | 359.18 | 483.42 |
| Render through PNG save (s) | 9.386 | 9.024 | 9.446 |

One warm-up per mode, then two measured renders per route in mirrored order, one host, same camera. Most elapsed time is outside the solve. Timing variation also makes the effect-off median longer than the structured median; no general end-to-end speedup or hardware throughput is established. The 1D ablation favored the direct tridiagonal solver (2.50 ms vs 3.17 ms structured). The 2D speed comparison is specifically against the supplied NumPy stencil CG implementation and tolerance. Other preconditioners, optimized sparse solvers, frame reuse and GPU baselines were not compared.

[Full frame records and preview](../../../../evidence/structured-graphics/)
