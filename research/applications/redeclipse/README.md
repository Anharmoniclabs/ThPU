# Red Eclipse 2 CPU-only / ThPU compatibility checkpoint

This checkpoint targets the official open-source Red Eclipse 2.0.0 Linux
release. Red Eclipse uses the Tesseract deferred OpenGL renderer with GLSL,
dynamic lighting and shadows, ambient occlusion, HDR, bloom, tonemapping,
volumetric lighting, reflections, and refraction.

The test deliberately exposes no `/dev/dri` hardware device and forces Mesa
llvmpipe. An `LD_PRELOAD` bridge intercepts the unmodified game's
`SDL_GL_GetProcAddress` path. Every uploaded 4x4 shader matrix is reconstructed
from four identity basis vectors by the existing four-address ThPU functional
tile emulator. The returned matrix—not the original pointer—is submitted to
Mesa's real `glUniformMatrix4fv` and therefore consumed by the game's shaders.

This is a compatibility bridge, not a complete GPU replacement. Mesa llvmpipe
still executes vertex and fragment shaders, rasterization, depth, texture
sampling, lighting, shadows and post-processing. ThPU owns the mapped matrix
reconstruction stage and reports exactness and per-tile instruction counts.

## Proof design

Three equivalent runs are required:

1. `native`: CPU Mesa with matrices passed through unchanged;
2. `tile`: the same game and Mesa renderer with matrices returned by ThPU;
3. `perturb`: the tile path with a controlled translation perturbation.

The tile run must activate all four addresses, report zero transform failures,
and match native matrix bits. The perturbation run must change rendered pixels.
The official game archive is downloaded by the runner and is never committed
to this repository.

## Verified result (2026-11-04 UTC)

The official Red Eclipse 2.0.0 binary loaded the `institute` map through
OpenGL 4.5 on Mesa llvmpipe. `/dev/dri` was absent, so no physical GPU device
was available to the process.

| Check | Result |
|---|---:|
| Native vs. ThPU-mapped frame | 0 / 230,400 pixels different |
| Exact frame match | 100.000% |
| Numeric matrix mismatches | 0 |
| Signed-zero-only bit differences | 1,002 |
| Tile QMUL counts | 76,257 / 70,089 / 70,545 / 108,703 |
| Non-trivial tile products | 110,996 |
| Matrix uploads through ThPU | 12,515 |
| OpenGL draw calls observed | 86,717 |
| Shader compiles / program links | 504 / 362 |
| ThPU perturbation pixels changed | 191,788 / 230,400 (83.241%) |

The exact native/tile match establishes output parity. The deliberately
perturbed ThPU return changing 83.241% of the frame establishes that those
returned values were causally consumed by the live game's shader path.
Machine-readable reports, matched screenshots, and `verify.py` are under
`evidence/` and this directory.

## Current claim boundary

Passing this checkpoint proves an unmodified, modern shader-based open-source
game can run without a physical GPU and consume exact values produced by ThPU.
It does **not** prove that ThPU alone executes the complete graphics pipeline or
that it matches Cyberpunk 2077 quality/performance. Replacing llvmpipe requires
implementing shader execution, rasterization, depth/stencil, texture sampling,
render targets, synchronization and presentation behind a Vulkan/OpenGL API.

