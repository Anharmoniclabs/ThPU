# Four-tile scene rasterizer

`thpu_raster_api.py` accepts indexed opaque 3D triangles and returns top-down
RGBA8 pixels, a float depth buffer, and per-tile execution counts. `project()`
applies a 4×4 world-to-clip transform to homogeneous vertices. `render()`
accepts clip coordinates, topology, a flat RGB material and a scalar light
intensity per triangle. Standard signed OpenGL clip coordinates are used,
with positive Y up. Supported resolutions range from 1×1 to 4096×4096.
Optional opaque textures take a top-down linear float image, per-face image
index and per-corner UV array. Sampling is nearest neighbor with repeat wrap
and perspective correction. UV clipping follows the same polygon planes as
position. A per-face index of -1 keeps that face flat.

The native binaries run the existing CPU-hosted ThPU functional ISA. In
`project()` its arithmetic computes the nontrivial mantissa products and the
host assembles rounded binary32 outputs. In `render()` each quadrant is assigned
to a tile address (top-left 0, top-right 1, bottom-left 2, bottom-right 3).
The tile computes signed edge-product partials at each scanline origin. The
host assembles the exact edge values, advances them with integer addition
and applies the top-left coverage rule. The host also clips against all six
frustum planes, guards positive W, divides by W, interpolates Z, performs
the depth comparison and writes winning pixels. Each retained fragment runs
three tile Q15 multiplications for material RGB times lighting. On textured
faces the host interpolates UV/W and 1/W and reads the addressed texel. The
tile performs three more Q15 multiplications for texel RGB times material RGB.
The host
converts the returned results to 8-bit framebuffer channels. Clear alpha is
supplied by the caller; covered fragments have alpha 255. The geometry
and fragment paths do not link to Mesa, OpenGL, CUDA or a display driver.

This is a custom opaque renderer. Programmable shaders, linear filtering,
transparency, physically based materials and replacement of the application's
window-system graphics provider are outside its current interface.

## Verify

From this directory, with Python and NumPy:

```sh
python verify_scene.py --out my-scene-run
```

Linux hosts with Mesa EGL surfaceless software rendering can also run the
independent OpenGL reference:

```sh
python verify_scene.py --out my-scene-run --mesa-reference
python verify_texture.py --out my-scene-run --mesa-reference
```

The check exercises the six clip planes, a shared triangle edge at odd frame
dimensions, depth rejection and reverse draw order, an explicit native geometry
reference, per-frame completion counters, and controlled per-tile perturbation.
The perturbation halves the fragment light operand of only one tile at a time.
The software OpenGL reference draws the same triangles in a separate pipeline.
The native host reference deliberately reuses the scene and raster rules; only
the optional OpenGL check is independent of those rules.

On the recorded x86-64 Linux host the 159×113 controlled scene matched all
17,967 Mesa pixels. Across four additional seeded perspective scenes with
32 triangles each, 1 of 87,884 pixels differed from Mesa (maximum channel
delta 62). The difference occurred at the coverage boundary of a triangle
crossing the near plane. No conformance claim extends beyond these scenes.
The 147×113 textured fixture matched all 16,611 Mesa pixels, including the
clipped and occluded regions. Changing the texture while retaining geometry and
lighting changed 11,372 pixels; perturbing only tile 2 changed 3,146 pixels.

## Build

The distribution includes Linux x64 and Windows x64 libraries. To rebuild
on Linux with GCC, run `python build.py`. To build the Windows x64 library on
either host, use Zig 0.13.0 and `python build.py --windows --compiler PATH_TO_ZIG`.
Windows binaries were cross-built and their PE exports inspected on this host.

`src/isa.cpp`, `src/matrix.cpp`, `src/matrix.h`, `src/fabric.h`, and
`src/tgpu_host.h` are copied from the existing AnharmonicLabs/OpenArena runtime
as shipped in the OptiPlex build. `src/scene.cpp` adapts the edge-product
decomposition and coverage convention of `gtransfer/tiles/thpu_raster.cpp`.
The new scene ABI is declared in `src/scene.h`. All counters measure software
emulator work on the host CPU.
