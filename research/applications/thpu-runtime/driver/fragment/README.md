# ThPU fragment arithmetic in stock Blender Workbench

Linux Blender's unchanged Workbench engine submits normal OpenGL work to
Mesa llvmpipe. llvmpipe generates LLVM IR for its fragment variant functions.
This **process-local compiler instrument** intercepts `LLVMBuildFMul` in
LLVM 20.1. It replaces vector float32 multiplies with a positive constant
255 in `fs_variant_*` with calls to `thpu_fs_mul255`. The returned values
feed subsequent operations in the same native fragment function. No Blender
add-on or XPutImage color transform is enabled in this experiment.

**What executes.** Nonzero finite significands are decomposed into 7-bit
limbs. For each limb d, the original ThPU ISA computes
`QMUL(d << 8, 255 << 7)`. The host recombines these exact products and rounds
once to binary32. Zero and nonfinite inputs use their direct IEEE result.
Each llvmpipe worker owns a private four-address emulator; vector lanes are
assigned to tile IDs modulo four. All returned instruction validity,
saturation and retirement counts are checked. This pass has no neighbor
message traffic. The rest of the shader, raster/depth, textures, windowing,
and presentation still use Mesa. Multiplication by 255 is often involved in
color packing; the selection is by IR operation, not by a claim that every
matched site implements the same GLSL source instruction.

**Run here.** The included Linux x86-64 binary targets the system
`libLLVM.so.20.1`/symbol version `LLVM_20.1` and was tested on Ubuntu with
Blender 5.2.3 and Mesa llvmpipe 25.2.8. Your Mesa build must call this LLVM
C ABI and use the matching function names; zero lowered sites or zero runtime
work fails verification. The OptiPlex Windows Mesa binary is a different
target and requires a separate port. No OpenGL version overrides are used.

```bash
# To rebuild from source if needed (g++ and matching shared LLVM runtime):
sh build.sh
python3 check.py --numeric-only

# Run from within a Linux X11 display with ImageMagick "import", or:
xvfb-run -a -s "-screen 0 1024x768x24 +extension GLX" \
  python3 check.py --blender /path/to/blender --out ./runs
```

The checker launches dedicated private native, tile, and fault-injection
sessions. Each draws two different ordinary Workbench poses. The perturbation
changes only the tile multiplier to 239 at matched fragment sites. QA requires
byte-exact normal-vs-native poses, nonzero changes from the perturbed shader,
and positive per-tile execution. It writes P6 viewport captures, logs, and
an exact-pixel summary. `--verify <run-dir>` checks a previous experiment.
Shader disk caching is disabled in every run and each process gets a new
private cache/config directory; the instrument requires the cache-disable
setting before it rewrites IR. No compiled experiment shader is intended
for use outside the instrumented process.

The verification covers these poses and this fragment operation family.
Scalar and nonmatching vector FMul operations remain native. The work counts
include UI and initialization draws as well as scene draws, and can vary
across sessions. Pixel counts come from the captured viewport region.
