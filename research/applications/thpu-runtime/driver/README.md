# Stock Blender output-stage integration (Linux X11)

For a separate pass inside llvmpipe's compiled fragment functions on
Linux LLVM 20.1, see [fragment/README.md](fragment/README.md). The two
experiments use independent process-local modules and separate controls.

This optional native module applies a fixed three-channel color gain to the
pixels of **unmodified Blender Workbench** as Mesa submits an XImage to X11.
Renderer setup, triangle drawing, shaders, textures and depth remain in
Mesa. Red, green and blue display-code values pass through the original
four-address ThPU functional ISA. Each 2x2 quadrant of an uploaded rectangle
selects its own tile ID. Each output component comes from one checked
Q1.15 QMUL completion. The effect covers the application window, including
its UI. The scope is display-encoded RGB postprocessing, with no claim of
linear-light color management.

The target is Linux x86-64, an X11 display with Mesa software GLX
(`libGLX_mesa.so` drisw), and 24-bit-depth BGRX32 true-color image transfers.
Wayland, DRI3 and other present paths can bypass XImage. QA rejects a run
without the expected activity. For controlled testing use an isolated Xvfb
server and the Mesa CPU driver. The reference was run with Blender 5.2.3.

## Run

In this directory, `sh build.sh` builds the library with a C++17 compiler
and the Xlib development headers (e.g. `libx11-dev`). An Ubuntu x86-64
build is included. The vendored ISA implementation and header files are
unchanged copies from `research/applications/openarena` in
`Anharmoniclabs/ThPU` at `f21135922a7c0e3bd935ef95088b727478083e31`.

```bash
# Three dedicated GUI sessions, using the existing DISPLAY. im6 "import" required.
python3 check.py --blender /path/to/blender --out ./results
# Or with a locally installed Xvfb and xauth:
xvfb-run -a -s "-screen 0 1024x768x24 +extension GLX" python3 check.py --blender /path/to/blender
```

Run Blender with the stage enabled for just that process:

```bash
THPU_PRESENT_MODE=tile THPU_PRESENT_REPORT="$PWD/my-present.json" \
LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LD_PRELOAD="$PWD/libthpu_present.so" \
blender --gpu-backend opengl
```

QA compares two posed frames in three sessions:

* **native**: unmodified Mesa output.
* **scalar**: output stage with an ordinary host-C++ reference multiply.
* **tile**: same stage, each channel result supplied by a ThPU instruction.

For every tested viewport byte `check.py` independently computes
`(u8 * gain + 16384) >> 15` from the corresponding unfiltered capture
and compares directly with the displayed tile result. R/G/B gains are
7/8, 5/8 and 13/16, respectively. The script verifies two distinct poses,
scalar/tile parity, nonzero counts on every tile, no errors or unsupported
Mesa uploads, and exactly three QMULs per processed pixel.

`evidence/summary.json` contains the measured result. `evidence/pose.png`
shows an actual ThPU-processed viewport pose. The transfer counts include
the whole window and bootstrap draws, so they exceed the two viewport crops.
This experiment does not measure a frame-time or power advantage.
