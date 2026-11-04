# ThPU Vulkan transfer prototype

The executable path is a Linux Vulkan installable client driver (ICD). A Vulkan program issues one offscreen triangle-list draw; the OS loader selects this implementation using the process-local ICD manifest. Four emulated RTL instances accept addressed commands. The application invokes no ThPU-specific rendering API.

## Reproduce

### Shared 180-endpoint functional CPU backend

The optional Linux CPU ICD runs the same offscreen `vkCmdDraw` client and
supported shader pair on the shared Blender/LTX scheduler. Each device owns
18 dispatch and 18 completion controllers plus 144 compute addresses in 36
four-address banks. A 12×12 grid partitions the framebuffer. Triangle bounds
determine which bins receive each primitive; ordered draws are retained inside
each bin. Output is published only after all 18 group completions. Three CPU
workers service the groups.

From repository root on x86-64 Linux with `g++`, Python 3, Vulkan headers and
the Vulkan loader (Ubuntu: `libvulkan-dev`):

    python3 research/applications/vulkan/fabric180.py --out /tmp/new-thpu-vulkan-run

Use a fresh output path. The command builds the CPU ICD and client, checks the
four-address control and 180-endpoint layouts against the archived RTL
readbacks for both accepted shaders, and verifies pipeline rejection for the
unsupported shader. It prints the manifest path. Set `VK_DRIVER_FILES` to
that file and `THPU_VK_LAYOUT=180` in an application's environment to select
the expanded backend. Only the existing offscreen triangle subset is supported.
The expanded path rejects UIO and legacy quadrant remapping. The original
RTL/UIO ICD below retains its four-endpoint implementation. Neither driver
registers system-wide.

The [CPU draw report](evidence/fabric180-vulkan.json) records exact pixel
parity for the two shader variants. In the 64×64 scene, 103 of the 144
owners performed arithmetic: 25,206 products total and 18 successful group
publications. Empty bins legitimately retire without arithmetic. This test
measures functional routing and readback; it establishes no speedup.

On x86-64 Debian or Ubuntu with Python 3 and pip, install the distribution packages `g++ make libvulkan-dev mesa-vulkan-drivers`. From this directory run:

    python3 run.py --cache ./thpu_vulkan_cache --tile-map 0,1,2,3

Use `--install-deps` as root to install missing packages. No persistent Vulkan ICD is installed. The checksum-pinned Verilator wheel is downloaded to the local build cache. The runner's `--tile-map` sets top-left, top-right, bottom-left and bottom-right tile IDs, respectively. Every pair of routing runs must produce the exact same RGBA8 bytes on the two ThPU mappings. Mesa coverage must match, and the maximum color error may be one 8-bit channel step. All unsupported shader programs outside the documented recognized patterns are intended to be rejected. The negative control changes fragment multiplication to addition.

## Source layout

- `client/` contains the Vulkan application.
- `front/` accepts the implemented Vulkan calls and passes the SPIR-V modules and draw parameters into the backend.
- `shader/` contains GLSL, SPIR-V for Vulkan 1.0, and shader validation/lowering. The supplied modules were built with glslangValidator 12.0.0 using `glslangValidator -g0 --target-env vulkan1.0 -o program.spv program`.
- `tiles/` assigns raster regions and issues the coverage and fragment products.
- `fabric/` contains the four addressed RTL endpoints, register interface, and host transport.
- `hwqa/` contains the board-facing AXI4-Lite wrapper and its hardware checks. These are optional for the Colab emulation.
- `fabric/BOARD.md` explains the physical board transport and register interface.
- `tile/` contains the unmodified compute tile RTL and its recorded upstream origin and license information.
- `evidence/`, when present, contains the verification report, driver traces and raw frame readbacks. The output directory also includes a driver-comparison view as a PNG.

The frame target is offscreen RGBA8. The host handles command collection, clipping restrictions, interpolation and buffer movement. The reproduction runner pins its own CPU/RTL-emulation backend for each process. Extending this to a physical board requires a bus-connected register block, working host mapping and separate on-board measurements.
