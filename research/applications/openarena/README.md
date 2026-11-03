# OpenArena with the AnharmonicLabs ThPU software emulator

## Run

On x86-64 Debian/Ubuntu Linux with Python 3, pip, Pillow and NumPy, install `g++ ffmpeg openarena ioquake3 libegl-mesa0 libgl1-mesa-dri`. Unzip this archive and run:

    python3 run.py --action replay --frames 120

Headless replay uses SDL’s offscreen video backend and Mesa llvmpipe. On a desktop Linux session with a display, launch the stock game window on a local map with:

    python3 run.py --action play

Run the full original timedemo through the native and tile paths with `python3 run.py --action timedemo`. The game emits its own frame count and throughput, which the runner records in `performance.json`. Each replay process uses two llvmpipe workers. Perform this measurement on an otherwise idle machine; the capture comparison measures visual behavior separately.

For desktop play, move with W/A/S/D, look with the mouse, shoot with the primary button and press Esc for the game menu. Logs and a fresh per-run game home are kept in the printed output folder. The runner requests software OpenGL. It does not replace your system-wide graphics driver. Set `--cache PATH` to change where the runner stores artifacts. Debian/Ubuntu package versions and renderer behavior may vary. The report contains the exact engine, renderer and data-package fingerprints used here.

## How the game uses ThPU

The unmodified OpenArena/ioquake3 executable, stock renderer shared object, maps, models, textures and demo come from the distribution game packages. The process-local OpenGL interposer intercepts supported original scene draws. CPU code packs model-view matrix and vertex operands into tile instructions. The four-address software emulator executes the fixed-point multiplies, then host code assembles products and sums. The draw call consumes the returned eye-space vertex buffer. Mesa continues to handle projection and clipping downstream, rasterization, textures and pixel shading. The ThPU is a software instruction backend on the same CPU; this build has no Verilator, FPGA, LLM, or cloud gaming service dependency.

The controlled run deliberately changes the returned positions before the stock renderer consumes them. Compare it with the normal run to see the effect. The CPU-only baseline keeps the original renderer’s transform. Some pixels can differ due to floating-point order/rounding at geometry and texture boundaries. Review the measured differences from the exact packaged replay.

## Contents

- `driver/` wraps the supported stock OpenGL draw and vertex inputs.
- `math/` lowers matrix products to four addressed tile instruction streams.
- `emulator/` implements the CPU-hosted functional ThPU ISA.
- `include/` contains the ThPU native instruction ABI and fabric declarations.
- `game/` launches the distribution’s stock engine and requests the shipped demo.
- `qa/` captures real presented frames, matches camera and game time, and compares pixels.
- `evidence/`, if present, contains the captured report, video or frame previews and stats from the completed run.

Third-party game and Mesa binaries are installed from the user’s configured package repositories. Their licenses, credits and source information are provided by those packages. The included original ThPU ABI and tile design provenance refer to Anharmoniclabs/ThPU revision `b843cb324db8c1a8680a6f87a6687491d9fcdf60`.
