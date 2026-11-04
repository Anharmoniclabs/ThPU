# Neon District: ThPU game runtime checkpoint

Neon District is a small, playable 3D game harness for the CPU-hosted ThPU
functional emulator. It is the next compatibility checkpoint after the
OpenArena OpenGL experiment: a browser-facing launcher and game loop load a
manifest, send every world-to-clip matrix product through the four addressed
ThPU tiles, and consume the returned coordinates to rasterize the frame.

This is **not** a claim that ThPU implements DirectX 12, Vulkan 1.x, or the full
feature set required by Cyberpunk 2077. The host still handles triangle setup,
rasterization, depth ordering, input, HTTP transport, and presentation. The
tile emulator handles the mapped vertex transformations and exposes per-tile
instruction counters. No frame is generated from a prerecorded log.

## Run

From the repository root on x86-64 Linux with Python 3, NumPy, Pillow, and g++:

```bash
python3 research/applications/neon_district/run.py --action test
python3 research/applications/neon_district/run.py --action capture
python3 research/applications/neon_district/run.py --action play --open-browser
```

The launcher binds only to `127.0.0.1` by default. Use WASD or the arrow keys to
move, drag or Q/E to turn, Space to pulse the scanner, and T to switch between
the ThPU and matched CPU transform paths.

## Game package contract

`game.json` is a loadable game package. Another procedural scene can be run
without changing the engine:

```bash
python3 research/applications/neon_district/run.py --action play --game /path/to/game.json
```

The manifest declares the title, seed, world extent, building count, and color
palette. `schema.json` documents the accepted fields and bounds.

## Proof produced by the test action

The deterministic test writes `report.json`, `cpu.png`, `tile.png`, and
`perturbed.png` under the selected output directory. It requires:

1. all four tile addresses execute instructions;
2. CPU and ThPU clip coordinates match within the recorded tolerance;
3. CPU and ThPU rendered pixels match exactly for the deterministic frame;
4. deliberately perturbing the returned tile coordinates changes the image;
5. movement changes the camera and the rendered frame;
6. the game manifest validates against the runtime contract.

The report includes median, p95, and p99 frame time rather than only average
FPS. Performance is diagnostic: this functional emulator is expected to be
slower than NumPy/optimized CPU math.

`evidence/` retains the verified report, a live launcher frame, a 60-frame
capture report, and the corresponding H.264 gameplay clip from this checkpoint.

## Current compatibility boundary

| Layer | This checkpoint |
|---|---|
| Game/package loader | JSON manifest and procedural city scene |
| Input/game loop | Keyboard, pointer buttons, scanner action |
| ThPU work | Binary32 4x4 vertex transforms through four tile addresses |
| CPU host work | Scene generation, clipping, triangle rasterization, UI |
| Presentation | Local browser over PNG frames |
| Modern commercial games | Not yet supported |

The next graphics milestones are a command-buffer ABI, indexed mesh buffers,
depth-buffer rasterization, texture sampling, a shader subset, and then an API
translation layer. Those are prerequisites before testing a modern off-the-
shelf game rather than this controlled Cyberpunk-style workload.

