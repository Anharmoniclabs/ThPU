# OpenArena framebuffer captures

These are the raw readbacks and measurements from the stock OpenArena 0.8.8 demo `demo088-test1` at 320 × 240. They accompany the CPU/ThPU bridge implementation. The application and engine assets must be obtained through the package provisioning instructions. The files here are research outputs generated from that run.

| Collection | What it contains |
|---|---|
| `canonical-120` | 120 raw RGBA8 frames for each of baseline, repeated-native, host-transformed, emulated-tile, and deliberately perturbed shader-input modes. Per-frame metadata records game time and camera. Tile draw statistics include the native float-coordinate checker. |
| `independent-48` | 48 frames per mode from the separate matched comparison and the repeated native control. Use the original native/tile/frame SHA values to inspect run-to-run variation. |
| `timedemo-3398` | Complete timedemo logs and final counters for a native run and four-tile run. These timing runs did not perform pixel readback and have no corresponding full-length raw video. See `full_timedemo.json` for the exact scope. |

From this directory, list modes, recover exact original bytes, or verify the entire set:

    python3 restore_frames.py list
    python3 restore_frames.py restore canonical-120 tile /tmp/openarena-tile-frames
    python3 restore_frames.py verify

Files like `0000.rgba` are tightly packed 8-bit RGBA with the row order returned by the capture path. Each original frame has its own SHA-256. The store deduplicates equal frames and optionally compresses a bytewise XOR against a known frame; horizontal channel differences are inverted losslessly during restoration. Python's standard library suffices. An installed NumPy speeds up decoding. Reports, screenshots, replay clips, commands and runtime statistics remain readable without reconstructing pixels.

Each comparison report describes its own capture, including draws processed, exact numeric comparisons, pixel differences and controls. A successful short capture is evidence for these scenes and configurations. The stock OpenGL raster, shading and texturing path remains software-side; the bridge sends supported vertex transformation work to the emulated ThPU.
