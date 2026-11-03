# Production checkpoint

## Goal

Load and play a Cyberpunk-style procedural 3D workload through a graphical
launcher while consuming real values returned by the existing four-tile ThPU
functional emulator.

## Acceptance gates

- Manifest contract rejects malformed packages.
- Clean C++17 build reuses the published OpenArena ThPU ISA and matrix backend.
- Every tile address receives non-zero instruction work.
- Matched CPU and ThPU transforms meet the measured tolerance and produce an
  identical deterministic frame.
- Perturbing returned ThPU coordinates changes rendered pixels.
- Keyboard controls change camera state and rendered pixels.
- Browser launcher presents frames, controls, backend selection, and counters.
- Test report records median, p95, and p99 frame time.

## Status vocabulary

This checkpoint is integrated when all automated gates pass locally. It is not
release-ready for a commercial modern game: texture sampling, depth buffering,
shader translation, modern API coverage, audio, packaging, and device/browser
matrix validation remain open.

