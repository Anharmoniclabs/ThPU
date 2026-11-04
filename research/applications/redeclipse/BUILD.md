# Reproduction contract

- Upstream: `redeclipse/base` release `v2.0.0` Linux archive
- Archive SHA-256: `b15c14214e4b86c232828b39d3531fa9217b41bc695892f10166aef746387190`
- Renderer: Mesa llvmpipe with `LIBGL_ALWAYS_SOFTWARE=1`
- Hardware device condition: `/dev/dri` absent
- Scene: `institute`
- Frame size: 640×360
- ThPU source dependency: sibling `openarena/emulator/isa.cpp`,
  `openarena/math/matrix.h`, and `openarena/include/fabric.h`

Build the bridge from the repository root:

```bash
g++ -std=c++17 -O2 -shared -fPIC -ffp-contract=off \
  -Iresearch/applications/openarena/include \
  -Iresearch/applications/openarena/math \
  research/applications/openarena/emulator/isa.cpp \
  research/applications/redeclipse/driver/matrix_force.cpp \
  research/applications/redeclipse/driver/gl_bridge.cpp \
  -ldl -o libthpu_redeclipse.so
```

