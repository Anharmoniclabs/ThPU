# Native ThPU matrix library for Windows x64

The binary in this checkpoint is built from the unchanged `math/matrix.cpp`
and `emulator/isa.cpp` OpenArena ThPU sources. The public functions are declared
in `math/matrix.h`. It uses the functional four-tile ISA on the host CPU.

From the ThPU repository root, with Zig 0.13.0 available and `thpu_matrix.def`
from this package in the current directory, run the following shell command.
The toolchain used for this checkpoint was the PyPI `ziglang==0.13.0` distribution.

```sh
zig c++ -target x86_64-windows-gnu -std=c++17 -O2 -ffp-contract=off \
  -shared -s \
  -Iresearch/applications/openarena/include \
  -Iresearch/applications/openarena/math \
  research/applications/openarena/emulator/isa.cpp \
  research/applications/openarena/math/matrix.cpp \
  thpu_matrix.def -o thpu_matrix.dll
```

`objdump -p thpu_matrix.dll` lists the exports `otc_matrix_create`,
`otc_matrix_destroy`, `otc_matrix_transform`, `otc_matrix_qmuls`, and
`otc_matrix_products`. The imports are KERNEL32 and Windows universal CRT API sets.
The packaged Windows x64 DLL SHA-256 is
`b04eeff9ebda7191a1775b9f148d83e02ed94ef41b1a9dbe311a96dd6839dd03`.

To run the original native numerical self-check on Windows with Python and
NumPy installed, use:

```powershell
py research/applications/openarena/math/test_matrix.py thpu_matrix.dll
```

The same C++ sources compiled as a Linux x64 shared object passed that check
on the build host. All 2,436 binary32 outputs matched across 609 vertices,
including subnormals. All four tiles executed QMUL operations.

The corresponding source files are included here. To rebuild directly from
this extracted src folder, use:

```sh
zig c++ -target x86_64-windows-gnu -std=c++17 -O2 -ffp-contract=off \
  -shared -s -Iinclude -Imath emulator/isa.cpp math/matrix.cpp \
  thpu_matrix.def -o ../thpu_matrix.dll
```
