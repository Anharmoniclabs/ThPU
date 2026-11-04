ThPU topology and Windows graphics continuation

Run from PowerShell:
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Run.ps1

Uses the existing LLVM/Visual Studio C++ tools, Python with NumPy, and Blender
5.2. No package installation is performed. Run.ps1 rebuilds the local DLL,
checks topology and pixels, and runs Blender in the background. latest.json
points to the newest run. A complete run has both report.json and
blender-report.json marked PASS.

Implementation:
  The existing C++ rasterizer is linked to the existing functional tile ISA.
  Four screen quadrants can be assigned to any permutation of four tile IDs.
  Tile QMUL results supply coverage products and fragment color products.
  Host code interpolates colors, reconstructs products and writes pixels.
  Blender consumes these pixels as a packed texture on an emission plane;
  Cycles CPU renders it. The normal/alternate outputs and a self-contained
  ThPU-GFX.blend are saved in the run directory.

Verification:
  8,840 mesh/torus routes checked against independent breadth-first search.
  24 tile assignments x two gain sets checked byte-for-byte against preserved
  Linux RTL-backed raster captures, whose hashes are checked before use.
  Per-tile work counters must move with the selected quadrant assignments.
  Invalid draws must leave pixels and stats untouched; an unavailable physical
  backend must fail. Blender image buffer readback must be exact; its rendered
  RGB may differ by at most one 8-bit level. Altered gains must alter the render.

Scope:
  All execution here is CPU-hosted. The topology check is a functional graph
  check, independent of the rasterizer's quadrant-address mapping. Neither
  implements packet delivery or physical neighbor links. No FPGA/SSD/GPU code
  executes, no hardware driver is installed, and this is not a Windows Vulkan
  ICD or a general graphics API. Interactive viewport stability is untested.
  Shader inputs retain the existing restricted triangle/range requirements.
  Archived Linux reference results are used for correctness, not Windows speed.
