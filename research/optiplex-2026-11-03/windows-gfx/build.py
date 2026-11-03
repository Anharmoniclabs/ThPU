"""Build the existing ThPU rasterizer and functional ISA for Windows x64.

Run: python -B build.py
Requires the already installed LLVM and Visual Studio C++ build tools.
Only this directory's build/ folder is written. No driver is installed.
"""
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[2]
BUILD = ROOT / "build"


def main():
    compiler = Path(r"C:\Program Files\LLVM\bin\clang++.exe")
    arena = SOURCE / "research/applications/openarena"
    raster = SOURCE / "research/applications/vulkan/tiles"
    sources = [arena / "emulator/isa.cpp", raster / "thpu_raster.cpp"]
    headers = [arena / "include/fabric.h", arena / "include/tgpu_host.h",
               raster / "thpu_raster.h"]
    BUILD.mkdir(exist_ok=True)
    exports = BUILD / "thpu_gfx.def"
    exports.write_text("EXPORTS\n thpu_draw_rgba8\n thpu_raster_error\n", encoding="ascii")
    dll = BUILD / "thpu_gfx.dll"
    command = [str(compiler), "-std=c++17", "-O2", "-ffp-contract=off",
               "-Wall", "-Wextra", "-shared", "-fuse-ld=lld",
               "-I" + str(arena / "include"), "-I" + str(raster),
               *map(str, sources), "-Wl,/def:" + str(exports), "-o", str(dll)]
    result = subprocess.run(command, cwd=BUILD, text=True, capture_output=True)
    (BUILD / "compile.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    record = {
        "backend": "CPU functional ThPU ISA; sequential addressed tiles",
        "compiler": subprocess.check_output([str(compiler), "--version"], text=True),
        "command": command,
        "source_sha256": {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources + headers},
        "dll_sha256": hashlib.sha256(dll.read_bytes()).hexdigest(),
    }
    (BUILD / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(dll)


if __name__ == "__main__":
    main()
