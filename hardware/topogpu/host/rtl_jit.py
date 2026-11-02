"""On-demand, content-addressed build of tgpu_compute_tile RTL into a native .so.

This is *JIT-style model compilation*: RTL is compiled on first use and cached
by source/toolchain digest. It is not an LLVM instruction JIT or physical GPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RTL_FILES = (
    ROOT / "rtl/tgpu_alu.sv",
    ROOT / "rtl/tgpu_decoder.sv",
    ROOT / "rtl/tgpu_graph_accum.sv",
    ROOT / "rtl/tgpu_compute_tile.sv",
)
HOST_FILES = (ROOT / "host/native/tgpu_host.cpp", ROOT / "host/native/tgpu_host.h", ROOT / "host/rtl_jit.py")


def _run(command: list[str], *, cwd: Path, log: Path) -> str:
    proc = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, check=False)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(command) + "\n")
        stream.write(proc.stdout + "\n")
    if proc.returncode:
        raise RuntimeError(
            "Native RTL compilation failed (exit %s). Log: %s\n%s"
            % (proc.returncode, log, proc.stdout[-5000:])
        )
    return proc.stdout


def _root_from_verilator() -> Path:
    configured = os.environ.get("VERILATOR_ROOT")
    if configured:
        root = Path(configured)
        if (root / "include/verilated.h").is_file():
            return root
    version = subprocess.check_output(["verilator", "-V"], text=True)
    match = re.search(r"VERILATOR_ROOT\s*=\s*(\S+)", version)
    candidates = []
    if match:
        candidates.append(Path(match.group(1)))
    candidates.extend((Path("/usr/share/verilator"), Path("/usr/local/share/verilator")))
    for root in candidates:
        if (root / "include/verilated.h").is_file():
            return root
    raise RuntimeError("Could not locate verilated.h; install Verilator development headers")


def build_native(*, rebuild: bool = False) -> Path:
    for command in ("verilator", "g++"):
        if shutil.which(command) is None:
            raise RuntimeError("Missing %s. Run: make setup" % command)
    version = subprocess.check_output(["verilator", "--version"], text=True).strip()
    compiler_version = subprocess.check_output(["g++", "--version"], text=True).splitlines()[0]
    hasher = hashlib.sha256()
    hasher.update((version + "\n" + compiler_version + "\n" +
                   platform.machine() + "\n" + "tgpu-host-v1-cpp17-O2").encode())
    for path in (*RTL_FILES, *HOST_FILES):
        hasher.update(str(path.relative_to(ROOT)).encode())
        hasher.update(path.read_bytes())
    digest = hasher.hexdigest()
    folder = ROOT / "build/native" / digest[:20]
    library = folder / "libtgpu_host.so"
    if library.is_file() and not rebuild:
        return library
    folder.mkdir(parents=True, exist_ok=True)
    objdir = folder / "obj_dir"
    log = folder / "build.log"
    if log.exists():
        log.unlink()
    cmd = ["verilator", "--cc", "--top-module", "tgpu_compute_tile",
           "--Mdir", str(objdir), *[str(p) for p in RTL_FILES]]
    _run(cmd, cwd=ROOT, log=log)
    # Verilator 5.020 can emit several .cpp units and no __ALL.cpp until make.
    # Newer versions may generate a compiled amalgamation. Support both.
    amalgamated = objdir / "Vtgpu_compute_tile__ALL.cpp"
    if amalgamated.is_file():
        model_sources = [amalgamated]
    else:
        model_sources = sorted(objdir.glob("Vtgpu_compute_tile*.cpp"))
    if not model_sources:
        raise RuntimeError("No generated Verilator C++ model sources in " + str(objdir))
    include = _root_from_verilator() / "include"
    sources = [
        HOST_FILES[0], *model_sources, include / "verilated.cpp",
    ]
    # Verilator versions may refer to their thread support in verilated.cpp.
    threaded = include / "verilated_threads.cpp"
    if threaded.is_file():
        sources.append(threaded)
    command = ["g++", "-O2", "-std=c++17", "-fPIC", "-shared",
               "-pthread", "-I", str(include), "-I", str(include / "vltstd"),
               "-I", str(objdir), *[str(p) for p in sources],
               "-o", str(library)]
    _run(command, cwd=ROOT, log=log)
    if not library.is_file():
        raise RuntimeError("Linker did not create: " + str(library))
    (folder / "manifest.json").write_text(
        json.dumps({"build_key": digest, "verilator": version,
                    "compiler": compiler_version, "library": str(library),
                    "rtl_top": "tgpu_compute_tile", "native": True}, indent=2) + "\n"
    )
    return library


if __name__ == "__main__":
    print(build_native())
