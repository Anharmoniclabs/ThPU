"""Build the raster/transform library for the current Linux host or Windows x64."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", action="store_true", default=os.name=="nt",
                   help="Target Windows x86_64 using Zig 0.13.0.")
    p.add_argument("--compiler", help="g++ on Linux or path to zig for Windows x64 target.")
    p.add_argument("--output", type=Path, help="Install the rebuilt library at this path.")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    output = (args.output or (root / "bin" / ("thpu_scene.dll" if args.windows else "libthpu_scene.so"))).resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / output.name
        if args.windows:
            cmd = [args.compiler or "zig", "c++", "-target", "x86_64-windows-gnu", "-s"]
        else:
            cmd = [args.compiler or "g++", "-fPIC", "-fvisibility=hidden", "-Wall", "-Wextra", "-pthread"]
        cmd += ["-std=c++17", "-O2", "-ffp-contract=off", "-shared"]
        cmd += [str(root / "src" / source) for source in ("scene.cpp", "isa.cpp", "matrix.cpp")]
        subprocess.run(cmd + ["-o", str(staging)], cwd=scratch, check=True)
        os.replace(staging, output)
    print(output)


if __name__ == "__main__":
    main()
