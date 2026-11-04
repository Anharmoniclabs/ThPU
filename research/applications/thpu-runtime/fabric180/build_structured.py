"""Build the optional shared C/ASM ABI against an installed ThPU compute library."""
import argparse
import os
import platform
from pathlib import Path
import subprocess
import tempfile


def build(compute, out):
    compute = Path(compute).resolve(strict=True)
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        library = Path(temp) / out.name
        native = []
        if platform.system()=="Linux" and platform.machine()=="x86_64":
            native = ["-DTHPU_GREEN_AVX2", str(Path(__file__).with_name("green_update_x86_64.S"))]
        subprocess.run(["g++", "-ffp-contract=off", *native, "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread",
                        str(Path(__file__).with_name("structured.cpp")),
                        "-L"+str(compute.parent), "-l:libthpu_compute.so",
                        "-Wl,-rpath,$ORIGIN", "-o", str(library)], check=True)
        os.replace(library,out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.compute, args.out)
