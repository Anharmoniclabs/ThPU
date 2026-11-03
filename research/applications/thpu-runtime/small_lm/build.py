"""Build on Linux x64 (GCC), or build Windows x64 with pinned Zig 0.13.0."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def build(windows=False, zig="zig"):
    with tempfile.TemporaryDirectory(prefix="thpu-tiny-") as temp:
        temp = Path(temp)
        target = ["-target","x86_64-windows-gnu"] if windows else []
        cc = [zig,"cc"] if windows else [os.getenv("CC","gcc")]
        cxx = [zig,"c++"] if windows else [os.getenv("CXX","g++")]
        opts = ["-O3","-ffp-contract=off","-Isrc",*target]
        if not windows:
            opts.append("-fPIC")
        if windows and subprocess.check_output([zig,"version"], text=True).strip() != "0.13.0":
            raise RuntimeError("Windows cross build was validated with Zig 0.13.0.")
        objects = []
        for source in (["src/api.c","vendor/win.c"] if windows else ["src/api.c"]):
            obj = temp / (Path(source).stem + ".o")
            subprocess.run([*cc,"-std=gnu11",*opts,"-c",source,"-o",str(obj)],check=True,cwd=HERE)
            objects.append(str(obj))
        name = "thpu_small.dll" if windows else "libthpu_small.so"
        # Link output to a temporary name on the same filesystem for atomic replacement.
        with tempfile.TemporaryDirectory(prefix=".thpu-build-",dir=HERE) as stage:
            out = Path(stage) / name
            subprocess.run([*cxx,"-std=c++17",*opts,"-shared","-s","src/dense.cpp","src/isa.cpp",
                            *objects,"-lm","-o",str(out)],check=True,cwd=HERE)
            os.replace(out,HERE/name)
        print(HERE/name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows",action="store_true")
    p.add_argument("--zig",default="zig")
    args = p.parse_args()
    build(args.windows,args.zig)
