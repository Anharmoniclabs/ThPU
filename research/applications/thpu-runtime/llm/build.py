"""Rebuild the Linux x86-64 runner with the pinned llama.cpp scheduler and Verilated tile.

Requires Python 3.12, pip, curl, cmake, make and g++. Each invocation produces a
new private build directory; the shipped binaries and model are never changed.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = "llama_cpp_python-0.3.36.tar.gz"
ARCHIVE_SHA = "832db0699007f1be95a7e41ef12e88926b02ba836461e36a36372db2760c1a2e"
ARCHIVE_URL = "https://files.pythonhosted.org/packages/ec/e9/e7de2b0463ea3ffbf0ede6cb21b58c1258a8f6521aae45ca773a59fe7cf3/" + ARCHIVE
MARKER = "        // - norm may be automatically assigned"
PATCH = """        if (cur->op == GGML_OP_ROPE) {
            for (const auto & backend : backends) {
                if (strcmp(ggml_backend_name(backend.get()), "ThPU") == 0 &&
                    ggml_backend_supports_op(backend.get(), cur)) {
                    ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                    break;
                }
            }
        }
"""


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,help="Existing pinned llama-cpp-python source distribution")
    ap.add_argument("--out",type=Path,default=Path.cwd()/"thpu-builds")
    ap.add_argument("--jobs",type=int,default=2)
    args=ap.parse_args()
    if args.jobs < 1 or args.jobs > (os.cpu_count() or 1):
        ap.error("--jobs must be positive and no greater than this host's CPU count")
    args.out.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix="cmdr35-",dir=args.out.resolve()))
    print("Build directory:",work,flush=True)
    archive=args.archive.expanduser().resolve() if args.archive else work/ARCHIVE
    if not args.archive:
        subprocess.run(["curl","-fL","--retry","3","-o",archive,ARCHIVE_URL],check=True)
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=ARCHIVE_SHA:
            raise ValueError(f"Pinned upstream checksum mismatch: {archive}")
    with tarfile.open(archive) as tar:
        tar.extractall(work,filter="data")
    tree=work/"llama_cpp_python-0.3.36/vendor/llama.cpp"
    p=tree/"src/llama-context.cpp"
    text=p.read_text()
    if text.count(MARKER)!=1:
        raise ValueError("Wrong upstream scheduler version")
    p.write_text(text.replace(MARKER,PATCH+MARKER))
    build=work/"cmake"
    subprocess.run(["cmake","-S",tree,"-B",build,"-DGGML_NATIVE=OFF","-DGGML_CUDA=OFF",
                    "-DBUILD_SHARED_LIBS=ON","-DLLAMA_BUILD_TESTS=OFF","-DLLAMA_BUILD_EXAMPLES=OFF",
                    "-DLLAMA_BUILD_TOOLS=OFF","-DCMAKE_BUILD_TYPE=Release"],check=True)
    subprocess.run(["cmake","--build",build,"--target","llama","--parallel",str(args.jobs)],check=True)
    tile_tool=subprocess.run([sys.executable,ROOT/"tile/build_tile.py",work/"verilated"],
                             check=True,stdout=subprocess.PIPE,text=True)
    tile=Path(tile_tool.stdout.rstrip().splitlines()[-1]).resolve(strict=True)
    output=work/"runtime"
    lib=output/"lib"
    lib.mkdir(parents=True)
    for name in ("llama","ggml","ggml-base","ggml-cpu"):
        soname=f"lib{name}.so.0"
        shutil.copy2(build/"bin"/soname, lib/soname)
    shutil.copy2(tile,lib/tile.name)
    subprocess.run(["g++","-std=c++17","-O2","-ffp-contract=off","-fno-fast-math",ROOT/"generate.cpp",ROOT/"functional/isa.cpp",
                    *["-I"+str(d) for d in (tree/"include",tree/"ggml/include",tree/"ggml/src",
                                              ROOT/"tile/host/native",ROOT/"functional")],
                    "-L"+str(build/"bin"),"-L"+str(lib),"-Wl,-rpath,$ORIGIN/lib",
                    "-lllama","-lggml","-lggml-base","-ltgpu_host","-o",output/"generate"],check=True)
    print("Use with run.py --runtime",output)


if __name__=="__main__":
    main()
