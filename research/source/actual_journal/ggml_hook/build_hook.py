"""Build a pinned CUDA wheel under the selected directory, without installing it."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request

from apply_patch import apply

SHA = "832db0699007f1be95a7e41ef12e88926b02ba836461e36a36372db2760c1a2e"
URL = ("https://files.pythonhosted.org/packages/ec/e9/e7de2b0463ea3ffbf0ede6cb21b58c1258a8f6521aae45ca773a59fe7cf3/"
       "llama_cpp_python-0.3.36.tar.gz")


def prepare(work, archive):
    work.mkdir(parents=True, exist_ok=False)
    if archive is None:
        archive = work / "llama_cpp_python-0.3.36.tar.gz"
        urllib.request.urlretrieve(URL, archive)
    with archive.open("rb") as file:
        h = hashlib.sha256()
        for part in iter(lambda: file.read(1 << 20), b""):
            h.update(part)
    if h.hexdigest() != SHA:
        raise ValueError("Wrong 0.3.36 sdist checksum")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(work, filter="data")
    root = work / "llama_cpp_python-0.3.36"
    apply(root)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="New output directory")
    parser.add_argument("--sdist", type=Path, help="Optional local pinned PyPI source tarball")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cuda-arch", choices=("75", "80", "86", "89", "90"), default="75")
    args = parser.parse_args()
    work = args.work.resolve()
    root = prepare(work, args.sdist)
    if not args.prepare_only:
        env = {**os.environ, "CMAKE_ARGS": ("-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON "
               f"-DCMAKE_CUDA_ARCHITECTURES={args.cuda_arch}"), "FORCE_CMAKE": "1"}
        env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "2")
        subprocess.run([sys.executable, "-m", "pip", "wheel", str(root), "--no-deps",
                        "--no-cache-dir", "--wheel-dir", str(work / "wheels")], env=env, check=True)


if __name__ == "__main__":
    main()
