"""Restore a compatible, weight-free LTX operator runtime for this host."""
import json
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


UPSTREAM_URL = "https://github.com/leejet/stable-diffusion.cpp.git"
PROGRAMS = ("thpu-ltx-matrix-test", "thpu-ltx-worker")
ABI_ERROR = re.compile(r"version [`'](?:GLIBC|GLIBCXX|CXXABI)_[0-9.]+['`] not found")


def loader_problem(runtime):
    """Check both programs and transitive libraries without starting a worker."""
    lib = runtime / "bin"
    env = {**os.environ, "LC_ALL": "C", "LD_LIBRARY_PATH": str(lib)}
    for name in PROGRAMS:
        result = subprocess.run(["ldd", lib / name], env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for line in result.stdout.splitlines():
            if ABI_ERROR.search(line):
                return line.strip()
        if result.returncode or "not found" in result.stdout:
            raise RuntimeError(f"Cannot resolve {name} dependencies:\n{result.stdout}")
    return None


def toolchain():
    if all(shutil.which(t) for t in ("cmake", "ninja", "git", "cc", "c++")):
        return
    apt = ([] if os.geteuid() == 0 else ["sudo"]) + ["apt-get"]
    subprocess.run([*apt, "update"], check=True)
    subprocess.run([*apt, "install", "-y", "--no-install-recommends",
                    "cmake", "ninja-build", "build-essential", "git"], check=True)


def checkout(source, revision):
    def git(*args):
        subprocess.run(["git", "-C", source, *args], check=True)
    source.mkdir()
    git("init", "--quiet")
    git("remote", "add", "origin", UPSTREAM_URL)
    git("sparse-checkout", "set", "--cone", "cmake", "ggml", "include", "src", "thirdparty")
    git("fetch", "--depth=1", "--no-tags", "origin", revision)
    git("checkout", "--quiet", "--detach", "FETCH_HEAD")
    git("submodule", "update", "--init", "--depth=1", "--", "ggml")


def install(src, release, target, *, fabric="classic"):
    package = [sys.executable, src / "package.py"]
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="ltx-abi-") as scratch:
        work = Path(scratch)
        original = work / "prebuilt"
        subprocess.run([*package, "restore", "--release", release, "--out", original], check=True)
        problem = loader_problem(original)
        if not problem and fabric == "classic":
            original.rename(target)
            return
        reason = f"prebuilt ABI mismatch: {problem}" if problem else "Fabric180 requires the grouped source backend"
        print(f"LTX local build: {reason}\n"
              "Building the pinned CPU worker and operator test against the host libraries. "
              "Only source code is fetched.", flush=True)
        toolchain()
        pinned = json.loads(release.read_text())
        tree, build, local = work / "source", work / "build", work / "release"
        checkout(tree, pinned["upstream_commit"])
        subprocess.run([sys.executable, src / "build.py", "--source", tree,
                        "--build", build, "--jobs", "1"], check=True)
        subprocess.run([*package, "create", "--source", tree, "--build", build,
                        "--out", local], check=True)
        manifest = local / "release.json"
        rebuilt = json.loads(manifest.read_text())
        for key in ("upstream_commit", "ggml_commit"):
            if rebuilt[key] != pinned[key]:
                raise ValueError(f"Local build changed the pinned {key}")
        subprocess.run([*package, "restore", "--release", manifest, "--out", target], check=True)
        if fabric == "180":
            expected = hashlib.sha256((src.parent / "fabric180/fabric180.hpp").read_bytes()).hexdigest()
            if json.loads((target / "build.json").read_text()).get("fabric180_sha256") != expected:
                raise RuntimeError("LTX build manifest does not match the shared Fabric180 header")
        # Retain the new binary hashes separately from the published WSL release.
        shutil.copyfile(manifest, target / "host-build-release.json")
    problem = loader_problem(target)  # Check after removing the build tree.
    if problem:
        raise RuntimeError(f"Rebuilt LTX still has an incompatible ABI: {problem}")
