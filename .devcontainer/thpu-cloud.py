"""Bring up the portable OptiPlex engines without starting model inference."""
import argparse
import ctypes.util
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import thpu_cloud_graphics
import thpu_cloud_ltx

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "research/distributions"
SRC = ROOT / "research/applications/thpu-runtime"
RFT_ARCHIVE_SHA = "b24046b47c47462bfd0e660b88452db77f0669a708bc56720d0651f6376aacc9"
BASE_ARCHIVE = "AnharmonicLabs_ThPU_Graphics_and_Language_Runtime.zip"
PY = sys.executable


def run(*args, cwd=None, env=None):
    subprocess.run(args, check=True, cwd=cwd, env=env)


def dependencies():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("These native packages require Linux x86-64.")
    flags = next(line.split(":", 1)[1].split() for line in
                 Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags"))
    if not {"avx2", "fma"}.issubset(flags):
        raise SystemExit("This CPU must expose AVX2 and FMA for the OptiPlex binaries.")
    if sys.version_info < (3, 12):
        raise SystemExit("Use Ubuntu 24.04 and /usr/bin/python3 (3.12+).")
    probe = subprocess.run([PY, "-c", "import numpy, scipy.fft"], capture_output=True)
    native = ("fftw3", "gomp", "X11", "Xrender", "Xfixes", "Xi", "xkbcommon",
              "GL", "SM", "ICE", "Xext", "Xxf86vm", "Xcursor", "Xrandr", "EGL")
    if probe.returncode or not all(map(ctypes.util.find_library, native)) or not shutil.which("ffmpeg"):
        if Path(PY).resolve() != Path("/usr/bin/python3").resolve():
            raise SystemExit("Run with /usr/bin/python3 so the Ubuntu dependencies can be installed.")
        apt = ([] if os.geteuid() == 0 else ["sudo"]) + ["apt-get"]
        run(*apt, "update")
        run(*apt, "install", "-y", "--no-install-recommends",
            "python3-numpy", "python3-scipy", "libfftw3-double3", "libgomp1", "ffmpeg",
            "libx11-6", "libxrender1", "libxfixes3", "libxi6", "libxkbcommon0",
            "libgl1", "libsm6", "libice6", "libxext6", "libxxf86vm1", "libxcursor1",
            "libxrandr2", "libegl1", "libgl1-mesa-dri")
        run(PY, "-c", "import numpy, scipy.fft")


def restore(target, fabric):
    if fabric == "180":
        thpu_cloud_ltx.toolchain()
    run(PY, DIST / "runtime-offline/restore.py", "--output-dir", target)
    archive = target / BASE_ARCHIVE
    always_on = ROOT / "research/applications/always-on-thpu"
    base = Path(subprocess.check_output(
        [PY, always_on / "prepare_runtime.py", "--archive", archive,
         "--cache", target / "original"], text=True).strip())
    run(PY, always_on / "prepare_development.py", "--release", base,
        "--out", target / "graphics", "--fabric", fabric)
    run(PY, target / "graphics/verify_files.py")
    archive.unlink()  # Only the verified temporary reassembly; Git retains the parts.
    run(PY, DIST / "grok314-compact-runtime/restore.py", "--out", target / "grok")
    thpu_cloud_ltx.install(SRC / "ltx", DIST / "ltx-native-runtime/release.json",
                           target / "ltx", fabric=fabric)
    archive = DIST / "rft-native-runtime/thpu-rft-v1.tar.gz"
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != RFT_ARCHIVE_SHA:
            raise ValueError("RFT archive checksum mismatch")
    with tarfile.open(archive) as tar:
        tar.extractall(target / "rft", filter="data")
    if fabric == "180":
        run(PY, SRC / "compute/graphics/build.py", "--compute", target / "rft/libthpu_compute.so",
            "--out", target / "rft/libthpu_graphics_light.so")


def smoke(runtime, out, fabric):
    out.mkdir(parents=True)
    gfx = runtime / "graphics/gfx"
    classic = {k:v for k,v in os.environ.items() if k != "THPU_FABRIC"}
    run(PY, gfx / "verify_scene.py", "--out", out / "scene", env=classic)
    run(PY, gfx / "verify_texture.py", "--out", out / "texture", env=classic)
    if fabric == "180":
        run(PY, gfx / "verify_fabric180.py", "--out", out / "fabric180")
        run(PY, SRC / "fabric180/test_structured.py", runtime / "rft/libthpu_structured_tiles.so")
        run(PY, SRC / "compute/graphics/verify.py",
            env={**classic, "THPU_GRAPHICS_LIGHT_LIB": str(runtime / "rft/libthpu_graphics_light.so")})
    run(PY, "-m", "unittest", "discover", "-s", SRC / "toeplitz", "-p", "test_backend.py")
    for binary, libraries in [
        ("rft/test_compute", "rft"),
        ("rft/thpu/test_fast_canonical", "rft"),
        ("grok/runtime/packed-isa-test", "grok/runtime/lib"),
        ("ltx/bin/thpu-ltx-matrix-test", "ltx/bin"),
    ]:
        run(runtime / binary, cwd=out,
            env={**os.environ, "LD_LIBRARY_PATH": str(runtime / libraries)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("start", "status", "check", "render", "audio"), default="start")
    parser.add_argument("--input", type=Path, help="Existing .blend scene or media file for a queue job")
    parser.add_argument("--fabric", choices=("classic", "180"),
                        default="180" if os.environ.get("THPU_FABRIC") == "180" else "classic",
                        help="Select a separately installed graphics and LTX layout")
    args = parser.parse_args()
    if args.fabric == "180":
        os.environ["THPU_FABRIC"] = "180"
    else:
        os.environ.pop("THPU_FABRIC", None)
    if args.input and args.action not in ("render", "audio"):
        parser.error("--input is for render and audio")
    if args.action == "audio" and not args.input:
        parser.error("audio requires --input")
    # Version the install and socket together when a release changes.
    key = hashlib.sha256(RFT_ARCHIVE_SHA.encode())
    for manifest in ("runtime-offline/manifest.json", "grok314-compact-runtime/release.json",
                     "ltx-native-runtime/release.json"):
        key.update((DIST / manifest).read_bytes())
    for source in (SRC / "blender/thpu_engine.py", SRC / "thpu.py", SRC / "ltx/build.py",
                   SRC / "fabric180/fabric180.hpp", *sorted((SRC/"ltx").glob("*.cpp")),
                   *sorted((SRC/"ltx").glob("*.h")),
                   Path(thpu_cloud_ltx.__file__), Path(__file__)):
        key.update(source.read_bytes())
    key.update((ROOT / "research/green-gram/src/thpu_engine/geometries.py").read_bytes())
    key.update((SRC / "blender/structured_light.py").read_bytes())
    if args.fabric == "180":
        key.update(b"fabric180-v1")
        for extra in ("fabric180/structured.cpp", "fabric180/structured.h", "fabric180/build_structured.py",
                      "fabric180/green_update_x86_64.S",
                      "compute/graphics/build.py",
                      "compute/graphics/light.cpp", "compute/thpu_compute.h"):
            key.update((SRC / extra).read_bytes())
        for source in (SRC / "gfx/build.py",
                       SRC / "gfx/thpu_raster_api.py", SRC / "gfx/verify_fabric180.py",
                       *sorted(p for p in (SRC/"gfx/src").iterdir() if p.suffix in (".cpp", ".hpp", ".h")),
                       ROOT / "research/applications/always-on-thpu/prepare_development.py",
                       ROOT / "research/applications/always-on-thpu/windows/thpu_service.py"):
            key.update(source.read_bytes())
    # GGML_NATIVE is compiled for the current virtual CPU when the archive is incompatible.
    key.update(os.confstr("CS_GNU_LIBC_VERSION").encode())
    flags = next(line for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("flags"))
    key.update(flags.encode())
    version = key.hexdigest()[:12]
    data = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local/share")) / "thpu-cloud"
    runtime = data / version
    checkout = hashlib.sha256(os.fsencode(ROOT)).hexdigest()[:6]
    state = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local/state")) / "thpu-cloud" / f"{version}-{checkout}"
    client = SRC / "compute/rft/client.py"
    dispatcher = [PY, ROOT / "research/applications/always-on-thpu/windows/thpu_service.py",
                  "--state-dir", state / "graphics"]
    if args.action in ("render", "audio"):
        if not (state / "graphics/queue.sqlite3").is_file():
            parser.error("Run start first")
        if args.action == "audio":
            run(*dispatcher, "toeplitz-filter", "--input", args.input)
        elif args.input:
            run(*dispatcher, "render", "--scene", args.input)
        else:
            run(*dispatcher, "selftest")
        return
    call = [PY, client, args.action if args.action == "status" else "start",
            "--runtime", runtime / "rft", "--state", state]
    if args.action == "status":
        print(f"Runtime: {runtime} (installed={runtime.is_dir()}, fabric={args.fabric})", flush=True)
        run(*call)
        if (state / "graphics/queue.sqlite3").is_file():
            run(*dispatcher, "status")
        return
    dependencies()
    if os.environ.get("CODESPACES") == "true":
        rtl = ROOT / "hardware/topogpu"
        if not (rtl / ".venv/bin/python").is_file() or not shutil.which("verilator"):
            run("bash", rtl / "scripts/setup_codespace.sh")
    os.umask(0o077)
    data.mkdir(parents=True, exist_ok=True)
    with (data / "install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fresh = not runtime.exists()
        if fresh:
            with tempfile.TemporaryDirectory(dir=data) as tmp:
                staged = Path(tmp) / "install"
                restore(staged, args.fabric)
                smoke(staged, staged / "smoke", args.fabric)
                staged.rename(runtime)
        elif args.action == "check":
            with tempfile.TemporaryDirectory(dir=data) as tmp:
                smoke(runtime, Path(tmp) / "smoke", args.fabric)
        run(*call)
        run(PY, client, "forward", "--runtime", runtime / "rft", "--state", state,
            "--input", ROOT / "research/optiplex-rft-engine-2026-11-04/input-1024.json")
        graphics = thpu_cloud_graphics.start(ROOT, runtime, state, fabric=args.fabric)
    print(f"THPU CLOUD READY\nGraphics/LTX fabric: {args.fabric}\nRuntime: {runtime}\nBlender frame: {graphics['frame']}"
          f"\nRFT socket: {state}/rft.sock\nModel workers started by this profile: 0", flush=True)


if __name__ == "__main__":
    main()
