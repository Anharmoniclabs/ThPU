"""Build the Linux DoomGeneric port and download the Freedoom: Phase 2 campaign."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import zipfile

ENGINE_REV = "e257a09527062bfb986b6e5e0780839b6cbd5b71"
ENGINE_URL = f"https://codeload.github.com/ozkl/doomgeneric/tar.gz/{ENGINE_REV}"
ENGINE_SHA = "26f8f60daa6c6e4d3c01e5eac9fb700d592dede803d13ac848154ff356b2a2e7"
GAME_URL = "https://github.com/freedoom/freedoom/releases/download/v0.13.0/freedoom-0.13.0.zip"
GAME_SHA = "3f9b264f3e3ce503b4fb7f6bdcb1f419d93c7b546f4df3e874dd878db9688f59"
WAD_SHA = "a8772e088847032510d97ba2312406a6998f21cbab44d4ff10696faa9c0ecd4b"
FLAGS = ["-std=gnu11", "-O2", "-fPIC", "-fwrapv", "-fno-strict-aliasing", "-DNORMALUNIX",
         "-DLINUX", "-DSNDSERV", "-D_DEFAULT_SOURCE", "-DDOOMGENERIC_RESX=320",
         "-DDOOMGENERIC_RESY=200"]


RENDER_OBJS = ("r_main.o", "r_segs.o", "r_plane.o", "r_bsp.o", "r_things.o")
RENDER_DEFINE = "-DFixedMul=thpu_render_fixed_mul"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(path, url, digest):
    if path.is_file() and sha(path) == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "download"
        print("Downloading", path.name, flush=True)
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "30",
                        "--silent", "--show-error", "--output", part, url], check=True)
        if sha(part) != digest:
            raise RuntimeError(f"Checksum mismatch for {path.name}.")
        part.replace(path)
    return path


def extract_wad(cache):
    data = cache/"freedoom-0.13.0"
    wad = data/"freedoom2.wad"
    archive = fetch(cache/"downloads/freedoom.zip", GAME_URL, GAME_SHA)
    if wad.is_file() and sha(wad) == WAD_SHA:
        return wad
    data.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data) as tmp, zipfile.ZipFile(archive) as z:
        for name in ["COPYING.txt", "CREDITS.txt", "CREDITS-MUSIC.txt", "freedoom2.wad"]:
            target = Path(tmp)/name
            with z.open("freedoom-0.13.0/"+name) as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)
            if name == wad.name and sha(target) != WAD_SHA:
                raise RuntimeError("Freedoom Phase 2 WAD checksum mismatch.")
            target.replace(data/name)
    return wad


def compile_engine(cache):
    archive = fetch(cache/"downloads/doomgeneric.tar.gz", ENGINE_URL, ENGINE_SHA)
    compiler = subprocess.check_output(["gcc", "--version"]).decode().splitlines()[0]
    machine = subprocess.check_output(["gcc", "-dumpmachine"]).decode().strip()
    key = hashlib.sha256(repr((ENGINE_SHA, FLAGS, RENDER_OBJS, RENDER_DEFINE, compiler, machine)).encode()).hexdigest()[:20]
    build = cache/("engine_"+key)
    if not build.is_dir():
        print("Compiling pinned DoomGeneric engine", flush=True)
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp)/"stage"
            source = stage/"source"
            obj = stage/"objects"
            source.mkdir(parents=True)
            obj.mkdir()
            prefix = "doomgeneric-" + ENGINE_REV + "/"
            with tarfile.open(archive) as tar:
                for entry in tar.getmembers():
                    if not entry.isfile() or not entry.name.startswith(prefix):
                        continue
                    name = entry.name[len(prefix):]
                    # Only extract the upstream direct source files and engine license.
                    if name == "LICENSE":
                        target = stage/"LICENSE"
                    elif re.fullmatch(r"doomgeneric/([a-zA-Z0-9_+.\-]+\.[ch]|Makefile)", name):
                        target = source/Path(name).name
                    else:
                        continue
                    with tar.extractfile(entry) as inp, target.open("wb") as out:
                        shutil.copyfileobj(inp, out)
            line = next(l for l in (source/"Makefile").read_text().splitlines()
                        if l.startswith("SRC_DOOM = "))
            names = line.split("=", 1)[1].split()
            names.remove("doomgeneric_xlib.o")

            def compile_one(name):
                defines = [RENDER_DEFINE] if name in RENDER_OBJS else []
                subprocess.run(["gcc", *FLAGS, *defines, "-c", source/(Path(name).stem+".c"),
                                "-o", obj/name], check=True, capture_output=True)

            try:
                with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
                    list(pool.map(compile_one, names))
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(exc.stderr.decode(errors="replace")) from exc
            stage.rename(build)
    return build


def prepare(cache, adapter, tile_include, tile_so):
    """Return (shared library path, WAD path); all compilation occurs on this machine."""
    cache, adapter, tile_include, tile_so = map(lambda p: Path(p).resolve(),
                                               (cache, adapter, tile_include, tile_so))
    cache.mkdir(parents=True, exist_ok=True)
    with (cache/"provision.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        wad = extract_wad(cache)
        build = compile_engine(cache)
        # Tile runtimes built without SONAME encode an absolute dependency path.
        # Include that path in the key to avoid reusing a lib bound to an old runtime.
        render_math = adapter.parent/"render_math.cpp"
        inputs = [build.name, sha(adapter), sha(render_math), sha(tile_so), str(tile_so),
                  sha(tile_include/"tgpu_host.h")]
        key = hashlib.sha256(json.dumps(inputs).encode()).hexdigest()[:20]
        folder = cache/("game_"+key)
        lib = folder/"libthpudoom.so"
        if not lib.is_file():
            folder.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                out = Path(tmp)/lib.name
                cxxflags = ["-std=c++17", *FLAGS[1:]]
                inc = ["-I"+str(build/"source"), "-I"+str(tile_include)]
                if adapter.suffix != ".c":
                    raise ValueError("Expected the ThPU platform adapter as a C source.")
                adapter_obj = Path(tmp)/"platform.o"
                subprocess.run(["gcc", *FLAGS, *inc, "-c", adapter, "-o", adapter_obj], check=True)
                subprocess.run(["g++", *cxxflags, *inc, "-shared", "-Wl,-z,defs", render_math,
                                adapter_obj, *sorted((build/"objects").glob("*.o")),
                                str(tile_so), "-Wl,-rpath,"+str(tile_so.parent), "-lm", "-o", out],
                               check=True)
                out.replace(lib)
        return lib, wad
