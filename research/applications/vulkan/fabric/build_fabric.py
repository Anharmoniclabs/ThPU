"""Compile the address-decoded four-tile RTL peripheral into a userspace shared library."""
import fcntl, hashlib, importlib.util, json, os, platform, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
def build(tile, cache):
    cache.mkdir(parents=True,exist_ok=True)
    pin=json.loads((tile/"ORIGIN.json").read_text())
    rtl=[]
    for name, oid in pin["git_blob_sha1"].items():
        p=tile/name
        data=p.read_bytes()
        if hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()!=oid:
            raise ValueError(f"Incorrect pinned tile source {name}")
        if name.endswith(".sv"): rtl.append(p)
    spec=importlib.util.spec_from_file_location("pinned_tile_builder",tile/"build_tile.py")
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.install_tools(cache)
    toolroot=Path(os.environ["VERILATOR_ROOT"])
    files=[HERE/"thpu_fabric4.sv",*rtl]
    srcs=[*files,HERE/"fabric.cpp",HERE/"fabric.h",HERE/"fabric_uio.h",Path(__file__),tile/"host/native/tgpu_host.h"]
    key=hashlib.sha256(b''.join(hashlib.sha256(p.read_bytes()).digest() for p in srcs)
                 +subprocess.check_output(["g++","--version"])+mod.WHEEL_SHA256.encode()+platform.machine().encode()).hexdigest()
    final=cache/key[:20]; so=final/"libthpu_fabric.so"
    if so.is_file(): return so
    with tempfile.TemporaryDirectory(dir=cache) as t:
        temp=Path(t); obj=temp/"obj"; release=temp/"complete"; release.mkdir()
        subprocess.run(["verilator","--cc","--top-module","thpu_fabric4","--Mdir",obj,*files],check=True)
        inc=toolroot/"include"
        subprocess.run(["g++","-O2","-std=c++17","-shared","-fPIC","-pthread",
                        "-I"+str(obj),"-I"+str(inc),"-I"+str(inc/"vltstd"),"-I"+str(tile/"host/native"),
                        HERE/"fabric.cpp",*sorted(obj.glob("V*.cpp")),inc/"verilated.cpp",inc/"verilated_threads.cpp",
                        "-o",release/so.name],check=True)
        release.rename(final)
    return so
if __name__=="__main__":
    tile,cache=map(lambda x:Path(x).resolve(),sys.argv[1:])
    cache.mkdir(parents=True,exist_ok=True)
    with (cache/"fabric.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX); print(build(tile,cache),flush=True)
