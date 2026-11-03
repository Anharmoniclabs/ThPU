"""Check a real llvmpipe fragment IR lowering with two live Blender viewport poses."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MODES = ("native", "tile", "perturb")


def read_frame(folder, desc):
    blob = (folder / desc["file"]).read_bytes()
    header = f'P6\n{desc["width"]} {desc["height"]}\n255\n'.encode("ascii")
    if (not blob.startswith(header) or len(blob) != len(header) + desc["width"]*desc["height"]*3
            or hashlib.sha256(blob).hexdigest() != desc["sha256"]):
        raise ValueError(f"Invalid capture: {folder / desc['file']}")
    return blob[len(header):]


def verify(root):
    frames = {m: json.loads((root/m/"frames.json").read_text()) for m in MODES}
    stats = {m: json.loads((root/m/"jit.json").read_text()) for m in ("tile", "perturb")}
    for m, f in frames.items():
        if (f["status"] != "COMPLETE" or len(f["frames"]) != 2 or f["backend"] != "OPENGL"
                or "llvmpipe" not in f["renderer"].lower() or f["changed_pixels_ge16"] < 1):
            raise ValueError(f"Incomplete viewport run: {m}")
    for m, f in stats.items():
        if (f["lowered_fragment_ir_sites"] <= 0 or min(f["tile_qmuls"]) <= 0
                or min(f["lane_calls"]) <= 0 or f["perturb"] != (m == "perturb")):
            raise ValueError(f"No matching compiled fragment-stage execution: {m}")
    poses = []
    for i in range(2):
        n, t, p = [read_frame(root/m, frames[m]["frames"][i]) for m in MODES]
        if len(n) != len(t) or len(p) != len(t):
            raise ValueError("Frame dimensions differ; use the same display geometry.")
        diff = sum(n[j:j+3] != t[j:j+3] for j in range(0,len(n),3))
        change = sum(t[j:j+3] != p[j:j+3] for j in range(0,len(t),3))
        if diff or not change: raise ValueError(f"Pose {i}: parity {diff}; perturbation {change}")
        poses.append({"pose":i,"pixels":len(n)//3,"native_vs_tile_different_pixels":diff,
                      "tile_vs_perturb_different_pixels":change,
                      "ppm_sha256":{m: frames[m]["frames"][i]["sha256"] for m in MODES}})
    return {"status":"PASS","platform":"Linux GLX, llvmpipe using LLVM 20.1",
            "blender":frames["tile"]["blender"],"renderer":frames["tile"]["renderer"],
            "scope":"selected vector f32 multiply-by-255 sites inside llvmpipe fragment functions",
            "poses":poses, "work":stats}


def run(args):
    args.out.mkdir(parents=True,exist_ok=True)
    root=Path(tempfile.mkdtemp(prefix="fs-",dir=args.out)).resolve()
    print("Evidence:", root, flush=True)
    library=(HERE/"libthpu_fragment_llvm20.so").resolve(strict=True)
    for m in MODES:
        folder=root/m
        folder.mkdir()
        env=os.environ.copy()
        for key in ("LD_PRELOAD","THPU_FS_PERTURB","THPU_PRESENT_MODE","THPU_PRESENT_REPORT","THPU_FABRIC_UIO"):
            env.pop(key,None)
        env.update(THPU_VIEW_RUN=str(folder),THPU_FS_REPORT=str(folder/"jit.json"),
                   BLENDER_USER_RESOURCES=str(folder/"prefs"), BLENDER_USER_CONFIG=str(folder/"prefs"/"config"),
                   LIBGL_ALWAYS_SOFTWARE="1",GALLIUM_DRIVER="llvmpipe",
                   MESA_SHADER_CACHE_DISABLE="true",MESA_SHADER_CACHE_DIR=str(folder/"cache"))
        if m!="native": env["LD_PRELOAD"]=str(library)
        if m=="perturb": env["THPU_FS_PERTURB"]="1"
        print("Rendering",m,"fragment variant",flush=True)
        cmd=[args.blender,"--factory-startup","--disable-autoexec","--gpu-backend","opengl",
             "-p","50","50","800","600","--python-exit-code","11","--python",
             str(HERE.parent/"fixture"/"frames.py")]
        with (folder/"blender.log").open("wb") as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=log,timeout=240,check=True)
    summary=verify(root)
    (root/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return summary


def numeric_test():
    if os.getenv("THPU_FS_PERTURB")=="1":
        raise ValueError("Unset THPU_FS_PERTURB for the binary32 numerical test.")
    lib=ctypes.CDLL(str(HERE/"libthpu_fragment_llvm20.so"))
    fn=lib.thpu_fs_mul255
    fn.argtypes=[ctypes.c_float,ctypes.c_uint];fn.restype=ctypes.c_float
    bits=[0,0x80000000,1,0x80000001,0x7fffff,0x800000,0x7f7fffff,0xff7fffff,0x7f800000,0xff800000]
    rng=random.Random(147274)
    bits.extend(rng.getrandbits(32) for _ in range(12000))
    for i,u in enumerate(bits):
        x=struct.unpack("<f",struct.pack("<I",u))[0]; got=fn(x,i%4)
        reference=ctypes.c_float(x*255.0).value
        if got!=got and reference!=reference: continue
        if struct.pack("<f",got)!=struct.pack("<f",reference):
            raise ValueError(f"binary32 mismatch at 0x{u:08x}: {got}, {reference}")
    return {"status":"PASS","tested_binary32_values":len(bits),"gain":255}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blender",default="blender")
    ap.add_argument("--out",type=Path,default=Path("./thpu-fragment-results"))
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument("--verify",type=Path)
    mode.add_argument("--numeric-only",action="store_true")
    args=ap.parse_args()
    result=numeric_test() if args.numeric_only else (verify(args.verify) if args.verify else run(args))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
