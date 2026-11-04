"""Run in an installed Linux 180-profile Codespace. No model weights or service restart."""
import argparse
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
src=here.parents[1]

def config():
    root=Path(os.environ.get("XDG_STATE_HOME",Path.home()/".local/state"))/"thpu-cloud"
    for p in sorted(root.glob("*/graphics/startup-selftest.json"),key=lambda p:p.stat().st_mtime,reverse=True):
        c=json.loads(p.read_text())["config"]
        if str(c.get("fabric"))=="180" and Path(c["runtime"]).is_dir() and Path(c["blender"]).is_file():
            return Path(c["runtime"]),Path(c["blender"])
    raise SystemExit("Start your existing 180 profile, or provide --runtime and --blender.")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("scene","runtime","blender","out"):parser.add_argument("--"+name,type=Path)
    parser.add_argument("--hq-kit",type=Path,help="Extracted Limestone Falls HQ benchmark folder")
    parser.add_argument("--width",type=int,choices=(960,1920,3840),default=3840,help="HQ camera size")
    parser.add_argument("--streak-only",action="store_true",help="Compare only the 1D lighting stage")
    a=parser.parse_args()
    if a.hq_kit and a.scene:parser.error("choose --scene or --hq-kit")
    if bool(a.runtime)!=bool(a.blender):parser.error("supply --runtime and --blender together")
    runtime,blender=(a.runtime.resolve(),a.blender.resolve()) if a.runtime else config()
    scene=((a.hq_kit/"Mike-Jungle-HQ.blend" if a.hq_kit else a.scene) or runtime/"blender/demo/thpu-lab-demo.blend").resolve(strict=True)
    out=a.out.resolve() if a.out else Path(tempfile.mkdtemp(prefix="thpu-light-",dir=Path.cwd()))
    if a.out:out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=out) as td:
        work=Path(td);addon=work/"blender";addon.mkdir()
        (work/"gfx").symlink_to(runtime/"gfx",target_is_directory=True)
        for f in ("thpu_engine.py","structured_light.py"):shutil.copy2(src/"blender"/f,addon/f)
        shutil.copy2(here.parents[3]/"green-gram/src/thpu_engine/geometries.py",addon/"green_grid.py")
        native=work/"libthpu_compute.so"
        native.symlink_to((runtime.parent/"rft/libthpu_compute.so").resolve(strict=True))
        light=work/"libthpu_graphics_light.so"
        subprocess.run([sys.executable,here/"build.py","--compute",native,"--out",light],check=True)
        env=dict(os.environ,LIGHT_ADDON=str(addon),LIGHT_OUT=str(out),THPU_GRAPHICS_LIGHT_LIB=str(light),
                 THPU_FABRIC="180",THPU_WORKERS="3",THPU_FRAME_HASH="1",OPENBLAS_NUM_THREADS="1")
        if a.hq_kit:
            kit=a.hq_kit.resolve(strict=True)
            subprocess.run([sys.executable,kit/"native/gfx/build.py"],check=True)
            env.update(LIGHT_HQ_KIT=str(kit),LIGHT_WIDTH=str(a.width))
        env["LIGHT_SUITE"]="" if a.streak_only else "2d"
        env.pop("THPU_TEST_GRAM_SCALE",None)
        subprocess.run([sys.executable,here/"verify.py"],env=env,check=True)
        subprocess.run([blender,"-t","3","-b",scene,"--python-exit-code","1","-P",here/"render_probe.py"],env=env,check=True)
    records=json.loads((out/"frames.json").read_text())
    green,native=("green","native") if a.streak_only else ("green2d","native2d")
    hashes={m:{r["rgba_sha256"] for r in records if r["mode"]==m} for m in ("off",green,native)}
    if any(len(v)!=1 for v in hashes.values()) or hashes[native]!=hashes[green]:
        raise RuntimeError("Unstable frames or unequal solver pixels: "+str(hashes))
    print("Effect changed final pixels:",hashes["off"]!=hashes[green])
    print("mode    complete frame (s)     light pass (ms)     solver (ms)")
    for m in hashes:
        rows=[r for r in records if r["mode"]==m and not r["warmup"]]
        med=statistics.median
        print(m,med(r["wall_s"] for r in rows),med(r["light"].get("pass_ns",0)/1e6 for r in rows),med(r["light"].get("solve_ns",0)/1e6 for r in rows))
    print("Frames and measurements:",out)
if __name__=="__main__":main()
