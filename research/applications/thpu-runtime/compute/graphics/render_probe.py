"""Blender child: time real camera renders, verify pass attribution, record output."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import bpy

dest=Path(os.environ["LIGHT_OUT"])
sys.path.insert(0,os.environ["LIGHT_ADDON"])
import thpu_engine as engine
engine.register()
scene=bpy.context.scene
scene.render.engine=engine.ENGINE_ID
scene.thpu_fabric_layout="180"
scene.render.image_settings.file_format="PNG"
if os.getenv("LIGHT_HQ_KIT"):
    scene.render.resolution_percentage=100
    scene.render.resolution_x=int(os.environ.get("LIGHT_WIDTH","3840"))
    scene.render.resolution_y=scene.render.resolution_x*9//16
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import hq_probe
    hq_probe.install()
records=[]
# One warmup per route, then balanced repeated renders of the exact same camera.
suffix=os.environ.get("LIGHT_SUITE","2d")
for i,base in enumerate(("off","green","native","off","green","native","native","green","off")):
    mode=base if base=="off" else base+suffix
    scene.thpu_structured_light=mode
    png=dest/(mode+".png")
    scene.render.filepath=str(png)
    cpu=time.process_time();start=time.perf_counter()
    bpy.ops.render.render(write_still=True)
    wall=time.perf_counter()-start;cpu=time.process_time()-cpu
    r=engine.LAST_FRAME
    if r.get("kind")!="final" or not png.is_file():raise RuntimeError("Camera did not render")
    light=r.get("structured_light",{})
    if base=="green" and (r["width"]>16 and not light.get("toeplitz_calls")):
        raise RuntimeError("Expected native Toeplitz products for this scene")
    if mode=="off" and light:raise RuntimeError("Stale lighting receipt")
    if base!="green" and light.get("toeplitz_calls",0):raise RuntimeError("Unexpected spectral call")
    item=dict(mode=mode,warmup=i<3,wall_s=wall,cpu_s=cpu,width=r["width"],height=r["height"],
              triangles=r["triangles"],rgba_sha256=r["rgba_sha256"],light=light,
              raster_qmuls=sum(r["hq"]["passes"].values()) if "hq" in r else sum(t["completed"] for t in r["native"]["tiles"]),
              depth_sha256=r.get("depth_sha256"),
              process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    records.append(item)
    print("LIGHT",mode,round(wall,4),light,flush=True)
(dest/"frames.json").write_text(json.dumps(records,indent=2))
