"""Camera, directional shadow, mirrored-water and lighting passes, with matched CPU control."""
import bpy, os, sys, ctypes as C, hashlib
from pathlib import Path
import numpy as np
from mathutils import Vector,Matrix
root=Path(os.environ["LIGHT_HQ_KIT"])
sys.path.insert(0,os.environ["LIGHT_ADDON"])
import thpu_engine as engine
sys.path.insert(0,str(root/"native/gfx"))
import thpu_raster_api as api
engine.backend=lambda:api


host=False; workers=3
s=bpy.context.scene;s.frame_set(24);graph=bpy.context.evaluated_depsgraph_get()
w=s.render.resolution_x;h=s.render.resolution_y
cam=s.camera.evaluated_get(graph)
vp=np.asarray(cam.calc_matrix_camera(graph,x=w,y=h)@cam.matrix_world.inverted(),np.float32)
def ortho():
 center=Vector((0,2,2));eye=center+Vector((-8,-10,16))*2
 view=(Matrix.Translation(eye)@((center-eye).to_track_quat('-Z','Y').to_matrix().to_4x4())).inverted()
 return np.asarray(Matrix(((1/20,0,0,0),(0,1/20,0,0),(0,0,-2/88,-1),(0,0,0,1)))@view,np.float32)
lightvp=ortho();reflect=np.eye(4,dtype=np.float32);reflect[2,2]=-1;reflect[2,3]=-.62
mvp=vp@reflect
def render():
    world,tr,rgb,li,pstats,tex,_=engine.scene_arrays(graph,np.eye(4,dtype=np.float32))
    passes={}; proj=sum(pstats["tile_qmuls"])
    def draw(tag,mat,ww,hh,faces=tr,colors=rgb,lights=li,textures=tex):
        nonlocal proj
        xy,d=api.project(world,mat);proj+=sum(d["tile_qmuls"])
        a,z,t=api.render(xy,faces,colors,ww,hh,light=lights,reference=host,owners=144,workers=workers,**textures)
        passes[tag]=sum(row["completed"] for row in t["tiles"])
        if not host: assert len(t["groups"])==18 and all(g["published"]==1 for g in t["groups"])
        return a,z
    a,z=draw("camera",vp,w,h)
    side=1536
    _,sh=draw("sun",lightvp,side,side,textures={})
    # Reject below-water geometry and both horizontal water layers in the mirrored view.
    keep=np.max(world[tr,2],axis=1)>-.285
    mt={**tex,"uv":tex["uv"][keep],"texture_indices":tex["texture_indices"][keep]} if tex else {}
    mir,_=draw("reflection",mvp,w//2,h//2,tr[keep],rgb[keep],li[keep],mt)
    double=lambda v:np.ascontiguousarray(v,np.float64)
    inv=double(np.linalg.inv(vp.astype(np.float64)));sun=double(lightvp);ref=double(mvp)
    image=np.empty_like(a);count=np.zeros(144,np.uint64)
    # ctypes explicitly passes array pointers and checked native scalar dimensions.
    ptr=lambda v:C.c_void_p(v.ctypes.data)
    ret=api._library().jungle_finish(ptr(a),ptr(z),w,h,ptr(sh),side,ptr(mir),w//2,h//2,ptr(inv),ptr(sun),ptr(ref),int(host),workers,ptr(image),ptr(count))
    assert ret==0 and (not count.any() if host else int(count.sum())==9*w*h)
    assert (sum(passes.values())+proj==0) if host else (min(passes.values())>0 and proj>0)
    return image,z,dict(passes=passes,projection=proj,light_resolve=int(count.sum()),triangles=len(tr))

def install():
    # Keep the exact three-pass raster and resolve from the previously published HQ kit.
    # This scene-specific renderer only overrides the camera frame path in this test process.
    def draw(depsgraph,projection,width,height,kind,local_space=None):
        if (width,height)!=(w,h) or kind!="final":
            raise ValueError("HQ probe is for the fixed final camera")
        image,depth,r=render()
        mode=s.thpu_structured_light
        record=dict(kind=kind,width=w,height=h,triangles=r["triangles"],hq=r,
                    depth_sha256=hashlib.sha256(depth.tobytes()).hexdigest())
        if mode!="off":
            image,record["structured_light"]=engine.light_backend()(image,mode)
        record["rgba_sha256"]=hashlib.sha256(image.tobytes()).hexdigest()
        engine.LAST_FRAME.clear()
        engine.LAST_FRAME.update(record)
        return image
    engine.draw_scene=draw

