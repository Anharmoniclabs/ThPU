"""Check perspective-correct texture sampling, UV clipping and occlusion."""
import argparse
import json
from pathlib import Path

import numpy as np

from thpu_raster_api import render


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mesa-reference",action="store_true")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    width,height=147,113
    # Sloped square with nonuniform clip W, clipped on the left and at near Z.
    xyz=np.array([[-1.35,-.77,-1.3],[.81,-.82,.42],[.89,.78,.39],[-1.28,.87,-1.22],
                  [-.32,-.36,-.96],[.24,-.31,-.96],[.08,.42,-.96]],dtype="f")
    w=np.array([.55,2.1,2.1,.55,1,1,1],dtype="f")
    v=np.column_stack((xyz*w[:,None],w))
    t=np.array([[0,1,2],[0,2,3],[4,5,6]])
    uv_vertices=np.array([[-.17,.13],[2.17,.13],[2.17,1.67],[-.17,1.67],
                          [0,0],[0,0],[0,0]],dtype="f")
    uv=uv_vertices[t]
    xx,yy=np.meshgrid(np.arange(8),np.arange(8))
    img=(np.stack((45+xx*25,52+yy*25,56+(xx+yy)%5*28),axis=-1)/255).astype("f")
    kwargs=dict(uv=uv,textures=[img],texture_indices=[0,0,-1],light=[1,1,.8])
    colors=np.array([[1,1,1],[1,1,1],[1,.05,.25]],dtype="f")
    got,depth,stats=render(v,t,colors,width,height,**kwargs)
    host,host_z,_=render(v,t,colors,width,height,reference=True,**kwargs)
    assert np.array_equal(got,host) and np.array_equal(depth,host_z)
    # Draw the foreground first: z must eliminate some texture fetches.
    order=[2,0,1]
    earlier=dict(uv=uv[order],textures=[img],texture_indices=[-1,0,0],light=[.8,1,1])
    reordered,rz,rs=render(v,t[order],colors[order],width,height,**earlier)
    assert np.array_equal(got,reordered) and np.array_equal(depth,rz)
    assert sum(s["texture_samples"] for s in stats["tiles"])>sum(s["texture_samples"] for s in rs["tiles"])
    samples=[s["texture_samples"] for s in stats["tiles"]]
    assert min(samples)>0
    assert all(s["shade_qmuls"]==3*(s["color_writes"]+s["texture_samples"]) for s in stats["tiles"])
    # Make the UV mapping affine while retaining the identical NDC geometry
    # and depth planes. A correct perspective divide must change many pixels.
    affine_v=np.column_stack((xyz,np.ones(len(xyz))))
    affine,_,_=render(affine_v,t,colors,width,height,**kwargs)
    affine_changed=int(np.any(got!=affine,axis=2).sum())
    assert affine_changed>1000
    rotated,rotated_z,_=render(v,t,colors,width,height,**dict(kwargs,textures=[img[::-1,::-1]]))
    texture_changed=int(np.any(got!=rotated,axis=2).sum())
    assert texture_changed>1000 and np.array_equal(depth,rotated_z)
    fault,fault_z,_=render(v,t,colors,width,height,perturb_tile=2,**kwargs)
    mask=np.any(got!=fault,axis=2); y,x=np.where(mask)
    assert len(x)>100 and (x<(width+1)//2).all() and (y>=(height+1)//2).all()
    assert np.array_equal(depth,fault_z)
    report={"size":[width,height],"host_differences":0,"texture_samples":samples,
            "ordering_rgb_differences":0,"perspective_vs_affine_changed_pixels":affine_changed,
            "changed_texture_pixels":texture_changed,"tile_2_perturbed_pixels":len(x)}
    if args.mesa_reference:
        from verify_mesa import independent_draw
        oracle,meta=independent_draw(v,t,colors,np.array(kwargs["light"],dtype="f"),width,height,
                                     uv=uv,textures=[img],texture_indices=kwargs["texture_indices"])
        d=np.abs(got.astype(np.int16)-oracle.astype(np.int16))
        report["mesa_reference"]={**meta,"different_pixels":int((d.max(axis=2)>0).sum()),
                                  "max_channel_delta":int(d.max())}
        # Compare all pixels to an independent renderer; allow one 8-bit step
        # for Q15-vs-floating material rounding.
        assert d.max()<=1, report
    report["status"]="PASS"
    (args.out/"texture.ppm").write_bytes(f"P6\n{width} {height}\n255\n".encode()+got[:,:,:3].tobytes())
    (args.out/"texture.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
