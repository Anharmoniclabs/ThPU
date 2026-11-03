"""Exercise tile coverage, depth and pixel writes with controlled 3D cases."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from thpu_raster_api import project, render


def fixture():
    # Far rectangle covers every pixel. Side-clipped orange and near-plane-
    # clipped green triangles overlap it. The last blue triangle is hidden.
    v = np.array([
        [-1,-1,.8,1], [1,-1,.8,1], [1,1,.8,1], [-1,1,.8,1],
        [-1.5,.5,-.3,1], [.65,.8,-.3,1], [.3,-.75,-.3,1],
        [-.64,-.8,-1.5,1], [.89,-.67,-.6,1], [.5,.63,-.6,1],
        [-.3,-.25,.95,1], [.25,-.21,.95,1], [.1,.45,.95,1],
        [4,0,0,1], [4,1,0,1], [5,0,0,1],
    ], dtype=np.float32)
    t = np.array([[0,1,2],[0,2,3],[4,5,6],[7,8,9],[10,11,12],[13,14,15]], dtype=np.uint32)
    rgb = np.array([[.16,.40,.78],[.16,.40,.78],[.95,.39,.09],
                    [.23,.90,.22],[.03,.01,1],[1,1,1]], dtype=np.float32)
    light = np.array([.75,.75,.90,.85,1,1], dtype=np.float32)
    return v,t,rgb,light


def compare_plane(plane):
    # Known analytic intersection: A is outside the plane, B/C inside, so
    # halfway across AB and AC yields the four vertices of its clipped polygon.
    a=np.array([-.625,-.75,.125,1.0]); b=np.array([.75,-.375,.375,1.0]); c=np.array([.25,.875,-.5,1.0])
    axis=plane//2
    sign=1 if plane%2 else -1
    a[axis]=sign*1.5; b[axis]=sign*.5; c[axis]=sign*.5
    single = render([a,b,c],[[0,1,2]],[[.25,.63,.92]],71,65)
    cut = render([(a+b)/2,b,c,(a+c)/2],[[0,1,2],[0,2,3]],
                 [[.25,.63,.92]]*2,71,65)
    assert np.array_equal(single[0],cut[0]), f"clip plane {plane}"
    assert np.array_equal(np.isfinite(single[1]),np.isfinite(cut[1]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mesa-reference",action="store_true",help="Independent Linux EGL software GL comparison")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    v,t,rgb,light=fixture()
    w,h=159,113
    started=time.perf_counter()
    rgba,z,stats=render(v,t,rgb,w,h,light=light)
    tile_seconds=time.perf_counter()-started
    native,zn,nstats=render(v,t,rgb,w,h,light=light,reference=True)
    assert np.array_equal(rgba,native) and np.array_equal(z,zn)
    assert stats['clipped_out']==1 and all(tile['completed']>0 for tile in stats['tiles'])
    assert all(tile['shade_qmuls']==3*tile['color_writes'] for tile in stats['tiles'])
    assert sum(tile['depth_rejects'] for tile in stats['tiles'])>0
    assert all(tile['completed']==0 for tile in nstats['tiles'])
    assert np.isfinite(z).all() and ((z>=0)&(z<=1)).all()
    # Shared edge of the full-screen rectangle must be shaded exactly once.
    full,_,fs=render(v,t[:2],rgb[:2],w,h,light=light[:2])
    assert sum(s['color_writes'] for s in fs['tiles'])==w*h
    assert sum(s['covered_samples'] for s in fs['tiles'])==w*h
    assert np.all(full==[31,76,149,255])
    perm,_,_=render(v,t[::-1],rgb[::-1],w,h,light=light[::-1])
    assert np.array_equal(perm,rgba)
    for plane in range(6):
        compare_plane(plane)
    rng = np.random.default_rng(17)
    local = rng.uniform(-2, 2, (80,4)).astype(np.float32)
    matrix = rng.uniform(-1,1,(4,4)).astype(np.float32)
    clip, transform = project(local, matrix)
    terms = local[:,None,:] * matrix[None,:,:]
    expected = ((terms[:,:,0] + terms[:,:,1]) + terms[:,:,2]) + terms[:,:,3]
    assert np.array_equal(clip.view(np.uint32), expected.view(np.uint32))
    assert min(transform["tile_qmuls"]) > 0
    changed=[]
    for tile in range(4):
        damaged,zd,_=render(v,t,rgb,w,h,light=light,perturb_tile=tile)
        mask=np.any(damaged!=rgba,axis=2)
        yy,xx=np.indices((h,w))
        expected=(xx >= (w+1)//2).astype(int) + 2*(yy >= (h+1)//2)
        assert np.array_equal(mask,expected==tile)
        assert np.array_equal(z,zd)
        changed.append(int(mask.sum()))
    report=dict(status="PASS",size=[w,h],pixel_count=w*h,host_rgb_differences=0,host_depth_differences=0,
                projected_coordinates_checked=int(clip.size), transform=transform,
                clipped_plane_cases=6,perturb_changed_in_each_quadrant=changed,tile_seconds=tile_seconds,stats=stats)
    if args.mesa_reference:
        from verify_mesa import independent_draw
        other,metadata=independent_draw(v,t,rgb,light,w,h)
        diff=np.abs(rgba.astype(int)-other.astype(int))
        counts={"different_pixels":int(np.any(diff,axis=2).sum()),"max_channel_delta":int(diff.max()),
                "mean_abs_channel_delta":float(diff.mean())}
        report["independent_mesa"]={**metadata,**counts}
        assert counts['max_channel_delta']<=1,counts
        # Broader characterization, with varying W, clipping, overlapping
        # depths and subpixel positions. Record mismatches without relabeling
        # them as exact or conflating this with the deterministic check above.
        varied = []
        for seed in range(5,9):
            prng = np.random.default_rng(seed)
            perspective_w = prng.uniform(0.4,3.0,(96,1))
            ndc = prng.uniform(-1.5,1.5,(96,3))
            vertices = np.concatenate((ndc*perspective_w,perspective_w),axis=1).astype("f")
            faces = np.arange(96).reshape(-1,3)
            colors = prng.uniform(.1,.8,(32,3)).astype("f")
            lights = prng.uniform(.5,.9,32).astype("f")
            tile_image, tile_z, _ = render(vertices,faces,colors,173,127,light=lights)
            host_image, host_z, _ = render(vertices,faces,colors,173,127,light=lights,reference=True)
            assert np.array_equal(tile_image,host_image) and np.array_equal(tile_z,host_z)
            mesa_image,_ = independent_draw(vertices,faces,colors,lights,173,127)
            delta = np.abs(tile_image.astype(np.int16)-mesa_image.astype(np.int16))
            varied.append({"seed":seed,"pixels":173*127,
                           "different_pixels":int((delta.max(axis=2)>0).sum()),
                           "max_channel_delta":int(delta.max())})
        report["independent_mesa_perspective_characterization"] = varied
    (args.out/'scene.ppm').write_bytes(f"P6\n{w} {h}\n255\n".encode()+rgba[:,:,:3].tobytes())
    (args.out/'scene.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
