"""Independent dense oracle, wrap removal, fault control and image shape checks."""
import os
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"blender"))
from structured_light import apply,library,scatter,scatter_edges

def run():
    fn=library(os.environ["THPU_GRAPHICS_LIGHT_LIB"])
    rng=np.random.default_rng(51)
    for n in (3,5,17,64):
        for smooth in (True, False):
            guide=np.zeros((3,n)) if smooth else rng.random((3,n))
            rhs=rng.normal(size=(3,n))
            for mode in (0,1):
                result=np.empty_like(rhs);stats=np.zeros(4,np.uint64)
                assert fn(n,3,guide,rhs,result,mode,stats)==0
                for i in range(3):
                    delta=np.abs(np.diff(guide[i]))
                    cuts=sorted(np.flatnonzero(delta>.075),key=lambda k:(-delta[k],k))[:4]
                    weights=np.ones(n-1);weights[cuts]=.125
                    B=np.diff(np.eye(n),axis=0)
                    A=.12*np.eye(n)+B.T@(weights[:,None]*B)
                    np.testing.assert_allclose(result[i],np.linalg.solve(A,rhs[i]),rtol=1e-11,atol=1e-11)
                    np.testing.assert_allclose(A@result[i],rhs[i],rtol=1e-11,atol=1e-11)
    for h,w in ((1,1),(9,17),(67,129)):
        rgba=rng.integers(0,256,(h,w,4),np.uint8)
        a,_,af=apply(rgba,"green",return_field=True);b,_,bf=apply(rgba,"native",return_field=True)
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(a[:,:,3],rgba[:,:,3])
        np.testing.assert_allclose(af,bf,atol=1e-12)
    for shape in ((1,4),(4,5),(7,9)):
        grid=rng.random(shape);source=rng.random(shape);n=grid.size
        ids=np.arange(n).reshape(shape)
        u=np.r_[ids[:,:-1].ravel(),ids[:-1].ravel()]
        v=np.r_[ids[:,1:].ravel(),ids[1:].ravel()]
        B=np.eye(n)[u]-np.eye(n)[v]
        cut=set(zip(*scatter_edges(grid)))
        weights=np.array([.125 if pair in cut else 1. for pair in zip(u,v)])
        A=.12*np.eye(n)+B.T@(weights[:,None]*B)
        expected=np.linalg.solve(A,.12*source.ravel()).reshape(shape)
        for structured in (True,False):
            actual,_=scatter(source,grid,structured)
            np.testing.assert_allclose(actual,expected,atol=1e-10)
    for m1,m2 in (("green2d","native2d"),("green","native")):
        a,_,af=apply(rgba,m1,return_field=True);b,_,bf=apply(rgba,m2,return_field=True)
        np.testing.assert_array_equal(a,b);np.testing.assert_allclose(af,bf,atol=1e-10)
    before=apply(rgba,"green2d")[0]
    os.environ["THPU_TEST_GRAM_SCALE"]="0.75"
    try:after=apply(rgba,"green2d")[0]
    finally:os.environ.pop("THPU_TEST_GRAM_SCALE")
    assert np.any(before!=after),"Native Toeplitz return not consumed"
    print("PASS: independent dense solves and residuals, image borders, alpha and returned-value fault control")
if __name__=="__main__":run()
