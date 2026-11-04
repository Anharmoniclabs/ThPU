"""Opt-in camera/viewport highlight diffusion on completed linear RGBA8 pixels."""
import ctypes as C
import importlib.util
from functools import lru_cache
import os
from pathlib import Path
import time

import numpy as np


@lru_cache(maxsize=1)
def library(path):
    lib = C.CDLL(path)
    native = lib.thpu_graphics_light
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    counts = np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags="C_CONTIGUOUS")
    native.argtypes = [C.c_int, C.c_int, array, array, array, C.c_int, counts]
    native.restype = C.c_int
    return native


@lru_cache(maxsize=1)
def grid_class():
    here = Path(__file__).resolve()
    path = here.with_name("green_grid.py")
    if not path.is_file():
        path = here.parents[3]/"green-gram/src/thpu_engine/geometries.py"
    spec = importlib.util.spec_from_file_location("_thpu_graphics_green_grid", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.GreenGrid


def scatter_edges(guide):
    """Up to 16 strongest horizontal or vertical intensity transitions, deterministic ties."""
    h,w=guide.shape
    ids=np.arange(guide.size).reshape(h,w)
    starts=np.r_[ids[:,:-1].ravel(),ids[:-1].ravel()]
    ends=np.r_[ids[:,1:].ravel(),ids[1:].ravel()]
    strength=np.abs(guide.ravel()[starts]-guide.ravel()[ends])
    ix=np.flatnonzero(strength>.075)
    ix=ix[np.argsort(-strength[ix],kind="stable")[:16]]
    return starts[ix],ends[ix]


def scatter(field,guide,structured):
    a,b=scatter_edges(guide)
    rhs=.12*field.ravel()
    def stencil(vec):
        v=vec.reshape(field.shape)
        y=.12*v
        dx=v[:,1:]-v[:,:-1]
        y[:,1:]+=dx
        y[:,:-1]-=dx
        dy=v[1:]-v[:-1]
        y[1:]+=dy
        y[:-1]-=dy
        z=y.ravel()
        flux=-.875*(vec[a]-vec[b])
        np.add.at(z,a,flux)
        np.add.at(z,b,-flux)
        return z
    steps=0
    if structured:
        grid=grid_class()(field.shape,topology="free",shift=.12)
        edits=np.column_stack((a,b,np.full(a.size,-.875)))
        x=grid.factor(edits,solve_small=np.linalg.solve)(rhs).real
    else:
        # Equal equations, free image borders. CG on the five-point stencil.
        x=np.zeros_like(rhs);res=rhs.copy();p=res.copy()
        dot=lambda u,v:np.sum(u*v)
        rs=dot(res,res);target=rs*1e-24
        while rs>target and steps<256:
            ap=stencil(p);alpha=rs/dot(p,ap)
            x+=alpha*p;res-=alpha*ap
            nxt=dot(res,res);p=res+(nxt/rs)*p;rs=nxt;steps+=1
    residual=np.linalg.norm(stencil(x)-rhs)/max(np.linalg.norm(rhs),1e-30)
    if not np.isfinite(residual) or residual>1e-10:
        raise RuntimeError(f"Lighting equation failed residual check: {residual}")
    return x.reshape(field.shape),dict(grid_edges=int(a.size),relative_residual=float(residual),
                                      cg_iterations=steps,grid_backend="GreenGrid.free" if structured else "CPU stencil CG")


def apply(rgba, mode, *, return_field=False):
    if mode not in ("green", "native", "green2d", "native2d"):
        raise ValueError("Choose green or native for structured lighting")
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("Expected linear RGBA8 framebuffer")
    start = time.perf_counter_ns()
    h, w = rgba.shape[:2]
    if min(h, w) < 1:
        raise ValueError("Empty framebuffer")
    # Equal treatment for partial edge blocks. A 1- or 2-cell horizontal grid
    # gets an explicit identity bypass instead of a degenerate cyclic system.
    block = 8
    hh, ww = (h+7)//8, (w+7)//8
    if ww < 3:
        result = (rgba, {"backend":"identity", "reason":"grid too narrow", "toeplitz_calls":0})
        return (*result, np.zeros((hh, ww))) if return_field else result
    yp = np.arange(0, h, block)
    xp = np.arange(0, w, block)
    areas = np.diff(np.append(yp, h))[:,None]*np.diff(np.append(xp, w))
    guide = np.zeros((hh,ww))
    for c, weight in enumerate((.2126,.7152,.0722)):
        sums = np.add.reduceat(np.add.reduceat(rgba[:,:,c], yp, axis=0, dtype=np.uint32), xp, axis=1)
        guide += weight*sums/(255*areas)
    rhs = np.ascontiguousarray(.12*np.maximum(guide-.12, 0))
    field = np.empty_like(rhs)
    counts = np.zeros(4, np.uint64)
    default = Path(__file__).resolve().parents[2]/"rft/libthpu_graphics_light.so"
    path = os.environ.get("THPU_GRAPHICS_LIGHT_LIB", str(default))
    begin = time.perf_counter_ns()
    status = library(path)(ww,hh,guide,rhs,field,int(mode.startswith("green")),counts)
    if status or not np.isfinite(field).all():
        raise RuntimeError(f"Graphics light solve failed ({status})")
    grid_stats={}
    if mode.endswith("2d"):
        field,grid_stats=scatter(field,guide,mode=="green2d")
    solve_ns = time.perf_counter_ns()-begin
    # Bilinear interpolation at actual block centers, including short border blocks.
    centers_x = (xp + np.minimum(xp+block,w)-1)/2
    centers_y = (yp + np.minimum(yp+block,h)-1)/2
    expanded = np.array([np.interp(np.arange(w),centers_x,row) for row in field])
    fy = np.interp(np.arange(h),centers_y,np.arange(hh))
    out = rgba.copy()
    for first in range(0,h,64):
        rows=fy[first:first+64]; low=rows.astype(int); frac=(rows-low)[:,None]
        glow=expanded[low]*(1-frac)+expanded[np.minimum(low+1,hh-1)]*frac
        rgb=rgba[first:first+64,:,:3]
        out[first:first+64,:,:3]=np.rint(np.clip(rgb+(255.-rgb)*.48*glow[:,:,None],0,255))
    record = dict(backend=mode,grid=[ww,hh],edited_interior_edges=int(counts[0]),
                  toeplitz_calls=int(counts[1]),fft_executions=int(counts[2]),
                  spectrum_preparations=int(counts[3]),solve_ns=solve_ns,
                  pass_ns=time.perf_counter_ns()-start,tile_instructions=0,**grid_stats)
    return (out,record,field) if return_field else (out,record)
