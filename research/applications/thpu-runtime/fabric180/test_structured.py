"""Exercise a single native fabric ABI with application-independent FP64 inputs."""
import argparse
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import statistics
import time

import numpy as np

class Edge(C.Structure):
    _fields_=[("a",C.c_int),("b",C.c_int),("delta",C.c_double)]

class Receipt(C.Structure):
    _fields_=[(k,C.c_uint64) for k in ("active","groups","calls","ffts","preparations","edits")]
    _fields_+= [("rows",C.c_uint64*144),("serial",C.c_uint64),("factor_reuses",C.c_uint64),("avx2_elements",C.c_uint64)]

def binding(binary):
    lib=C.CDLL(str(binary.resolve()))
    ptr=C.c_void_p
    lib.thpu_structured_create.argtypes=[C.c_int,ptr,ptr,C.c_int]
    lib.thpu_structured_create.restype=ptr
    lib.thpu_structured_destroy.argtypes=[ptr]
    lib.thpu_structured_apply.argtypes=[ptr,C.c_int,ptr,ptr,ptr,ptr,C.c_int,C.POINTER(Receipt)]
    lib.thpu_structured_error.restype=C.c_char_p
    return lib

def test(binary):
    lib=binding(binary)
    rng=np.random.default_rng(394)
    errors=[]
    for n,h,edited in ((9,3,False),(21,150,True),(64,257,True)):
        c=.55**np.arange(n);r=c.copy() if edited else rng.normal(size=n);r[0]=c[0]
        a,b=np.indices((n,n));G=np.where(a>=b,c[np.abs(a-b)],r[np.abs(a-b)])
        rhs=rng.normal(size=(h,n));expected=rhs@G.T
        e=(Edge*1)(Edge(1,n-1,-.125))
        offsets=np.minimum(np.arange(h+1,dtype=np.int32),1)
        if edited:
            B=np.eye(n)[:,1]-np.eye(n)[:,-1]
            expected[0]=np.linalg.solve(np.linalg.inv(G)-.125*np.outer(B,B),rhs[0])
        p=lib.thpu_structured_create(n,c.ctypes.data,r.ctypes.data,3);assert p
        def submit(_):
            y=np.empty_like(rhs);receipt=Receipt()
            status=lib.thpu_structured_apply(p,h,rhs.ctypes.data,y.ctypes.data,
                offsets.ctypes.data if edited else None,e if edited else None,int(edited),C.byref(receipt))
            if status:raise RuntimeError(lib.thpu_structured_error().decode())
            assert receipt.calls==h and receipt.ffts==2*h+receipt.preparations
            if n*h<=16384:
                assert receipt.serial==h and receipt.groups==0 and sum(receipt.rows)==0
            else:
                assert receipt.groups==18 and receipt.active==min(h,144) and sum(receipt.rows)==h
            np.testing.assert_allclose(y,expected,rtol=1e-12,atol=1e-12)
            return float(np.max(np.abs(expected-y)))
        try:
            # A failed downdate or a non-symmetric edited operator cannot publish a result.
            y=np.empty_like(rhs);bad=(Edge*1)(Edge(0,2,-100.))
            assert lib.thpu_structured_apply(p,h,rhs.ctypes.data,y.ctypes.data,offsets.ctypes.data,bad,1,C.byref(Receipt()))!=0
            with ThreadPoolExecutor(max_workers=2) as pool:errors.extend(pool.map(submit, range(6)))
        finally:lib.thpu_structured_destroy(p)
    # Non-image workload: many RHS sharing one boundary edit, then change it.
    n,h=65,257
    col=.5**np.arange(n);G=col[np.abs(np.subtract.outer(np.arange(n),np.arange(n)))]
    rhs=rng.normal(size=(h,n));offsets=np.arange(h+1,dtype=np.int32)
    p=lib.thpu_structured_create(n,col.ctypes.data,col.ctypes.data,3);assert p
    try:
        for a,b in [(0,7),(0,9),(0,7)]:
            edits=(Edge*h)(*[Edge(a,b,-.1) for _ in range(h)])
            y=np.empty_like(rhs);rec=Receipt()
            assert lib.thpu_structured_apply(p,h,rhs.ctypes.data,y.ctypes.data,offsets.ctypes.data,edits,h,C.byref(rec))==0
            v=np.eye(n)[:,a]-np.eye(n)[:,b]
            ref=np.linalg.solve(np.linalg.inv(G)-.1*np.outer(v,v),rhs.T).T
            np.testing.assert_allclose(y,ref,rtol=1e-12,atol=1e-12)
            assert rec.factor_reuses>=h-3 and rec.groups==18
            errors.append(float(np.max(np.abs(ref-y))))
    finally:lib.thpu_structured_destroy(p)
    return {"max_abs":max(errors),"repeat_edit_rows":h,"last_factor_reuses":rec.factor_reuses,
            "last_avx2_elements":rec.avx2_elements,"last_active_owners":rec.active,"last_published_groups":rec.groups}

def compare(old,new):
    rng=np.random.default_rng(394);results=[]
    for n,h in ((120,80),(480,270),(1024,1024)):
        guide=rng.random((h,n));rhs=rng.random((h,n));gold=None
        wrappers=[]
        for path in (old,new):
            f=C.CDLL(str(path.resolve())).thpu_graphics_light
            f.argtypes=[C.c_int,C.c_int]+[C.c_void_p]*3+[C.c_int,C.c_void_p]
            wrappers.append(f)
        times=[[],[]]
        for repeat in range(11):
            for j in ([0,1] if repeat%2==0 else [1,0]):
                out=np.empty_like(rhs);counts=np.zeros(4,np.uint64)
                start=time.perf_counter_ns()
                ret=wrappers[j](n,h,guide.ctypes.data,rhs.ctypes.data,out.ctypes.data,1,counts.ctypes.data)
                elapsed=(time.perf_counter_ns()-start)/1e6
                assert ret==0 and counts[1]==h
                if gold is None:gold=out.copy()
                else:np.testing.assert_array_equal(gold.view(np.uint64),out.view(np.uint64))
                if repeat:times[j].append(elapsed)
        results.append(dict(width=n,rows=h,previous_ms=times[0],shared_ms=times[1],
            median_ms=[statistics.median(t) for t in times],different_float_bits=0))
    return results

def matched_assembly(scalar,optimized):
    # Compare the same 3-worker shared solver, same cached columns, same RHS.
    # Only the compiled update leaf differs. Measure complete warmed batches.
    n,h=1024,288
    rng=np.random.default_rng(305)
    rhs=rng.normal(size=(h,n));col=.65**np.arange(n);k=12
    offsets=k*np.arange(h+1,dtype=np.int32)
    edges=(Edge*(h*k))(*[Edge(j,j+19,-.02) for _ in range(h) for j in range(k)])
    libs=[binding(path) for path in (scalar,optimized)]
    plans=[lib.thpu_structured_create(n,col.ctypes.data,col.ctypes.data,3) for lib in libs]
    times=[[],[]];out=np.empty_like(rhs);gold=None;updates=[0,0]
    try:
        assert all(plans)
        for rep in range(13):
            for j in ([0,1] if rep%2==0 else [1,0]):
                rec=Receipt();start=time.perf_counter_ns()
                code=libs[j].thpu_structured_apply(plans[j],h,rhs.ctypes.data,out.ctypes.data,
                    offsets.ctypes.data,edges,h*k,C.byref(rec))
                elapsed=(time.perf_counter_ns()-start)/1e6
                assert code==0 and rec.groups==18 and rec.factor_reuses>=h-3
                updates[j]+=rec.avx2_elements
                if rep:times[j].append(elapsed)
                if gold is None:gold=out.copy()
                else:np.testing.assert_array_equal(gold.view(np.uint64),out.view(np.uint64))
    finally:
        for lib,plan in zip(libs,plans):lib.thpu_structured_destroy(plan)
    assert updates[0]==0
    return dict(rows=h,width=n,edits=k,workers=3,scalar_ms=times[0],native_ms=times[1],
                native_asm_elements=updates[1],median_ms=[statistics.median(t) for t in times],
                different_float_bits=0)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary",type=Path)
    ap.add_argument("--compare-light",nargs=2,type=Path,metavar=("OLD","NEW"))
    ap.add_argument("--scalar-engine",type=Path,help="Same core compiled without the ASM leaf")
    args=ap.parse_args()
    report={"independent_dense_tests":test(args.binary)}
    if args.compare_light:report["graphics_abi_cases"]=compare(*args.compare_light)
    if args.scalar_engine:report["matched_asm"]=matched_assembly(args.scalar_engine,args.binary)
    print(json.dumps(report,indent=2))
