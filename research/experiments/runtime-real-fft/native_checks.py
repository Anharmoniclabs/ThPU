"""Native ThPU regression/benchmark helpers; no reference output in native path."""
import ctypes as C
import numpy as np
from pathlib import Path
from scipy.linalg import toeplitz
from concurrent.futures import ThreadPoolExecutor
import json, os

class Edge(C.Structure):
    _fields_=[('a',C.c_int),('b',C.c_int),('delta',C.c_double)]
class Receipt(C.Structure):
    _fields_=[(x,C.c_uint64) for x in ['active','groups','calls','ffts','preparations','edits']]+[('rows',C.c_uint64*144)]+[(x,C.c_uint64) for x in ['serial','factor_reuses','avx2_elements']]
class Stats(C.Structure):
    _fields_=[(x,C.c_uint64) for x in ['n','length','preparations','calls','ffts','bytes','real_spectrum']]

def bind(path):
    lib=C.CDLL(str(Path(path).resolve())); ptr=C.c_void_p
    for name in ['thpu_structured_create','thpu_structured_create_real']:
        if hasattr(lib,name):
            f=getattr(lib,name);f.argtypes=[C.c_int,ptr,ptr,C.c_int];f.restype=ptr
    lib.thpu_structured_destroy.argtypes=[ptr]
    lib.thpu_structured_apply.argtypes=[ptr,C.c_int,ptr,ptr,ptr,ptr,C.c_int,C.POINTER(Receipt)]
    lib.thpu_structured_apply.restype=C.c_int
    lib.thpu_structured_error.restype=C.c_char_p
    if hasattr(lib,'thpu_structured_owned_array_bytes'):
        lib.thpu_structured_owned_array_bytes.argtypes=[ptr,C.POINTER(C.c_uint64)]
    return lib

class Plan:
    def __init__(self,lib,c,r,workers=3,real=False):
        self.lib=lib;self.n=len(c);self.real=real
        c=np.ascontiguousarray(c,dtype='float64');r=np.ascontiguousarray(r,dtype='float64')
        self.p=getattr(lib,'thpu_structured_create_real' if real else 'thpu_structured_create')(self.n,c.ctypes.data,r.ctypes.data,workers)
        if not self.p:raise RuntimeError(lib.thpu_structured_error().decode())
    def close(self):
        if self.p:self.lib.thpu_structured_destroy(self.p);self.p=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def run(self,x,offsets=None,edges=None,out=None,check=True):
        x=np.asarray(x);assert x.dtype==np.float64 and x.flags.c_contiguous
        if out is None:out=np.empty_like(x)
        rec=Receipt()
        count=len(edges) if edges is not None else 0
        ret=self.lib.thpu_structured_apply(self.p,len(x),x.ctypes.data,out.ctypes.data,offsets.ctypes.data if offsets is not None else None,edges,count,C.byref(rec))
        if ret and check:raise RuntimeError(self.lib.thpu_structured_error().decode())
        return out,rec,ret
    def memory(self):
        n=C.c_uint64()
        if not hasattr(self.lib,'thpu_structured_owned_array_bytes'):return None
        assert self.lib.thpu_structured_owned_array_bytes(self.p,C.byref(n))==0
        return n.value

def edits_for(n,batch,k=0):
    if not k:return None,None
    off=np.arange(batch+1,dtype=np.int32)*k
    pairs=[(j%n,(j+max(1,n//3))%n,-.01) for j in range(k)]
    return off,(Edge*(batch*k))(*[Edge(*e) for _ in range(batch) for e in pairs])

def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),np.finfo(float).tiny))

def main():
    root=Path(__file__).resolve().parent
    old=bind(root/'build/base/libthpu_test.so');new=bind(root/'build/patched/libthpu_test.so')
    rng=np.random.default_rng(9317);rows=[];checks=[]
    for n in [1,2,3,8,17,33,65,128]:
      for batch in [1,3,17]:
       for k in ([0] if n==1 else [0,1,3]):
        c=.65**np.arange(n);r=c.copy() if k else rng.normal(size=n);r[0]=c[0]
        G=toeplitz(c,r);x=np.ascontiguousarray(rng.normal(size=(batch,n)));off,edges=edits_for(n,batch,k)
        if k:
            A=np.linalg.inv(G)
            for e in edges[:k]:
                v=np.eye(n)[:,e.a]-np.eye(n)[:,e.b];A+=e.delta*np.outer(v,v)
            ref=np.linalg.solve(A,x.T).T
        else:ref=x@G.T
        outputs=[]
        for lib,isreal in [(old,False),(new,False),(new,True)]:
            with Plan(lib,c,r,3,isreal) as p:
                y,rec,ret=p.run(x,off,edges);np.testing.assert_allclose(y,ref,rtol=1e-11,atol=1e-11)
                assert rec.calls==batch and rec.ffts==2*batch+rec.preparations
                err=rel(y,ref);res=rel(y@A.T,x) if k else None
                assert err<1e-10 and (res is None or res<1e-10)
                outputs.append(y.copy())
        assert np.array_equal(outputs[0].view(np.uint64),outputs[1].view(np.uint64))
        rows.append(dict(n=n,batch=batch,edits=k,real_vs_oracle=rel(outputs[2],ref),residual=rel(outputs[2]@A.T,x) if k else None,legacy_unchanged=True))
    # Real scheduling coverage, concurrent submission, heterogeneous edits, cache recovery.
    for real in [False,True]:
        n,batch=65,257;c=.6**np.arange(n);G=toeplitz(c);x=np.ascontiguousarray(rng.normal(size=(batch,n)))
        with Plan(new,c,c,3,real) as p:
            for a,b in [(0,7),(0,9),(0,7)]:
                edges=(Edge*batch)(*[Edge(a,b,-.1) for _ in range(batch)]);off=np.arange(batch+1,dtype=np.int32)
                v=np.eye(n)[:,a]-np.eye(n)[:,b];A=np.linalg.inv(G)-.1*np.outer(v,v);ref=np.linalg.solve(A,x.T).T
                def submit(_):
                    y,r,_=p.run(x,off,edges);np.testing.assert_allclose(y,ref,rtol=1e-11,atol=1e-11)
                    assert r.active==144 and r.groups==18 and sum(r.rows)==batch
                    return rel(y,ref)
                with ThreadPoolExecutor(2) as pool: list(pool.map(submit,range(6)))
            # Runtime failure clears ALL counters; next request recovers.
            edges[0]=Edge(0,1,-100)
            _,r,code=p.run(x,off,edges,check=False);assert code and bytes(r)==bytes(Receipt())
            edges[0]=Edge(0,7,-.1)
            y,r,_=p.run(x,off,edges);assert r.calls==batch
            checks.append('concurrency/cache/failure/recovery real='+str(real))
    # Demonstrate upstream stale receipt and overlap bugs, then regression gate.
    regressions={}
    c=.5**np.arange(17);x=rng.normal(size=(2,17)).astype('float64')
    for label,lib,real in [('base',old,False),('patched_legacy',new,False),('patched_real',new,True)]:
      with Plan(lib,c,c,1,real) as p:
        out=np.full_like(x,12.);receipt=Receipt();receipt.calls=999;receipt.groups=18
        status=lib.thpu_structured_apply(p.p,0,x.ctypes.data,out.ctypes.data,None,None,0,C.byref(receipt))
        stale=receipt.calls
        backing=np.arange(35,dtype='float64');snapshot=backing.copy()
        receipt2=Receipt()
        status2=lib.thpu_structured_apply(p.p,2,backing.ctypes.data,backing[1:].ctypes.data,None,None,0,C.byref(receipt2))
        regressions[label]=dict(invalid_status=status,receipt_calls_after_invalid=stale,overlap_status=status2,overlap_buffer_unchanged=bool(np.array_equal(backing,snapshot)))
        if label!='base':assert stale==0 and status2!=0 and np.array_equal(backing,snapshot)
    # NaN input failure / reset / reuse, coefficients rejected.
    for real in [False,True]:
      with Plan(new,c,c,3,real) as p:
        bad=x.copy();bad[0,2]=np.nan
        _,r,code=p.run(bad,check=False);assert code and bytes(r)==bytes(Receipt())
        y,_,_=p.run(x);np.testing.assert_allclose(y,x@toeplitz(c).T,rtol=1e-12,atol=1e-12)
    # Complex caller control: old and new retain exact original path including nonreal coefficients.
    complex_cases=0
    for lib in [old,new]:
        lib.thpu_toeplitz_prepare.argtypes=[C.c_size_t,C.c_void_p,C.c_void_p,C.c_int];lib.thpu_toeplitz_prepare.restype=C.c_void_p
        lib.thpu_toeplitz_apply.argtypes=[C.c_void_p,C.c_void_p,C.c_void_p,C.c_size_t]
        lib.thpu_toeplitz_destroy.argtypes=[C.c_void_p]
    for n in [1,7,16,33,128]:
        cc=rng.normal(size=n)+1j*rng.normal(size=n);rr=rng.normal(size=n)+1j*rng.normal(size=n);rr[0]=cc[0]
        xx=rng.normal(size=n)+1j*rng.normal(size=n);outs=[]
        for lib in [old,new]:
            p=lib.thpu_toeplitz_prepare(n,cc.ctypes.data,rr.ctypes.data,0);assert p
            yy=np.empty(n,np.complex128);assert lib.thpu_toeplitz_apply(p,xx.ctypes.data,yy.ctypes.data,n)==0
            lib.thpu_toeplitz_destroy(p);outs.append(yy)
        assert np.array_equal(outs[0].view(np.uint64),outs[1].view(np.uint64));np.testing.assert_allclose(outs[1],toeplitz(cc,rr)@xx,rtol=1e-12,atol=1e-12);complex_cases+=1
    report=dict(status='PASS',scope='actual native shared runtime; CPU only; synthetic operator fixtures',oracle_configurations=len(rows),native_evaluations=len(rows)*3,max_relative_error=max(r['real_vs_oracle'] for r in rows),max_relative_residual=max(r['residual'] or 0 for r in rows),rows=rows,regressions=regressions,checks=checks,complex_unchanged_cases=complex_cases)
    (root/'evidence/native_checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='rows'},indent=2))

if __name__=='__main__':main()
