"""Verify addressed Q15 operations against an independent integer model and bank counters."""
import ctypes as c
import os, random, sys

class Inputs(c.Structure):
    _fields_=[('instruction',c.c_uint32)]+[(n,c.c_int16) for n in 'a b acc north south east west wn ws we ww'.split()]+[('valid',c.c_uint8),('reserved',c.c_uint8)]
class Outputs(c.Structure):
    _fields_=[('result',c.c_int16),('valid',c.c_uint8),('sat',c.c_uint8),('illegal',c.c_uint8),('reserved',c.c_uint8*3),('cycle',c.c_uint64)]

def check(library):
    lib=c.CDLL(library)
    lib.thpu_fabric_create.restype=c.c_void_p
    lib.thpu_fabric_destroy.argtypes=[c.c_void_p]
    lib.thpu_fabric_batch.argtypes=[c.c_void_p,c.c_uint,c.POINTER(Inputs),c.POINTER(Outputs),c.c_uint32]
    lib.thpu_fabric_completed.argtypes=[c.c_void_p,c.c_uint]
    lib.thpu_fabric_completed.restype=c.c_uint64
    if 'THPU_FABRIC_UIO' in os.environ: raise ValueError('This register emulation test needs an unselected board transport.')
    fabric=lib.thpu_fabric_create()
    assert fabric
    rng=random.Random(245); counts=[0]*4
    clip=lambda v:max(-32768,min(32767,v))
    def q(a,b):
        z=a*b
        return ((abs(z)+16384)//32768)*(1 if z>=0 else -1)
    try:
        for i in range(512):
            dest=rng.randrange(4)
            op=rng.choice([1,2,3,4,5,18,63])
            vals=[rng.randint(-32768,32767) for _ in range(11)]
            a,b,acc,*rest=vals
            value={1:a+b,2:a-b,4:a-b,3:q(a,b),5:acc+clip(q(a,b)),
                   18:sum(q(a-n,w) for n,w in zip(rest[:4],rest[4:])),63:0}[op]
            valid=i%13!=0
            inp=Inputs(op<<26,*vals,valid,0);out=Outputs()
            assert lib.thpu_fabric_batch(fabric,dest,c.byref(inp),c.byref(out),1)==0
            counts[dest]+=valid
            if valid:
                assert out.valid==1 and out.result==clip(value) and out.illegal==(op==63)
                assert out.sat==(value!=clip(value) or (op==5 and q(a,b)!=clip(q(a,b))))
            else: assert not out.valid
            assert counts==[lib.thpu_fabric_completed(fabric,j) for j in range(4)]
        assert lib.thpu_fabric_batch(fabric,4,None,None,0)<0
    finally:
        lib.thpu_fabric_destroy(fabric)
    os.environ['THPU_FABRIC_UIO']='/dev/null'
    try: assert not lib.thpu_fabric_create(), 'Must not fall back to emulation'
    finally: del os.environ['THPU_FABRIC_UIO']
    print('512 routed cases; completion counters',counts,'; invalid physical selection rejected')

if __name__=='__main__': check(sys.argv[1])
