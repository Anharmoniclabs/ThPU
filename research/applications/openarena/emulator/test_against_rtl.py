"""Compare application-visible outputs from two ThPU ABI shared objects."""
import ctypes as c
from itertools import product
import json
import random
import sys

class Inputs(c.Structure):
    _fields_ = [('instruction', c.c_uint32)] + [(n, c.c_int16) for n in 'a b acc north south east west wn ws we ww'.split()] + [('valid', c.c_uint8), ('reserved', c.c_uint8)]

class Outputs(c.Structure):
    _fields_ = [('result', c.c_int16), ('valid', c.c_uint8), ('saturation', c.c_uint8), ('illegal', c.c_uint8), ('reserved', c.c_uint8 * 3), ('cycle', c.c_uint64)]

def execute(path, batches):
    lib = c.CDLL(path)
    lib.thpu_fabric_create.restype = c.c_void_p
    lib.thpu_fabric_destroy.argtypes = [c.c_void_p]
    lib.thpu_fabric_batch.argtypes = [c.c_void_p,c.c_uint,c.POINTER(Inputs),c.POINTER(Outputs),c.c_uint32]
    fabric = lib.thpu_fabric_create()
    if not fabric: raise RuntimeError('Fabric initialization failed')
    result = []
    try:
        for tile, records in batches:
            n=len(records)
            out=(Outputs*n)()
            if lib.thpu_fabric_batch(fabric,tile,(Inputs*n)(*records),out,n): raise RuntimeError('Dispatch failed')
            result.append([(x.result,x.valid,x.saturation,x.illegal,x.cycle) for x in out])
    finally: lib.thpu_fabric_destroy(fabric)
    return result

def main(a,b):
    rng=random.Random(20261103)
    extreme=[-32768,-32767,-16384,-1,0,1,16384,32766,32767]
    opcodes=[1,2,3,4,5,18,63]
    records=[Inputs(op<<26,x,y,z,*([x,y,z,-1,32767,-32768,16384,-16384]),1,0)
             for x,y,z,op in product(extreme,extreme,extreme,opcodes)]
    for i in range(8192):
        records.append(Inputs((rng.randrange(64)<<26)|rng.randrange(1<<26),*[rng.randrange(-32768,32768) for _ in range(11)],i%9!=0,0))
    batches=[(i%4,records[j:j+47]) for i,j in enumerate(range(0,len(records),47))]
    if execute(a,batches)!=execute(b,batches): raise RuntimeError('Functional vs RTL mismatch')
    print(json.dumps(dict(records=len(records),batches=len(batches),tile_addresses=4,result='equal',compared=['result','valid','saturation','illegal','completion_count'])))
if __name__=='__main__':main(*sys.argv[1:])
