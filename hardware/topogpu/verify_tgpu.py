"""Independent deterministic WARP Topological GPU reference verification."""
import json,random,time
from pathlib import Path
import numpy as np
from tgpu_reference import *
rng=random.Random(70821)
checks={}

def check(name,func):
    start=time.perf_counter()
    info=func()
    checks[name]={'status':'PASS','seconds':round(time.perf_counter()-start,5),**info}

def encoding():
    for _ in range(4096):
        args=(rng.randrange(64),rng.randrange(16),rng.randrange(16),
              rng.randrange(16),rng.randrange(-8192,8192))
        assert decode(encode(*args))==args
    return {'roundtrips':4096}

def scalar():
    boundary=[-32768,-32767,-1,0,1,32766,32767];count=0
    for op in (1,2,3,4,5):
        for a,b,c in [(a,b,32767) for a in boundary for b in boundary]+[
                (rng.randrange(-32768,32768),rng.randrange(-32768,32768),
                 rng.randrange(-32768,32768)) for _ in range(1000)]:
            val,flag=alu(op,a,b,c)
            assert -32768<=val<=32767 and isinstance(flag,bool)
            if op==4: assert (val,flag)==alu(2,a,b,c)
            count+=1
    return {'vectors':count,'Q15':'nearest, half-away-from-zero; saturating'}

def graph():
    for _ in range(4096):
        center=rng.randrange(-32768,32768)
        ns=[rng.randrange(-32768,32768) for _ in range(4)]
        ws=[rng.randrange(-32768,32768) for _ in range(4)]
        expected=sat16(sum(qmul_diff_wide(center-n,w) for n,w in zip(ns,ws)))
        assert graph_accum(center,ns,ws)==expected
    narrow=0
    for n in [22500,22500,-22500,-22500]:narrow=sat16(narrow+n)[0]
    assert narrow==-12233 and sat16(sum([22500,22500,-22500,-22500]))[0]==0
    return {'vectors':4096,'wide_accumulator_counterexample':-12233}

def braid():
    a,b=fibonacci_braids()
    error=float(np.linalg.norm(a@b@a-b@a@b))
    unit=float(max(np.linalg.norm(a.conj().T@a-np.eye(2)),
                   np.linalg.norm(b.conj().T@b-np.eye(2))))
    assert error<1e-12 and unit<1e-12
    return {'braid_residual':error,'unitarity_residual':unit}

def spectral():
    generator=np.random.default_rng(1701)
    x=generator.normal(size=64)+1j*generator.normal(size=64)
    y=phi_rft(x);fft=np.fft.fft(x,norm='ortho')
    difference=float(np.max(abs(abs(y)-abs(fft))))
    assert difference<1e-12
    return {'max_magnitude_delta_vs_fft':difference,'sparsity_advantage':'none'}

def routing():
    for _ in range(1000):
        src,dst=rng.randrange(64),rng.randrange(64)
        path=route_torus(src,dst)
        assert path[0]==src and path[-1]==dst and len(path)<=9
        assert all(((a%8-b%8)%8 in (0,1,7)) and
                   ((a//8-b//8)%8 in (0,1,7)) for a,b in zip(path,path[1:]))
    return {'packet_paths':1000,'logical_braids_per_hop':0}

def memory():
    s=Scratchpad();s.write(4094,12345);assert s.read(4094)==12345
    s.data[4094]^=1
    try:s.read(4094);assert False,'fault not detected'
    except RuntimeError:pass
    s.write(4094,12345);s.data[4094]^=3
    assert s.read(4094)!=12345
    return {'single_bit_detected':True,'even_bit_fault_can_escape':True}

def trainable_math():
    v=np.array([0.6,0.8],complex)
    a,b=fibonacci_braids()
    assert np.linalg.norm(a@b@b.conj().T@a.conj().T@v-v)<1e-12
    return {'reversibility':'PASS'}

for k,fn in [('isa',encoding),('alu',scalar),('graph',graph),('braid',braid),
             ('spectral',spectral),('routing',routing),('memory',memory),
             ('unitary_inverse',trainable_math)]:
    check(k,fn)
results={'name':'AnharmonicLabs Topological GPU functional oracle',
         'rtl_simulated':False,'tests':checks,'overall':'PASS'}
Path(__file__).with_name('verification_results.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
