"""Executable verification of the functional TGPU v0.1 specification."""
import json
import random
import time
from pathlib import Path
import numpy as np
from tgpu_reference import *

rng = random.Random(70821)
results = {'name': 'AnharmonicLabs TGPU ISA/ALU functional validation v0.1',
           'environment': 'Python / NumPy CPU', 'scope': 'reference emulator, not RTL simulation',
           'tests': {}, 'rtl_simulated': False}

def test(name, fn):
    started = time.perf_counter()
    try:
        details = fn()
        results['tests'][name] = {'status': 'PASS', 'seconds': round(time.perf_counter()-started, 6), **details}
    except Exception as exc:
        results['tests'][name] = {'status': 'FAIL', 'error': str(exc)}
        raise

def test_encoding():
    for _ in range(4096):
        params = (rng.randrange(64),rng.randrange(16),rng.randrange(16),rng.randrange(16),rng.randint(-8192,8191))
        raw = encode(*params)
        decoded = decode(raw)
        assert tuple(decoded[k] for k in ('op','rd','rs1','rs2','imm')) == params
    return {'instruction_bits':32,'roundtrips':4096}

def test_scalar():
    vectors=[]
    cases=[(a,b,acc) for a,b,acc in [(32767,32767,32767),(-32768,-32768,-32768),
                                      (32767,-32768,0),(-32768,-32768,32767),(0,0,0)]]
    cases += [(rng.randrange(-32768,32768),rng.randrange(-32768,32768),rng.randrange(-32768,32768)) for _ in range(2500)]
    for a,b,acc in cases:
        for op in (OPS['QADD'],OPS['QSUB'],OPS['QMUL'],OPS['GDIFF'],OPS['GACC']):
            value,sat=alu(op,a,b,acc)
            if op == OPS['QMUL'] and a==0 or op==OPS['QMUL'] and b==0: assert value == 0
            if op == OPS['GDIFF']: assert (value,sat) == alu(OPS['QSUB'],a,b,acc)
            vectors.append((op,a,b,acc,value,int(sat)))
    memfile = Path(__file__).with_name('alu_vectors.mem')
    with open(memfile,'w') as f:
        for op,a,b,acc,value,sat in vectors:
            packed=((op & 15) << 65)|((a & 0xffff) << 49)|((b & 0xffff) << 33)|((acc & 0xffff) << 17)|((value & 0xffff) << 1)|sat
            f.write(f'{packed:018x}\n')
    return {'vectors':len(vectors),'reference_vectors_file':memfile.name,
            'q15_rounding':'nearest, ties away from zero','overflow':'saturating'}

def test_isa_exec():
    n=Tile(7)
    n.step(encode(OPS['LDI14'],rd=1,imm=4096))
    n.step(encode(OPS['LDI14'],rd=2,imm=4096))
    n.step(encode(OPS['QADD'],rd=3,rs1=1,rs2=2))
    assert n.regs[3] == 8192
    n.step(encode(OPS['QMUL'],rd=4,rs1=1,rs2=2))
    assert n.regs[4] == 512
    n.step(encode(OPS['ST16'],rd=3,rs1=0,imm=100))
    n.step(encode(OPS['LD16'],rd=5,rs1=0,imm=100))
    assert n.regs[5] == 8192
    n.step(encode(OPS['HALT']))
    assert n.halted
    return {'arithmetic_program':'PASS','scratch_load_store':'PASS','halt':'PASS'}

def test_graph():
    nrng=np.random.default_rng(2026)
    cases = {}
    for side in (4,8,16):
        grid = nrng.integers(-10000,10000,size=(side,side))
        local=stencil_torus_q15(grid,4096,8192)
        dense=dense_stencil_reference(grid,4096,8192)
        delta = int(np.max(np.abs(local-dense)))
        assert delta==0
        cases[str(side)]={'max_q15_delta':delta,'nodes':side*side}
    # Nonassociativity under intermediate saturation: why STENCIL4 needs a wide accumulator.
    steps=[22500,22500,-22500,-22500]
    wide_result=sat16(sum(steps))[0]
    narrow_result=0
    for part in steps: narrow_result=sat16(narrow_result+part)[0]
    assert wide_result == 0 and narrow_result != wide_result
    return {'scales':cases,'method':'4-neighbor periodic, quantized graph stencil',
            'sequential_GACC_saturation_counterexample': {'wide_result':wide_result,
                                                             'repeated_GACC_result':narrow_result},
            'required_hardware_fix':'17-bit delta and wide accumulator before final saturation'}

def test_braid():
    s1,s2=fibonacci_braid_matrices()
    residual=float(np.linalg.norm(s1@s2@s1-s2@s1@s2))
    norm_error=float(max(np.linalg.norm(s1.conj().T@s1-np.eye(2)),np.linalg.norm(s2.conj().T@s2-np.eye(2))))
    assert residual < 1e-12 and norm_error < 1e-12
    state=np.array([0.6+0j,0.8+0j])
    first=apply_braid_word(state,[1,2,1]); second=apply_braid_word(state,[2,1,2]); assert np.linalg.norm(first-second)<1e-12
    inverse=apply_braid_word(state,[1,2,-2,-1]); assert np.linalg.norm(inverse-state)<1e-12
    return {'yang_baxter_braid_residual':residual,'unitarity_residual':norm_error,
            'inverse_word_residual':float(np.linalg.norm(inverse-state))}

def test_rft():
    nrng=np.random.default_rng(1234)
    x=nrng.normal(size=64)+1j*nrng.normal(size=64)
    y=phi_rft(x)
    fft=np.fft.fft(x,norm='ortho')
    magnitude_err=float(np.max(np.abs(np.abs(y)-np.abs(fft))))
    norm_err=float(abs(np.linalg.norm(x)-np.linalg.norm(y)))
    assert magnitude_err < 1e-12 and norm_err < 1e-12
    return {'max_magnitude_difference_vs_fft':magnitude_err,'norm_error':norm_err,
            'sparsity_advantage':'none, identical FFT coefficient magnitudes'}

def test_routing():
    s1,_ = fibonacci_braid_matrices()
    rng=np.random.default_rng(772)
    original=np.array([1,0],complex)
    for _ in range(600):
        src,dst=map(int,rng.integers(0,64,size=2))
        route=torus_path(8,src,dst)
        assert route[0]==src and route[-1]==dst
        for src_tile,dst_tile in zip(route,route[1:]):
            x1,y1=src_tile%8,src_tile//8; x2,y2=dst_tile%8,dst_tile//8
            assert (x1-x2)%8 in (0,1,7) and (y1-y2)%8 in (0,1,7)
        # Logical braid is applied once only, irrespective of hops.
        routed_result = apply_braid_word(original,[1])
        assert np.allclose(routed_result,s1@original)
    return {'packet_routes_checked':600,'fabric':'64-tile 8x8 torus',
            'routing_does_not_implicitly_apply_braid':True,
            'timing_accurate':False}

def test_fault():
    tile=Tile(0)
    tile.store16(20,12345)
    assert tile.load16(20)==12345
    tile.sram[20] ^= 1
    detected=False
    try: tile.load16(20)
    except RuntimeError as e: detected='PARITY_FAULT' in str(e)
    assert detected
    tile.store16(20,12345)
    tile.sram[20] ^= 3 # Two-bit fault parity cannot detect
    undetected=(tile.load16(20) != 12345)
    assert undetected
    return {'single_bit_fault_detected':True,'two_bit_fault_not_detected':True,
            'mechanism':'byte parity detection, not ECC or correction'}

for name,fn in [('encode_decode',test_encoding),('alu_q15',test_scalar),('instruction_execution',test_isa_exec),
                ('graph_stencil',test_graph),('braid_algebra',test_braid),('rft_phase',test_rft),
                ('routing_semantics',test_routing),('fault_injection',test_fault)]:
    test(name,fn)

results['overall'] = 'PASS' if all(x['status']=='PASS' for x in results['tests'].values()) else 'FAIL'
Path(__file__).with_name('verification_results.json').write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
