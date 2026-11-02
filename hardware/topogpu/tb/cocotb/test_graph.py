import random
import cocotb
from cocotb.triggers import Timer
from tgpu_reference import graph_accum
def s(h):
    n=int(h.value)
    return n-65536 if n&0x8000 else n
@cocotb.test()
async def wide_graph_crosscheck(dut):
    rng=random.Random(14017)
    boundary_cases=[
        [32767, -32768,-32768,-32768,-32768, 32767,32767,32767,32767],
        [-32768, 32767,32767,32767,32767, -32768,-32768,-32768,-32768],
        [32767, 32767,-32768,32767,-32768, -32768,32767,-32768,32767],
        [0, -32768,32767,-32768,32767, -32768,32767,32767,-32768],
    ]
    random_cases=[[rng.randrange(-32768,32768) for _ in range(9)] for _ in range(1200)]
    for vals in boundary_cases+random_cases:
        center,*rest=vals
        ns=rest[:4];ws=rest[4:]
        for name,val in zip(('center','north','south','east','west','wn','ws','we','ww'),vals):
            getattr(dut,name).value=val&65535
        await Timer(1,unit='ns')
        result,overflow=graph_accum(center,ns,ws)
        assert s(dut.result)==result,(vals,result,s(dut.result))
        assert int(dut.saturation.value)==int(overflow)
