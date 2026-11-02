import cocotb
from cocotb.triggers import Timer
from tgpu_reference import OPS,encode,graph_accum
async def tick(d):
    d.clk.value=0
    await Timer(2,unit='ns')
    d.clk.value=1
    await Timer(2,unit='ns')
    d.clk.value=0
    await Timer(1,unit='ns')
def s(h):
    n=int(h.value)
    return n-65536 if n&32768 else n
@cocotb.test()
async def registered_alu_graph_and_trap(d):
    d.clk.value=0;d.rst_n.value=0;d.valid.value=0;d.instruction.value=0
    for name in ('a','b','acc','north','south','east','west','wn','ws','we','ww'):
        getattr(d,name).value=0
    await tick(d);d.rst_n.value=1;d.valid.value=1
    d.a.value=4000;d.b.value=5000;d.acc.value=100
    d.instruction.value=encode(OPS['QADD'])
    await tick(d)
    assert int(d.out_valid.value)==1 and s(d.result)==9000 and int(d.illegal.value)==0
    d.a.value=30000
    neighbors=[1000,2000,3000,4000];weights=[5000,6000,7000,8000]
    for n,v in zip(('north','south','east','west','wn','ws','we','ww'),neighbors+weights):
        getattr(d,n).value=v
    d.instruction.value=encode(OPS['STENCIL4'])
    await tick(d)
    assert s(d.result)==graph_accum(30000,neighbors,weights)[0]
    d.instruction.value=encode(OPS['BRAID1'])
    await tick(d)
    assert int(d.illegal.value)==1
    d.valid.value=0;await tick(d)
    assert int(d.out_valid.value)==0
