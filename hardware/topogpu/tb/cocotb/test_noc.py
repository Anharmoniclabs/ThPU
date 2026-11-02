import random
import cocotb
from cocotb.triggers import Timer
async def tick(d):
    d.clk.value=0
    await Timer(2,unit='ns')
    d.clk.value=1
    await Timer(2,unit='ns')
    d.clk.value=0
    await Timer(1,unit='ns')
def route(x,y):
    dx=(x-0)%8;dy=(y-0)%8
    return (1 if dx<=4 else 2) if x!=0 else ((3 if dy<=4 else 4) if y!=0 else 0)
@cocotb.test()
async def handshake_and_backpressure(d):
    d.clk.value=0;d.rst_n.value=0;d.in_valid.value=0;d.in_flit.value=0
    d.out_ready.value=0
    await tick(d);d.rst_n.value=1;await tick(d)
    rng=random.Random(1056)
    for _ in range(140):
        x,y=rng.randrange(8),rng.randrange(8)
        word=(x<<29)|(y<<26)|rng.randrange(1<<26)
        p=route(x,y)
        d.in_flit.value=word;d.in_valid.value=1;d.out_ready.value=0
        await Timer(1,unit='ns')
        assert int(d.in_ready.value)==1
        await tick(d);d.in_valid.value=0
        for _ in range(rng.randrange(1,5)):
            await Timer(1,unit='ns')
            assert int(d.out_valid.value)==1<<p
            assert int(d.in_ready.value)==0
            assert (int(d.out_flits.value)>>(p*32))&0xffffffff==word
            await tick(d)
        d.out_ready.value=1<<p
        await tick(d);await Timer(1,unit='ns')
        assert int(d.out_valid.value)==0
