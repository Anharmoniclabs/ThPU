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
@cocotb.test()
async def byte_parity_and_faults(d):
    for name in ('clk','wr_en','rd_en','inject_en','wr_addr','rd_addr',
                 'inject_addr','wr_data','inject_mask'):getattr(d,name).value=0
    d.rst_n.value=0;await tick(d);d.rst_n.value=1
    rng=random.Random(987)
    cases=[(0,0),(2047,65535)]+[(rng.randrange(2048),rng.randrange(65536)) for _ in range(120)]
    for addr,val in cases:
        d.wr_en.value=1;d.wr_addr.value=addr;d.wr_data.value=val
        await tick(d)
        d.wr_en.value=0;d.rd_en.value=1;d.rd_addr.value=addr
        await tick(d)
        assert int(d.rd_valid.value)==1
        assert int(d.rd_data.value)==val
        assert int(d.parity_fault.value)==0
        d.rd_en.value=0
    # Restore address 2047 before injection: randomized cases might hit it.
    d.wr_en.value=1;d.wr_addr.value=2047;d.wr_data.value=0xA515
    await tick(d);d.wr_en.value=0
    d.inject_en.value=1;d.inject_addr.value=2047;d.inject_mask.value=1
    await tick(d);d.inject_en.value=0
    d.rd_en.value=1;d.rd_addr.value=2047
    await tick(d)
    assert int(d.parity_fault.value)==1
