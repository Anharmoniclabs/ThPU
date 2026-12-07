import random
import cocotb
from cocotb.triggers import Timer
from tgpu_reference import OPS,alu
def s(h):
    n=int(h.value)
    return n-65536 if n&0x8000 else n
@cocotb.test()
async def q15_crosscheck(dut):
    rng=random.Random(70821)
    cases=[(0,0,0),(32767,32767,32767),(-32768,-32768,-32768)]
    cases += [(rng.randrange(-32768,32768),rng.randrange(-32768,32768),
               rng.randrange(-32768,32768)) for _ in range(1000)]
    for a,b,acc in cases:
        for name in ('QADD','QSUB','QMUL','GDIFF','GACC','QSHL9'):
            dut.op.value=OPS[name];dut.a.value=a&65535
            dut.b.value=b&65535;dut.acc.value=acc&65535
            await Timer(1,unit='ns')
            expected,flag=alu(OPS[name],a,b,acc)
            assert s(dut.result)==expected,(name,a,b,acc,expected,s(dut.result))
            assert int(dut.saturation.value)==int(flag)
            assert int(dut.illegal_op.value)==0
    dut.op.value=15
    await Timer(1,unit='ns')
    assert int(dut.illegal_op.value)==1
