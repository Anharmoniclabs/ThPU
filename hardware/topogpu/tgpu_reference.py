"""AnharmonicLabs TGPU executable mathematical ISA reference; not a physical GPU."""
from __future__ import annotations
import math
import numpy as np
OPS={'NOP':0,'QADD':1,'QSUB':2,'QMUL':3,'GDIFF':4,'GACC':5,'QSHL9':0x0b,
     'STENCIL4':0x12,'RFT8':0x18,'BRAID1':0x20,'BRAID2':0x21,'HALT':0x3f}

def sat16(x:int)->tuple[int,bool]:
    return max(-32768,min(32767,int(x))), not(-32768<=x<=32767)

def qmul(a:int,b:int)->tuple[int,bool]:
    product=int(a)*int(b)
    rounded=((abs(product)+16384)>>15)*(1 if product>=0 else -1)
    return sat16(rounded)

def alu(op:int,a:int,b:int,acc:int=0)->tuple[int,bool]:
    if op==OPS['QADD']: return sat16(a+b)
    if op in (OPS['QSUB'],OPS['GDIFF']): return sat16(a-b)
    if op==OPS['QMUL']: return qmul(a,b)
    if op==OPS['GACC']:
        v,flag=qmul(a,b)
        out,overflow=sat16(acc+v)
        return out,flag or overflow
    if op==OPS['QSHL9']: return sat16(int(a)<<7)
    raise ValueError('Illegal scalar ALU opcode')

def qmul_diff_wide(d:int,w:int)->int:
    p=int(d)*int(w)
    return ((abs(p)+16384)>>15)*(1 if p>=0 else -1)

def graph_accum(center:int,neighbors:list[int],weights:list[int])->tuple[int,bool]:
    assert len(neighbors)==len(weights)==4
    return sat16(sum(qmul_diff_wide(center-neighbor,w)
                     for neighbor,w in zip(neighbors,weights)))

def encode(op:int,rd:int=0,rs1:int=0,rs2:int=0,imm:int=0)->int:
    if not(0<=op<64 and all(0<=r<16 for r in (rd,rs1,rs2))
           and -8192<=imm<=8191): raise ValueError('ISA operand out of range')
    return op<<26|rd<<22|rs1<<18|rs2<<14|(imm&0x3fff)

def decode(word:int)->tuple[int,int,int,int,int]:
    immediate=word&0x3fff
    if immediate&0x2000: immediate-=0x4000
    return (word>>26&63,word>>22&15,word>>18&15,word>>14&15,immediate)

def route_torus(src:int,dst:int,n:int=8)->list[int]:
    x,y=src%n,src//n;dx,dy=dst%n,dst//n;path=[src]
    for axis,target in (('x',dx),('y',dy)):
        cur=x if axis=='x' else y
        fwd=(target-cur)%n;back=(cur-target)%n
        step=1 if fwd<=back else -1
        for _ in range(min(fwd,back)):
            if axis=='x':x=(x+step)%n
            else:y=(y+step)%n
            path.append(y*n+x)
    return path

def phi_rft(x,beta=0.37,sigma=0.23):
    x=np.asarray(x,dtype=np.complex128);k=np.arange(x.size)
    golden=(1+np.sqrt(5))/2
    phase=np.exp(1j*np.pi*sigma*k*k/x.size+2j*np.pi*beta*np.mod(k/golden,1))
    return phase*np.fft.fft(x,norm='ortho')

def fibonacci_braids():
    phi=(1+math.sqrt(5))/2
    F=np.array([[1/phi,math.sqrt(1/phi)],[math.sqrt(1/phi),-1/phi]],complex)
    R=np.diag(np.exp(1j*np.array([-4*math.pi/5,3*math.pi/5])))
    return R,F@R@F

class Scratchpad:
    """4096 bytes, per-byte parity detection only (not ECC)."""
    def __init__(self):
        self.data=bytearray(4096);self.parity=bytearray(4096)
    def write(self,addr,value):
        assert 0<=addr<=4094 and addr%2==0
        for i in range(2):
            b=(value>>(8*i))&255
            self.data[addr+i]=b;self.parity[addr+i]=b.bit_count()&1
    def read(self,addr):
        assert 0<=addr<=4094 and addr%2==0
        for i in range(2):
            if (self.data[addr+i].bit_count()&1)!=self.parity[addr+i]:
                raise RuntimeError('PARITY_FAULT')
        val=self.data[addr]|self.data[addr+1]<<8
        return val-65536 if val&32768 else val
