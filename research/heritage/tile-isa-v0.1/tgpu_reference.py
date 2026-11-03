"""AnharmonicLabs TGPU v0.1 -- executable *functional* ISA and mathematical reference.

Not a quantum computer, GPU driver, timing-accurate NoC, or synthesized hardware.
Input formats: Q1.15 signed 16-bit registers; 32-bit experimental instructions.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import deque
import math
import numpy as np

# Instructions are an original experimental encoding, *not* RISC-V encodings.
OPS = {
    'NOP': 0x00, 'QADD': 0x01, 'QSUB': 0x02, 'QMUL': 0x03,
    'GDIFF': 0x04, 'GACC': 0x05, 'GSTEPW':0x06, 'GCOMMIT':0x07,
    'LD16': 0x08, 'ST16': 0x09, 'LDI14': 0x0A,
    'EDGE_READ': 0x10, 'EDGE_WRITE': 0x11, 'STENCIL4': 0x12,
    'RFT8': 0x18, 'PHASE': 0x19,
    'BRAID1': 0x20, 'BRAID2': 0x21,
    'SEND': 0x28, 'RECV': 0x29, 'BARRIER': 0x2A,
    'PARITY_CHECK': 0x30, 'TRACE': 0x31,
    'HALT': 0x3F,
}
ALU_OPS = {OPS[n] for n in ('QADD','QSUB','QMUL','GDIFF','GACC')}
QMIN, QMAX, QONE = -32768, 32767, 32768


def sign14(value: int) -> int:
    value &= 0x3FFF
    return value - 0x4000 if value & 0x2000 else value


def encode(op: int, rd=0, rs1=0, rs2=0, imm=0) -> int:
    if not (0 <= op < 64 and 0 <= rd < 16 and 0 <= rs1 < 16 and 0 <= rs2 < 16 and -8192 <= imm <= 8191):
        raise ValueError('operand does not fit proposed TGPU encoding')
    return (op << 26) | (rd << 22) | (rs1 << 18) | (rs2 << 14) | (imm & 0x3FFF)


def decode(word: int) -> dict:
    word &= 0xFFFFFFFF
    return {'op': (word >> 26) & 63, 'rd': (word >> 22) & 15,
            'rs1': (word >> 18) & 15, 'rs2': (word >> 14) & 15,
            'imm': sign14(word)}


def sat16(value: int) -> tuple[int, bool]:
    return max(QMIN, min(QMAX, int(value))), value < QMIN or value > QMAX


def qmul(a: int, b: int) -> tuple[int, bool]:
    """Q1.15 signed multiplication, nearest with half-away-from-zero ties, saturation."""
    p = int(a) * int(b)
    rounded_mag = (abs(p) + (1 << 14)) >> 15
    rounded = rounded_mag if p >= 0 else -rounded_mag
    return sat16(rounded)


def alu(op: int, a: int, b: int, acc: int = 0) -> tuple[int, bool]:
    for x in (a, b, acc):
        if not (QMIN <= x <= QMAX):
            raise ValueError('Q1.15 register outside signed 16-bit range')
    if op == OPS['QADD']:
        return sat16(a + b)
    if op in (OPS['QSUB'], OPS['GDIFF']):
        return sat16(a - b)
    if op == OPS['QMUL']:
        return qmul(a, b)
    if op == OPS['GACC']:
        mul, sm = qmul(a, b)
        val, sa = sat16(acc + mul)
        return val, bool(sm or sa)
    raise ValueError(f'unsupported scalar ALU op {op}')


@dataclass
class Tile:
    """Virtual tile. Memory parity detects odd-bit faults; it does NOT correct errors."""
    tile_id: int
    def __post_init__(self):
        self.regs = [0] * 16
        self.sram = bytearray(4096)
        self.parity = bytearray(4096)
        self.halted = False
        self.saturation_flag = False

    @staticmethod
    def bit_parity(byte: int) -> int:
        return int(byte).bit_count() & 1

    def store16(self, byte_addr: int, value: int):
        if not (0 <= byte_addr <= 4094 and byte_addr % 2 == 0):
            raise ValueError('invalid aligned scratchpad store')
        packed = int(value) & 0xffff
        for i, byte in enumerate((packed & 255, packed >> 8)):
            self.sram[byte_addr+i] = byte
            self.parity[byte_addr+i] = self.bit_parity(byte)

    def load16(self, byte_addr: int) -> int:
        if not (0 <= byte_addr <= 4094 and byte_addr % 2 == 0):
            raise ValueError('invalid aligned scratchpad load')
        for i in range(2):
            if self.parity[byte_addr+i] != self.bit_parity(self.sram[byte_addr+i]):
                raise RuntimeError('PARITY_FAULT: memory data corruption detected')
        v = self.sram[byte_addr] | (self.sram[byte_addr + 1] << 8)
        return v if v < 32768 else v - 65536

    def step(self, word: int):
        dec = decode(word)
        op, rd, rs1, rs2, imm = (dec[k] for k in ('op','rd','rs1','rs2','imm'))
        if self.halted:
            raise RuntimeError('HALTED')
        if op in ALU_OPS:
            result, flag = alu(op, self.regs[rs1], self.regs[rs2], self.regs[rd])
            self.regs[rd], self.saturation_flag = result, flag
        elif op == OPS['LDI14']:
            self.regs[rd] = imm
        elif op == OPS['LD16']:
            self.regs[rd] = self.load16(self.regs[rs1] + imm)
        elif op == OPS['ST16']:
            self.store16(self.regs[rs1] + imm, self.regs[rd])
        elif op == OPS['PARITY_CHECK']:
            self.regs[rd] = self.load16(self.regs[rs1] + imm)
        elif op == OPS['NOP']:
            pass
        elif op == OPS['HALT']:
            self.halted = True
        else:
            raise NotImplementedError(f'opcode 0x{op:02x} is reserved for future functional unit / NoC integration')


def torus_path(width: int, src: int, dst: int) -> list[int]:
    """Deterministic wrap-around X then Y routing; excludes congestion and arbitration."""
    n = width * width
    if not (0 <= src < n and 0 <= dst < n):
        raise ValueError('out-of-range node')
    x, y = src % width, src // width
    dx, dy = dst % width, dst // width
    path = [src]
    for axis, target in (('x',dx), ('y',dy)):
        current = x if axis == 'x' else y
        forward = (target - current) % width
        backward = (current - target) % width
        step = 1 if forward <= backward else -1
        for _ in range(min(forward, backward)):
            if axis == 'x': x = (x + step) % width
            else: y = (y + step) % width
            path.append(y * width + x)
    assert path[-1] == dst
    return path


def stencil_torus_q15(grid: np.ndarray, horiz_w: int, vert_w: int) -> np.ndarray:
    """4-neighbor periodic weighted Laplacian; each edge is counted at both ends."""
    v = np.asarray(grid, dtype=np.int64)
    if v.ndim != 2 or v.shape[0] != v.shape[1]:
        raise ValueError('expected square grid')
    h = v.shape[0]
    out = np.zeros_like(v)
    for row in range(h):
        for col in range(h):
            acc = 0
            for rr, cc, weight in ((row,(col+1)%h,horiz_w),(row,(col-1)%h,horiz_w),
                                    ((row+1)%h,col,vert_w),((row-1)%h,col,vert_w)):
                d, _ = sat16(int(v[row,col] - v[rr,cc]))
                val, _ = qmul(weight, d)
                acc += val
            out[row,col] = sat16(acc)[0]
    return out


def dense_stencil_reference(grid: np.ndarray, horiz_w: int, vert_w: int) -> np.ndarray:
    """Independent dense graph adjacency baseline, with the same per-edge Q15 quantization."""
    n = grid.shape[0]
    weights = [[[] for _ in range(n*n)] for __ in range(n*n)]
    for r in range(n):
        for c in range(n):
            i = r*n+c
            for rr,cc,w in ((r,(c+1)%n,horiz_w),(r,(c-1)%n,horiz_w),
                            ((r+1)%n,c,vert_w),((r-1)%n,c,vert_w)):
                weights[i][rr*n+cc].append(w)
    flattened = grid.reshape(-1)
    output = []
    for i in range(n*n):
        total = 0
        for j in range(n*n):
            for w in weights[i][j]:
                d, _ = sat16(int(flattened[i]) - int(flattened[j]))
                total += qmul(w,d)[0]
        output.append(sat16(total)[0])
    return np.array(output, dtype=np.int64).reshape((n,n))


def phi_rft(x: np.ndarray, beta: float = 0.37, sigma: float = 0.23) -> np.ndarray:
    """Unitary phase-modulated FFT variant; not a sparsity-improving transform."""
    x = np.asarray(x, dtype=np.complex128)
    k = np.arange(x.size)
    golden_ratio = (1 + np.sqrt(5))/2
    chirp = np.exp(1j * np.pi * sigma * k*k/x.size)
    golden_phase = np.exp(2j*np.pi * beta * np.mod(k/golden_ratio,1))
    return golden_phase * chirp * np.fft.fft(x, norm='ortho')


def fibonacci_braid_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Established 2D Fibonacci fusion-sector braid representation (not physical anyons)."""
    phi = (1 + math.sqrt(5))/2
    F = np.array([[1/phi, math.sqrt(1/phi)], [math.sqrt(1/phi), -1/phi]], dtype=complex)
    R = np.diag(np.exp(1j * np.array([-4*math.pi/5,3*math.pi/5])))
    return R, F@R@F


def apply_braid_word(psi: np.ndarray, word: list[int]) -> np.ndarray:
    s1,s2 = fibonacci_braid_matrices()
    matrices = {1:s1, 2:s2, -1:s1.conj().T, -2:s2.conj().T}
    psi = np.asarray(psi, dtype=np.complex128)
    for generator in word:
        psi = matrices[generator] @ psi
    return psi
