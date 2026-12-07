"""Typed Python API for a Verilator-generated AnharmonicLabs TGPU compute tile.

The native bridge advances the *actual sequential RTL* one rising edge per call.
It does not simulate physical timing, global memory, or an entire 64-tile NoC.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .rtl_jit import build_native

_SIGNED_PINS = ("a", "b", "acc", "north", "south", "east", "west", "wn", "ws", "we", "ww")


class _Input(C.Structure):
    _fields_ = [("instruction", C.c_uint32)] + [
        (name, C.c_int16) for name in _SIGNED_PINS
    ] + [("valid", C.c_uint8), ("reserved", C.c_uint8)]


class _Output(C.Structure):
    _fields_ = [
        ("result", C.c_int16),
        ("out_valid", C.c_uint8),
        ("saturation", C.c_uint8),
        ("illegal", C.c_uint8),
        ("reserved", C.c_uint8 * 3),
        ("cycle", C.c_uint64),
    ]


assert C.sizeof(_Input) == 28, C.sizeof(_Input)
assert C.sizeof(_Output) == 16, C.sizeof(_Output)


@dataclass(frozen=True)
class WireInputs:
    instruction: int = 0
    a: int = 0
    b: int = 0
    acc: int = 0
    north: int = 0
    south: int = 0
    east: int = 0
    west: int = 0
    wn: int = 0
    ws: int = 0
    we: int = 0
    ww: int = 0
    valid: int = 1


@dataclass(frozen=True)
class ProgramResult:
    registers: tuple[int, ...]
    steps: int
    status: int  # 0=completed, 1=HALT, 2=illegal opcode, 3=invalid length


@dataclass(frozen=True)
class TileOutput:
    result: int
    out_valid: bool
    saturation: bool
    illegal: bool
    cycle: int


def _validate(wires: WireInputs) -> _Input:
    if not isinstance(wires, WireInputs):
        raise TypeError("step requires a WireInputs instance")
    if not 0 <= wires.instruction <= 0xFFFFFFFF:
        raise ValueError("instruction must be a 32-bit unsigned word")
    if wires.valid not in (0, 1):
        raise ValueError("valid must be 0 or 1")
    for name in _SIGNED_PINS:
        value = getattr(wires, name)
        if not isinstance(value, int) or not -32768 <= value <= 32767:
            raise ValueError(f"{name} must be a signed Q1.15 16-bit integer")
    return _Input(
        wires.instruction, *(getattr(wires, name) for name in _SIGNED_PINS),
        wires.valid, 0
    )


class TgpuTile:
    def __init__(self, *, library: str | Path | None = None):
        path = Path(library) if library is not None else build_native()
        self.library_path = path.resolve()
        self._lib = C.CDLL(str(self.library_path))
        self._lib.tgpu_create.argtypes = []
        self._lib.tgpu_create.restype = C.c_void_p
        self._lib.tgpu_destroy.argtypes = [C.c_void_p]
        self._lib.tgpu_destroy.restype = None
        self._lib.tgpu_reset.argtypes = [C.c_void_p]
        self._lib.tgpu_reset.restype = C.c_int
        self._lib.tgpu_step.argtypes = [
            C.c_void_p, C.POINTER(_Input), C.POINTER(_Output)
        ]
        self._lib.tgpu_step.restype = C.c_int
        self._lib.tgpu_step_batch.argtypes = [
            C.c_void_p, C.POINTER(_Input), C.POINTER(_Output), C.c_uint32
        ]
        self._lib.tgpu_step_batch.restype = C.c_int
        self._lib.tgpu_abi_version.argtypes = []
        self._lib.tgpu_abi_version.restype = C.c_char_p
        self._lib.tgpu_program_abi_version.argtypes = []
        self._lib.tgpu_program_abi_version.restype = C.c_char_p
        self._lib.tgpu_run_program.argtypes = [
            C.c_void_p, C.POINTER(C.c_uint32), C.c_uint32,
            C.POINTER(C.c_int16), C.POINTER(C.c_int16),
            C.c_uint32, C.POINTER(C.c_uint32), C.POINTER(C.c_uint8)
        ]
        self._lib.tgpu_run_program.restype = C.c_int
        version = self._lib.tgpu_abi_version().decode("ascii")
        if version != "anharmoniclabs.tgpu.host.1":
            raise RuntimeError("Incompatible TGPU wire ABI: " + version)
        program_version = self._lib.tgpu_program_abi_version().decode("ascii")
        if program_version != "anharmoniclabs.tgpu.program.1":
            raise RuntimeError("Incompatible TGPU program ABI: " + program_version)
        self._handle = self._lib.tgpu_create()
        if not self._handle:
            raise RuntimeError("Failed to create Verilated TGPU tile")

    def reset(self) -> None:
        self._ensure_open()
        if self._lib.tgpu_reset(self._handle):
            raise RuntimeError("tgpu_reset failed")

    def step(self, wires: WireInputs) -> TileOutput:
        self._ensure_open()
        inp = _validate(wires)
        out = _Output()
        if self._lib.tgpu_step(self._handle, C.byref(inp), C.byref(out)):
            raise RuntimeError("tgpu_step failed")
        return TileOutput(out.result, bool(out.out_valid),
                          bool(out.saturation), bool(out.illegal),
                          int(out.cycle))

    def step_many(self, commands: Sequence[WireInputs]) -> list[TileOutput]:
        """Run sequential RTL rising edges with one native C ABI call.

        This cuts Python FFI overhead but does not parallelize clock cycles.
        Validate all commands before execution, preventing partial side effects.
        """
        self._ensure_open()
        count = len(commands)
        if not count:
            return []
        if count > 1000000:
            raise ValueError("Maximum 1,000,000 operations per batch")
        validated = [_validate(command) for command in commands]
        input_buffer = (_Input * count)(*validated)
        output_buffer = (_Output * count)()
        status = self._lib.tgpu_step_batch(
            self._handle, input_buffer, output_buffer, count
        )
        if status:
            raise RuntimeError("tgpu_step_batch failed")
        return [
            TileOutput(value.result, bool(value.out_valid),
                       bool(value.saturation), bool(value.illegal),
                       int(value.cycle))
            for value in output_buffer
        ]

    def run_program(self, instructions: Sequence[int], *,
                    initial_registers: Sequence[int] | None = None,
                    max_steps: int = 10000) -> ProgramResult:
        """Fetch/decode/execute a bounded program in the RTL tile's 16-register file."""
        self._ensure_open()
        words = list(instructions)
        if not 1 <= len(words) <= 256:
            raise ValueError("program must contain 1..256 32-bit instructions")
        if any(not isinstance(word, int) or not 0 <= word <= 0xFFFFFFFF for word in words):
            raise ValueError("each instruction must be a 32-bit unsigned word")
        if not 1 <= max_steps <= 1000000:
            raise ValueError("max_steps must be 1..1000000")
        regs = list(initial_registers) if initial_registers is not None else [0] * 16
        if len(regs) != 16 or any(not isinstance(v, int) or not -32768 <= v <= 32767 for v in regs):
            raise ValueError("initial_registers must contain sixteen signed Q1.15 values")
        code = (C.c_uint32 * len(words))(*words)
        initial = (C.c_int16 * 16)(*regs)
        output = (C.c_int16 * 16)()
        steps = C.c_uint32(0)
        status = C.c_uint8(0)
        rc = self._lib.tgpu_run_program(
            self._handle, code, len(words), initial, output,
            max_steps, C.byref(steps), C.byref(status)
        )
        if rc == -3:
            raise TimeoutError("TopoGPU program exceeded max_steps")
        if rc:
            raise RuntimeError(f"tgpu_run_program failed with status {rc}")
        return ProgramResult(tuple(int(v) for v in output), int(steps.value), int(status.value))

    def graph_step(self, flat_q15: Sequence[int], *,
                   opcode: int = 0x12) -> TileOutput:
        """Map 9 Q1.15 values directly to the graph input pins.

        Order: center, north, south, east, west, wn, ws, we, ww.
        Inputs are read as scalars, not zero-copy mapped into RTL SRAM.
        """
        if len(flat_q15) != 9:
            raise ValueError("A four-neighbor stencil requires 9 values")
        v = [int(value) for value in flat_q15]
        return self.step(WireInputs(
            instruction=opcode << 26,
            a=v[0], north=v[1], south=v[2], east=v[3], west=v[4],
            wn=v[5], ws=v[6], we=v[7], ww=v[8]
        ))

    def _ensure_open(self):
        if not self._handle:
            raise RuntimeError("Tile has been closed")

    def close(self):
        if self._handle:
            self._lib.tgpu_destroy(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_handle", None):
            self.close()
