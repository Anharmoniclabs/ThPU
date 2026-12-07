# AnharmonicLabs TGPU — ISA / ALU / RTL Research Spec v0.2

## Experimental 32-bit instruction format
- bits 31:26: six-bit opcode
- bits 25:22: destination register
- bits 21:18: source register 1
- bits 17:14: source register 2
- bits 13:0: signed 14-bit immediate
- Sixteen 16-bit signed Q1.15 scalar registers are implemented in the tile RTL for program mode.

## Decode allocation
| Opcode | Name | Scope |
|---|---|---|
| 0x00 | NOP | RTL program sequencer |
| 0x01 | QADD | RTL scalar ALU + program writeback |
| 0x02 | QSUB | RTL scalar ALU + program writeback |
| 0x03 | QMUL | RTL scalar ALU + program writeback |
| 0x04 | GDIFF | RTL scalar ALU + program writeback (subtract) |
| 0x05 | GACC | RTL scalar ALU + program writeback with intermediate Q15 saturation |
| 0x0B | QSHL7 | Saturating signed left shift by seven; restores one Q1.15 product scale |
| 0x0A | LDI14 | RTL program sequencer; sign-extended immediate writeback |
| 0x3F | HALT | RTL program sequencer; retires and completes program |
| 0x12 | STENCIL4 | RTL graph ALU within registered tile |
| 0x18 | RFT8 | Reserved; Python spectral oracle is NOT an RTL RFT core |
| 0x20,0x21 | BRAID1, BRAID2 | Reserved; Python braid algebra is NOT an RTL braid core |
| 0x28,0x29,0x2a | SEND, RECV, BARRIER | Reserved; NoC RTL handles flits but is NOT instruction driven |
| 0x30,0x31 | PARITY_CHECK, TRACE | Reserved; parity implemented in standalone SRAM |


**Program engine:** The registered `tgpu_compute_tile` now has a bounded 256-word instruction store, an in-tile program counter/fetch path, opcode/register/immediate decode, sixteen 16-bit registers, scalar ALU execution, and register writeback. Host ports load instructions and initial register values and read back the final register file. The original pin-driven single-operation interface remains available while the sequencer is idle. Programs execute sequentially; there are no branches, load/store instructions, interrupts, or global scheduling. Unsupported opcodes terminate with an illegal-instruction status.

## Mathematical ALU semantics
- Q1.15 operands are signed 16-bit.
- Add/sub: saturate output to [-32768,32767].
- Multiply: product signed 32-bit; round 15 fractional bits to nearest, ties away from zero; saturate to Q1.15.
- Graph four-edge stencil: neighbor delta is signed 17-bit (no early overflow); each weighted delta is rounded to integer Q1.15 with a 34-bit product; accumulate the four outputs in signed 35-bit before *single final* saturation.
- Router flit: 32 bits, [31:29] destination X, [28:26] destination Y, [25:0] opaque payload. Output port enum 0 local, 1 east, 2 west, 3 south, 4 north. Ties pick east/south.
- SRAM: 2048 × 16 bits (4096 B), sync 1-cycle read, single write; parity detects odd flips in each byte, without correction. Explicit injection port is a test feature.

## Validation and comparison
1. Python reference checks mathematical identities and ALU semantics.
2. Cocotb tests independently check each RTL module via Icarus.
3. Yosys checks elaboration and generic logic consistency (not technology-mapped speed).
4. Gem5 Garnet run is a conventional Mesh_XY baseline, not proof of TGPU routing speed.
5. OpenROAD uses 20ns initial constraint as a target, not an achieved Fmax.

## Explicit gaps
Global hardware scheduler, branch/control-flow unit, general load/store datapath, credit-based full NoC, coherence, braiding physical semantics, actual RFT RTL, SRAM ECC, physical timing, and full-GPU power/area measurements are **not** included. The new single-tile sequencer is not a claim of a complete general-purpose GPU.
