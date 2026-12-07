# AnharmonicLabs Topological GPU native host API v2

## What the runtime implements

The source of truth is the existing tgpu_compute_tile SystemVerilog. host/rtl_jit.py calls Verilator only when the generated library does not match the local RTL and host ABI fingerprints; the native C++ library exposes a fixed C ABI. This is on-demand model compilation (JIT-style), not an instruction-level LLVM JIT. The host API revision adds an RTL-resident 256-word program store, fetch/decode sequencing, a 16 x 16-bit register file, scalar writeback, and a bounded program-run C entry point. The original wire ABI remains `anharmoniclabs.tgpu.host.1`; the additive program interface is identified separately as `anharmoniclabs.tgpu.program.1`.

## Mapping from RTL pins to functions

| RTL port | Python/C API | Note |
| --- | --- | --- |
| clk and rst_n | TgpuTile.step and TgpuTile.reset | Each step evaluates a rising edge and returns to low clock |
| valid | WireInputs.valid | Idle cycles clear out_valid; registered result holds |
| instruction[31:0] | WireInputs.instruction | 32-bit word; upper SIX bits select opcode |
| a, b, acc | WireInputs.a, b, acc | Signed Q1.15 operands |
| north/south/east/west | Same-named WireInputs fields | Graph neighbor values |
| wn/ws/we/ww | Same-named WireInputs fields | Graph weights |
| result, saturation, illegal, out_valid | TileOutput fields | Registered results from actual Verilated RTL |

ABI input structure: 28 bytes (32-bit instruction, eleven signed 16-bit operands, 8-bit valid and padding). ABI output: 16 bytes (16-bit result, 8-bit flags and padding, 64-bit cycle index). The native library uses compile-time layout assertions; the Python wrapper validates input ranges.

## Run from a Codespace

    cd /workspaces/ThPU/hardware/topogpu
    make setup
    make host
    make demo
    make wasm

Example Python API:

    from host.driver import TgpuTile, WireInputs
    from tgpu_reference import encode, OPS
    with TgpuTile() as tile:
        print(tile.step(WireInputs(instruction=encode(OPS['QADD']), a=8192, b=4096)))
        print(tile.graph_step([8192,0,0,0,0,8192,8192,8192,8192]))

graph_step unpacks nine values from an ordered buffer to the nine RTL ports. A contiguous numpy int16 array is accepted, but this is not zero-copy DMA or direct SRAM. The v2 program interface implements instruction fetch, decode, a 16-register scalar Q1.15 file, host register initialization/readback, and bounded sequential execution. It is a single-tile sequencer: no branch unit, interrupt system, global scheduler, or multi-tile program dispatch is claimed.

## Meaning of simulated cycles

Each TgpuTile.step drives pins while the clock is low, evaluates combinational logic, raises the clock, evaluates RTL registers, snapshots outputs, then returns the clock to low. The cycle field counts rising edges, NOT wall-clock time or an achieved silicon frequency. TgpuFabric clocks independent tile models with a host graph descriptor. Inter-tile NoC handshakes and timing are not implemented; routes are functional.

## Separate WebAssembly reference

make wasm uses Clang to compile host/wasm/tgpu_wasm_ref.c into a standalone portable .wasm mathematical reference with exported tgpu_wasm_eval. Its return word holds signed result bits [15:0], saturation bit 16 and illegal bit 17. The Node suite checks independently computed Q1.15 results and flags. Wasm is combinational and not generated from the RTL.

## Verification gates

make reference: math and ISA checks. make cocotb: simulator-backed RTL. make lint: strict width diagnostics. make synth: Yosys generic synthesis. make host: Verilator native shared library and cycle/semantic checks. make wasm: pure integer Wasm reference verified independently using Node.

Neither a fast software model nor a Wasm build establishes quantum speedup, GPU replacement, physical timing, or superior performance.

## High-throughput host batching

TgpuTile.step_many takes a sequence of WireInputs and invokes tgpu_step_batch through one C ABI boundary. Each element still produces one **sequential** rising edge; output includes per-element cycle index. Full input range-checking happens before any input executes. Batching reduces Python FFI cost, not combinational RTL work or logical cycle count.

Use make bench-host to measure single-step Python calls versus batched native calls on the same workload and verify bit-for-bit output equality. This is a host API overhead benchmark, never a comparison to CUDA or a physical GPU.

## Program API v1 (host API revision 2)

The existing pin-driven `tgpu_step` and `tgpu_step_batch` interfaces remain available. New `tgpu_run_program` (identified by `tgpu_program_abi_version`) loads 1..256 32-bit instructions, initializes sixteen signed Q1.15 registers, starts the in-RTL program counter, and returns all sixteen registers after completion.

Instruction format:
- `[31:26]`: opcode
- `[25:22]`: destination register
- `[21:18]`: source register 1
- `[17:14]`: source register 2
- `[13:0]`: signed immediate

Program execution currently supports NOP (0x00), QADD (0x01), QSUB (0x02), QMUL (0x03), GDIFF (0x04), GACC (0x05), LDI14 (0x0A), QSHL7 (0x0B), and HALT (0x3F). Each fetched instruction retires in one registered tile clock. Unsupported opcodes terminate with an illegal-instruction status. Program size is bounded at 256 words and host execution is bounded by a caller-supplied maximum step count.

Status values: 0=normal end-of-buffer, 1=HALT, 2=illegal opcode, 3=invalid program length. This is a small in-tile scalar processor, not a complete general-purpose CPU: no branches, loads/stores, interrupts, privilege model, cache hierarchy, or OS are implemented.
