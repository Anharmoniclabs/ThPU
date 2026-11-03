# AnharmonicLabs Topological GPU v0.1

Early research artifacts for a *proposed* topology-aware processing architecture.

- `TGPU_ISA_RTL_ALU_SPEC_v0_1.md`: the architectural proposal and integration matrix.
- `tgpu_reference.py`: executable 32-bit instruction encoding, Q1.15 ALU, tile memory, 8x8 torus routing, graph stencil, phase RFT, and Fibonacci braid references.
- `verify_tgpu.py`: Python functional tests and generation of bit-for-bit RTL test vectors.
- `rtl/tgpu_alu.sv`: combinational Q1.15 arithmetic RTL (proposed, **not synthesized**).
- `rtl/tgpu_decoder.sv`: standalone 32-bit instruction decoder (proposed, **not synthesized**).
- `tb/tb_tgpu_alu.sv`: SystemVerilog regression consuming `alu_vectors.mem` (**not run here** because Icarus/Verilator is unavailable).
- `verification_results.json`: recorded reference-test measurements from this environment.
- `alu_vectors.mem`: 12,525 reference vectors for later HDL simulation.

## Run reference verification

```bash
python -m pip install numpy
python verify_tgpu.py
```

## Run RTL verification with Icarus Verilog (external environment)

```bash
iverilog -g2012 -s tb_tgpu_alu -o tgpu_sim rtl/tgpu_alu.sv tb/tb_tgpu_alu.sv
vvp tgpu_sim
```

## Proven / not proven

- Python functional tests ran successfully, including graph stencil, braid algebra, phase RFT, ISA encoding, and parity detection.
- The RTL has **not** been compiled, simulated, synthesized, timing-closed, or verified on an FPGA.
- The simulator is not cycle-accurate and does not model full NoC contention, power, or real fault probabilities.
- The quantum-inspired braid representation is a **classical numerical model** and does not imply physical topological quantum computation or quantum speedups.
- No novelty, speedup, PPA or portability claim is established by this prototype.
