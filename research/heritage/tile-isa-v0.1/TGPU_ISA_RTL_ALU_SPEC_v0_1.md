# AnharmonicLabs TGPU — ISA, RTL, ALU & NoC Specification v0.1

**Date:** 2026-11-02  
**Status:** Experimental technical design; Python reference verified, RTL not yet simulated or synthesized.  
**Lab:** AnharmonicLabs. Former laboratory branding in historic documents is legacy-only.

## 1. Purpose, evidence, and boundaries

TGPU is a proposed hybrid architecture using (A) a spatial/graph execution model, (B) a physically routed packet network, and (C) operator-based spectral and algebraic units. The three are separately specified. **Packets crossing network links never implicitly apply braid operators.** Such a coupling would make a result dependent on routing congestion.

**Source A (NASA, Wyrwas 2018):** *Body of Knowledge for Graphics Processing Units*, NEPP-BOK-2018, pp. 7–9 (pipelines, parallelism, memory coherence); pp. 10–11 (packaging and HBM); pp. 12–19 (fault containment, test vectors, observation); pp. 20–22 (cross-platform math/logic and neural network workloads). This is background on GPU construction and verification, **not a topological ISA or RTL specification**.

**Source B (RFTPU, 2025):** *RFTPU Technical Specification v2*, §§4–7: 8×8 proposed tile fabric, 4 KB scratchpad, 32-bit NoC links, 16-bit signed Q1.15 arithmetic, 8-point transform ROM, FPGA small demo. Its proposed 64-tile ASIC clocks and performance are **not measured silicon**.

**External methodology:** official gem5 Garnet 2.0 documentation (router pipeline, virtual channels, credits); cocotb documentation (Python HDL cosimulation); OpenROAD documentation (RTL to P&R); RISC-V official ISA reference (separate custom instruction encoding spaces).

**Crucial limits:** TGPU is not a classical simulation of fault-tolerant quantum hardware merely because it uses braid matrices. BRAID instructions are conventional numerical linear transformations. General topology, quantum speedup, better AI learning, or faster hardware execution are not proven.

## 2. Top-level architecture (proposed)

```
              Host software / assembly / topology compiler
                                |
                      TGPU instruction stream
                                |
                Fetch -> Decode -> Scoreboard/Issue
                                |
        +------------+----------+-----------+------------+
        | Q1.15 ALU  | Graph PE | RFT8 PE   | Braid PE   |
        +------------+----------+-----------+------------+
                                |
                  16-reg RF / 4KB local SRAM
                                |
              Topology router / packet NoC / DMA
                                |
                Integrity monitor / perf counters
```

**Physical base fabric:** 64 tiles in an 8×8 conventional mesh, reusing existing RFTPU implementation concepts. An *optional* wrapped torus requires additional physical links and must be costed. An arbitrary geometric manifold or hypercube in software maps to logical adjacency descriptors; it does **not** dynamically create free physical wires.

**Per-tile recommended v0.1 resources:** 16 × 16-bit general scalar registers (proposed), 4 KB scratchpad (inherited specification), 32-bit physical packet link target (inherited), byte-parity in functional emulator (initial integrity experiment), separate SIMD/complex units in future variants. The baseline instruction issue width is **one**, until the pipeline is demonstrably correct.

## 3. Experimental 32-bit standalone ISA

This is an **original research encoding**, not RV32 or an NVIDIA ISA. If a RISC-V host extension is desired later, use the custom encoding spaces prescribed by RISC-V rather than overlaying this standalone layout on standard RISC-V words.

```
31            26 25   22 21   18 17   14 13                      0
+---------------+-------+-------+-------+------------------------+
|  opcode 6b    | rd 4b | rs1 4b| rs2 4b| signed immediate 14b   |
+---------------+-------+-------+-------+------------------------+
```

`imm14` sign-extends to the effective address/displacement or literal; its range is -8192..8191. Registers are `r0..r15`. `r0` starts as 0 but is **not hardwired to zero** in v0.1; software must preserve it when used as an address base. This is deliberate and differs from RISC-V.

### Opcode table

| Code | Mnemonic | Execution unit | Functional contract | Status |
|---|---|---|---|---|
| 0x00 | `NOP` | Control | No operation | Python implemented |
| 0x01 | `QADD rd,rs1,rs2` | Scalar | sat16(R[rs1]+R[rs2]) | Python + RTL drafted |
| 0x02 | `QSUB rd,rs1,rs2` | Scalar | sat16(R[rs1]-R[rs2]) | Python + RTL drafted |
| 0x03 | `QMUL rd,rs1,rs2` | Scalar | sat16(round_away(R[rs1]×R[rs2]/2^15)) | Python + RTL drafted |
| 0x04 | `GDIFF rd,rs1,rs2` | Graph/scalar | Q1.15 saturating vertex difference | Python + RTL drafted |
| 0x05 | `GACC rd,rs1,rs2` | Graph/scalar | sat16(R[rd] + Qmul(R[rs1],R[rs2])); intermediate multiply saturates | Python + RTL drafted |
| 0x06 | `GSTEPW` | Graph accumulator | Proposed 17-bit vertex difference × weight accumulated into a **wide signed** accumulator | **Unimplemented** |
| 0x07 | `GCOMMIT` | Graph accumulator | Round/saturate wide graph accumulator at completion | **Unimplemented** |
| 0x08 | `LD16 rd,[rs1+imm]` | Load/store | 16-bit aligned local SRAM load, parity checked | Python only |
| 0x09 | `ST16 rd,[rs1+imm]` | Load/store | 16-bit aligned local SRAM store | Python only |
| 0x0A | `LDI14 rd,imm` | Scalar | Sign-extended 14-bit integer literal into 16-bit register (raw Q15 bits) | Python only |
| 0x10 | `EDGE_READ` | Graph | Read neighbor identifier and weight via graph descriptor | **Unimplemented** |
| 0x11 | `EDGE_WRITE` | Graph | Update logical graph descriptor with ownership synchronization | **Unimplemented** |
| 0x12 | `STENCIL4` | Graph | Four-neighbor weighted graph stencil, microcoded or dedicated | Standalone Python reference only |
| 0x18 | `RFT8` | RFT | Apply selected 8-point transform over descriptor-named block | Python transform reference only |
| 0x19 | `PHASE` | RFT | Complex phase rotation; exact format TBD | **Unimplemented** |
| 0x20 | `BRAID1` | Braid | Apply specified generator σ₁ to a complex state | Python math reference only |
| 0x21 | `BRAID2` | Braid | Apply specified generator σ₂ to a complex state | Python math reference only |
| 0x28 | `SEND` | NoC | Send packet and completion status; no implicit mathematical operation | Routing model only |
| 0x29 | `RECV` | NoC | Receive and check packet | Routing model only |
| 0x2A | `BARRIER` | Scheduler/NoC | Wait for outstanding dependencies and messages | **Unimplemented** |
| 0x30 | `PARITY_CHECK` | Reliability/memory | Checked 16-bit SRAM read in emulator | Python only |
| 0x31 | `TRACE` | Reliability | Emit event to observability buffer | **Unimplemented** |
| 0x3F | `HALT` | Control | Stop instruction issue | Python implemented |

**Encoding caveat:** specialized `RFT8`, `BRAID`, `STENCIL4`, `SEND`, `RECV` instructions need **secondary descriptor formats** for pointer, state width, shape, phase basis and completion. Their opcode allocations are placeholders, not a complete executable binary contract. Do not claim ISA implementation until operand ABI and exceptions are frozen.

## 4. Scalar ALU numerical semantics (frozen v0.1)

- Scalars are signed 16-bit Q1.15, with mathematical value `integer / 32768`.
- `QADD`, `QSUB`, `GDIFF` saturate to `[-32768,32767]`; no modular wraparound.
- `QMUL` uses a signed 32-bit intermediate, rounding to nearest with ties **away from zero**, then saturating to 16 bits.
- `GACC` performs `sat16(acc + sat16(round_away(a*b/32768)))` (multiply **then** add); it is **not** an IEEE fused multiply-add.
- The `saturation` flag is raised if either stage clamps. Overflow is sticky only in a future status CSR, not in the present combinational RTL.
- `illegal_op` reports unsupported arithmetic selectors. Divide, FP32, FP64, full complex ALU, and tensor operations are deferred.
- The Q1.15 format cannot accurately represent exact `+1.0`, and higher-precision spectral/braid units must use an explicitly specified complex format (e.g. prospective Q2.30 or FP32).

**Mini program:**

```text
LDI14 r1, 4096       ; 0.125 in Q1.15
LDI14 r2, 4096       ; 0.125
QMUL  r3, r1, r2     ; 512 -> 0.015625
GDIFF r4, r1, r2     ; 0
GACC  r5, r1, r4     ; r5 += r1*r4
```

## 5. Graph execution semantics

- Graph data is a **versioned logical adjacency descriptor**, not physical wiring.
- For an undirected weighted graph, the graph Laplacian is `(Lx)_i = Σ_{j∈N(i)} w_ij(x_i - x_j)`.
- The v0 reference includes a periodic 4-neighbor square lattice with symmetric edge weights.
- The present **Python numerical stencil** forms a saturating 16-bit difference for each neighbor, multiplies each contribution in Q1.15, **sums into a wide integer**, and saturates only the final result. This is a specified *quantized approximation* to a graph Laplacian.
- **Critical RTL gap:** a naive lowering into sequential 16-bit `GDIFF` + `GACC` does NOT in general reproduce this stencil. Intermediate saturation changes the answer. A compliant `STENCIL4` must retain at least a 17-bit signed difference and an appropriately sized wide accumulator, with an explicit final rounding/saturation instruction (`GSTEPW` / `GCOMMIT` proposed). Existing `GACC` remains a useful standalone saturating fused update, not a universal graph accumulation primitive.
- Counterexample: contributions `[22500,22500,-22500,-22500]` sum to 0 in a wide accumulator, but four sequential saturated `GACC`-style additions produce a nonzero result. This is a verification test for the proposed wider graph unit.
- The dense and local formulations must match **with identical fixed-point rounding and accumulation policies**, not just similar floating-point outputs. The current Python exact comparison verifies the *specified saturating-difference, wide-sum approximation* at the tested values; it does not validate every possible Q1.15 graph input.
- For irregular graphs, dynamic degree, vertex reorder, aliasing, and graph version transitions need explicit locking/snapshot semantics.
- Constant-degree neighbor stencils offer O(V) arithmetic in V vertices, compared with a naive dense O(V²) formulation; compare against **optimized CSR sparse algorithms**, not only naive dense multiplication.

## 6. RFT engine contract

- Retain the historical RFTPU's eight-point ROM-based variants as a first compatible tile payload; do not infer the entire 64-tile design has been implemented.
- Separate *canonical eigenbasis-based RFT* from the *fast phase-modulated FFT RFT*.
- The fast phase form `Ψ = D_phi C_sigma F` is unitary for unimodular phase diagonals but preserves exactly the coefficient magnitudes of ordinary FFT, hence **no FFT sparsity gain**.
- For an 8-point Q1.15 ROM engine, quantify rounding and saturation, rather than asserting real-valued exact energy conservation under truncation.
- The ISA needs `mode`, `length`, `src`, `dst`, `precision`, and `completion` descriptors (not yet encoded).

## 7. Braid engine contract

- Never use the involutory 2×2 weighted swap as an evidence of non-Abelian anyon computation.
- Use a well-defined two-dimensional Fibonacci fusion-sector representation as one mathematical reference:
  `σ1=R`, `σ2=F R F` where `F=[[1/φ,sqrt(1/φ)],[sqrt(1/φ),-1/φ]]` and `R=diag(e^{-4πi/5},e^{3πi/5})`.
- Golden test: `||σ1σ2σ1-σ2σ1σ2||₂ <= 1e-12`, and both generators are unitary within tolerance.
- Braids act on a specifically identified logical complex state, not on networking packet movement. Algebraic braid history and physical NoC path history are separate.
- The real machine would need a defined complex number format, a complex 2x2 matrix-vector unit, rounding-error analysis, state pointer encoding, and an instruction completion rule.
- This emulates an established braid representation on classical hardware and does not supply physical fault protection or quantum advantage.

## 8. Network-on-Chip, cache and synchronization

**v0.1 baseline:** physical 8×8 mesh; 32-bit bidirectional links as a *target inherited from the RFTPU proposal*; per-tile local SRAM; explicit packet queues; graph-descriptor memory shared only through versioned software-controlled synchronization.

**Required router RTL:** per-port FIFO, explicit packet destination, deterministic baseline routing, switch arbitration, backpressure/credit counters, deadlock analysis, and eventually virtual channels. Use gem5 Garnet 2.0 to test channel count, buffer depth, link latency and custom routing before silicon. A torus or hypercube may improve hop distance while costing additional wires and arbitration complexity.

**Correctness invariants:** packet conservation (except explicitly dropped/error states), in-order delivery where required, no invalid buffer underflow/overflow, no credit creation, no deadlock under specified traffic/load, no braid state modification during routing. Performance must include congestion, not merely theoretical graph distance.

**Memory:** allocate an initial 4 KB per tile, then partition into code/data/adjacency scratch according to measured pressure. A proper memory model will need host transfers, DMA, alignment rules, read-after-write hazards, and eventually ECC for critical data and network metadata.

## 9. Reliability and observability requirements (derived from NASA)

The NASA source discusses silent corruption, upset propagation from shared resources, software-based self-tests, and off-device logging. Therefore, TGPU should expose:

| Feature | v0.1 Python | RTL requirement |
|---|---|---|
| Byte parity | Demonstrated | Memory read checker plus exception/status |
| SECDED ECC | Not present | Design and fault-injection test for SRAM + register state |
| Packet CRC + retry | Not present | CRC check, sequence ID, timeout, duplicate suppression |
| Scrubbing | Not present | Low-priority scrub engine + health metrics |
| Local fault isolation | Concept only | Tile quarantine + reroute + exact replay contract |
| Watchdog | Not present | Bounded forward-progress counter |
| Event trace | Not present | Error counters, reason codes, timestamps |
| Independent golden model | Present for core maths | Cosim scoreboard and detached logs |

**Important:** byte parity detects odd numbers of flipped bits and **does not correct** data. It cannot detect every two-bit error. Avoid describing it as ECC. A software fault injector is also not radiation qualification.

## 10. Proposed RTL hierarchy and verification stages

| Module | Purpose | Current artifact |
|---|---|---|
| `tgpu_decoder.sv` | Decode 32-bit experimental ISA | Draft RTL included |
| `tgpu_alu.sv` | QADD/QSUB/QMUL/GDIFF/GACC | Draft combinational RTL included |
| `tgpu_regfile.sv` | 16 × 16-bit registers, hazard policy | Not implemented |
| `tgpu_tile.sv` | Fetch, issue, scoreboarding, commit | Not implemented |
| `tgpu_sram.sv` | 4 KB SRAM, align, parity/ECC | Not implemented |
| `tgpu_graph.sv` | Neighbor lookup, 17-bit differences, wide graph accumulator, stencil microcode | Not implemented |
| `tgpu_rft8.sv` | Fixed-point 8-point transforms | Legacy implementation exists in earlier RFTPU project; not integrated here |
| `tgpu_braid.sv` | Complex braid generator/phase unit | Not implemented |
| `tgpu_router.sv` | 5-port baseline mesh router / credits / arbitration | Not implemented |
| `tgpu_fault.sv` | Fault registers, checks, injection, recovery | Not implemented |
| `tgpu_top.sv` | 64-tile simulation top-level | Not implemented |

### Minimal reproducible verification gates

1. **ISA:** encode/decode round trip, reserved opcodes trap, deterministic error behavior.
2. **ALU:** Python golden model generates 12,525 vectors, including sign boundaries, roundoff, and saturation; later HDL must exactly match all of them.
3. **Graph:** same fixed-point output from dense and 4-neighbor local Laplacian at three scales; extend to irregular graphs and many seeds.
4. **Braid:** numerical unitarity, braid relations, inverse-word recovery, routing independence.
5. **RFT:** unitary norm and magnitude-preservation checks; fixed-point kernel ROM parity/rounding checks as separate gate.
6. **NoC:** throughput, tail latency, buffer occupancy, and deadlock testing under uniform/random/hotspot/burst traffic. Compare equal wire/bandwidth budgets.
7. **Faults:** single-bit corruption detection, ECC single-bit correction/double-bit detection once implemented, injected router stalls and checkpoint/replay.
8. **RTL simulation:** compile modules, run vectors with Icarus/Verilator/cocotb; **not performed here**.
9. **Synthesis:** Yosys targeting FPGA, then OpenROAD with a supported open PDK, obtaining area/timing/power *estimates*; **not performed here**.
10. **Workload fairness:** graph stencil vs tuned sparse CPU/GPU; spectral kernel vs matched FFT; constrained neural pipeline vs mature baseline at matched accuracy, measurement conditions and memory traffic.

## 11. What the initial executable checks showed

The included `verify_tgpu.py` completed 8/8 Python functional test groups:

- 4,096 experimental ISA encode/decode round trips.
- 12,525 Q1.15 arithmetic golden vectors written to `alu_vectors.mem`.
- A miniature arithmetic program and 4 KB SRAM load/store.
- Periodic *quantized* graph stencils on 4×4, 8×8, 16×16 lattices: exact integer correspondence with a dense reference using identical quantization. A saturation-order counterexample demonstrates why the RTL graph unit needs a wider accumulator.
- Established Fibonacci braid relation residual approximately 3.60e-16.
- Phase-modulated RFT magnitude difference vs FFT approximately 4.44e-16.
- 600 torus route validity checks; routes do not change the logical braid operation.
- One-bit parity fault detected; a selected two-bit fault **not** detected.

**None of these results validates RTL hardware, NoC cycle timing, net power efficiency, an ISA's completeness, or superiority to optimized GPU implementations.**

## 12. Next integration order (engineering recommendation)

**Stage 1 — Freeze ISA + ALU:** simulate the supplied SystemVerilog ALU against the generated vectors; add CSR/exception semantics, register file, instruction decoder tests.

**Stage 2 — One tile:** implement SRAM, scoreboard, 8-point RFT data path, and 2×2 complex braid unit; verify independent units plus integrated instruction stream.

**Stage 3 — Fabric:** connect 64 simulated tiles using real bounded queues, credits, arbitration and routing. Begin with a mesh; introduce torus/graph-aware routing only if workload evaluation justifies it.

**Stage 4 — Performance and hardening:** add ECC, packet integrity, fault injection, benchmarks vs optimized sparse/spectral baselines, synthesize one tile to FPGA; only then evaluate 64-tile FPGA or ASIC claims.

---

### References

1. Edward Wyrwas, *Body of Knowledge for Graphics Processing Units*, NASA NEPP, 2018, pp. 7–22 (user-provided PDF).
2. *RFTPU: Resonance Fourier Transform Processor — Technical Specification V2.0*, Dec. 2025, §§2–7 (user-provided historical specification).
3. gem5 Garnet 2.0 documentation: https://www.gem5.org/documentation/general_docs/ruby/garnet-2/
4. RISC-V International, ISA reference (custom encoding): https://docs.riscv.org/reference/isa/v20250508/unpriv/intro.html
5. cocotb: https://www.cocotb.org/
6. OpenROAD flow: https://openroad-flow-scripts.readthedocs.io/en/latest/user/UserGuide.html
