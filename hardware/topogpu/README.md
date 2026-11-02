# AnharmonicLabs — Topological GPU Codespaces Research Gate (v0.2)

This isolated folder extends the existing WARP research repository with a **functional processor research harness**, not a complete GPU. It keeps the legacy WARP CPU, Toeplitz, A100 and CUDA compatibility experiments unchanged.

## One-command Codespaces setup

The root `.devcontainer/devcontainer.json` provisions an Ubuntu 24.04 Codespace with Icarus Verilog, Verilator, Yosys, and an isolated Python venv containing cocotb. Open a **new Codespace on the current branch** to run setup automatically.

In the Codespaces terminal:

```bash
cd hardware/topogpu
make doctor
make all
```

To use an **already-open Codespace** after pulling the latest commit:

```bash
cd hardware/topogpu
make setup
make all
```

### Ubuntu 24.04 shared Python dependency

cocotb 2.x embeds Python into the HDL simulator. If you see `ValueError: Unable to find libpython`, install the shared library:

```bash
sudo apt-get update
sudo apt-get install -y python3-dev libpython3-dev
cd hardware/topogpu
make doctor
make all
```

`make setup` now installs both development packages automatically. The doctor and cocotb runner verify that the shared library is discoverable before attempting RTL simulation. This does not require rebuilding the virtual environment.

`make all` performs the mathematical reference, five independent cocotb RTL test suites, and generic Yosys synthesis. A missing tool or failed test causes a nonzero exit. Python and RTL simulation results are never conflated.

| Stage | Command | Actual scope |
|---|---|---|
| Math reference | `make reference` | ISA encode/decode, Q15, graph, braid, RFT, torus paths, memory parity |
| ALU RTL | `make cocotb` | Q1.15 saturation/rounding against Python |
| Graph RTL | `make cocotb` | Four 17-bit differences, wide accumulation, final saturation |
| NoC RTL | `make cocotb` | Single-entry 8×8 torus router; ready/valid stalls, packet preservation |
| Scratchpad RTL | `make cocotb` | 4KiB SRAM, byte parity, injected single-bit fault |
| Compute tile RTL | `make cocotb` | Registered ALU and STENCIL4 selection; unsupported opcode trap |
| Generic synthesis | `make synth` | Yosys elaboration/netlist; no frequency or PPA claim |
| Lint | `make lint` | Verilator structural diagnostics |

The NoC RTL is **a single-input, one-buffer research router**, not a complete contention-safe many-to-many fabric. Routing never changes a logical braid state.

## Optional gem5 Garnet 2.0 — more realistic NoC baseline

Gem5 is intentionally NOT built on Codespaces creation. This optional stage is a large C++ build and may require a larger Codespaces machine. The documented setup tests the standard **Mesh_XY reference**, not a custom torus:

```bash
sudo apt-get update
sudo apt-get install -y scons python3-dev libprotobuf-dev protobuf-compiler \
  libboost-all-dev zlib1g-dev libhdf5-dev libpng-dev libcapstone-dev libfmt-dev
make garnet-setup
make garnet
cat build/garnet/summary.csv
```

`GEM5_DIR=/existing/gem5` can reuse a checkout; `GEM5_JOBS=2` limits build concurrency. Official instructions: https://www.gem5.org/documentation/general_docs/ruby/garnet_synthetic_traffic/

## Optional OpenROAD physical-design flow

```bash
bash scripts/run_openroad.sh setup
# Install compatible OpenROAD and Yosys binaries, as described in official ORFS instructions.
make openroad
```

This points OpenROAD Flow Scripts at `openroad/config.mk` with Nangate45 and a *research-only* 20ns clock constraint. Only the `tgpu_compute_tile` is placed/routed, not a 64-tile GPU. OpenROAD tools are not automatically built by Codespaces. Reference: https://openroad-flow-scripts.readthedocs.io/en/latest/user/BuildWithPrebuilt.html

## Strict lint and graph width regression

The graph ALU must sign-extend 17-bit neighbor differences before Q1.15 weighted multiplication, preserve the sign when promoting rounded terms to a **35-bit accumulator**, and saturate **only once** at the final Q1.15 output. Verilator warnings such as `WIDTHTRUNC` and `WIDTHEXPAND` are correctness risks, not diagnostics to suppress. The `make lint` target now uses strict Verilator warnings and is part of `make all`; CI runs it independently as a regression gate.

Run `make lint && make cocotb && make synth` after any signed-width RTL edit. Boundary test vectors for the graph unit include +/-32768 saturation, mixed-sign neighbors, and mixed-sign edge weights.

## RTL-native software driver and portable WebAssembly reference

An on-demand content-addressed Verilator compiler now generates a shared C ABI model of the registered compute tile. The native backend is cycle-edge faithful to that RTL tile, not to a full GPU or a NoC. Python can call individual tiles with typed Q1.15 pins; the topology fabric is a functional graph descriptor, not interconnect RTL.

    make host        # Build/load RTL-native library and verify cycle-level outputs
    make demo        # Demonstrate top-level wire mapping in Python
    make wasm        # Compile independent integer math to Wasm and test with Node
    make bench-host  # Optional batch-vs-scalar Python/FFI overhead benchmark

Native step_many executes sequential clock edges through one C ABI call with a contiguous array of instruction/operand records. This reduces Python boundary overhead; it does not execute multiple tile cycles in parallel. The native library is cached by source and compiler fingerprints. This is JIT-style on-demand model compilation, not per-instruction JIT machine-code optimization. The Wasm backend is a separate functional reference with no clock.

See docs/HOST_API_v1.md for ABI layouts, tick behavior, supported opcodes and limitations.

## Architecture status and boundaries

- `tgpu_reference.py`: Python mathematical oracle. Its braid matrices are classical simulations of established Fibonacci-anyon representations, **not** physical qubits.
- `rtl/tgpu_alu.sv`: scalar/graph Q1.15 arithmetic.
- `rtl/tgpu_graph_accum.sv`: preserves 17-bit neighbor differences and accumulates in wide precision to avoid premature saturation.
- `rtl/tgpu_noc_router.sv`: torus shortest-path XY routing with single-stage buffering; no virtual channels.
- `rtl/tgpu_sram.sv`: synchronous 4KiB memory, per-byte parity, non-correcting parity; even-bit errors may escape.
- `rtl/tgpu_compute_tile.sv`: synthesizable registered datapath test target, not a full CPU.
- `docs/ISA_v0_2.md`: proposed instruction encoding, implemented versus reserved opcodes, RTL verification scope.
- `.github/workflows/topogpu-rtl.yml`: automatic Python, cocotb, and Yosys gates. Heavy gem5/OpenROAD runs remain manual.

NASA source: *Wyrwas, NEPP Body of Knowledge for GPUs (2018)*, especially pipeline/memory design (pp. 8–9) and fault testing methodology (pp. 12–19). Old RFTPU architecture is a reference blueprint, not certified 64-tile silicon.

**This does not claim quantum speedup, CUDA replacement, complete processor implementation, or any performance breakthrough.** The next research gate is a full multi-router NoC with credit/VC modeling, a coherently specified memory interface, and matched performance/energy baselines.
