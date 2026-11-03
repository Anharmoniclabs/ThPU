# Seven cycles and their synthesis cost

These are two constant-schedule builds of the same four-tile STENCIL4 design.
They retain the same four arithmetic tiles, Q1.15 weights, handshake,
local memory interface, fault output and external image interface. Both
specializations passed the independent fixed-point oracle on the same 64
grids, including saturated inputs. Hardware counts come from Yosys 0.33
mapping the core to Xilinx 7-series primitives. Cycle counts come from
Verilator 5.020. This is a small bounded 2x2 stencil workload.

| Measurement | Direct overlapped | Shared pipelined |
|---|---:|---:|
| Clocks per four-pixel submission | 15 | 22 |
| LUT1 through LUT6 primitives | 2,633 | 1,931 |
| Flip-flops | 607 | 495 |
| DSP48E1 arithmetic blocks | 8 | 8 |
| RAM64M distributed-memory primitives | 28 | 35 |
| RAMB18E1 / RAMB36E1 block RAM | 0 / 0 | 0 / 0 |

For this implementation, direct overlap saved 7 clocks (31.8%) at the
cost of 702 additional logic LUT primitives and 112 additional flip-flops.
The compiler mapped the storage reachable in this test to distributed
memory; the LUT count above excludes RAM64M. See results.json for full
primitive counts including carry chains and wide multiplexers.

Both core counts are within the headline LUT and flip-flop counts of
an Artix-7 XC7A35T (20,800 LUTs and 41,600 flip-flops, as listed in the
Digilent Cmod A7 reference manual). There is no board pin assignment,
host bus wrapper, routed fit, measured power, or constrained clock result
in this comparison. Different critical paths can change the wall-time result.
The graphics and language runtimes use CPU-hosted implementations; their
runtime measurements are independent of this synthesis experiment.

On Linux with Yosys (XC7 support and ABC), Verilator, make and g++:

```sh
python3 topology/compare.py --output ./new-xc7-run
```

Each owned output directory holds the fixed-mode RTL, the generated wrapper,
the exact Yosys script, compiler logs and the resource JSON. Inputs are
checked against recorded SHA-256 hashes. The runner removes unreachable
transport states and ties mode/stress for the fixed, unstalled comparison.
