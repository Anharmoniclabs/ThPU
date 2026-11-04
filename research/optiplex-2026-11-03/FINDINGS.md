# Findings and boundaries

## Current executable graphics path

The existing Vulkan experiment's rasterizer was compiled for Windows x64 and
linked to the existing OpenArena functional tile ISA. No arithmetic source was
rewritten. The Windows entry point is a restricted C ABI triangle rasterizer,
not a Windows Vulkan ICD. It supports the original bounded vertex/color/gain
inputs and four quadrant-to-tile assignments.

The CPU prepares instructions, invokes four addressed software endpoints
sequentially, reconstructs products and interpolates colors. Tile QMUL returns
supply coverage and fragment products. There are no tile-to-tile packet links
in this Windows graphics path. Blender consumes its RGBA output as an emission
texture; Cycles CPU performs the subsequent render.

Recorded validation:

- 8,840 mesh/torus endpoint paths checked against independent breadth-first search, including rectangular and one-dimensional grids.
- 24 tile permutations for each of two gain sets: 48 byte-exact matches to the preserved Linux RTL-backed raster frames. Reference hashes were checked first.
- Per-tile completion/work counters followed the quadrant assignments.
- Duplicate tile IDs, unsupported gains and invalid triangle counts were rejected without committing pixels or stats. Selecting an unavailable physical backend failed without a software fallback.
- Blender image-buffer readback was exact. Both 64×64 rendered RGB images had zero difference from their ThPU inputs. Altered gains changed 1,431 rendered pixels.
- Reopening the saved `.blend` preserved both packed control images and the material connection. The first save omitted an unused alternate image; assigning it a persistent user fixed this and the reopen check passed.

The work is CPU-hosted. Hardware GPU/FPGA execution, a complete graphics API,
parallel scaling, display latency and interactive viewport stability were not
established. These checks demonstrate dataflow and correctness, not speedup.

## What the topology contributes

The separate [matched RTL experiment](../source/next_ab/mesh/matched_mesh.sv)
instantiates four original compute tiles, four 4 KiB local SRAMs, four
single-entry routers and one alternative shared SRAM. It exchanges horizontal
and vertical neighbor values for one 2×2 no-flux Q1.15 STENCIL4 operation.

The 320 archived records cover 64 input grids in five modes. This session
audited equal input values, output words and saturation flags across modes.
It did not rerun the HDL simulator.

| Transport mode | Total simulated cycles | Exchange cycles | Shared halo SRAM bytes | Router link bytes |
|---|---:|---:|---:|---:|
| Direct, serialized | 33 | 24 | 0 | 32 |
| Direct, serialized with stalls | 45 | 36 | 0 | 32 |
| Direct, overlapping | 15 | 6 | 0 | 32 |
| Direct, overlapping with stalls | 19 | 10 | 0 | 32 |
| Shared, pipelined | 22 | 13 | 24 | 0 |

All modes have nine common cycles, 32 local SRAM data bytes and sixteen
delivered payload bytes. Overlapped direct exchange saves 31.818% of the
modeled total cycles relative to the shared path. Receiver stalls reduce that
advantage to 13.636%. Serialized direct routing is slower than the shared path.
The benefit depends on locality and scheduling; it is not an automatic property
of having routers. Memory-interface and wire-interface byte counts are different
quantities and must not be presented as a reduction in total transferred bytes.

The independent 8×8 torus descriptor has 64 nodes and 128 undirected edges.
Across all 4,096 ordered endpoint pairs, including self-pairs, it averages four
hops (maximum eight), versus 5.25 hops (maximum fourteen) without wrapping.
This is 23.810% fewer mean graph hops under uniform pair weighting. The example
0→63 follows 0→7→63. These logical routes are not a connected 64-tile device.

Source evidence: [matched schedules](../evidence/routing-rope/evidence/mesh/mesh_summary.json),
[case records](../evidence/routing-rope/evidence/mesh/mesh_cases.json),
[functional topology implementation](../../hardware/topogpu/host/fabric.py).

## Separate topology-aware solver results

The archived Green–Gram solver uses structured-grid inverses and small defect
corrections. Its CPU setup-plus-one-batch medians, recomputed from the CSV, are:

| Vertices / defects | Green–Gram | Sparse LU | Interpretation |
|---|---:|---:|---|
| 1024 / 128 | 2.051523 ms | 5.460372 ms | Green takes about 1/2.66 the time |
| 1024 / 256 | 7.087766 ms | 7.024580 ms | Within 1%; sparse is slightly faster |
| 1024 / 512 | 31.366440 ms | 13.070716 ms | Green loses |

At 1024 vertices and 512 defects, traced setup-plus-solve memory was 10.044 MiB
for the implicit solver versus 16.169 MiB for the explicit response-table
control (about 37.9% less). Python allocation tracing omits some native
allocations. This is a separate CPU algorithm result, not a benefit demonstrated
by the Windows graphics runtime or a general win over optimized GPU solvers.
See [profiling protocol and CSVs](../green-gram/benchmarks/profiles/profile_notes.md).

## Current performance limits

The saved OptiPlex matrix test used seven warm samples per size and preallocated
outputs. ThPU results were bitwise equal to the staged NumPy reference:

| Vertices | ThPU median | NumPy reference median | ThPU/reference time |
|---:|---:|---:|---:|
| 1,024 | 1.5468 ms | 0.0821 ms | 18.84× |
| 16,384 | 28.6827 ms | 1.2114 ms | 23.68× |
| 65,536 | 99.7004 ms | 5.0430 ms | 19.77× |

Background activity was uncontrolled and NumPy is not a tuned native C++
baseline. The new raster validation had no paired native raster timing baseline.
The archived Linux OpenArena timedemo measured 39.2 fps through the tile path
versus 126.3 fps native, from one sequential sample per mode on a different host.
Neither dataset establishes an OptiPlex gaming speedup. No energy advantage,
physical clock rate or memory-bandwidth advantage was measured.

The FPGA evidence reports Xilinx 7-series synthesis and AXI tests, with
`hardware_execution: false` and no place-and-route or board timing. The Windows
display driver remains Microsoft Basic Display Adapter in the inspected state.

## Storage investigation

The goal was execution of user-written ThPU code on the SSD controller itself.
A CPU program booted from the SSD, a file of arrays or a firmware updater does
not establish that capability. The Axiom board identity and program-load /
execute / result-readback interface remain unverified. The exact document
findings and hashes are in [storage/README.md](storage/README.md).
