# Connecting a physical four-tile ThPU

The Vulkan application issues the same supported draw in both modes. The driver submits addressed instructions to the tile peripheral. With no device option the transport executes the synthesizable peripheral in Verilator. Setting `THPU_FABRIC_UIO` selects a Linux userspace MMIO transport and requires a matching device. The reference notebook deliberately runs in emulation. The register transport is scalar and synchronous. It implements no command DMA or inter-tile network.

## RTL endpoint and register layout

The top for an AXI4-Lite system is `hwqa/thpu_axi_lite.sv`. It wraps `fabric/thpu_fabric4.sv` and four instances of the pinned `tgpu_compute_tile`. Each local 256-byte window comprises four 64-byte register banks. Within the window the tile base is `tile_id << 6`. The logical quadrant mapping order is top left, top right, bottom left, bottom right. Physical tile ID in this protocol means the elaborated RTL instance selected by address bits 7 and 6. Board place-and-route determines FPGA coordinates.

| Byte offset in bank | Access | Contents |
|---:|---|---|
| 0x00 | Write | 32-bit original tile instruction |
| 0x04 | Write | a, b (two signed 16-bit values, first in low half) |
| 0x08 | Write | accumulator in low half |
| 0x0C, 0x10 | Write | north/south, east/west |
| 0x14, 0x18 | Write | north/south weights, east/west weights |
| 0x1C | Write | bit 0 submits the current operands |
| 0x20 | Read | bit 0 result valid, 1 saturation, 2 illegal instruction, 3 busy, 4 attempted submit while busy |
| 0x24 | Read | last signed tile result |
| 0x28, 0x2C | Read | low and high halves of the 64-bit completion count |
| 0x30, 0x34, 0x38 | Read | tile ID, signature 0x54485034, layout version 1 |

The counter increments when the addressed instance returns a result. Independent IDs allow rerouting the same logical screen region to a different instance without changing its shader. The current host submits work synchronously, so independent addressing alone implies no throughput gain.

## Board integration

1. Integrate the AXI4-Lite wrapper into your FPGA design. Assign the address window and set `BASE_ADDR` to the address presented by the bus. Supply a compatible clock and reset, board constraints and a Linux-accessible MMIO bridge. Synthesize, place and route for the specific device and validate timing before programming it.
2. Bind only this peripheral to a Linux UIO device. Expose the 256-byte register window in map0 using uncached device-memory attributes, aligned 32-bit little-endian loads/stores and exclusive access. The host checks map0's offset and size, a signature, layout version, all four IDs and idle state before dispatch.
3. Use the client, ICD manifest and shaders produced by the Linux build. For an initialized board, set the following paths to the real run directory, source directory and the correct UIO device.

```bash
export VK_DRIVER_FILES="$RUN_DIR/thpu_icd.json"
export VK_ICD_FILENAMES="$VK_DRIVER_FILES"
export THPU_FABRIC_UIO=/dev/uio0    # replace with the assigned ThPU device
export THPU_TILE_MAP=2,0,3,1
"$RUN_DIR/draw" "$SOURCE_DIR/shader/triangle.vert.spv" \
    "$SOURCE_DIR/shader/triangle.frag.spv" "$RUN_DIR/board.rgba"
cmp "$RUN_DIR/board.rgba" "$RUN_DIR/thpu_0.rgba"
```

The command compares board results with the emulator output from the same build. Check the per-bank completion counts as well. The software rejects an unavailable device and a wrong register identity. Tests accompanying this package cover RTL emulation and the hardware design checks stated in the evidence. A programmed board, routed timing, host link and a successful silicon readback are separate deliveries.
