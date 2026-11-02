// Verilator-generated top-level ports -> testable native C ABI.
// Each tgpu_step drives inputs while the clock is low, then generates
// exactly one rising edge, captures outputs, and returns to clock-low.
#include "tgpu_host.h"
#include "Vtgpu_compute_tile.h"
#include "verilated.h"
#include <cstdint>
#include <new>

static_assert(sizeof(tgpu_wire_inputs) == 28, "host input ABI layout changed");
static_assert(sizeof(tgpu_wire_outputs) == 16, "host output ABI layout changed");

class TgpuHost {
public:
    VerilatedContext context;
    Vtgpu_compute_tile dut;
    uint64_t cycles;
    TgpuHost() : context(), dut(&context), cycles(0) { reset(); }
    void reset() {
        dut.clk = 0;
        dut.rst_n = 0;
        dut.valid = 0;
        dut.instruction = 0;
        dut.a = 0; dut.b = 0; dut.acc = 0;
        dut.north = 0; dut.south = 0; dut.east = 0; dut.west = 0;
        dut.wn = 0; dut.ws = 0; dut.we = 0; dut.ww = 0;
        dut.eval();
        // Reset logic observes an actual clock edge as well as reset assertion.
        dut.clk = 1; dut.eval(); context.timeInc(1);
        dut.clk = 0; dut.eval(); context.timeInc(1);
        dut.rst_n = 1; dut.eval();
        cycles = 0;
    }
    void step(const tgpu_wire_inputs& in, tgpu_wire_outputs& out) {
        dut.clk = 0;
        dut.valid = (in.valid != 0);
        dut.instruction = in.instruction;
        dut.a = static_cast<uint16_t>(in.a);
        dut.b = static_cast<uint16_t>(in.b);
        dut.acc = static_cast<uint16_t>(in.acc);
        dut.north = static_cast<uint16_t>(in.north);
        dut.south = static_cast<uint16_t>(in.south);
        dut.east = static_cast<uint16_t>(in.east);
        dut.west = static_cast<uint16_t>(in.west);
        dut.wn = static_cast<uint16_t>(in.wn);
        dut.ws = static_cast<uint16_t>(in.ws);
        dut.we = static_cast<uint16_t>(in.we);
        dut.ww = static_cast<uint16_t>(in.ww);
        dut.eval();
        dut.clk = 1;
        dut.eval();  // Registered RTL outputs committed on the rising edge.
        context.timeInc(1);
        ++cycles;
        out.result = static_cast<int16_t>(static_cast<uint16_t>(dut.result));
        out.out_valid = dut.out_valid ? 1 : 0;
        out.saturation = dut.saturation ? 1 : 0;
        out.illegal = dut.illegal ? 1 : 0;
        out.reserved[0] = out.reserved[1] = out.reserved[2] = 0;
        out.cycle = cycles;
        dut.clk = 0;
        dut.eval();
        context.timeInc(1);
    }
};

extern "C" {
void* tgpu_create(void) {
    try { return new TgpuHost(); }
    catch (...) { return nullptr; }
}
int tgpu_reset(void* handle) {
    if (!handle) return -1;
    static_cast<TgpuHost*>(handle)->reset();
    return 0;
}
int tgpu_step(void* handle, const tgpu_wire_inputs* in, tgpu_wire_outputs* out) {
    if (!handle || !in || !out) return -1;
    static_cast<TgpuHost*>(handle)->step(*in, *out);
    return 0;
}
int tgpu_step_batch(void* handle, const tgpu_wire_inputs* inputs,
                    tgpu_wire_outputs* outputs, uint32_t count) {
    if (!handle || count > 1000000 || (count && (!inputs || !outputs))) return -1;
    TgpuHost* core = static_cast<TgpuHost*>(handle);
    for (uint32_t i = 0; i < count; ++i) core->step(inputs[i], outputs[i]);
    return 0;
}
void tgpu_destroy(void* handle) { delete static_cast<TgpuHost*>(handle); }
const char* tgpu_abi_version(void) { return "anharmoniclabs.tgpu.host.1"; }
}
