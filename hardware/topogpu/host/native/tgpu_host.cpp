// Verilator-generated top-level ports -> stable native C ABI.
#include "tgpu_host.h"
#include "Vtgpu_compute_tile.h"
#include "verilated.h"
#include <algorithm>
#include <cstdint>
#include <new>
#include <vector>

static_assert(sizeof(tgpu_wire_inputs) == 28, "host input ABI layout changed");
static_assert(sizeof(tgpu_wire_outputs) == 16, "host output ABI layout changed");

class TgpuHost {
public:
    VerilatedContext context;
    Vtgpu_compute_tile dut;
    uint64_t cycles;
    std::vector<uint32_t> cached_program;
    TgpuHost() : context(), dut(&context), cycles(0), cached_program() { reset(); }

    void clock_edge() {
        dut.clk = 0; dut.eval();
        dut.clk = 1; dut.eval();
        context.timeInc(1); ++cycles;
        dut.clk = 0; dut.eval();
        context.timeInc(1);
    }

    void reset() {
        dut.clk = 0; dut.rst_n = 0; dut.valid = 0; dut.instruction = 0;
        dut.a = 0; dut.b = 0; dut.acc = 0;
        dut.north = 0; dut.south = 0; dut.east = 0; dut.west = 0;
        dut.wn = 0; dut.ws = 0; dut.we = 0; dut.ww = 0;
        dut.program_load = 0; dut.program_address = 0; dut.program_instruction = 0;
        dut.program_start = 0; dut.program_length = 0;
        dut.program_reg_write = 0; dut.program_reg_address = 0;
        dut.program_reg_data_in = 0; dut.program_reg_read_address = 0;
        dut.eval();
        dut.clk = 1; dut.eval(); context.timeInc(1);
        dut.clk = 0; dut.eval(); context.timeInc(1);
        dut.rst_n = 1; dut.eval();
        cycles = 0;
    }

    void step(const tgpu_wire_inputs& in, tgpu_wire_outputs& out) {
        dut.program_load = 0; dut.program_start = 0; dut.program_reg_write = 0;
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
        clock_edge();
        out.result = static_cast<int16_t>(static_cast<uint16_t>(dut.result));
        out.out_valid = dut.out_valid ? 1 : 0;
        out.saturation = dut.saturation ? 1 : 0;
        out.illegal = dut.illegal ? 1 : 0;
        out.reserved[0] = out.reserved[1] = out.reserved[2] = 0;
        out.cycle = cycles;
    }

    int run_program(const uint32_t* instructions, uint32_t count,
                    const int16_t* initial, int16_t* output,
                    uint32_t max_steps, uint32_t* steps, uint8_t* status) {
        if (!instructions || !initial || !output || !steps || !status ||
            count == 0 || count > 256 || max_steps == 0) return -1;
        reset();
        dut.valid = 0;
        const bool same_program = cached_program.size() == count &&
            std::equal(cached_program.begin(), cached_program.end(), instructions);
        if (!same_program) {
            dut.program_load = 1;
            for (uint32_t i = 0; i < count; ++i) {
                dut.program_address = static_cast<uint8_t>(i);
                dut.program_instruction = instructions[i];
                clock_edge();
            }
            dut.program_load = 0;
            cached_program.assign(instructions, instructions + count);
        }
        dut.program_reg_write = 1;
        for (uint32_t i = 0; i < 16; ++i) {
            dut.program_reg_address = static_cast<uint8_t>(i);
            dut.program_reg_data_in = initial[i];
            clock_edge();
        }
        dut.program_reg_write = 0;
        dut.program_length = static_cast<uint16_t>(count);
        dut.program_start = 1;
        clock_edge();
        dut.program_start = 0;

        *steps = 0;
        while (dut.program_busy && *steps < max_steps) {
            clock_edge();
            ++(*steps);
        }
        if (dut.program_busy) return -3; // bounded execution; caller can reject timeout
        *status = static_cast<uint8_t>(dut.program_status);
        for (uint32_t i = 0; i < 16; ++i) {
            dut.program_reg_read_address = static_cast<uint8_t>(i);
            dut.eval();
            output[i] = static_cast<int16_t>(static_cast<uint16_t>(dut.program_reg_data_out));
        }
        return 0;
    }
};

extern "C" {
void* tgpu_create(void) {
    try { return new TgpuHost(); } catch (...) { return nullptr; }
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
int tgpu_run_program(void* handle, const uint32_t* instructions, uint32_t count,
                     const int16_t* initial_registers, int16_t* output_registers,
                     uint32_t max_steps, uint32_t* steps, uint8_t* status) {
    if (!handle) return -1;
    return static_cast<TgpuHost*>(handle)->run_program(
        instructions, count, initial_registers, output_registers,
        max_steps, steps, status);
}
void tgpu_destroy(void* handle) { delete static_cast<TgpuHost*>(handle); }
const char* tgpu_abi_version(void) { return "anharmoniclabs.tgpu.host.1"; }\nconst char* tgpu_program_abi_version(void) { return "anharmoniclabs.tgpu.program.1"; }
}
