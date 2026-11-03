#include "fabric.h"
#include "Vthpu_fabric4.h"
#include "fabric_uio.h"
#include <cstdio>
#include <memory>
#include <new>

namespace {
struct Emulated {
    VerilatedContext context;
    Vthpu_fabric4 dut;
    Emulated() : dut(&context) {
        dut.clk = 0; dut.rst_n = 0; dut.wr = 0; dut.addr = 0; dut.wdata = 0;
        clock(); dut.rst_n = 1; clock();
    }
    ~Emulated() { dut.final(); }
    bool settle(unsigned, uint64_t) { clock(); return true; }
    void clock() {
        dut.clk = 0; dut.eval();
        dut.clk = 1; dut.eval();
        dut.clk = 0; dut.eval();
    }
    void write(unsigned base, unsigned word, uint32_t value) {
        dut.wr = 1; dut.addr = base + 4*word; dut.wdata = value; clock();
        dut.wr = 0;
    }
    uint32_t read(unsigned base, unsigned word) {
        dut.wr = 0; dut.addr = base + 4*word; dut.eval(); return dut.rdata;
    }
    uint64_t count(unsigned base) {
        // No producer runs while this synchronous emulator reads back the two halves.
        const uint64_t hi = read(base,11);
        return (hi << 32) | read(base,10);
    }
};
struct Fabric {
    std::unique_ptr<Emulated> emulated;
    std::unique_ptr<Uio> device;
    Fabric() {
        if (const char *path = std::getenv("THPU_FABRIC_UIO")) device = std::make_unique<Uio>(path);
        else emulated = std::make_unique<Emulated>();
    }
};
uint32_t pack(int16_t lo, int16_t hi) {
    return uint16_t(lo) | (uint32_t(uint16_t(hi)) << 16);
}
}
extern "C" void *thpu_fabric_create() {
    try { return new Fabric(); }
    catch (const std::exception &e) { std::fprintf(stderr,"ThPU fabric: %s\n", e.what()); return nullptr; }
    catch (...) { return nullptr; }
}
extern "C" void thpu_fabric_destroy(void *f) { delete static_cast<Fabric*>(f); }
extern "C" uint64_t thpu_fabric_completed(void *f, unsigned tile) {
    if (!f || tile>3) return 0;
    auto &fabric = *static_cast<Fabric*>(f);
    return fabric.device ? fabric.device->count(tile*64) : fabric.emulated->count(tile*64);
}
template<class Transport>
static int batch(Transport &f, unsigned tile, const tgpu_wire_inputs *in, tgpu_wire_outputs *out,
                 uint32_t count) {
    const unsigned base = tile * 64;
    if (f.read(base,12) != tile || f.read(base,13) != 0x54485034 || f.read(base,14)!=1) return -2;
    uint64_t sequence = f.count(base);
    for (uint32_t i=0; i<count; i++) {
        const auto &v = in[i]; auto &o = out[i]; o = {};
        if (!v.valid) { o.cycle = f.count(base); continue; }
        f.write(base,0,v.instruction); f.write(base,1,pack(v.a,v.b)); f.write(base,2,pack(v.acc,0));
        f.write(base,3,pack(v.north,v.south)); f.write(base,4,pack(v.east,v.west));
        f.write(base,5,pack(v.wn,v.ws)); f.write(base,6,pack(v.we,v.ww));
        f.write(base,7,1);
        if (!f.settle(base, ++sequence)) return -4;
        const auto flags = f.read(base,8);
        if (!(flags & 1) || (flags & 0x18)) return -3;
        o.result = static_cast<int16_t>(f.read(base,9));
        o.out_valid = 1; o.saturation = (flags >> 1) & 1; o.illegal = (flags >> 2) & 1;
        o.cycle = f.count(base);
        if (o.cycle != sequence) return -5;
    }
    return 0;
}
extern "C" int thpu_fabric_batch(void *handle, unsigned tile, const tgpu_wire_inputs *in,
                                 tgpu_wire_outputs *out, uint32_t count) {
    if (!handle || tile>=4 || (count && (!in || !out))) return -1;
    auto &f = *static_cast<Fabric*>(handle);
    return f.device ? batch(*f.device,tile,in,out,count) : batch(*f.emulated,tile,in,out,count);
}
