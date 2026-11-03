// Exact Doom 16.16 renderer multiplication using the existing Q1.15 tile.
// Two seven-bit digits are shifted by a total of 15 bits, so the RTL QMUL
// returns their exact integer product without a rounding loss or saturation.
#include "tgpu_host.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
bool enabled = false;
uint64_t calls = 0, edges = 0;
struct Tile {
    void *handle = nullptr;
    ~Tile() { if (handle) tgpu_destroy(handle); }
};
Tile tile;
[[noreturn]] void failure(const char *s) {
    std::fprintf(stderr, "ThPU renderer error: %s\n", s);
    std::abort();
}
int32_t bits_to_fixed(uint64_t product) {
    // Doom narrows the arithmetic right shift to 32 bits. Those middle bits
    // are identical for a logical shift of the two's-complement bit pattern.
    const uint32_t mid = static_cast<uint32_t>(product >> 16);
    int32_t signed_mid;
    std::memcpy(&signed_mid, &mid, sizeof(mid));
    return signed_mid;
}
}

extern "C" void thpu_geometry_mode(int mode) {
    enabled = mode == 1;
    if (enabled && !tile.handle) {
        if (std::strcmp(tgpu_abi_version(), "anharmoniclabs.tgpu.host.1") != 0)
            failure("unsupported tile ABI");
        tile.handle = tgpu_create();
        if (!tile.handle || tgpu_reset(tile.handle)) failure("tile initialization failed");
    }
}
extern "C" uint64_t thpu_geometry_calls() { return calls; }
extern "C" uint64_t thpu_geometry_edges() { return edges; }

extern "C" int32_t thpu_render_fixed_mul(int32_t a, int32_t b) {
    if (!enabled) return bits_to_fixed(static_cast<int64_t>(a) * b);
    if (!a || !b) return 0;
    const uint32_t ax = a < 0 ? -static_cast<int64_t>(a) : a;
    const uint32_t bx = b < 0 ? -static_cast<int64_t>(b) : b;
    tgpu_wire_inputs in[25]{};
    tgpu_wire_outputs out[25];
    unsigned shift[25], count = 0;
    for (uint32_t x = ax, i = 0; x; x >>= 7, i += 7) {
        const unsigned digit_a = x & 127U;
        if (!digit_a) continue;
        for (uint32_t y = bx, j = 0; y; y >>= 7, j += 7) {
            const unsigned digit_b = y & 127U;
            if (!digit_b) continue;
            in[count].instruction = 0x03U << 26;
            in[count].valid = 1;
            in[count].a = static_cast<int16_t>(digit_a << 8);
            in[count].b = static_cast<int16_t>(digit_b << 7);
            shift[count++] = i+j;
        }
    }
    if (tgpu_step_batch(tile.handle, in, out, count)) failure("RTL step failed");
    uint64_t magnitude = 0;
    for (unsigned k=0; k<count; ++k) {
        if (!out[k].out_valid || out[k].illegal || out[k].saturation || out[k].result < 0)
            failure("invalid fixed-point partial product");
        magnitude += static_cast<uint64_t>(out[k].result) << shift[k];
    }
    ++calls;
    edges += count;
    return bits_to_fixed((a < 0) != (b < 0) ? uint64_t(0)-magnitude : magnitude);
}
