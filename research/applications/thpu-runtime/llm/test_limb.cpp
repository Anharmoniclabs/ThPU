// Deterministic check against independently evaluated binary64 products.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "limb_rope.hpp"

static uint32_t next_word(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float finite_word(uint32_t word) {
    if ((word & 0x7f800000u) == 0x7f800000u) word ^= 0x00800000u;
    float value;
    std::memcpy(&value, &word, sizeof value);
    return value;
}

int main() {
    LimbEngine engine;
    uint32_t state = 123456789;
    const uint32_t edges[] = {0,0x80000000u,1,0x007fffffu,0x00800000u,0x3f800000u,
                              0xbf800000u,0x3f800001u,0x7f7fffffu,0xff7fffffu};
    uint64_t count = 0;
    auto check = [&](float a, float b) {
        double expected = double(a)*double(b);
        double actual = engine.product(BinaryFactor(a),BinaryFactor(b),count++ % 4);
        if (std::memcmp(&actual,&expected,sizeof expected))
            throw std::runtime_error("Tile reconstructed product differs from exact host product");
    };
    for (auto a : edges) for (auto b : edges) check(finite_word(a),finite_word(b));
    for (int i=0;i<4096;++i) {
        auto a = finite_word(next_word(state));
        auto b = finite_word(next_word(state));
        check(a,b);
    }
    for (int t=0;t<4;++t) if (!engine.completed(t)) return 2;
    std::printf("PASS: %llu bit-identical products; four active functional tiles.\n",
                static_cast<unsigned long long>(count));
}
