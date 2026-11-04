#include "matrix.h"
#include "fabric.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <array>
#include <stdexcept>
#ifdef THPU_GAME_FABRIC180
#include "fabric180.hpp"
#endif

namespace {
constexpr unsigned tiles = 4;
using Bank = std::unique_ptr<void, decltype(&thpu_fabric_destroy)>;
#ifdef THPU_GAME_FABRIC180
struct Grouped {
    thpu180::Fabric scheduler;
    std::vector<Bank> banks;
    std::array<uint64_t, thpu180::compute_tiles> counts{};
    uint64_t publications=0;
    explicit Grouped(unsigned workers) : scheduler(workers) {
        for (unsigned i=0; i<thpu180::compute_tiles/tiles; ++i) {
            banks.emplace_back(thpu_fabric_create(), thpu_fabric_destroy);
            if (!banks.back()) throw std::runtime_error("Could not allocate OpenArena tile bank");
        }
    }
};
#endif
struct Engine {
    void *fabric = nullptr;
    unsigned next = 0;
    uint64_t qmuls[tiles]{};
    uint64_t products = 0;
#ifdef THPU_GAME_FABRIC180
    std::unique_ptr<Grouped> grouped;
#endif
    ~Engine() { thpu_fabric_destroy(fabric); }
};

// A finite binary32 value is (-1)^sign × odd significand × 2^exponent.
// Strip trailing zeros: whole-number world coordinates often need a single limb.
struct Binary {
    uint32_t mantissa;
    int exponent;
    bool negative;
    bool finite;
};
Binary decompose(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const unsigned field = (bits >> 23) & 255;
    const uint32_t magnitude = (bits & 0x7fffff) | (field ? 0x800000 : 0);
    const int zeros = magnitude ? __builtin_ctz(magnitude) : 0;
    return {magnitude >> zeros, (field ? int(field) - 150 : -149) + zeros,
            (bits >> 31) != 0, field != 255};
}

struct Term { uint8_t slot, shift; };
struct Product { uint64_t magnitude; int exponent; bool negative; };
struct Batch {
    static constexpr unsigned capacity = 16 * 4 * 4;
    tgpu_wire_inputs in[capacity]{};
    tgpu_wire_outputs out[capacity];
    Term terms[capacity];
};

void plan(const Binary &a, const Binary &b, Product &p, unsigned slot, Batch &batch,
          unsigned &num, unsigned &nontrivial) {
    p = {0, a.exponent + b.exponent, a.negative != b.negative};
    if (!a.mantissa || !b.mantissa) return;
    if (a.mantissa == 1 || b.mantissa == 1) {
        p.magnitude = a.mantissa == 1 ? b.mantissa : a.mantissa;
        return; // Sign/scale changes are exact exponent operations.
    }
    ++nontrivial;
    for (unsigned x=a.mantissa, i=0; x; x>>=7, i+=7) {
        const unsigned low_x = x & 127;
        if (!low_x) continue;
        for (unsigned y=b.mantissa, j=0; y; y>>=7, j+=7) {
            const unsigned low_y = y & 127;
            if (!low_y) continue;
            // QMUL shifts by 15. Split input shifts 8+7 cancel it exactly.
            auto &in = batch.in[num];
            in.instruction = 3u << 26;
            in.valid = 1;
            in.a = int16_t(low_x << 8);
            in.b = int16_t(low_y << 7);
            batch.terms[num++] = {uint8_t(slot),uint8_t(i+j)};
        }
    }
}
float rounded(const Product &p) {
    // Every 24 × 24 bit integer product is exactly representable in binary64.
    const double positive = std::ldexp(static_cast<double>(p.magnitude), p.exponent);
    return static_cast<float>(p.negative ? -positive : positive);
}
}
extern "C" void *otc_matrix_create() {
    try {
        std::unique_ptr<Engine> e(new Engine);
        e->fabric = thpu_fabric_create();
        return e->fabric ? e.release() : nullptr;
    } catch (...) { return nullptr; }
}
extern "C" void otc_matrix_destroy(void *p) { delete static_cast<Engine*>(p); }
extern "C" void *otc_matrix_create_grouped(unsigned workers) {
#ifdef THPU_GAME_FABRIC180
    try {
        auto e=std::make_unique<Engine>();
        e->grouped=std::make_unique<Grouped>(workers);
        return e.release();
    } catch (...) { return nullptr; }
#else
    (void)workers; return nullptr;
#endif
}
extern "C" uint64_t otc_matrix_qmuls(void *p, unsigned tile) {
#ifdef THPU_GAME_FABRIC180
    if(p && static_cast<Engine*>(p)->grouped)
        return tile<thpu180::compute_tiles ? static_cast<Engine*>(p)->grouped->counts[tile] : 0;
#endif
    return p && tile<tiles ? static_cast<Engine*>(p)->qmuls[tile] : 0;
}
extern "C" uint64_t otc_matrix_products(void *p) {
    return p ? static_cast<Engine*>(p)->products : 0;
}
extern "C" uint64_t otc_matrix_publications(void *p) {
#ifdef THPU_GAME_FABRIC180
    if(p && static_cast<Engine*>(p)->grouped) return static_cast<Engine*>(p)->grouped->publications;
#else
    (void)p;
#endif
    return 0;
}
static int transform_span(void *bank, unsigned &next, bool fixed, const Binary coefficients[16],
                          const float *vertices, size_t count, float *out,
                          uint64_t (&qmuls)[tiles], uint64_t &product_count) {
    Batch batch;
    uint64_t initial[tiles]{}, issued[tiles]{};
    for (unsigned t=0; t<tiles; ++t)
        if (!fixed || next==t) initial[t] = thpu_fabric_completed(bank,t);
    uint64_t actual_products=0;
    for (size_t v=0; v<count; ++v) {
        Product products[16];
        unsigned num=0, nontrivial=0;
        for (unsigned col=0; col<4; ++col) {
            const auto x=decompose(vertices[v*4 + col]);
            if (!x.finite) return -2;
            for (unsigned row=0; row<4; ++row) {
                const unsigned j=4*col+row;
                plan(coefficients[j],x,products[j],j,batch,num,nontrivial);
            }
        }
        const unsigned tile=next;
        if (!fixed) next=(tile+1)%tiles;
        if (num && thpu_fabric_batch(bank,tile,batch.in,batch.out,num)) return -3;
        for (unsigned j=0; j<num; ++j) {
            const auto &r=batch.out[j]; const auto &term=batch.terms[j];
            if (!r.out_valid || r.illegal || r.saturation || r.result<0) return -4;
            products[term.slot].magnitude += uint64_t(r.result) << term.shift;
        }
        for (unsigned row=0; row<4; ++row) {
            float sum=rounded(products[row]);
            for (unsigned col=1; col<4; ++col) sum += rounded(products[col*4+row]);
            out[v*4 + row]=sum;
        }
        actual_products+=nontrivial;
        issued[tile]+=num;
    }
    for (unsigned t=0; t<tiles; ++t) {
        if (fixed && t!=next) continue;
        if (thpu_fabric_completed(bank,t)-initial[t]!=issued[t]) return -5;
        qmuls[t]+=issued[t];
    }
    product_count+=actual_products;
    return 0;
}

extern "C" int otc_matrix_transform(void *p, const float matrix[16], const float *vertices,
                                    size_t count, float *out) {
    if (!p || !matrix || (count && (!vertices || !out)) || count>SIZE_MAX/4) return -1;
    auto &engine = *static_cast<Engine*>(p);
    Binary coefficients[16];
    for (unsigned j=0;j<16;++j) {
        coefficients[j]=decompose(matrix[j]);
        if (!coefficients[j].finite) return -2;
    }
    if (!count) return 0;
#ifdef THPU_GAME_FABRIC180
    if (engine.grouped) {
        auto &g=*engine.grouped;
        constexpr unsigned owners=thpu180::compute_tiles;
        std::array<uint64_t,owners> products{};
        try {
            g.scheduler.run([&](unsigned id) {
                // Divide before multiplying so very large size_t counts cannot wrap.
                auto boundary=[&](unsigned i){return (count/owners)*i+(count%owners)*i/owners;};
                auto first=boundary(id), last=boundary(id+1);
                if(first==last) return;
                unsigned address=id%tiles; uint64_t issued[tiles]{};
                if(transform_span(g.banks[id/tiles].get(),address,true,coefficients,
                                  vertices+4*first,last-first,out+4*first,issued,products[id]))
                    throw std::runtime_error("Grouped ThPU vertex transform failed");
                g.counts[id]+=issued[address];
            });
        } catch (...) { return -6; }
        g.publications+=g.scheduler.last().published_groups;
        for (auto n:products) engine.products+=n;
        return 0;
    }
#endif
    return transform_span(engine.fabric,engine.next,false,coefficients,vertices,count,out,
                          engine.qmuls,engine.products);
}
