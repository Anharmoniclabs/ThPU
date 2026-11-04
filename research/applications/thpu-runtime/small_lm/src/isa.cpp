// Functional execution of the AnharmonicLabs four-address ThPU tile ISA.
// The application reads the actual result, validity, saturation and illegal flags.
#include "fabric.h"
#include <algorithm>
#include <cstdlib>
#include <new>

namespace {
struct Fabric { uint64_t completed[4]{}; };
int qmul(int x, int y) {
    auto p=static_cast<int64_t>(x)*y;
    auto q=(std::abs(p)+16384)>>15;
    return static_cast<int>(p < 0 ? -q : q);
}
int clip(int value) { return std::clamp(value,-32768,32767); }
}
extern "C" void* thpu_fabric_create() {
    return std::getenv("THPU_FABRIC_UIO") ? nullptr : new(std::nothrow) Fabric;
}
extern "C" void thpu_fabric_destroy(void *f) { delete static_cast<Fabric*>(f); }
extern "C" uint64_t thpu_fabric_completed(void *f,unsigned id) {
    return f && id<4 ? static_cast<Fabric*>(f)->completed[id] : 0;
}
extern "C" int thpu_fabric_batch(void *f,unsigned id,const tgpu_wire_inputs* in,
                                  tgpu_wire_outputs* out,uint32_t count) {
    if (!f || id>=4 || (count && (!in || !out))) return -1;
    auto &completed=static_cast<Fabric*>(f)->completed[id];
    for (uint32_t i=0;i<count;++i) {
        const auto &v=in[i]; auto &r=out[i]; r={};
        r.cycle=completed;
        if (!v.valid) continue;
        r.out_valid=1; r.cycle=++completed;
        int value=0;
        switch (v.instruction>>26) {
            case 1: value=int(v.a)+v.b; break;
            case 2: case 4: value=int(v.a)-v.b; break;
            case 3: value=qmul(v.a,v.b); break;
            case 5: {
                const int m=qmul(v.a,v.b);
                r.saturation=clip(m)!=m;
                value=v.acc+clip(m); break;
            }
            case 18:
                value=qmul(v.a-v.north,v.wn)+qmul(v.a-v.south,v.ws)
                     +qmul(v.a-v.east,v.we)+qmul(v.a-v.west,v.ww);
                break;
            default: r.illegal=1;
        }
        r.result=static_cast<int16_t>(clip(value)); r.saturation |= value!=clip(value);
    }
    return 0;
}
