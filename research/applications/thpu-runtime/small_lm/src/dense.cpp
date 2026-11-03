// Symmetric Q8/Q14 dot products on the original four-address tile emulator.
#include "fabric.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

struct RowMatrix {
    std::vector<int16_t> weights;
    std::vector<float> scales;
};
struct Dense {
    int mode; // FP32, host integer, tile, all-products fault, attention-only fault
    int bits;
    bool attention;
    void *fabric = nullptr;
    uint64_t calls = 0;
    uint64_t qk[4]{}, av[4]{};
    std::unordered_map<const float*, RowMatrix> cache;
    std::vector<tgpu_wire_inputs> inputs;
    std::vector<tgpu_wire_outputs> outputs;
    std::vector<int16_t> activation;
    std::vector<int16_t> dynamic_row;
    ~Dense() { if (fabric) thpu_fabric_destroy(fabric); }
};
static thread_local Dense* active;

static float scale_for(const float* values, int n, int limit, int stride=1) {
    float peak = 0;
    for (int k = 0; k < n; ++k) peak = std::max(peak, std::abs(values[k*stride]));
    return peak == 0 ? 1.f : peak / float(limit);
}
static int16_t quantize(float value, float scale, int limit) {
    return static_cast<int16_t>(std::clamp(std::round(value / scale), -float(limit), float(limit)));
}
extern "C" void* dense_create(int mode, int bits, int attention) {
    Dense *s = new Dense{};
    s->mode = mode;
    s->bits = bits;
    s->attention = attention != 0;
    if (mode >= 2) {
        s->fabric = thpu_fabric_create();
        if (!s->fabric) { delete s; return nullptr; }
    }
    return s;
}
extern "C" void dense_destroy(void* s) { delete static_cast<Dense*>(s); }
extern "C" void dense_activate(void* s) { active = static_cast<Dense*>(s); }
extern "C" uint64_t dense_count(void* s, unsigned id) {
    auto &ctx = *static_cast<Dense*>(s);
    if (id < 4) return ctx.fabric ? thpu_fabric_completed(ctx.fabric,id) : 0;
    if (id == 4) return ctx.calls;
    if (id < 9) return ctx.qk[id-5];
    if (id < 13) return ctx.av[id-9];
    return 0;
}

static float prepare_lhs(Dense &s, const float *x, int n) {
    const bool wide = s.bits == 14;
    const int limit = wide ? 16383 : 127;
    const int terms = wide ? 4 : 1;
    float xs = scale_for(x,n,limit);
    s.activation.resize(n);
    s.inputs.resize(n*terms);
    s.outputs.resize(n*terms);
    for (int k=0; k<n; ++k) {
        int q = s.activation[k] = quantize(x[k],xs,limit);
        for (int t=0; t<terms; ++t) {
            auto &wire = s.inputs[k*terms+t];
            wire.instruction = 3u << 26;
            wire.valid = 1;
            int a = wide ? (t < 2 ? q%128 : q/128) : q;
            wire.a = int16_t(a*256);
        }
    }
    return xs;
}
static int64_t dot_row(Dense &s, const int16_t* row, int n, unsigned tile,
                       uint64_t *attention_counts = nullptr) {
    const bool wide = s.bits == 14;
    const int terms = wide ? 4 : 1;
    int64_t sum = 0;
    if (s.mode == 1) {
        for (int k=0; k<n; ++k) sum += int(row[k]) * int(s.activation[k]);
    } else {
        // Combined shifts 8+7 cancel the 15-bit QMUL downshift. Q8
        // magnitudes <=127 ensure each signed result fits exactly.
        for (int k=0; k<n; ++k) {
            const int w = row[k];
            if (wide) {
                s.inputs[k*4].b = s.inputs[k*4+2].b = int16_t((w%128)*128);
                s.inputs[k*4+1].b = s.inputs[k*4+3].b = int16_t((w/128)*128);
            } else {
                s.inputs[k].b = int16_t(w*128);
            }
        }
        const uint64_t before = attention_counts ? thpu_fabric_completed(s.fabric,tile) : 0;
        if (thpu_fabric_batch(s.fabric,tile,s.inputs.data(),s.outputs.data(),unsigned(n*terms)))
            { std::fputs("ThPU batch failed\n",stderr); std::abort(); }
        for (int k=0; k<n*terms; ++k) {
            const auto &v = s.outputs[k];
            if (!v.out_valid || v.illegal || v.saturation)
                { std::fputs("ThPU lane error\n",stderr); std::abort(); }
            // For signed base-128 limbs, (a0+128*a1)*(b0+128*b1)
            // reconstructs exactly; the tile supplies every variable product.
            static constexpr int factor[4] = {1,128,128,16384};
            sum += int64_t(v.result) * (wide ? factor[k%4] : 1);
        }
        if (attention_counts) attention_counts[tile] += thpu_fabric_completed(s.fabric,tile)-before;
        if (tile == 0 && (s.mode == 3 || (s.mode == 4 && attention_counts))) sum = 0;
    }
    return sum;
}

extern "C" int thpu_dense_matmul(float* out, const float* x, const float* w, int n, int d) {
    auto &s = *active;
    ++s.calls;
    if (!s.mode) return 0; // original llama2.c kernel
    const int limit = s.bits == 14 ? 16383 : 127;
    auto &m = s.cache[w];
    if (m.scales.empty()) {
        m.weights.resize(size_t(n)*d);
        m.scales.resize(d);
        for (int i=0; i<d; ++i) {
            const float* row = w + size_t(i)*n;
            m.scales[i] = scale_for(row,n,limit);
            for (int k=0; k<n; ++k)
                m.weights[size_t(i)*n+k] = quantize(row[k],m.scales[i],limit);
        }
    }
    const float xs = prepare_lhs(s,x,n);
    for (int i=0; i<d; ++i) {
        int64_t sum = dot_row(s,m.weights.data()+size_t(i)*n,n,unsigned(i%4));
        out[i] = float(sum) * (xs*m.scales[i]);
    }
    return 1;
}

extern "C" void softmax(float*, int); // unchanged host normalization from llama2.c

static float attention_dot(Dense &s, const float* row, int n, int stride,
                           float lhs_scale, unsigned tile, uint64_t* counts) {
    const int limit = s.bits == 14 ? 16383 : 127;
    const float rs = scale_for(row,n,limit,stride);
    s.dynamic_row.resize(n);
    for (int i=0; i<n; ++i) s.dynamic_row[i] = quantize(row[i*stride],rs,limit);
    return float(dot_row(s,s.dynamic_row.data(),n,tile,counts)) * (lhs_scale*rs);
}

extern "C" int thpu_attention_head(float* out, float* scores, const float* query,
                                    const float* keys, const float* values,
                                    int width, int positions, int kv_stride, int head) {
    auto &s = *active;
    if (!s.attention || !s.mode) return 0;
    const float qs = prepare_lhs(s,query,width);
    const float divisor = std::sqrt(float(width));
    for (int t=0; t<positions; ++t)
        scores[t] = attention_dot(s,keys+t*kv_stride,width,1,qs,(head+t)%4,s.qk) / divisor;
    softmax(scores,positions);
    const float as = prepare_lhs(s,scores,positions);
    for (int channel=0; channel<width; ++channel)
        out[channel] = attention_dot(s,values+channel,positions,kv_stride,as,(head+channel)%4,s.av);
    return 1;
}
