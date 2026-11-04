// Isolated Grok layer-0 V projection experiment. Existing Q4_K bytes stay packed.
#include "fabric.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

constexpr int width = 6144, rows = 1024, block = 256, blocks = width / block;
struct WeightBlock { uint16_t d, minimum; uint8_t scale_bits[12], quants[128]; };
struct ActBlock { float d; int8_t quants[256]; int16_t sums[16]; };
static_assert(sizeof(WeightBlock) == 144 && sizeof(ActBlock) == 292);
using Time = std::chrono::steady_clock;

float tile_dot(const WeightBlock *weights, const ActBlock *acts, void *bank, unsigned lane, bool fault) {
    std::array<tgpu_wire_inputs, block> request{};
    std::array<tgpu_wire_outputs, block> response{};
    for (auto &v : request) { v.valid = 1; v.instruction = 3u << 26; }
    float total = 0;
    for (int b = 0; b < blocks; ++b) {
        auto &w = weights[b];
        auto &a = acts[b];
        for (int k = 0; k < block; ++k) {
            uint8_t packed = w.quants[(k/64)*32 + k%32];
            int nibble = ((k/32)%2) ? (packed >> 4) : (packed & 15);
            request[k].a = int16_t(nibble * 256);
            request[k].b = int16_t(a.quants[k] * 128);
        }
        if (thpu_fabric_batch(bank, lane, request.data(), response.data(), block))
            throw std::runtime_error("Tile rejected QMUL batch");
        int weighted = 0, offset = 0;
        const auto *s = w.scale_bits;
        for (int g = 0; g < 8; ++g) {
            int scale = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
            int minimum = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
            int dot = 0;
            for (int k = g*32; k < (g+1)*32; ++k) {
                auto &v = response[k];
                if (!v.out_valid || v.illegal || v.saturation) throw std::runtime_error("Invalid tile return");
                dot += fault ? 0 : v.result;
            }
            weighted += scale*dot;
            offset += minimum*(a.sums[g*2]+a.sums[g*2+1]);
        }
        total += a.d*(ggml_fp16_to_fp32(w.d)*weighted - ggml_fp16_to_fp32(w.minimum)*offset);
    }
    return total;
}

int main(int argc, char **argv) {
    if (argc != 2) { std::fprintf(stderr,"Usage: native_projection verified-value.q4k\n"); return 2; }
    std::vector<WeightBlock> weights(rows*blocks);
    std::ifstream input(argv[1], std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(weights.data()), weights.size()*sizeof(WeightBlock)) ||
        input.peek() != std::char_traits<char>::eof()) throw std::runtime_error("Wrong matrix size");
    ggml_cpu_init();
    auto wt = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
    if (!wt || !wt->vec_dot || wt->vec_dot_type != GGML_TYPE_Q8_K) return 2;
    auto at = ggml_get_type_traits_cpu(wt->vec_dot_type);
    if (!at || !at->from_float) return 2;
    std::vector<float> x(width), ref(rows);
    uint32_t state = 314;
    for (auto &v : x) { state = state*1664525u + 1013904223u; v = (int(state >> 8) - 8388608)/8388608.0f; }
    std::vector<ActBlock> acts(blocks);
    at->from_float(x.data(), acts.data(), width);
    auto oracle = [&]() {
        for (int row = 0; row < rows; ++row)
            wt->vec_dot(width, &ref[row], 0, &weights[row*blocks], 0, acts.data(), 0, 1);
    };
    oracle();
    auto elapsed_ms = [](Time::time_point t) { return std::chrono::duration<double,std::milli>(Time::now()-t).count(); };
    std::array<double,5> oracle_times{};
    for (auto &ms : oracle_times) { auto begin=Time::now(); oracle(); ms=elapsed_ms(begin); }
    std::sort(oracle_times.begin(),oracle_times.end());
    std::printf("{\"oracle\":\"pinned GGML Q4_K x Q8_K single-thread row dots\",\"oracle_ms_median_5\":%.6f,\"rows\":%d,\"width\":%d,\"samples\":[",oracle_times[2],rows,width);
    bool first = true;
    std::vector<float> clean_output;
    for (int tiles : {4,8}) for (int workers : {1,2,3,4}) {
        using Bank = std::unique_ptr<void,decltype(&thpu_fabric_destroy)>;
        std::vector<Bank> banks;
        for (int i=0; i<tiles/4;++i) {
            banks.emplace_back(thpu_fabric_create(),thpu_fabric_destroy);
            if (!banks.back()) throw std::runtime_error("Fabric unavailable");
        }
        std::vector<float> result(rows);
        auto execute = [&](bool fault) {
            auto worker = [&](int w) {
                for (int addr=w;addr<tiles;addr+=workers)
                    for (int row=addr*(rows/tiles);row<(addr+1)*(rows/tiles);++row)
                        result[row] = tile_dot(&weights[row*blocks], acts.data(), banks[addr/4].get(), addr%4, fault && addr==tiles-1);
            };
            std::vector<std::thread> pool;
            for (int w=1;w<workers;++w) pool.emplace_back(worker,w);
            worker(0);
            for (auto &thread : pool) thread.join();
        };
        execute(false);
        if (clean_output.empty()) clean_output=result;
        if (result!=clean_output) throw std::runtime_error("Partition changed row values");
        std::array<double,5> times{};
        for (auto &ms : times) { auto begin=Time::now(); execute(false); ms=elapsed_ms(begin); }
        if(result!=clean_output) return 3;
        std::sort(times.begin(), times.end());
        double sq=0, norm=0, max_error=0;
        for (int i=0;i<rows;++i) {
            double err = double(result[i])-ref[i];
            sq+=err*err; norm+=double(ref[i])*ref[i]; max_error=std::max(max_error,std::abs(err));
        }
        double rel=std::sqrt(sq/norm);
        if (!(rel<1e-5)) throw std::runtime_error("Native projection tolerance exceeded");
        for (int a=0;a<tiles;++a) if (thpu_fabric_completed(banks[a/4].get(),a%4)!=6ULL*rows*width/tiles) return 4;
        execute(true);
        int changed=0;
        for (int i=0;i<rows;++i) if (result[i]!=clean_output[i]) {
            if (i<rows-rows/tiles) throw std::runtime_error("Fault outside tile");
            ++changed;
        }
        if (!changed) return 5;
        std::printf("%s{\"tiles\":%d,\"workers\":%d,\"median_ms\":%.6f,\"relative_l2\":%.9g,\"max_abs\":%.9g,\"qmul_per_tile_per_clean_pass\":%d,\"fault_changed_rows\":%d}",first?"":",",tiles,workers,times[2],rel,max_error,rows*width/tiles,changed);
        first=false;
    }
    std::puts("]}");
}
