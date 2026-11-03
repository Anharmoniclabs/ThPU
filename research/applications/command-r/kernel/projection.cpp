#include "projection.h"
#include "tgpu_host.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {
constexpr int block_size = 64;
constexpr int lanes = 4;
constexpr int qmax = 32767;
constexpr uint32_t stencil4 = 0x12u << 26;
constexpr uint32_t qmul = 0x03u << 26;

// The symmetric code range leaves room to negate either endpoint on a tile port.
int16_t encode(float value, double inverse_scale) {
    return static_cast<int16_t>(std::lround(value * inverse_scale));
}

bool valid(const tgpu_wire_outputs &out) {
    return out.out_valid && !out.illegal;
}
}

extern "C" int thpu_project_row(void *tile, const float *weights, const float *activation,
                                int width, float *dst, uint64_t *instructions,
                                uint64_t *products) {
    if (!tile || !weights || !activation || width <= 0 || !dst || !instructions || !products)
        return -1;

    // Fixed stack buffers keep the host working set independent of model size.
    tgpu_wire_inputs groups[block_size / lanes]{};
    tgpu_wire_outputs sums[block_size / lanes];
    tgpu_wire_inputs retry[lanes]{};
    tgpu_wire_outputs scalars[lanes];
    for (auto &in : groups) { in.instruction = stencil4; in.valid = 1; }
    for (auto &in : retry) { in.instruction = qmul; in.valid = 1; }
    uint64_t dispatched = 0;
    double result = 0;

    for (int start = 0; start < width; ) {
        const int size = std::min(block_size, width - start);
        double max_w = 0, max_x = 0;
        for (int i = 0; i < size; ++i) {
            const double w = weights[start + i], x = activation[start + i];
            if (!std::isfinite(w) || !std::isfinite(x)) return -2;
            max_w = std::max(max_w, std::abs(w));
            max_x = std::max(max_x, std::abs(x));
        }
        const double inv_w = max_w ? qmax / max_w : 0;
        const double inv_x = max_x ? qmax / max_x : 0;
        const int count = (size + lanes - 1) / lanes;
        for (int g = 0; g < count; ++g) {
            int16_t x[lanes]{}, w[lanes]{};
            for (int k = 0; k < std::min(lanes, size - lanes * g); ++k) {
                const int i = start + g * lanes + k;
                x[k] = encode(activation[i], inv_x);
                w[k] = encode(weights[i], inv_w);
            }
            // STENCIL4 computes sum((center - neighbor) * edge_weight).
            // center = 0 and neighbor = -x turn this into a four-term dot.
            auto &in = groups[g];
            in.north = -x[0]; in.south = -x[1]; in.east = -x[2]; in.west = -x[3];
            in.wn = w[0]; in.ws = w[1]; in.we = w[2]; in.ww = w[3];
        }
        if (tgpu_step_batch(tile, groups, sums, count) != 0) return -3;
        dispatched += count;
        int64_t block_sum = 0;
        for (int g = 0; g < count; ++g) {
            if (!valid(sums[g])) return -3;
            if (!sums[g].saturation) {
                block_sum += sums[g].result;
                continue;
            }
            // All individual symmetric Q15 products fit. If the 4-term
            // output saturates, reissue its real lanes through the tile ALU.
            const auto &in = groups[g];
            retry[0].a = -in.north; retry[0].b = in.wn;
            retry[1].a = -in.south; retry[1].b = in.ws;
            retry[2].a = -in.east;  retry[2].b = in.we;
            retry[3].a = -in.west;  retry[3].b = in.ww;
            const int used = std::min(lanes, size - lanes * g);
            if (tgpu_step_batch(tile, retry, scalars, used) != 0) return -3;
            dispatched += used;
            for (int k = 0; k < used; ++k) {
                if (!valid(scalars[k]) || scalars[k].saturation) return -3;
                block_sum += scalars[k].result;
            }
        }
        // The tile returns Q15-rounded products. Undo the two encodes and
        // account for its 15-bit right shift before combining scale blocks.
        result += block_sum * ((32768.0 / (double(qmax) * qmax)) * max_w * max_x);
        start += size;
    }
    if (!std::isfinite(result) || std::abs(result) > std::numeric_limits<float>::max())
        return -4;
    *dst = static_cast<float>(result);
    *instructions += dispatched;
    *products += static_cast<uint64_t>(width);
    return 0;
}
