#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

// NeoX indexing pairs channel p with p + head_dim/2. Qwen2 uses this
// rotation on query and key heads. Angles depend on position and pair only.
inline void thpu_neox_rotate(float * x, const int32_t * pos, int heads, int tokens,
                             int dim, float base, float freq_scale, float ext_factor,
                             float attn_factor, float corr_low, float corr_high) {
    const int half = dim / 2;
    const float theta_scale = std::pow(base, -2.0f / dim);
    const float magnitude = ext_factor == 0.0f ? attn_factor :
        attn_factor * (1.0f + 0.1f * std::log(1.0f / freq_scale));
    for (int pair = 0; pair < half; ++pair) {
        const float omega = std::pow(theta_scale, static_cast<float>(pair));
        const float ramp = (pair - corr_low) / std::max(0.001f, corr_high - corr_low);
        const float mix = (1.0f - std::min(1.0f, std::max(0.0f, ramp))) * ext_factor;
        for (int token = 0; token < tokens; ++token) {
            const float raw = pos[token] * omega;
            const float angle = ext_factor == 0.0f ? raw * freq_scale :
                (raw * freq_scale) * (1.0f - mix) + raw * mix;
            const float c = std::cos(angle) * magnitude;
            const float s = std::sin(angle) * magnitude;
            for (int head = 0; head < heads; ++head) {
                float * a = x + (static_cast<size_t>(token) * heads + head) * dim + pair;
                const float lo = a[0], hi = a[half];
                a[0] = lo * c - hi * s;
                a[half] = lo * s + hi * c;
            }
        }
    }
}
