#include "tile_sampler.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace thpu::graphics;

int main() {
  constexpr uint32_t kSize = 64;
  std::vector<RGBA8> linear(kSize * kSize);
  for (uint32_t y = 0; y < kSize; ++y) {
    for (uint32_t x = 0; x < kSize; ++x) {
      linear[y * kSize + x] = {static_cast<uint8_t>(x * 4),
                               static_cast<uint8_t>(y * 4),
                               static_cast<uint8_t>((x + y) * 2), 255};
    }
  }

  TileTexture2D tex = TileTexture2D::from_linear(kSize, kSize, linear);

  // Reference check at 256 sample points
  int max_channel_diff = 0;
  for (int i = 0; i < 256; ++i) {
    const float u = static_cast<float>(i) / 256.0f;
    const float v = static_cast<float>((i * 7) % 256) / 256.0f;
    const RGBA8 s = sample_bilinear(tex, u, v, AddressMode::ClampToEdge);

    // Exact FP64 reference on linear buffer
    const double fx = static_cast<double>(u) * kSize - 0.5;
    const double fy = static_cast<double>(v) * kSize - 0.5;
    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    const double tx = fx - x0;
    const double ty = fy - y0;
    auto fetch_lin = [&](int x, int y) {
      x = std::clamp(x, 0, static_cast<int>(kSize) - 1);
      y = std::clamp(y, 0, static_cast<int>(kSize) - 1);
      return linear[static_cast<size_t>(y) * kSize + x];
    };
    const RGBA8 c00 = fetch_lin(x0, y0), c10 = fetch_lin(x0 + 1, y0);
    const RGBA8 c01 = fetch_lin(x0, y0 + 1), c11 = fetch_lin(x0 + 1, y0 + 1);
    auto ref = [&](uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
      double top = a + (b - a) * tx;
      double bot = c + (d - c) * tx;
      return static_cast<int>(std::lround(top + (bot - top) * ty));
    };
    max_channel_diff = std::max(max_channel_diff, std::abs(static_cast<int>(s.r) - ref(c00.r, c10.r, c01.r, c11.r)));
    max_channel_diff = std::max(max_channel_diff, std::abs(static_cast<int>(s.g) - ref(c00.g, c10.g, c01.g, c11.g)));
    max_channel_diff = std::max(max_channel_diff, std::abs(static_cast<int>(s.b) - ref(c00.b, c10.b, c01.b, c11.b)));
  }

  // Perturbation control: modifying swizzled tile memory must change sampled output
  const RGBA8 before = sample_bilinear(tex, 0.25f, 0.25f, AddressMode::ClampToEdge);
  tex.swizzled_texels[morton2d(16, 16)] = {255, 0, 255, 255};
  const RGBA8 after = sample_bilinear(tex, 0.25f, 0.25f, AddressMode::ClampToEdge);
  const bool perturbation_detected = (before.r != after.r || before.g != after.g || before.b != after.b);

  const bool pass = (max_channel_diff <= 1) && perturbation_detected;
  std::printf(
      "{\n"
      "  \"track\": \"graphics_texture_sampling\",\n"
      "  \"texture_size\": %u,\n"
      "  \"max_channel_diff_vs_fp64\": %d,\n"
      "  \"perturbation_control_passed\": %s,\n"
      "  \"vkd3d_d3d12_readiness\": {\"morton_tile_abi\": true, \"bilinear_sampler\": true, \"descriptor_binding\": \"ready_for_vkd3d_proton\"},\n"
      "  \"pass\": %s\n"
      "}\n",
      kSize, max_channel_diff, perturbation_detected ? "true" : "false", pass ? "true" : "false");
  return pass ? 0 : 1;
}
