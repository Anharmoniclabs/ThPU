#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace thpu::graphics {

enum class AddressMode : uint8_t { Repeat = 0, ClampToEdge = 1 };

struct RGBA8 {
  uint8_t r, g, b, a;
};

// 2D Morton (Z-order) index for 16x16 cache-friendly tile addressing
inline uint32_t part1by1(uint32_t x) noexcept {
  x &= 0x0000ffffu;
  x = (x ^ (x << 8)) & 0x00ff00ffu;
  x = (x ^ (x << 4)) & 0x0f0f0f0fu;
  x = (x ^ (x << 2)) & 0x33333333u;
  x = (x ^ (x << 1)) & 0x55555555u;
  return x;
}

inline uint32_t morton2d(uint32_t x, uint32_t y) noexcept {
  return part1by1(x) | (part1by1(y) << 1);
}

struct TileTexture2D {
  uint32_t width = 0;
  uint32_t height = 0;
  std::vector<RGBA8> swizzled_texels;

  static TileTexture2D from_linear(uint32_t w, uint32_t h, const std::vector<RGBA8>& linear) {
    TileTexture2D tex;
    tex.width = w;
    tex.height = h;
    tex.swizzled_texels.resize(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        tex.swizzled_texels[morton2d(x, y)] = linear[static_cast<size_t>(y) * w + x];
      }
    }
    return tex;
  }

  RGBA8 fetch(int32_t x, int32_t y, AddressMode mode) const noexcept {
    if (mode == AddressMode::Repeat) {
      x = ((x % static_cast<int32_t>(width)) + static_cast<int32_t>(width)) %
          static_cast<int32_t>(width);
      y = ((y % static_cast<int32_t>(height)) + static_cast<int32_t>(height)) %
          static_cast<int32_t>(height);
    } else {
      x = std::clamp(x, 0, static_cast<int32_t>(width) - 1);
      y = std::clamp(y, 0, static_cast<int32_t>(height) - 1);
    }
    return swizzled_texels[morton2d(static_cast<uint32_t>(x), static_cast<uint32_t>(y))];
  }
};

inline RGBA8 sample_bilinear(const TileTexture2D& tex, float u, float v,
                             AddressMode mode = AddressMode::Repeat) noexcept {
  const float fx = u * static_cast<float>(tex.width) - 0.5f;
  const float fy = v * static_cast<float>(tex.height) - 0.5f;
  const int32_t x0 = static_cast<int32_t>(std::floor(fx));
  const int32_t y0 = static_cast<int32_t>(std::floor(fy));
  const float tx = fx - static_cast<float>(x0);
  const float ty = fy - static_cast<float>(y0);

  const RGBA8 c00 = tex.fetch(x0, y0, mode);
  const RGBA8 c10 = tex.fetch(x0 + 1, y0, mode);
  const RGBA8 c01 = tex.fetch(x0, y0 + 1, mode);
  const RGBA8 c11 = tex.fetch(x0 + 1, y0 + 1, mode);

  auto bilerp = [tx, ty](uint8_t a, uint8_t b, uint8_t c, uint8_t d) -> uint8_t {
    const float top = a + (b - a) * tx;
    const float bot = c + (d - c) * tx;
    const float val = top + (bot - top) * ty;
    return static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
  };

  return {bilerp(c00.r, c10.r, c01.r, c11.r), bilerp(c00.g, c10.g, c01.g, c11.g),
          bilerp(c00.b, c10.b, c01.b, c11.b), bilerp(c00.a, c10.a, c01.a, c11.a)};
}

}  // namespace thpu::graphics
