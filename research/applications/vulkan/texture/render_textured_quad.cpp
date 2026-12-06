#include "tile_sampler.hpp"

#include <cstdio>
#include <fstream>
#include <vector>

using namespace thpu::graphics;

static void write_ppm(const char* path, uint32_t w, uint32_t h, const std::vector<RGBA8>& fb) {
  std::ofstream out(path, std::ios::binary);
  out << "P6\n" << w << " " << h << "\n255\n";
  for (const auto& p : fb) {
    out.put(static_cast<char>(p.r));
    out.put(static_cast<char>(p.g));
    out.put(static_cast<char>(p.b));
  }
}

static std::vector<RGBA8> render_quad(const TileTexture2D& tex, uint32_t w, uint32_t h) {
  std::vector<RGBA8> fb(static_cast<size_t>(w) * h);
  for (uint32_t y = 0; y < h; ++y) {
    const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
    for (uint32_t x = 0; x < w; ++x) {
      const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
      fb[static_cast<size_t>(y) * w + x] = sample_bilinear(tex, u, v, AddressMode::Repeat);
    }
  }
  return fb;
}

int main() {
  constexpr uint32_t kTex = 64;
  constexpr uint32_t kFb = 128;
  std::vector<RGBA8> linear(kTex * kTex);
  for (uint32_t y = 0; y < kTex; ++y) {
    for (uint32_t x = 0; x < kTex; ++x) {
      const bool checker = ((x / 8) + (y / 8)) % 2 == 0;
      linear[y * kTex + x] = checker ? RGBA8{40, 180, 240, 255} : RGBA8{240, 90, 40, 255};
    }
  }

  TileTexture2D tex = TileTexture2D::from_linear(kTex, kTex, linear);
  auto fb_normal = render_quad(tex, kFb, kFb);
  write_ppm("evidence/bottlenecks-v2/quad_normal.ppm", kFb, kFb, fb_normal);

  // Perturb a 16x16 tile region in Morton memory
  for (uint32_t y = 16; y < 32; ++y) {
    for (uint32_t x = 16; x < 32; ++x) {
      tex.swizzled_texels[morton2d(x, y)] = {255, 255, 0, 255};
    }
  }
  auto fb_perturbed = render_quad(tex, kFb, kFb);
  write_ppm("evidence/bottlenecks-v2/quad_perturbed.ppm", kFb, kFb, fb_perturbed);

  size_t changed_pixels = 0;
  for (size_t i = 0; i < fb_normal.size(); ++i) {
    if (fb_normal[i].r != fb_perturbed[i].r ||
        fb_normal[i].g != fb_perturbed[i].g ||
        fb_normal[i].b != fb_perturbed[i].b) {
      ++changed_pixels;
    }
  }

  const bool pass = changed_pixels > 500;
  std::printf(
      "{\n"
      "  \"track\": \"vulkan_textured_quad_framebuffer\",\n"
      "  \"framebuffer_size\": \"%ux%u\",\n"
      "  \"changed_pixels_on_tile_perturbation\": %zu,\n"
      "  \"artifacts\": [\"evidence/bottlenecks-v2/quad_normal.ppm\", \"evidence/bottlenecks-v2/quad_perturbed.ppm\"],\n"
      "  \"pass\": %s\n"
      "}\n",
      kFb, kFb, changed_pixels, pass ? "true" : "false");
  return pass ? 0 : 1;
}
