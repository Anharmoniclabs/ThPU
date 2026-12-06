#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <vector>

extern "C" {
void thpu_transform_avx2_asm(const float* m, const float* in, float* out, size_t n);
void thpu_bilerp8_avx2_asm(const float* c00, const float* c10,
                           const float* c01, const float* c11,
                           const float* tx, const float* ty, float* out);
}

static inline uint64_t now_ns() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + ts.tv_nsec;
}

static inline uint32_t part1by1(uint32_t x) {
  x &= 0x0000ffffu;
  x = (x ^ (x << 8)) & 0x00ff00ffu;
  x = (x ^ (x << 4)) & 0x0f0f0f0fu;
  x = (x ^ (x << 2)) & 0x33333333u;
  x = (x ^ (x << 1)) & 0x55555555u;
  return x;
}
static inline uint32_t morton2d(uint32_t x, uint32_t y) { return part1by1(x) | (part1by1(y) << 1); }

struct RGBA8 { uint8_t r, g, b, a; };

int main() {
  constexpr int W = 640, H = 480, kFrames = 120;
  constexpr uint32_t kTex = 64;

  // Build Morton-swizzled checkerboard texture
  std::vector<RGBA8> tex(kTex * kTex);
  for (uint32_t y = 0; y < kTex; ++y)
    for (uint32_t x = 0; x < kTex; ++x) {
      bool chk = ((x / 8) + (y / 8)) % 2 == 0;
      tex[morton2d(x, y)] = chk ? RGBA8{30, 190, 250, 255} : RGBA8{245, 95, 35, 255};
    }

  // 3D cube: 24 vertices (4 per face), 12 triangles
  const float cube_pos[24 * 4] = {
    -1,-1, 1,1,  1,-1, 1,1,  1, 1, 1,1, -1, 1, 1,1, // front
     1,-1,-1,1, -1,-1,-1,1, -1, 1,-1,1,  1, 1,-1,1, // back
    -1,-1,-1,1, -1,-1, 1,1, -1, 1, 1,1, -1, 1,-1,1, // left
     1,-1, 1,1,  1,-1,-1,1,  1, 1,-1,1,  1, 1, 1,1, // right
    -1, 1, 1,1,  1, 1, 1,1,  1, 1,-1,1, -1, 1,-1,1, // top
    -1,-1,-1,1,  1,-1,-1,1,  1,-1, 1,1, -1,-1, 1,1  // bottom
  };
  const float cube_uv[24 * 2] = {
    0,0, 1,0, 1,1, 0,1,  0,0, 1,0, 1,1, 0,1,  0,0, 1,0, 1,1, 0,1,
    0,0, 1,0, 1,1, 0,1,  0,0, 1,0, 1,1, 0,1,  0,0, 1,0, 1,1, 0,1
  };
  uint32_t idx[36];
  for (uint32_t f = 0; f < 6; ++f) {
    idx[6*f+0]=4*f+0; idx[6*f+1]=4*f+1; idx[6*f+2]=4*f+2;
    idx[6*f+3]=4*f+0; idx[6*f+4]=4*f+2; idx[6*f+5]=4*f+3;
  }

  std::vector<RGBA8> fb(W * H);
  std::vector<float> zbuf(W * H);
  alignas(32) float clip[24 * 4];
  uint64_t shaded_pixels = 0;

  uint64_t t0 = now_ns();
  for (int frame = 0; frame < kFrames; ++frame) {
    std::fill(fb.begin(), fb.end(), RGBA8{15, 18, 28, 255});
    std::fill(zbuf.begin(), zbuf.end(), 1e9f);

    float a = frame * 0.04f;
    float c = std::cos(a), s = std::sin(a);
    float aspect = float(W) / float(H), f = 1.6f;
    // Column-major MVP: rotate Y + translate Z=-3.5 + perspective
    alignas(32) float mvp[16] = {
      c * f / aspect, 0, -s, -s,
      0,              f,  0,  0,
      s * f / aspect, 0,  c,  c,
      0,              0, -3.5f, 3.5f
    };

    // 1) AVX2/FMA ASM vertex transform
    thpu_transform_avx2_asm(mvp, cube_pos, clip, 24);

    // 2) Tile-free/Mesa-free rasterizer + 8-wide AVX2/FMA ASM bilinear sampler
    for (int t = 0; t < 12; ++t) {
      int i0 = idx[3*t+0], i1 = idx[3*t+1], i2 = idx[3*t+2];
      auto to_scr = [&](int i, float& sx, float& sy, float& invw) {
        invw = 1.0f / clip[4*i+3];
        sx = (clip[4*i+0] * invw * 0.5f + 0.5f) * W;
        sy = (0.5f - clip[4*i+1] * invw * 0.5f) * H;
      };
      float x0, y0, w0, x1, y1, w1, x2, y2, w2;
      to_scr(i0, x0, y0, w0); to_scr(i1, x1, y1, w1); to_scr(i2, x2, y2, w2);
      float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
      if (area <= 0.0f) continue;
      float inv_area = 1.0f / area;

      int minx = std::max(0, (int)std::floor(std::min({x0, x1, x2})));
      int maxx = std::min(W - 1, (int)std::ceil(std::max({x0, x1, x2})));
      int miny = std::max(0, (int)std::floor(std::min({y0, y1, y2})));
      int maxy = std::min(H - 1, (int)std::ceil(std::max({y0, y1, y2})));

      alignas(32) float r00[8], r10[8], r01[8], r11[8], g00[8], g10[8], g01[8], g11[8];
      alignas(32) float b00[8], b10[8], b01[8], b11[8], tx[8], ty[8], ro[8], go[8], bo[8];
      int px_idx[8];

      for (int y = miny; y <= maxy; ++y) {
        int n = 0;
        auto flush = [&]() {
          if (n == 0) return;
          for (int k = n; k < 8; ++k) { r00[k]=r10[k]=r01[k]=r11[k]=g00[k]=g10[k]=g01[k]=g11[k]=b00[k]=b10[k]=b01[k]=b11[k]=tx[k]=ty[k]=0.0f; }
          thpu_bilerp8_avx2_asm(r00, r10, r01, r11, tx, ty, ro);
          thpu_bilerp8_avx2_asm(g00, g10, g01, g11, tx, ty, go);
          thpu_bilerp8_avx2_asm(b00, b10, b01, b11, tx, ty, bo);
          for (int k = 0; k < n; ++k) {
            fb[px_idx[k]] = {uint8_t(ro[k]), uint8_t(go[k]), uint8_t(bo[k]), 255};
          }
          shaded_pixels += n;
          n = 0;
        };
        for (int x = minx; x <= maxx; ++x) {
          float px = x + 0.5f, py = y + 0.5f;
          float e0 = (x1 - x0)*(py - y0) - (y1 - y0)*(px - x0);
          float e1 = (x2 - x1)*(py - y1) - (y2 - y1)*(px - x1);
          float e2 = (x0 - x2)*(py - y2) - (y0 - y2)*(px - x2);
          if (e0 < 0 || e1 < 0 || e2 < 0) continue;
          float l0 = e1 * inv_area, l1 = e2 * inv_area, l2 = e0 * inv_area;
          float invw = l0 * w0 + l1 * w1 + l2 * w2;
          float z = 1.0f / invw;
          int pid = y * W + x;
          if (z >= zbuf[pid]) continue;
          zbuf[pid] = z;

          float u = (l0 * cube_uv[2*i0]*w0 + l1 * cube_uv[2*i1]*w1 + l2 * cube_uv[2*i2]*w2) * z;
          float v = (l0 * cube_uv[2*i0+1]*w0 + l1 * cube_uv[2*i1+1]*w1 + l2 * cube_uv[2*i2+1]*w2) * z;
          float fx = u * kTex - 0.5f, fy = v * kTex - 0.5f;
          int ix0 = (int)std::floor(fx), iy0 = (int)std::floor(fy);
          tx[n] = fx - ix0; ty[n] = fy - iy0;
          auto fetch = [&](int tx_, int ty_) {
            tx_ = ((tx_ % (int)kTex) + (int)kTex) % (int)kTex;
            ty_ = ((ty_ % (int)kTex) + (int)kTex) % (int)kTex;
            return tex[morton2d(tx_, ty_)];
          };
          RGBA8 c00 = fetch(ix0, iy0), c10 = fetch(ix0+1, iy0), c01 = fetch(ix0, iy0+1), c11 = fetch(ix0+1, iy0+1);
          r00[n]=c00.r; r10[n]=c10.r; r01[n]=c01.r; r11[n]=c11.r;
          g00[n]=c00.g; g10[n]=c10.g; g01[n]=c01.g; g11[n]=c11.g;
          b00[n]=c00.b; b10[n]=c10.b; b01[n]=c01.b; b11[n]=c11.b;
          px_idx[n] = pid;
          if (++n == 8) flush();
        }
        flush();
      }
    }
  }
  double total_s = (now_ns() - t0) / 1e9;

  std::ofstream out("/tmp/thpu_standalone_frame.ppm", std::ios::binary);
  out << "P6\n" << W << " " << H << "\n255\n";
  for (auto& p : fb) { out.put(p.r); out.put(p.g); out.put(p.b); }

  std::printf("{\n  \"pipeline\": \"thpu_standalone_no_mesa\",\n  \"resolution\": \"%dx%d\",\n  \"frames\": %d,\n  \"total_seconds\": %.4f,\n  \"fps\": %.2f,\n  \"shaded_pixels\": %llu,\n  \"frame_artifact\": \"/tmp/thpu_standalone_frame.ppm\"\n}\n",
              W, H, kFrames, total_s, kFrames / total_s, (unsigned long long)shaded_pixels);
  return 0;
}
