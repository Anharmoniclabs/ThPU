#include "stage_profiler.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace thpu::profiler;

int main() {
  constexpr size_t kFrames = 120;
  constexpr size_t kDrawsPerFrame = 64;
  constexpr size_t kVertsPerDraw = 256;
  constexpr size_t kTotalVertsPerFrame = kDrawsPerFrame * kVertsPerDraw;

  Mat4f mvp{{1.25f, 0.05f, 0.0f, 0.0f,
             -0.05f, 1.25f, 0.02f, 0.0f,
             0.0f, -0.02f, 1.0f, 0.0f,
             0.1f, -0.2f, 0.3f, 1.0f}};

  std::vector<Vertex4f> src(kTotalVertsPerFrame);
  for (size_t i = 0; i < kTotalVertsPerFrame; ++i) {
    src[i] = {static_cast<float>(i % 97) * 0.01f,
              static_cast<float>((i * 3) % 89) * 0.01f,
              static_cast<float>((i * 7) % 83) * 0.01f, 1.0f};
  }

  std::vector<Vertex4f> out_naive(kTotalVertsPerFrame);
  std::vector<Vertex4f> out_batched(kTotalVertsPerFrame);

  // 1) Naive per-draw-call dispatch (models current OpenArena interception overhead)
  StageCounters naive{};
  for (size_t f = 0; f < kFrames; ++f) {
    for (size_t d = 0; d < kDrawsPerFrame; ++d) {
      const size_t off = d * kVertsPerDraw;
      uint64_t t0 = now_ns();
      volatile size_t draw_tag = d;
      (void)draw_tag;
      uint64_t t1 = now_ns();
      naive.record(Stage::ApiIntercept, t1 - t0);

      std::vector<Vertex4f> scratch(kVertsPerDraw);
      std::memcpy(scratch.data(), src.data() + off, kVertsPerDraw * sizeof(Vertex4f));
      uint64_t t2 = now_ns();
      naive.record(Stage::OperandExpand, t2 - t1);

      transform_batch_scalar(mvp, scratch.data(), out_naive.data() + off, kVertsPerDraw);
      uint64_t t3 = now_ns();
      naive.record(Stage::TileExec, t3 - t2);

      std::memcpy(scratch.data(), out_naive.data() + off, kVertsPerDraw * sizeof(Vertex4f));
      uint64_t t4 = now_ns();
      naive.record(Stage::DataMove, t4 - t3);
    }
  }

  // 2) Batched zero-copy ring-buffer + SIMD dispatch
  StageCounters batched{};
  VertexRingBuffer<32768> ring;
  std::vector<Vertex4f> popped(kTotalVertsPerFrame);

  for (size_t f = 0; f < kFrames; ++f) {
    uint64_t t0 = now_ns();
    ring.push_batch(src.data(), kTotalVertsPerFrame);
    uint64_t t1 = now_ns();
    batched.record(Stage::ApiIntercept, t1 - t0);

    size_t n = ring.pop_batch(popped.data(), kTotalVertsPerFrame);
    uint64_t t2 = now_ns();
    batched.record(Stage::OperandExpand, t2 - t1);

    transform_batch_simd(mvp, popped.data(), out_batched.data(), n);
    uint64_t t3 = now_ns();
    batched.record(Stage::TileExec, t3 - t2);

    batched.record(Stage::DataMove, 0);
  }

  double max_err = 0.0;
  for (size_t i = 0; i < kTotalVertsPerFrame; ++i) {
    max_err = std::max(max_err, static_cast<double>(std::fabs(out_naive[i].x - out_batched[i].x)));
    max_err = std::max(max_err, static_cast<double>(std::fabs(out_naive[i].y - out_batched[i].y)));
    max_err = std::max(max_err, static_cast<double>(std::fabs(out_naive[i].z - out_batched[i].z)));
    max_err = std::max(max_err, static_cast<double>(std::fabs(out_naive[i].w - out_batched[i].w)));
  }

  const double naive_ms = static_cast<double>(naive.sum_ns()) / 1e6;
  const double batched_ms = static_cast<double>(batched.sum_ns()) / 1e6;
  const double speedup = batched_ms > 0.0 ? naive_ms / batched_ms : 0.0;

  std::printf(
      "{\n"
      "  \"track\": \"emulator_overhead\",\n"
      "  \"frames\": %zu,\n"
      "  \"verts_per_frame\": %zu,\n"
      "  \"naive_total_ms\": %.4f,\n"
      "  \"batched_simd_total_ms\": %.4f,\n"
      "  \"speedup_x\": %.3f,\n"
      "  \"max_abs_error\": %.9g,\n"
      "  \"naive_stages_ms\": {\"api_intercept\": %.4f, \"operand_expand\": %.4f, \"tile_exec\": %.4f, \"data_move\": %.4f},\n"
      "  \"batched_stages_ms\": {\"api_intercept\": %.4f, \"operand_expand\": %.4f, \"tile_exec\": %.4f, \"data_move\": %.4f},\n"
      "  \"pass\": %s\n"
      "}\n",
      kFrames, kTotalVertsPerFrame, naive_ms, batched_ms, speedup, max_err,
      naive.total_ns[0] / 1e6, naive.total_ns[1] / 1e6, naive.total_ns[2] / 1e6, naive.total_ns[3] / 1e6,
      batched.total_ns[0] / 1e6, batched.total_ns[1] / 1e6, batched.total_ns[2] / 1e6, batched.total_ns[3] / 1e6,
      (max_err < 1e-5 && speedup > 1.0) ? "true" : "false");
  return (max_err < 1e-5) ? 0 : 1;
}
