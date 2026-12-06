#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <immintrin.h>
#include <string>
#include <vector>

namespace thpu::profiler {

enum class Stage : uint8_t {
  ApiIntercept = 0,
  OperandExpand = 1,
  TileExec = 2,
  DataMove = 3,
  Count = 4
};

inline uint64_t now_ns() noexcept {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL +
         static_cast<uint64_t>(ts.tv_nsec);
}

struct alignas(64) StageCounters {
  uint64_t total_ns[static_cast<size_t>(Stage::Count)]{};
  uint64_t calls[static_cast<size_t>(Stage::Count)]{};

  void record(Stage s, uint64_t elapsed_ns) noexcept {
    const auto idx = static_cast<size_t>(s);
    total_ns[idx] += elapsed_ns;
    calls[idx] += 1;
  }

  uint64_t sum_ns() const noexcept {
    uint64_t s = 0;
    for (size_t i = 0; i < static_cast<size_t>(Stage::Count); ++i) s += total_ns[i];
    return s;
  }
};

struct alignas(32) Vertex4f {
  float x, y, z, w;
};

struct alignas(32) Mat4f {
  float m[16];
};

// Lock-free single-producer / single-consumer ring buffer for zero-copy vertex batching
template <size_t Capacity>
class alignas(64) VertexRingBuffer {
  static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of two");

 public:
  bool push_batch(const Vertex4f* src, size_t count) noexcept {
    const size_t head = head_.load(std::memory_order_relaxed);
    const size_t tail = tail_.load(std::memory_order_acquire);
    if (Capacity - (head - tail) < count) return false;
    for (size_t i = 0; i < count; ++i) {
      buf_[(head + i) & (Capacity - 1)] = src[i];
    }
    head_.store(head + count, std::memory_order_release);
    return true;
  }

  size_t pop_batch(Vertex4f* dst, size_t max_count) noexcept {
    const size_t tail = tail_.load(std::memory_order_relaxed);
    const size_t head = head_.load(std::memory_order_acquire);
    const size_t avail = head - tail;
    const size_t n = avail < max_count ? avail : max_count;
    for (size_t i = 0; i < n; ++i) {
      dst[i] = buf_[(tail + i) & (Capacity - 1)];
    }
    tail_.store(tail + n, std::memory_order_release);
    return n;
  }

 private:
  alignas(64) std::atomic<size_t> head_{0};
  alignas(64) std::atomic<size_t> tail_{0};
  alignas(64) std::array<Vertex4f, Capacity> buf_{};
};

inline void transform_batch_scalar(const Mat4f& m, const Vertex4f* in,
                                   Vertex4f* out, size_t n) noexcept {
  for (size_t i = 0; i < n; ++i) {
    const float x = in[i].x, y = in[i].y, z = in[i].z, w = in[i].w;
    out[i].x = m.m[0] * x + m.m[4] * y + m.m[8] * z + m.m[12] * w;
    out[i].y = m.m[1] * x + m.m[5] * y + m.m[9] * z + m.m[13] * w;
    out[i].z = m.m[2] * x + m.m[6] * y + m.m[10] * z + m.m[14] * w;
    out[i].w = m.m[3] * x + m.m[7] * y + m.m[11] * z + m.m[15] * w;
  }
}

inline void transform_batch_simd(const Mat4f& m, const Vertex4f* in,
                                 Vertex4f* out, size_t n) noexcept {
#if defined(__SSE__)
  const __m128 c0 = _mm_loadu_ps(&m.m[0]);
  const __m128 c1 = _mm_loadu_ps(&m.m[4]);
  const __m128 c2 = _mm_loadu_ps(&m.m[8]);
  const __m128 c3 = _mm_loadu_ps(&m.m[12]);
  for (size_t i = 0; i < n; ++i) {
    const __m128 vx = _mm_set1_ps(in[i].x);
    const __m128 vy = _mm_set1_ps(in[i].y);
    const __m128 vz = _mm_set1_ps(in[i].z);
    const __m128 vw = _mm_set1_ps(in[i].w);
    __m128 res = _mm_add_ps(_mm_add_ps(_mm_mul_ps(c0, vx), _mm_mul_ps(c1, vy)),
                            _mm_add_ps(_mm_mul_ps(c2, vz), _mm_mul_ps(c3, vw)));
    _mm_storeu_ps(&out[i].x, res);
  }
#else
  transform_batch_scalar(m, in, out, n);
#endif
}

}  // namespace thpu::profiler
