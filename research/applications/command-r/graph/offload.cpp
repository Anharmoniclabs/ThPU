// Linux/ELF interposition for the pinned, dynamically linked llama.cpp driver.
// Replace selected GGML matmul nodes before evaluation. The CPU scheduler
// invokes the custom op, whose output is the activation for the rest of llama.
#include "ggml.h"
#include "ggml-backend.h"
#include "projection.h"
#include "tgpu_host.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <vector>

namespace {
constexpr char value_weight[] = "blk.0.attn_v.weight";
std::atomic<uint64_t> completed{0};

[[noreturn]] void fail(const char *reason) {
    std::fprintf(stderr, "THPU_PROJECTION_ERROR %s\n", reason);
    std::fflush(stderr);
    std::abort();
}

char mode() {
    static const char value = []() {
        const char *s = std::getenv("THPU_VPROJ");
        if (!s) return 'A';
        if (s[0] && !s[1] && std::strchr("ATZ", s[0])) return s[0];
        fail("THPU_VPROJ must be A, T, or Z");
    }();
    return value;
}
int layer_count() {
    static const int layers = []() {
        const char *s = std::getenv("THPU_DECODER_LAYERS");
        if (!s) return 0;
        char *end;
        const long n = std::strtol(s, &end, 10);
        if (s == end || *end || n < 0 || n > 40)
            fail("THPU_DECODER_LAYERS must be in 0..40");
        return static_cast<int>(n);
    }();
    return layers;
}
bool selected(const char *name) {
    if (!name || mode() == 'A') return false;
    if (!layer_count() || mode() == 'Z') return std::strcmp(name, value_weight) == 0;
    if (std::strncmp(name, "blk.", 4) != 0) return false;
    char *suffix;
    long layer = std::strtol(name + 4, &suffix, 10);
    if (suffix == name + 4 || layer < 0 || layer >= layer_count()) return false;
    for (const char *projection : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                                   ".attn_output.weight", ".ffn_up.weight",
                                   ".ffn_gate.weight", ".ffn_down.weight"}) {
        if (std::strcmp(suffix, projection) == 0) return true;
    }
    return false;
}

void execute(ggml_tensor *dst, int ith, int, void *weight_name) {
    // GGML invokes every worker in a multithreaded graph, then barriers.
    // Worker zero owns the single emulated tile and all destination writes.
    if (ith != 0) return;
    const auto start = std::chrono::steady_clock::now();
    const auto *w = dst->src[0], *x = dst->src[1];
    for (const ggml_tensor *t : {w, x, static_cast<const ggml_tensor *>(dst)}) {
        if (!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer))
            fail("custom op requires host-accessible GGML buffers");
    }
    if (x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        !ggml_is_contiguous_rows(w)) fail("unexpected projection layout");

    const int width = static_cast<int>(w->ne[0]);
    const int64_t rows = w->ne[1], tokens = x->ne[1];
    const auto *traits = ggml_get_type_traits(w->type);
    if (!traits || !traits->to_float) fail("GGUF weight type lacks a dequantizer");
    if (std::strcmp(tgpu_abi_version(), "anharmoniclabs.tgpu.host.1") != 0)
        fail("unexpected emulated tile ABI");
    std::unique_ptr<void, decltype(&tgpu_destroy)> tile(tgpu_create(), tgpu_destroy);
    if (!tile || tgpu_reset(tile.get())) fail("emulated tile initialization failed");

    std::vector<float> weights(width);
    uint64_t products = 0, instructions = 0, nonzero = 0;
    for (int64_t row = 0; row < rows; ++row) {
        const auto *packed = static_cast<const char *>(w->data) + row * w->nb[1];
        traits->to_float(packed, weights.data(), width);
        for (int64_t t = 0; t < tokens; ++t) {
            const auto *x_data = static_cast<const char *>(x->data) + t * x->nb[1];
            auto *out_data = static_cast<char *>(dst->data) + t * dst->nb[1];
            float *out = reinterpret_cast<float *>(out_data) + row;
            int status = thpu_project_row(tile.get(), weights.data(),
                    reinterpret_cast<const float *>(x_data), width, out, &instructions, &products);
            if (status || !std::isfinite(*out)) fail("tile row dispatch failed");
            nonzero += *out != 0.0f;
            if (mode() == 'Z') *out = 0.0f;
        }
    }
    const uint64_t expected = uint64_t(width) * rows * tokens;
    if (products != expected || instructions < (expected + 3) / 4)
        fail("incomplete tile work count");
    const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    // May be a GGML scheduler staging copy. The originating graph weight is
    // identified by the op's persistent userdata, independently of buffer names.
    std::fprintf(stderr, "THPU_VPROJ mode=%c name=%s width=%d rows=%lld tokens=%lld "
                 "products=%llu instructions=%llu nonzero_before_control=%llu ms=%.6f\n",
                 mode(), static_cast<const char *>(weight_name), width, (long long) rows, (long long) tokens,
                 (unsigned long long) products, (unsigned long long) instructions,
                 (unsigned long long) nonzero, ms);
    completed.fetch_add(1, std::memory_order_release);
}

} // namespace

extern "C" uint64_t thpu_completed_projections() {
    return completed.load(std::memory_order_acquire);
}

extern "C" ggml_tensor *ggml_mul_mat(ggml_context *ctx, ggml_tensor *w, ggml_tensor *x) {
    if (selected(w->name)) {
        if (w->ne[0] <= 0 || w->ne[0] > std::numeric_limits<int>::max() ||
            w->ne[0] != x->ne[0] || w->ne[1] <= 0 || x->ne[1] <= 0 ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1)
            fail("unsupported projection shape");
        ggml_tensor *inputs[] = {w, x};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1,
                              inputs, 2, execute, 1, w->name);
    }
    using Mul = decltype(&ggml_mul_mat);
    static const auto native = reinterpret_cast<Mul>(dlsym(RTLD_NEXT, "ggml_mul_mat"));
    if (!native) fail("could not resolve native ggml_mul_mat");
    return native(ctx, w, x);
}
