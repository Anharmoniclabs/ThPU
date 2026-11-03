#pragma once
#include "thpu_neox_cpu.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unistd.h>
#include <vector>

// Transfer logical activation elements only, including from strided Q/K views.
// Leave holes in strided destinations intact, including when dst aliases src.
static void thpu_copy_heads(float * packed, const ggml_tensor * t, bool to_host, cudaStream_t stream) {
    const size_t width = t->ne[0] * sizeof(float);
    char * device = static_cast<char *>(t->data);
    if (t->nb[1] == width && t->nb[2] == width * t->ne[1]) {
        const size_t bytes = width * t->ne[1] * t->ne[2];
        if (to_host) CUDA_CHECK(cudaMemcpyAsync(packed, device, bytes, cudaMemcpyDeviceToHost, stream));
        else CUDA_CHECK(cudaMemcpyAsync(device, packed, bytes, cudaMemcpyHostToDevice, stream));
        return;
    }
    for (int64_t i = 0; i < t->ne[2]; ++i) {
        float * h = packed + i * t->ne[1] * t->ne[0];
        char * d = device + i * t->nb[2];
        if (to_host) CUDA_CHECK(cudaMemcpy2DAsync(h, width, d, t->nb[1], width, t->ne[1], cudaMemcpyDeviceToHost, stream));
        else CUDA_CHECK(cudaMemcpy2DAsync(d, t->nb[1], h, width, width, t->ne[1], cudaMemcpyHostToDevice, stream));
    }
}

template<class Native>
static bool thpu_neox_dispatch(const ggml_tensor * src, const ggml_tensor * pos, ggml_tensor * dst,
                               int dim, float base, float freq_scale, float ext, float attn,
                               float corr_low, float corr_high, cudaStream_t stream, Native native) {
    const char * mode = std::getenv("THPU_HOOK_MODE");
    if (!mode || std::strcmp(mode, "off") == 0) return false;
    GGML_ASSERT(std::strcmp(mode, "on") == 0);
    // Pinned ggml reads this switch by presence when graph state initializes.
    // Require it in the fresh worker and also check the actual stream below.
    GGML_ASSERT(std::getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr);
    if (src->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || pos->type != GGML_TYPE_I32 ||
        src->ne[3] != 1 || src->ne[0] != dim || dim <= 0 || dim % 2 || !ggml_are_same_shape(src, dst) ||
        src->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || !ggml_is_contiguous(pos) ||
        ggml_nelements(pos) < src->ne[2] || base <= 0 || freq_scale <= 0) return false;

    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    GGML_ASSERT(capture == cudaStreamCaptureStatusNone);
    const int heads = src->ne[1], tokens = src->ne[2];
    const size_t elements = static_cast<size_t>(heads) * tokens * dim;
    const size_t bytes = elements * sizeof(float), pos_bytes = tokens * sizeof(int32_t);
    const char * path = std::getenv("THPU_HOOK_TRACE");
    GGML_ASSERT(path && *path);
    const char * check = std::getenv("THPU_HOOK_VALIDATE");
    const bool verify = check && std::strcmp(check, "1") == 0;

    std::vector<float> x(elements);
    std::vector<int32_t> positions(tokens);
    thpu_copy_heads(x.data(), src, true, stream);
    CUDA_CHECK(cudaMemcpyAsync(positions.data(), pos->data, pos_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    thpu_neox_rotate(x.data(), positions.data(), heads, tokens, dim, base, freq_scale, ext,
                     attn, corr_low, corr_high);

    double rel_l2 = 0, max_abs = 0, max_ref = 0;
    bool finite = true;
    for (float v : x) finite = finite && std::isfinite(v);
    if (verify) {
        // src on device is still unchanged; even an in-place native op is safe.
        native();
        std::vector<float> ref(elements);
        thpu_copy_heads(ref.data(), dst, true, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double err2 = 0, norm2 = 0;
        for (size_t i = 0; i < elements; ++i) {
            finite = finite && std::isfinite(ref[i]);
            const double d = static_cast<double>(x[i]) - ref[i];
            err2 += d*d;
            norm2 += static_cast<double>(ref[i]) * ref[i];
            max_abs = std::max(max_abs, std::abs(d));
            max_ref = std::max(max_ref, std::abs(static_cast<double>(ref[i])));
        }
        rel_l2 = std::sqrt(err2 / std::max(norm2, 1e-300));
        finite = finite && std::isfinite(rel_l2);
    }
    thpu_copy_heads(x.data(), dst, false, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream)); // host buffer must outlive H2D

    FILE * file = std::fopen(path, "a");
    GGML_ASSERT(file != nullptr);
    int wrote = std::fprintf(file,
        "{\"pid\":%ld,\"op\":\"rope_neox\",\"backend\":\"cpu\",\"requested_backend\":\"cuda\","
        "\"input_bytes\":%zu,\"position_bytes\":%zu,\"output_bytes\":%zu,"
        "\"transfer_d2h_bytes\":%zu,\"transfer_h2d_bytes\":%zu,\"rotation_pairs\":%zu,"
        "\"heads\":%d,\"positions\":%d,\"head_dim\":%d,\"native_checked\":%s,"
        "\"finite\":%s,\"relative_l2\":%.12g,\"max_abs_error\":%.12g,\"max_abs_reference\":%.12g}\n",
        static_cast<long>(getpid()), bytes, pos_bytes, bytes, bytes + pos_bytes + (verify ? bytes : 0),
        bytes, elements/2, heads, tokens, dim, verify ? "true" : "false", finite ? "true" : "false",
        finite ? rel_l2 : -1.0, finite ? max_abs : -1.0, finite ? max_ref : -1.0);
    const int closed = std::fclose(file);
    GGML_ASSERT(wrote > 0 && closed == 0);
    GGML_ASSERT(finite && (!verify || rel_l2 <= 5e-5));
    return true;
}
