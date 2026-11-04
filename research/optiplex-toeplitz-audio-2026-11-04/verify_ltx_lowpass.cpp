// Isolated probe of the deployed GGML lowpass operator. No inference hooks.
#include "ggml.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 5) return 2; // coefficients.f32, input.f32, output.f32, timings.txt
    constexpr int n = 513, channels = 6, taps = 12;
    std::vector<float> weights(taps), input(n*channels);
    std::ifstream wfile(argv[1], std::ios::binary), xfile(argv[2], std::ios::binary);
    if (!wfile.read(reinterpret_cast<char *>(weights.data()), taps*4) ||
        !xfile.read(reinterpret_cast<char *>(input.data()), input.size()*4)) return 3;
    ggml_init_params params{64*1024*1024, nullptr, false};
    auto ctx = ggml_init(params);
    auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, channels, 1);
    auto filter = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, taps, 1, 1);
    for (int i = 0; i < n*channels; ++i) static_cast<float *>(x->data)[i] = input[i];
    ggml_fp32_to_fp16_row(weights.data(), static_cast<ggml_fp16_t *>(filter->data), taps);
    // The same left=5/right=6 replication and stride=2 as Activation1D.
    auto first = ggml_view_2d(ctx, x, 1, channels, x->nb[1], 0);
    auto last = ggml_view_2d(ctx, x, 1, channels, x->nb[1], (n-1)*x->nb[0]);
    auto padded = ggml_concat(ctx, ggml_repeat_4d(ctx, first, 5, channels, 1, 1), x, 0);
    padded = ggml_concat(ctx, padded, ggml_repeat_4d(ctx, last, 6, channels, 1, 1), 0);
    auto tiled = ggml_repeat_4d(ctx, filter, taps, 1, channels, 1);
    auto output = ggml_conv_1d_dw(ctx, tiled, padded, 2, 0, 1);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    if (output->ne[0] != 257 || output->ne[1] != channels) return 4;
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) return 5;
    std::ofstream timings(argv[4]);
    for (int i = 0; i < 31; ++i) {
        auto start = std::chrono::steady_clock::now();
        if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) return 6;
        timings << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count() << '\n';
    }
    std::ofstream out(argv[3], std::ios::binary);
    out.write(static_cast<char *>(output->data), ggml_nbytes(output));
    ggml_free(ctx);
    return out ? 0 : 7;
}
