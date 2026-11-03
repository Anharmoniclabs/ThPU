#include "llama.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sys/resource.h>

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_model_n_params(model) != 34980831232ULL) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    auto vocab = llama_model_get_vocab(model);
    std::array<llama_token, 8> ids;
    const int count = llama_tokenize(vocab, "Hello", 5, ids.data(), ids.size(), false, false);
    if (count != 1 || llama_vocab_n_tokens(vocab) != 256000) {
        std::cerr << "Expected one token for 'Hello' and 256000 vocabulary entries, got " << count
                  << " tokens and " << llama_vocab_n_tokens(vocab) << " entries\n";
        return 4;
    }
    std::cerr << "MODEL_LOADED params=34980831232\nPROMPT_IDS " << ids[0] << '\n';
    const auto start = std::chrono::steady_clock::now();
    if (llama_decode(ctx, llama_batch_get_one(ids.data(), count)) != 0) return 5;
    const float *scores = llama_get_logits_ith(ctx, -1);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (!scores || !std::all_of(scores, scores + 256000, [](float x){ return std::isfinite(x); })) return 6;
    const int top = int(std::max_element(scores, scores + 256000) - scores);
    std::ofstream out(argv[2], std::ios::binary);
    out.write(reinterpret_cast<const char *>(scores), sizeof(float)*256000);
    out.close();
    if (!out) return 7;
    rusage mem{};
    if (getrusage(RUSAGE_SELF, &mem)) return 8;
    std::cerr << "TOP1 " << top << "\nDECODE_SECONDS " << seconds
              << "\nPEAK_RSS_KIB " << mem.ru_maxrss << '\n';
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
