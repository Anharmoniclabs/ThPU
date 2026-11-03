// Stream a greedy completion. A token is accepted only after the emulated
// tile has returned every selected projection to the live decoder graph.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void log_warnings(ggml_log_level level, const char *msg, void *) {
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN)
        std::fputs(msg, stderr);
}

static std::string format_chat(const llama_model *model, const std::string &text) {
    const char *tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) throw std::runtime_error("No chat template in the checkpoint.");
    const llama_chat_message msg{"user", text.c_str()};
    std::vector<char> buf(2048);
    int n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), buf.size());
    if (n >= static_cast<int>(buf.size())) {
        buf.resize(n + 1);
        n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), buf.size());
    }
    if (n <= 0 || n >= static_cast<int>(buf.size())) throw std::runtime_error("Cannot format chat input.");
    return std::string(buf.data(), n);
}

static int generate(int argc, char **argv) {
    if (argc != 5) throw std::runtime_error("Expected model path, prompt path, token limit and raw/chat mode.");
    const char *depth = std::getenv("THPU_DECODER_LAYERS"), *mode = std::getenv("THPU_VPROJ");
    auto completed = reinterpret_cast<uint64_t (*)()>(dlsym(RTLD_DEFAULT, "thpu_completed_projections"));
    if (!completed || !depth || !mode || std::strcmp(mode, "T") != 0)
        throw std::runtime_error("ThPU compute path is not loaded.");
    const int layers = std::stoi(depth), limit = std::stoi(argv[3]);
    if (layers < 0 || layers > 40 || limit < 1 || limit > 256)
        throw std::runtime_error("Select 0..40 decoder blocks and 1..256 generated tokens.");
    const bool chat = std::string(argv[4]) == "chat";
    if (!chat && std::string(argv[4]) != "raw") throw std::runtime_error("Expected raw or chat.");
    std::ifstream file(argv[2], std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open prompt file.");
    std::string prompt((std::istreambuf_iterator<char>(file)), {});
    if (prompt.empty() || prompt.size() > 1024*1024 || prompt.find('\0') != std::string::npos)
        throw std::runtime_error("Prompt must be nonempty UTF-8 text smaller than 1 MiB with no NUL.");
    llama_log_set(log_warnings, nullptr);
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu[] = {nullptr};
    mp.devices = cpu;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model || llama_model_n_params(model.get()) != 34980831232ULL)
        throw std::runtime_error("Expected the original Command-R 35B checkpoint.");
    if (chat) prompt = format_chat(model.get(), prompt);
    const auto *vocab = llama_model_get_vocab(model.get());
    std::vector<llama_token> ids(prompt.size() + 16);
    const int n = llama_tokenize(vocab, prompt.data(), prompt.size(), ids.data(), ids.size(), false, chat);
    if (n <= 0 || int64_t(n) + limit > llama_model_n_ctx_train(model.get()))
        throw std::runtime_error("Empty input or prompt plus response exceeds the model context.");
    ids.resize(n);
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(64, n + limit);
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("Cannot create Command-R inference context.");
    const uint64_t per_token = layers ? 7*layers : 1;
    std::fprintf(stderr, "Input: %d token(s). Each token evaluation dispatches %llu matrix projection(s) to the emulated tile.\n",
                 n, static_cast<unsigned long long>(per_token));
    unsigned calls = 0;
    const auto start = std::chrono::steady_clock::now();
    auto eval = [&](llama_token token) {
        const auto before = completed();
        if (llama_decode(ctx.get(), llama_batch_get_one(&token, 1)) != 0)
            throw std::runtime_error("Command-R decode failed.");
        auto *logits = llama_get_logits_ith(ctx.get(), -1); // wait for graph execution
        if (!logits || completed() - before != per_token)
            throw std::runtime_error("Missing ThPU projection writeback for this token.");
        ++calls;
        return logits;
    };
    float *logits = nullptr;
    for (size_t i = 0; i < ids.size(); ++i) {
        std::fprintf(stderr, "Prompt token %zu/%zu\n", i+1, ids.size());
        logits = eval(ids[i]);
    }
    int emitted = 0;
    const int nv = llama_vocab_n_tokens(vocab);
    for (; emitted < limit; ) {
        if (!std::all_of(logits, logits + nv, [](float x){return std::isfinite(x);}))
            throw std::runtime_error("Next-token scores contain nonfinite values.");
        const llama_token next = static_cast<llama_token>(std::max_element(logits, logits + nv) - logits);
        if (llama_vocab_is_eog(vocab, next)) break;
        std::vector<char> piece(64);
        int size = llama_token_to_piece(vocab, next, piece.data(), piece.size(), 0, false);
        if (size < 0) {
            piece.resize(-int64_t(size));
            size = llama_token_to_piece(vocab, next, piece.data(), piece.size(), 0, false);
        }
        if (size < 0) throw std::runtime_error("Could not decode generated token.");
        std::cout.write(piece.data(), size).flush();
        ++emitted;
        if (emitted < limit) logits = eval(next);
    }
    std::fprintf(stderr, "\nGenerated %d token(s), evaluated %u token(s), completed %llu ThPU projections in %.2f seconds.\n",
            emitted, calls, static_cast<unsigned long long>(completed()),
            std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
    ctx.reset();
    model.reset();
    llama_backend_free();
    return 0;
}

int main(int argc, char **argv) {
    try { return generate(argc, argv); }
    catch (const std::exception &e) {
        std::fprintf(stderr, "ThPU generation failed: %s\n", e.what());
        return 1;
    }
}
