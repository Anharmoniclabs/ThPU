#include "ggml-backend-impl.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <sys/resource.h>
#include <vector>

#include "trace35.hpp"
static bool native_bridge;
static size_t calls;

static bool accepts(ggml_backend_dev_t, const ggml_tensor * t) {
    if (t->op != GGML_OP_ROPE || t->type != GGML_TYPE_F32 || !t->src[0] || !t->src[1]) return false;
    const auto s = t->src[0];
    const auto p = t->src[1];
    const int rope_type = t->op_params[2];
    return s->type == GGML_TYPE_F32 && p->type == GGML_TYPE_I32 && !t->src[2] &&
           ggml_is_contiguous(p) && ggml_nelements(p) >= s->ne[2] && s->ne[3] == 1 &&
           t->op_params[1] == s->ne[0] && !(s->ne[0] % 2) &&
           (rope_type == GGML_ROPE_TYPE_NORMAL || rope_type == GGML_ROPE_TYPE_NEOX) &&
           !t->op_params[15] && s->nb[0] == 4 && t->nb[0] == 4;
}

static void rotate(float * x, const int32_t * pos, int heads, int tokens, int dim,
                   int rope_type, float base, float freq_scale, float ext_factor,
                   float attn_factor, float corr_low, float corr_high) {
    const int half = dim / 2;
    const float theta_scale = powf(base, -2.0f / dim);
    std::vector<float> cache(dim);
    for (int token = 0; token < tokens; ++token) {
        float theta = static_cast<float>(pos[token]);
        for (int i0 = 0; i0 < dim; i0 += 2) {
            const float theta_interp = freq_scale * theta;
            float angle = theta_interp;
            float mscale = attn_factor;
            if (ext_factor != 0.0f) {
                const float y = (i0 / 2 - corr_low) / std::max(0.001f, corr_high - corr_low);
                const float ramp_mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
                angle = theta_interp * (1.0f - ramp_mix) + theta * ramp_mix;
                mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
            }
            cache[i0] = cosf(angle) * mscale;
            cache[i0 + 1] = sinf(angle) * mscale;
            theta *= theta_scale;
        }
        for (int head = 0; head < heads; ++head) {
            float * row = x + (static_cast<size_t>(token) * heads + head) * dim;
            for (int i0 = 0; i0 < dim; i0 += 2) {
                const int pair = i0 / 2;
                float * a = rope_type == GGML_ROPE_TYPE_NEOX ? row + pair : row + i0;
                float * b = rope_type == GGML_ROPE_TYPE_NEOX ? row + pair + half : a + 1;
                const float lo = *a, hi = *b;
                *a = lo * cache[i0] - hi * cache[i0 + 1];
                *b = lo * cache[i0 + 1] + hi * cache[i0];
            }
        }
    }
}

static ggml_status compute(ggml_backend_t, ggml_cgraph * g) {
    if (native_bridge) {
        static ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        for(int i=0;i<ggml_graph_n_nodes(g);++i) calls += ggml_graph_node(g,i)->op == GGML_OP_ROPE;
        return ggml_backend_graph_compute(cpu,g);
    }
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        auto t = ggml_graph_node(g, i);
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
            t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_RESHAPE) continue;
        if (!accepts(nullptr, t)) return GGML_STATUS_FAILED;
        const auto src = t->src[0];
        const int dim = src->ne[0], heads = src->ne[1], tokens = src->ne[2];
        std::vector<float> x(static_cast<size_t>(dim) * heads * tokens);
        for (int j = 0; j < tokens; ++j)
            for (int k = 0; k < heads; ++k)
                memcpy(x.data() + (static_cast<size_t>(j) * heads + k) * dim,
                       static_cast<char *>(src->data) + j * src->nb[2] + k * src->nb[1], 4 * dim);
        for(int j=0;j<tokens;++j) capture_row(t->name,0,static_cast<int32_t *>(t->src[1]->data)[j],"in",x.data()+size_t(j)*heads*dim,dim);
        float f[6], corr[2];
        memcpy(f, t->op_params + 5, sizeof f);
        ggml_rope_yarn_corr_dims(dim, t->op_params[4], f[0], f[4], f[5], corr);
        rotate(x.data(), static_cast<int32_t *>(t->src[1]->data), heads, tokens, dim,
               t->op_params[2], f[0], f[1], f[2], f[3], corr[0], corr[1]);
        for (int j = 0; j < tokens; ++j)
            for (int k = 0; k < heads; ++k)
                memcpy(static_cast<char *>(t->data) + j * t->nb[2] + k * t->nb[1],
                       x.data() + (static_cast<size_t>(j) * heads + k) * dim, 4 * dim);
        for(int j=0;j<tokens;++j) capture_row(t->name,0,static_cast<int32_t *>(t->src[1]->data)[j],"out",x.data()+size_t(j)*heads*dim,dim);
        ++calls;
    }
    return GGML_STATUS_SUCCESS;
}

static ggml_backend_device dev{};
static void setup() {
    auto & i = dev.iface;
    i.get_name = [](ggml_backend_dev_t) { return "ThPU"; };
    i.get_description = [](ggml_backend_dev_t) { return "ThPU host-memory RoPE (normal + NeoX)"; };
    i.get_memory = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = 0; };
    i.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; };
    i.get_props = [](ggml_backend_dev_t d, ggml_backend_dev_props * p) {
        *p = {}; p->name = d->iface.get_name(d); p->description = d->iface.get_description(d); p->type = d->iface.get_type(d);
    };
    i.get_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
    i.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == ggml_backend_cpu_buffer_type(); };
    i.supports_op = i.offload_op = accepts;
    i.init_backend = [](ggml_backend_dev_t d, const char *) {
        static uint8_t guid[16] = {84, 104, 80, 85, 35};
        auto b = new ggml_backend{}; b->guid = &guid; b->device = d;
        b->iface.graph_compute = compute;
        b->iface.get_name = [](ggml_backend_t) { return "ThPU"; };
        b->iface.free = [](ggml_backend_t x) { delete x; };
        return b;
    };
    ggml_backend_device_register(&dev);
}

int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    native_bridge = std::string(argv[1]) == "B";
    const bool thpu = native_bridge || std::string(argv[1]) == "C";
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (thpu) { setup(); devices[0] = ggml_backend_dev_by_name("ThPU"); if (devices[0] != &dev) return 3; }
    mp.devices = devices; mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_MMAP; mp.use_extra_bufts = false;
    auto model = llama_model_load_from_file(argv[2], mp);
    if (!model) return 4;
    fprintf(stderr, "MODEL_LOADED params=%llu selected=%s\n", (unsigned long long) llama_model_n_params(model), argv[1]);
    auto cp = llama_context_default_params();
    cp.n_ctx = 256; cp.n_batch = 256; cp.n_ubatch = 64; cp.n_threads = 4; cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.op_offload = true;
    auto ctx = llama_init_from_model(model, cp); if (!ctx) return 5;
    const llama_chat_message messages[] = {{"user", "Reply briefly: what is two plus two?"}};
    const char * tmpl = llama_model_chat_template(model, nullptr);
    std::vector<char> prompt(4096);
    int prompt_len = llama_chat_apply_template(tmpl, messages, 1, true, prompt.data(), prompt.size());
    if (prompt_len < 0) return 6;
    if (prompt_len >= (int) prompt.size()) { prompt.resize(prompt_len + 1); prompt_len = llama_chat_apply_template(tmpl, messages, 1, true, prompt.data(), prompt.size()); }
    auto vocab = llama_model_get_vocab(model);
    std::vector<llama_token> ids(256);
    int n = llama_tokenize(vocab, prompt.data(), prompt_len, ids.data(), ids.size(), false, true);
    if (n <= 0) return 7;
    std::ofstream scores(argv[3], std::ios::binary);
    auto begin = std::chrono::steady_clock::now();
    FILE *teachers = fopen("../teacher.txt","r");
    fprintf(stderr,"PROMPT_IDS"); for(int i=0;i<n;++i) fprintf(stderr," %d",ids[i]); fprintf(stderr,"\n");
    for (int step = 0; step < 3; ++step) {
        setenv("TRACE_STEP",std::to_string(step).c_str(),1);
        if (llama_decode(ctx, llama_batch_get_one(ids.data(), n))) return 8;
        float * logits = llama_get_logits_ith(ctx, -1); const int nv = llama_vocab_n_tokens(vocab); if (!logits) return 9;
        scores.write(reinterpret_cast<char *>(logits), 4LL * nv); if (!scores) return 10;
        const int token = std::max_element(logits, logits + nv) - logits;
        fprintf(stderr, "TOP1 %d\n", token);
        char piece[1024]; const int bytes = llama_token_to_piece(vocab, token, piece, sizeof piece, 0, false);
        if (bytes > 0) fwrite(piece, 1, bytes, stdout);
        ids[0] = token; if(teachers && fscanf(teachers,"%d", &ids[0])!=1) return 12; n = 1;
    }
    struct rusage usage{}; getrusage(RUSAGE_SELF, &usage);
    fprintf(stderr, "PEAK_RSS_KIB %ld\n", usage.ru_maxrss);
    fprintf(stderr, "PROMPT_PLUS_GENERATION_SECONDS %.3f\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    fprintf(stderr, "THPU_ROPE_CALLS %zu\n", calls);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return thpu && !calls ? 11 : 0;
}
