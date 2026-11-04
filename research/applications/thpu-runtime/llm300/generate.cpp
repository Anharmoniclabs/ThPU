#include "ggml-backend-impl.h"
#include "llama.h"
#include "tgpu_host.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>
#include <memory>
#include "limb_rope.hpp"
#include "grok_rope.hpp"

static char mode;
static int step;
using Clock = std::chrono::steady_clock;
static uint64_t elapsed_ns(Clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
}
static uint64_t calls, pairs_done;
struct Coverage {
    uint64_t calls = 0, pairs = 0, rows = 0, scales = 0, scale_ns = 0, rope_ns = 0;
};
static constexpr int max_positions=256;
static Coverage coverage[max_positions][64][2];
static std::array<uint64_t,4> tile_instructions{};
static std::unique_ptr<LimbEngine> limb;

static bool accepts(ggml_backend_dev_t, const ggml_tensor * t) {
    if (t->op != GGML_OP_ROPE || t->type != GGML_TYPE_F32 || !t->src[0] || !t->src[1]) return false;
    const auto s = t->src[0];
    const auto p = t->src[1];
    // Pinned Grok-1, NeoX RoPE, full head dimension, unscaled angles.
    float f[4]; memcpy(f, t->op_params + 5, sizeof f);
    return s->type == GGML_TYPE_F32 && p->type == GGML_TYPE_I32 && !t->src[2] &&
           ggml_is_contiguous(p) && ggml_nelements(p) >= s->ne[2] && s->ne[3] == 1 &&
           t->op_params[1] == s->ne[0] && s->ne[0] == 128 &&
           t->op_params[2] == GGML_ROPE_TYPE_NEOX && !t->op_params[15] &&
           f[0] == 10000.0f && f[1] == 1.0f && f[2] == 0.0f && f[3] == 1.0f &&
           s->nb[0] == sizeof(float) && t->nb[0] == sizeof(float);
}

static ggml_status compute(ggml_backend_t, ggml_cgraph *g) {
  try {
    for (int ix=0; ix<ggml_graph_n_nodes(g); ++ix) {
        auto t=ggml_graph_node(g,ix);
        if (t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
            t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_RESHAPE) continue;
        const auto rope_begin = Clock::now();
        if (!accepts(nullptr,t)) return GGML_STATUS_FAILED;
        int layer=-1; char kind=0, trailing=0;
        if (std::sscanf(t->name,"%ccur-%d%c",&kind,&layer,&trailing)!=2 ||
            (kind!='Q' && kind!='K') || layer<0 || layer>=64)
            throw std::runtime_error(std::string("unrecognized routed tensor: ") + t->name);
        const auto src=t->src[0];
        const int dim=src->ne[0], heads=src->ne[1], tokens=src->ne[2];
        const auto *positions=static_cast<const int32_t*>(t->src[1]->data);
        const size_t rows=size_t(tokens)*heads;
        auto &entry=coverage[step][layer][kind=='K'];
        // The output can alias a view; copy the full input before any writeback.
        std::vector<float> data(rows*dim);
        for (int j=0;j<tokens;++j) for (int h=0;h<heads;++h)
            std::memcpy(data.data()+(size_t(j)*heads+h)*dim,
                        static_cast<const char*>(src->data)+j*src->nb[2]+h*src->nb[1],dim*4);
        std::vector<float> trig(dim);
        const float scale=std::pow(10000.f,-2.f/dim);
        for (int j=0;j<tokens;++j) {
            float theta=float(positions[j]);
            for (int i=0;i<dim;i+=2) {
                trig[i]=std::cos(theta); trig[i+1]=std::sin(theta); theta*=scale;
            }
            for (int h=0;h<heads;++h) {
                float *row=data.data()+(size_t(j)*heads+h)*dim;
                grok_rotate(*limb,row,trig.data(),dim,unsigned(h)%4);
                std::memcpy(static_cast<char*>(t->data)+j*t->nb[2]+h*t->nb[1],row,dim*4);
            }
        }
        const uint64_t n=rows*(dim/2);
        entry.calls++; entry.pairs+=n;
        entry.rope_ns+=elapsed_ns(rope_begin);
        pairs_done+=n; calls++;
    }
    return GGML_STATUS_SUCCESS;
  } catch (const std::exception &e) {
    std::fprintf(stderr,"ROPE_FAILURE %s\n",e.what());
    return GGML_STATUS_FAILED;
  }
}

static ggml_backend_device dev{};
static void setup() {
    auto & i = dev.iface;
    i.get_name = [](ggml_backend_dev_t) { return "ThPU"; };
    i.get_description = [](ggml_backend_dev_t) { return "AnharmonicLabs Grok-1 314B NeoX rotation validation"; };
    i.get_memory = [](ggml_backend_dev_t, size_t * free, size_t * total) { *free = *total = 0; };
    i.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_IGPU; };
    i.get_props = [](ggml_backend_dev_t d, ggml_backend_dev_props * p) {
        *p = {}; p->name = d->iface.get_name(d); p->description = d->iface.get_description(d); p->type = d->iface.get_type(d);
    };
    i.get_buffer_type = [](ggml_backend_dev_t) { return ggml_backend_cpu_buffer_type(); };
    i.supports_buft = [](ggml_backend_dev_t, ggml_backend_buffer_type_t b) { return b == ggml_backend_cpu_buffer_type(); };
    i.supports_op = i.offload_op = accepts;
    i.init_backend = [](ggml_backend_dev_t d, const char *) {
        static uint8_t guid[16] = {84, 104, 80, 85, 3, 14};
        auto b = new ggml_backend{}; b->guid = &guid; b->device = d;
        b->iface.graph_compute = compute;
        b->iface.get_name = [](ggml_backend_t) { return "ThPU"; };
        b->iface.free = [](ggml_backend_t x) { delete x; };
        return b;
    };
    ggml_backend_device_register(&dev);
}

// Four functional ISA tiles run serially on the host. Head h belongs to tile h % 4.
// Accept a decode step only when every layer returned its full Q and K rotations.
static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static void warnings(ggml_log_level level, const char *message, void *) {
    if (level >= GGML_LOG_LEVEL_WARN && level <= GGML_LOG_LEVEL_ERROR)
        std::fputs(message, stderr);
}

static int generate(int argc, char **argv) {
    require(argc == 6, "Usage: generate A|L model.gguf prompt.txt max_new_tokens threads");
    mode = argv[1][0];
    require(std::strlen(argv[1]) == 1 && (mode == 'A' || mode == 'L'), "Invalid mode.");
    int limit = std::stoi(argv[4]), threads = std::stoi(argv[5]);
    require(limit >= 1 && limit <= max_positions && threads >= 1 && threads <= 256, "Invalid token/thread limit.");
    std::ifstream input(argv[3],std::ios::binary);
    require(input.good(), "Cannot open input prompt.");
    const std::string message((std::istreambuf_iterator<char>(input)), {});
    require(!message.empty() && message.size() <= 65536 && message.find('\0') == std::string::npos, "Invalid prompt.");
    llama_log_set(warnings, nullptr);
    llama_backend_init();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (mode=='L') limb=std::make_unique<LimbEngine>();
    if (mode!='A') {
        setup();
        devices[0] = ggml_backend_dev_by_name("ThPU");
        require(devices[0] == &dev, "ThPU backend registration failed.");
    }
    auto mp = llama_model_default_params();
    const auto wall_start=Clock::now();
    mp.devices = devices; mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    mp.progress_callback=[](float progress,void *) {
        static int last=-1; const int bucket=int(progress*10);
        if(bucket!=last) { std::fprintf(stderr,"LOAD %d%%\n",bucket*10); last=bucket; }
        return true;
    };
    const auto load_start = Clock::now();
    auto model = llama_model_load_from_file(argv[2],mp);
    require(model && llama_model_n_params(model) > 300000000000ULL && llama_model_n_params(model) < 320000000000ULL && llama_model_n_layer(model) == 64 && llama_model_rope_type(model) == LLAMA_ROPE_TYPE_NEOX, "Expected pinned Grok-1 314B.");
    auto vocab = llama_model_get_vocab(model);
    char architecture[64]{};
    require(llama_model_meta_val_str(model,"general.architecture",architecture,sizeof architecture)>0 &&
            std::string(architecture)=="grok", "Expected Grok architecture.");
    // Grok-1 is a base completion model, without an instruction/chat template.
    const auto &chat=message;
    const int len=chat.size();
    std::vector<llama_token> ids(len + 16);
    int n = llama_tokenize(vocab,chat.data(),len,ids.data(),ids.size(),true,true);
    require(n > 0 && n+limit <= 1024, "Prompt plus reply exceeds this runner's 1024-token context.");
    ids.resize(n);
    auto cp = llama_context_default_params();
    cp.n_ctx = std::max(n+limit,128); cp.n_batch = std::max(n,64); cp.n_ubatch = 64;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.op_offload = mode!='A';
    auto ctx = llama_init_from_model(model,cp);
    require(ctx,"Context creation failed.");
    std::ofstream metrics("steps.tsv"), cov("coverage.tsv"), scores("scores.f32", std::ios::binary);
    require(metrics && cov && scores, "Cannot create run outputs.");
    metrics << "step\tinput_tokens\tnext_token\teog\teval_ns\trotated_pairs\ttile_instructions\tscale_ns\trope_ns\ttile0\ttile1\ttile2\ttile3\n";
    cov << "step\tlayer\tkind\tcalls\tpairs\n";
    const int nv = llama_vocab_n_tokens(vocab);
    std::fprintf(stderr,"MODEL params=%llu layers=64 vocab=%d prompt_tokens=%d load_ns=%llu\n",
                  (unsigned long long)llama_model_n_params(model),nv,n,(unsigned long long)elapsed_ns(load_start));
    for (step=0; step<limit; ++step) {
        auto old = tile_instructions;
        const auto begin = Clock::now();
        require(llama_decode(ctx,llama_batch_get_one(ids.data(),n))==0,"llama_decode failed.");
        float *logits = llama_get_logits_ith(ctx,-1);
        uint64_t eval_ns=elapsed_ns(begin), scale_ns=0, rope_ns=0, pairs=0, operations=0;
        require(logits && std::all_of(logits,logits+nv,[](float x){return std::isfinite(x);}),"Missing or nonfinite logits.");
        if (mode!='A') {
            for (int l=0;l<64;++l) for (int k=0;k<2;++k) {
                const auto &v=coverage[step][l][k];
                require(v.calls && v.pairs == uint64_t(n)*(k?512:3072),"Layer did not return all Q/K rotations.");
                scale_ns+=v.scale_ns; rope_ns+=v.rope_ns; pairs+=v.pairs;
                cov << step << '\t' << l << '\t' << (k?'K':'Q') << '\t' << v.calls << '\t' << v.pairs << '\n';
            }
            for (int t=0;t<4;++t) {
                if (mode=='L') tile_instructions[t]=limb->completed(t);
                auto issued = tile_instructions[t]-old[t];
                require(issued,"Missing tile instructions.");
                operations+=issued;
            }
        }
        scores.write(reinterpret_cast<char*>(logits), sizeof(float)*nv);
        const llama_token next = std::max_element(logits,logits+nv)-logits;
        const bool eog = llama_vocab_is_eog(vocab,next);
        metrics << step << '\t' << n << '\t' << next << '\t' << eog << '\t' << eval_ns << '\t'
                << pairs << '\t' << operations << '\t' << scale_ns << '\t' << rope_ns;
        for (int t=0;t<4;++t) metrics << '\t' << tile_instructions[t]-old[t];
        metrics << '\n'; metrics.flush();
        std::fprintf(stderr,"step=%d token=%d tile_instructions=%llu\n",step,next,(unsigned long long)operations);
        if(eog) break;
        std::vector<char> piece(64);
        int count=llama_token_to_piece(vocab,next,piece.data(),piece.size(),0,false);
        if(count<0) {
            piece.resize(-int64_t(count));
            count=llama_token_to_piece(vocab,next,piece.data(),piece.size(),0,false);
        }
        require(count>=0,"Could not detokenize prediction.");
        require(!count || std::fwrite(piece.data(),1,count,stdout)==size_t(count),"Output write failed.");
        std::fflush(stdout);
        ids[0] = next; n=1;  // Free generation: feed this backend's own token.
    }
    metrics.close(); cov.close(); scores.close();
    require(metrics && cov && scores,"Incomplete result files.");
    struct rusage usage{}; getrusage(RUSAGE_SELF,&usage);
    std::ofstream summary("summary.json");
    summary << "{\"mode\":\"" << mode << "\",\"parameters\":" << llama_model_n_params(model)
            << ",\"vocab\":" << nv << ",\"layers\":64,\"wall_ns\":" << elapsed_ns(wall_start)
            << ",\"peak_rss_kib\":" << usage.ru_maxrss << "}\n";
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return 0;
}
int main(int argc, char **argv) {
    try { return generate(argc,argv); }
    catch (const std::exception &error) { std::fprintf(stderr,"ERROR %s\n",error.what()); return 1; }
}
