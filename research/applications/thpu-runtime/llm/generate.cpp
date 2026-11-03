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

static char mode;
static int step;
static int scale_width = 2;
using Clock = std::chrono::steady_clock;
static uint64_t elapsed_ns(Clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
}
static uint64_t calls, rtl_count, rtl_saturations, pairs_done, writeback_changes, zeroed;
struct Coverage {
    uint64_t calls = 0, pairs = 0, rows = 0, scales = 0, scale_ns = 0, rope_ns = 0;
};
static constexpr int max_positions=256;
static Coverage coverage[max_positions][40][2];
static std::array<void *,4> tiles{};
static std::array<uint64_t,4> tile_instructions{};
static unsigned active_tile = 0;
static std::unique_ptr<LimbEngine> limb;
static bool using_tile() { return mode == 'T' || mode == 'Z'; }

static bool accepts(ggml_backend_dev_t, const ggml_tensor * t) {
    if (t->op != GGML_OP_ROPE || t->type != GGML_TYPE_F32 || !t->src[0] || !t->src[1]) return false;
    const auto s = t->src[0];
    const auto p = t->src[1];
    // Pinned Command-R, normal RoPE, full head dimension, unscaled angles.
    float f[4]; memcpy(f, t->op_params + 5, sizeof f);
    return s->type == GGML_TYPE_F32 && p->type == GGML_TYPE_I32 && !t->src[2] &&
           ggml_is_contiguous(p) && ggml_nelements(p) >= s->ne[2] && s->ne[3] == 1 &&
           t->op_params[1] == s->ne[0] && s->ne[0] == 128 &&
           t->op_params[2] == GGML_ROPE_TYPE_NORMAL && !t->op_params[15] &&
           f[0] == 8000000.0f && f[1] == 1.0f && f[2] == 0.0f && f[3] == 1.0f &&
           s->nb[0] == sizeof(float) && t->nb[0] == sizeof(float);
}

enum Op { Add = 1, Sub = 2, Mul = 3 };
struct Ref { int16_t value; bool sat; };
static Ref integer_ref(Op op, int16_t a, int16_t b) {
    int v;
    if (op == Mul) {
        const int p = int(a) * int(b);
        const int rounded = (std::abs(p) + (1 << 14)) >> 15;
        v = p < 0 ? -rounded : rounded;
    } else {
        v = op == Add ? int(a) + int(b) : int(a) - int(b);
    }
    return {int16_t(std::clamp(v, -32768, 32767)), v < -32768 || v > 32767};
}
static int16_t q15(double v) {
    return int16_t(std::clamp(std::nearbyint(v * 32768.), -32768., 32767.));
}
struct Batch {
    std::vector<tgpu_wire_inputs> cmd;
    std::vector<tgpu_wire_outputs> out;
    explicit Batch(size_t n) : cmd(n), out(n) {}
    void set(size_t i, Op op, int16_t a, int16_t b) {
        cmd[i].instruction = uint32_t(op) << 26;
        cmd[i].a = a; cmd[i].b = b; cmd[i].valid = 1;
    }
    void run() {
        if (using_tile() && tgpu_step_batch(tiles[active_tile],cmd.data(),out.data(),cmd.size()) != 0)
            throw std::runtime_error("RTL batch rejected");
        for (size_t i=0; i<cmd.size(); ++i) {
            const auto &c = cmd[i];
            auto r = integer_ref(Op(c.instruction >> 26), c.a, c.b);
            if (using_tile()) {
                const auto &y = out[i];
                if (!y.out_valid || y.illegal || y.result != r.value || bool(y.saturation) != r.sat ||
                    y.cycle != ++tile_instructions[active_tile])
                    throw std::runtime_error("RTL result, saturation, opcode or cycle disagrees with reference");
                ++rtl_count;
                rtl_saturations += y.saturation;
            } else { out[i].result = r.value; }
        }
    }
};

// The verifier checks inputs before timing. Each factor is an exact power of two.
static void compute_scales(const float *data, double *scales, size_t n_values, int width) {
    for (size_t offset=0; offset<n_values; offset+=width) {
        double peak = 0;
        for (int i=0; i<width; i+=2) {
            peak = std::max(peak, std::hypot(double(data[offset+i]),double(data[offset+i+1])));
        }
        *scales++ = peak > 0 ? std::exp2(std::ceil(std::log2(peak))) : 1.;
    }
}

static void fixed_row(float *row, const float *trig, int dim, const double *scales,
                      Batch &products, Batch &sums) {
    for (int i=0; i<dim; i+=2) {
        const double scale = scales[i/scale_width];
        const int16_t lo=q15(row[i]/scale), hi=q15(row[i+1]/scale);
        const int16_t c=q15(trig[i]), s=q15(trig[i+1]);
        products.set(2*i, Mul,lo,c); products.set(2*i+1, Mul,hi,s);
        products.set(2*i+2, Mul,lo,s); products.set(2*i+3, Mul,hi,c);
    }
    products.run();
    for (int i=0;i<dim;i+=2) {
        sums.set(i, Sub,products.out[2*i].result,products.out[2*i+1].result);
        sums.set(i+1, Add,products.out[2*i+2].result,products.out[2*i+3].result);
    }
    sums.run();
    for (int i=0;i<dim;++i) row[i] = float(sums.out[i].result * (scales[i/scale_width]/32768.));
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
            (kind!='Q' && kind!='K') || layer<0 || layer>=40)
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
        const size_t scales_per_row=dim/scale_width;
        std::vector<double> factors;
        if (mode!='L') {
            if (!std::all_of(data.begin(),data.end(),[](float x){return std::isfinite(x);}))
                throw std::runtime_error("nonfinite rotation input");
            factors.resize(rows*scales_per_row);
            const auto scaling_begin = Clock::now();
            compute_scales(data.data(),factors.data(),data.size(),scale_width);
            entry.scale_ns+=elapsed_ns(scaling_begin);
            entry.scales+=factors.size();
            entry.rows+=rows;
        }
        std::vector<float> trig(dim);
        Batch products(2*dim), sums(dim);
        const float scale=std::pow(8000000.f,-2.f/dim);
        for (int j=0;j<tokens;++j) {
            float theta=float(positions[j]);
            for (int i=0;i<dim;i+=2) {
                trig[i]=std::cos(theta); trig[i+1]=std::sin(theta); theta*=scale;
            }
            for (int h=0;h<heads;++h) {
                float *row=data.data()+(size_t(j)*heads+h)*dim;
                if (mode=='L') {
                    limb->rotate(row,trig.data(),dim,unsigned(h)%4);
                } else {
                    active_tile = unsigned(h) % tiles.size();
                    const size_t row_id = size_t(j)*heads+h;
                    fixed_row(row,trig.data(),dim,factors.data()+row_id*scales_per_row,products,sums);
                }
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
    i.get_description = [](ggml_backend_dev_t) { return "AnharmonicLabs Command-R rotation validation"; };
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

// All four RTL instances are clocked serially by the host. Head h belongs to
// instance h % 4. A position is accepted only after Q and K in all 40 layers
// returned the expected number of pairs and completed all six operations/pair.
static void require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}
static void warnings(ggml_log_level level, const char *message, void *) {
    if (level >= GGML_LOG_LEVEL_WARN && level <= GGML_LOG_LEVEL_ERROR)
        std::fputs(message, stderr);
}

static int generate(int argc, char **argv) {
    require(argc == 7, "Usage: generate A|T|L model.gguf prompt.txt max_new_tokens threads 2|128");
    mode = argv[1][0];
    require(std::strlen(argv[1]) == 1 && (mode == 'A' || mode == 'T' || mode == 'L'), "Invalid mode.");
    int limit = std::stoi(argv[4]), threads = std::stoi(argv[5]);
    scale_width = std::stoi(argv[6]);
    require(limit >= 1 && limit <= max_positions && threads >= 1 && threads <= 256, "Invalid token/thread limit.");
    require(scale_width == 2 || scale_width == 128, "Unsupported scaling width.");
    std::ifstream input(argv[3],std::ios::binary);
    require(input.good(), "Cannot open input prompt.");
    const std::string message((std::istreambuf_iterator<char>(input)), {});
    require(!message.empty() && message.size() <= 65536 && message.find('\0') == std::string::npos, "Invalid prompt.");
    llama_log_set(warnings, nullptr);
    llama_backend_init();
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    if (using_tile()) {
        require(std::string(tgpu_abi_version()) == "anharmoniclabs.tgpu.host.1", "Wrong tile ABI.");
        for (void *&tile : tiles) {
            tile = tgpu_create();
            require(tile && tgpu_reset(tile)==0, "Tile initialization failed.");
        }
    }
    if (mode=='L') limb=std::make_unique<LimbEngine>();
    if (mode!='A') {
        setup();
        devices[0] = ggml_backend_dev_by_name("ThPU");
        require(devices[0] == &dev, "ThPU backend registration failed.");
    }
    auto mp = llama_model_default_params();
    mp.devices = devices; mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    const auto load_start = Clock::now();
    auto model = llama_model_load_from_file(argv[2],mp);
    require(model && llama_model_n_params(model) == 34980831232ULL && llama_model_n_layer(model) == 40, "Expected Command-R 35B.");
    auto vocab = llama_model_get_vocab(model);
    const char *tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) tmpl = "command-r"; // This older pinned GGUF omits tokenizer.chat_template.
    const llama_chat_message msg{"user",message.c_str()};
    std::vector<char> chat(message.size()+2048);
    auto len = llama_chat_apply_template(tmpl,&msg,1,true,chat.data(),chat.size());
    if (len >= int(chat.size())) {
        chat.resize(len+1);
        len = llama_chat_apply_template(tmpl,&msg,1,true,chat.data(),chat.size());
    }
    require(len > 0 && len < int(chat.size()), "Unsupported chat template.");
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
    std::fprintf(stderr,"MODEL params=%llu layers=40 vocab=%d prompt_tokens=%d load_ns=%llu\n",
                  (unsigned long long)llama_model_n_params(model),nv,n,(unsigned long long)elapsed_ns(load_start));
    for (step=0; step<limit; ++step) {
        auto old = tile_instructions;
        const auto begin = Clock::now();
        require(llama_decode(ctx,llama_batch_get_one(ids.data(),n))==0,"llama_decode failed.");
        float *logits = llama_get_logits_ith(ctx,-1);
        uint64_t eval_ns=elapsed_ns(begin), scale_ns=0, rope_ns=0, pairs=0, operations=0;
        require(logits && std::all_of(logits,logits+nv,[](float x){return std::isfinite(x);}),"Missing or nonfinite logits.");
        if (mode!='A') {
            for (int l=0;l<40;++l) for (int k=0;k<2;++k) {
                const auto &v=coverage[step][l][k];
                require(v.calls && v.pairs == uint64_t(n)*4096,"Layer did not return all Q/K rotations.");
                scale_ns+=v.scale_ns; rope_ns+=v.rope_ns; pairs+=v.pairs;
                cov << step << '\t' << l << '\t' << (k?'K':'Q') << '\t' << v.calls << '\t' << v.pairs << '\n';
            }
            for (int t=0;t<4;++t) {
                if (mode=='L') tile_instructions[t]=limb->completed(t);
                auto issued = tile_instructions[t]-old[t];
                require(issued && (!using_tile() || issued == pairs*6/4),"Missing tile instructions.");
                operations+=issued;
            }
            require(!using_tile() || operations == 6*pairs,"Incomplete RTL rotation.");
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
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    for (auto tile : tiles) if (tile) tgpu_destroy(tile);
    return 0;
}
int main(int argc, char **argv) {
    try { return generate(argc,argv); }
    catch (const std::exception &error) { std::fprintf(stderr,"ERROR %s\n",error.what()); return 1; }
}
