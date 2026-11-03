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

static char mode;
static int step;
static int scale_width = 128;
using Clock = std::chrono::steady_clock;
static uint64_t elapsed_ns(Clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
}
static uint64_t calls, rtl_count, rtl_saturations, pairs_done, writeback_changes, zeroed;
struct Coverage {
    uint64_t calls = 0, pairs = 0, rows = 0, scales = 0, scale_ns = 0, rope_ns = 0;
};
static Coverage coverage[3][40][2];
static void *tile;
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
        if (using_tile() && tgpu_step_batch(tile,cmd.data(),out.data(),cmd.size()) != 0)
            throw std::runtime_error("RTL batch rejected");
        for (size_t i=0; i<cmd.size(); ++i) {
            const auto &c = cmd[i];
            auto r = integer_ref(Op(c.instruction >> 26), c.a, c.b);
            if (using_tile()) {
                const auto &y = out[i];
                if (!y.out_valid || y.illegal || y.result != r.value || bool(y.saturation) != r.sat ||
                    y.cycle != ++rtl_count)
                    throw std::runtime_error("RTL result, saturation, opcode or cycle disagrees with reference");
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
        if (mode!='F') {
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
                if (mode=='F') {
                    for (int i=0;i<dim;i+=2) {
                        const float lo=row[i], hi=row[i+1], c=trig[i], s=trig[i+1];
                        row[i]=std::fma(lo,c,-(hi*s));
                        row[i+1]=std::fma(lo,s,hi*c);
                    }
                } else {
                    const size_t row_id = size_t(j)*heads+h;
                    fixed_row(row,trig.data(),dim,factors.data()+row_id*scales_per_row,products,sums);
                }
                if (mode=='Z' && layer==0 && kind=='Q') {
                    for (int i=0;i<dim;++i) { writeback_changes += row[i]!=0.f; row[i]=0.f; }
                    zeroed += dim;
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


static bool start_tile() {
    if (std::string(tgpu_abi_version()) != "anharmoniclabs.tgpu.host.1") return false;
    tile=tgpu_create();
    return tile && tgpu_reset(tile)==0;
}
int main(int argc, char **argv) {
    if (argc==2 && std::string(argv[1])=="SELFTEST") {
        mode='T'; if (!start_tile()) return 21;
        Batch b(6);
        b.set(0,Mul,-32768,-32768); b.set(1,Add,32767,1); b.set(2,Sub,-32768,1);
        b.set(3,Mul,-12000,19693); b.set(4,Add,100,-100); b.set(5,Sub,110,32);
        b.run(); tgpu_destroy(tile);
        if (rtl_count!=6 || rtl_saturations!=3 || b.out[4].result!=0 || b.out[5].result!=78) return 22;
        puts("SELFTEST_PASS 6 verified RTL instructions"); return 0;
    }
    if (argc != 4 || std::strlen(argv[1])!=1 || !std::strchr("AFRTZ",argv[1][0])) return 2;
    mode=argv[1][0];
    if (const char *w = std::getenv("THPU_SCALE_WIDTH")) {
        if (std::strcmp(w,"2")==0) scale_width=2;
        else if (std::strcmp(w,"128")!=0) {
            std::fprintf(stderr,"THPU_SCALE_WIDTH must be 2 or 128\n"); return 17;
        }
    }
    const bool thpu=mode!='A';
    if (using_tile() && !start_tile()) return 21;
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
    const bool free_greedy = mode == 'A' || (mode == 'T' && std::getenv("THPU_FREE_GREEDY") && std::string(std::getenv("THPU_FREE_GREEDY")) == "1");
    FILE *teachers = free_greedy ? nullptr : std::fopen("../teacher.txt","r");
    if (!free_greedy && !teachers) { std::fprintf(stderr, "Missing CPU token history\n"); return 12; }
    std::fprintf(stderr, "THPU_FREE_GREEDY %d\n", free_greedy);
    fprintf(stderr,"PROMPT_IDS"); for(int i=0;i<n;++i) fprintf(stderr," %d",ids[i]); fprintf(stderr,"\n");
    for (step = 0; step < 3; ++step) {

        if (llama_decode(ctx, llama_batch_get_one(ids.data(), n))) return 8;
        float * logits = llama_get_logits_ith(ctx, -1); const int nv = llama_vocab_n_tokens(vocab); if (!logits) return 9;
        scores.write(reinterpret_cast<char *>(logits), 4LL * nv); if (!scores) return 10;
        if (!std::all_of(logits,logits+nv,[](float v){return std::isfinite(v);})) return 13;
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
    if (teachers) std::fclose(teachers);
    std::ofstream cov("coverage.tsv");
    uint64_t scale_intervals=0, scale_ns=0, rope_ns=0, scales=0, scale_rows=0;
    cov << "step\tlayer\tkind\tcalls\tpairs\trows\tscales\tscale_ns\trope_ns\n";
    for (int j=0;j<3;++j) for (int l=0;l<40;++l) for (int kind=0;kind<2;++kind) {
        const auto &c=coverage[j][l][kind];
        if (c.calls) cov<<j<<'\t'<<l<<'\t'<<(kind?'K':'Q')<<'\t'<<c.calls<<'\t'<<c.pairs
                        <<'\t'<<c.rows<<'\t'<<c.scales<<'\t'<<c.scale_ns<<'\t'<<c.rope_ns<<'\n';
        scale_ns+=c.scale_ns; rope_ns+=c.rope_ns; scales+=c.scales; scale_rows+=c.rows;
        if (c.scales) scale_intervals+=c.calls;
    }
    cov.close(); scores.close(); if (!cov || !scores) return 15;
    fprintf(stderr, "RTL_INSTRUCTIONS %llu\nRTL_SATURATIONS %llu\nROTATED_PAIRS %llu\nTILE_WRITEBACK_CHANGES %llu\nZEROED_VALUES %llu\n",
        (unsigned long long)rtl_count,(unsigned long long)rtl_saturations,(unsigned long long)pairs_done,
        (unsigned long long)writeback_changes,(unsigned long long)zeroed);
    if (using_tile() && rtl_count != 6*pairs_done) return 16;
    std::fprintf(stderr,"SCALE_WIDTH %d\nSCALE_COUNT %llu\nSCALE_ROWS %llu\nSCALE_INTERVALS %llu\n"
                        "SCALE_NS %llu\nROPE_NS %llu\nSCALE_SECONDS %.9f\nROPE_SECONDS %.9f\n",
        scale_width,(unsigned long long)scales,(unsigned long long)scale_rows,
        (unsigned long long)scale_intervals,(unsigned long long)scale_ns,(unsigned long long)rope_ns,
        scale_ns*1e-9, rope_ns*1e-9);
    if (tile) tgpu_destroy(tile);
    llama_free(ctx); llama_model_free(model); llama_backend_free();
    return thpu && !calls ? 11 : 0;
}
