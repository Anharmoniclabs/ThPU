// AnharmonicLabs: capture actual Command-R 35B pre-matmul activations.
// INSTRUMENTATION ONLY. GGML still computes the original native CPU product.
// Pinned to the existing llama.cpp / GGML API in ThPU research/applications/command-r.
#include "ggml.h"
#include "ggml-backend.h"
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>

namespace {
constexpr char weight_name[] = "blk.0.attn_k.weight";
std::atomic<uint64_t> captured{0};
std::mutex output_mutex;
[[noreturn]] void die(const char *msg) {
    std::fprintf(stderr,"THPU_ACT_ERROR %s\n",msg);
    std::fflush(stderr);
    std::abort();
}

void capture_copy(ggml_tensor *dst,int ith,int,void*) {
    if (ith) return;
    const auto *src=dst->src[0];
    if (!src||!src->data||!dst->data||src->type!=GGML_TYPE_F32||dst->type!=GGML_TYPE_F32||
        src->nb[0]!=sizeof(float)||dst->nb[0]!=sizeof(float)||
        src->ne[0]!=8192||src->ne[1]<1||src->ne[1]>1024||
        src->ne[2]!=1||src->ne[3]!=1||dst->ne[0]!=src->ne[0]||dst->ne[1]!=src->ne[1])
        die("Unexpected attention-K activation shape or dtype; refusing to record");
    const char *path=std::getenv("THPU_ACT_CAPTURE_PATH");
    if (!path||!*path) die("Capture path missing");
    const auto n=static_cast<uint32_t>(src->ne[1]);
    const uint32_t width=8192;
    std::lock_guard<std::mutex> guard(output_mutex);
    FILE *file=std::fopen(path,"ab");
    if (!file) die("Cannot open capture file");
    const char magic[8]={'T','H','P','U','A','C','T','1'};
    if (std::fwrite(magic,1,8,file)!=8 || std::fwrite(&width,4,1,file)!=1 ||
        std::fwrite(&n,4,1,file)!=1) die("Cannot write activation record header");
    for (uint32_t t=0;t<n;++t) {
        const auto *s=static_cast<const unsigned char*>(src->data)+size_t(t)*src->nb[1];
        auto *d=static_cast<unsigned char*>(dst->data)+size_t(t)*dst->nb[1];
        std::memcpy(d,s,width*sizeof(float));  // copied bits are the original GGML input
        if (std::fwrite(d,sizeof(float),width,file)!=width) die("Cannot write activation record");
    }
    if (std::fclose(file)) die("Failed to close activation file");
    captured.fetch_add(n,std::memory_order_release);
    std::fprintf(stderr,"THPU_ACT_CAPTURE matrix=%s tokens=%u width=%u cumulative=%llu\n",
        weight_name,n,width,(unsigned long long)captured.load());
}
} // namespace

extern "C" uint64_t thpu_captured_activation_tokens() {
    return captured.load(std::memory_order_acquire);
}

extern "C" ggml_tensor *ggml_mul_mat(ggml_context *ctx,ggml_tensor *w,ggml_tensor *x) {
    using NativeMul=decltype(&ggml_mul_mat);
    static const auto native=reinterpret_cast<NativeMul>(dlsym(RTLD_NEXT,"ggml_mul_mat"));
    if (!native) die("Cannot resolve native ggml_mul_mat");
    if (w && x && w->name && std::strcmp(w->name,weight_name)==0 &&
        std::getenv("THPU_ACT_CAPTURE_PATH")) {
        if (w->ne[0]!=8192||w->ne[1]!=8192||x->ne[0]!=8192||
            x->type!=GGML_TYPE_F32||x->ne[2]!=1||x->ne[3]!=1)
            die("Unexpected original Command-R 35B K projection");
        ggml_tensor *inputs[]={x};
        auto *x_copy=ggml_custom_4d(ctx,GGML_TYPE_F32,x->ne[0],x->ne[1],1,1,
                                    inputs,1,capture_copy,1,nullptr);
        return native(ctx,w,x_copy); // native CPU matrix multiplication unchanged
    }
    return native(ctx,w,x);
}
