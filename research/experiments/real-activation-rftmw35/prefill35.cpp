// AnharmonicLabs: pinned CPU Command-R 35B prefill driver, optional LD_PRELOAD capture.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using Clock=std::chrono::steady_clock;
static void errors(ggml_log_level lev,const char *msg,void*) {
    if (lev==GGML_LOG_LEVEL_ERROR||lev==GGML_LOG_LEVEL_WARN) std::fputs(msg,stderr);
}
int run(int argc,char **argv) {
    if (argc!=5) throw std::runtime_error("Usage: prefill35 MODEL text.txt score.f32 max_tokens");
    const int cap=std::stoi(argv[4]);
    if(cap<4||cap>256) throw std::runtime_error("Use 4..256 prompt tokens");
    std::ifstream f(argv[2],std::ios::binary);
    if(!f) throw std::runtime_error("Cannot read text file");
    std::string prompt((std::istreambuf_iterator<char>(f)),{});
    if(prompt.empty()||prompt.size()>8192||prompt.find('\0')!=std::string::npos)
        throw std::runtime_error("Invalid prompt text");
    llama_log_set(errors,nullptr);
    llama_backend_init();
    auto mp=llama_model_default_params();
    ggml_backend_dev_t cpu_only[]={nullptr};
    mp.devices=cpu_only; mp.n_gpu_layers=0; mp.use_extra_bufts=false;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto model=std::unique_ptr<llama_model,decltype(&llama_model_free)>(
        llama_model_load_from_file(argv[1],mp),llama_model_free);
    if(!model||llama_model_n_params(model.get())!=34980831232ULL)
        throw std::runtime_error("Wrong model (expected original Command-R 35B)");
    const auto *vocab=llama_model_get_vocab(model.get());
    if(llama_vocab_n_tokens(vocab)!=256000) throw std::runtime_error("Wrong vocabulary");
    std::vector<llama_token> ids(prompt.size()+32);
    int count=llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),int(ids.size()),false,false);
    if(count<4) throw std::runtime_error("Prompt must produce >=4 tokens");
    count=std::min(count,cap);ids.resize(size_t(count));
    auto cp=llama_context_default_params();
    cp.n_ctx=std::max(128,count+4);
    cp.n_batch=cp.n_ubatch=std::max(32,count);
    cp.n_threads=cp.n_threads_batch=4;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx=std::unique_ptr<llama_context,decltype(&llama_free)>(
        llama_init_from_model(model.get(),cp),llama_free);
    if(!ctx) throw std::runtime_error("Cannot create llama context");
    const auto started=Clock::now();
    if(llama_decode(ctx.get(),llama_batch_get_one(ids.data(),count)))
        throw std::runtime_error("Llama prefill failed");
    const float *logits=llama_get_logits_ith(ctx.get(),-1);
    if(!logits||!std::all_of(logits,logits+256000,[](float v){return std::isfinite(v);}))
        throw std::runtime_error("Nonfinite logits");
    std::ofstream out(argv[3],std::ios::binary);
    out.write(reinterpret_cast<const char*>(logits),256000*sizeof(float));
    if(!out) throw std::runtime_error("Unable to save final prefill logits");
    auto *capture=reinterpret_cast<uint64_t(*)()>(dlsym(RTLD_DEFAULT,"thpu_captured_activation_tokens"));
    const auto n_capture=capture?capture():0;
    const bool enabled=std::getenv("THPU_ACT_CAPTURE_PATH")!=nullptr;
    if(enabled && (!capture||n_capture!=static_cast<uint64_t>(count)))
        throw std::runtime_error("Capture must record EXACTLY one 8192-wide activation per evaluated prompt token");
    rusage usage{};getrusage(RUSAGE_SELF,&usage);
    const auto sec=std::chrono::duration<double>(Clock::now()-started).count();
    std::fprintf(stderr,"THPU_PREFILL tokens=%d capture=%llu elapsed_s=%.6f prompt_toks_per_sec=%.6f peak_rss_kib=%ld top1=%d\n",
        count,(unsigned long long)n_capture,sec,count/std::max(sec,1e-9),usage.ru_maxrss,
        static_cast<int>(std::max_element(logits,logits+256000)-logits));
    ctx.reset();model.reset();llama_backend_free();return 0;
}
int main(int argc,char **argv) {
    try {return run(argc,argv);}catch(const std::exception &e){
        std::fprintf(stderr,"THPU_PREFILL_ERROR %s\n",e.what());return 1;
    }
}
