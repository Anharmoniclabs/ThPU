// Persistent model/context/cache. Existing validated arithmetic is included unchanged.
#include "resident_backend.inc"
#include <csignal>
#include <iostream>
#include <sstream>
#include <unistd.h>
#include <sys/prctl.h>
static volatile std::sig_atomic_t cancelled=0;
static std::string hex(const std::string &s) {
    static const char *digits="0123456789abcdef"; std::string out;
    for(unsigned char c:s) {out+=digits[c>>4];out+=digits[c&15];} return out;
}
static std::string unhex(const std::string &s) {
    require(s.size()%2==0 && s.size()<=8192,"Prompt must be at most 4096 UTF-8 bytes");
    std::string out;
    auto digit=[](char c)->int {if(c>='0' && c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::runtime_error("Invalid prompt encoding");};
    for(size_t i=0;i<s.size();i+=2)out+=char(digit(s[i])*16+digit(s[i+1]));
    require(!out.empty() && out.find('\0')==std::string::npos,"Empty or invalid prompt");return out;
}
static int serve(int argc,char **argv) {
    require(argc==2,"Usage: resident-worker model.gguf");
    // Do not leave a 314B model orphaned if its supervising service dies.
    const auto parent=getppid();
    require(prctl(PR_SET_PDEATHSIG,SIGTERM)==0 && parent>1 && getppid()==parent,"Supervising process exited");
    std::signal(SIGUSR1,[](int){cancelled=1;}); mode='L';step=0;
    llama_log_set(warnings,nullptr);llama_backend_init();
    limb=std::make_unique<LimbEngine>();
    matrix=std::make_unique<thpu_matrix::Backend>(thpu_matrix::configured_tiles(8),
        thpu_matrix::configured_workers(3),1,true,512ULL*1024*1024,"matrix.tsv");
    setup();ggml_backend_dev_t devices[]={&dev,nullptr};
    auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=0;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;mp.use_extra_bufts=false;
    mp.progress_callback=[](float p,void*) {static int last=-1;int n=int(p*100);if(n!=last){
        std::cout<<"{\"type\":\"loading\",\"percent\":"<<n<<"}"<<std::endl;last=n;}return true;};
    auto begin=Clock::now();auto model=llama_model_load_from_file(argv[1],mp);
    require(model && llama_model_n_params(model)>300000000000ULL && llama_model_n_params(model)<320000000000ULL && llama_model_n_layer(model)==64,"Expected verified Grok-1");
    auto vocab=llama_model_get_vocab(model);const int nv=llama_vocab_n_tokens(vocab);
    auto cp=llama_context_default_params();cp.n_ctx=1024;cp.n_batch=1024;cp.n_ubatch=64;
    cp.n_threads=cp.n_threads_batch=3;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;cp.op_offload=true;
    cp.abort_callback=[](void*) {return cancelled!=0;};
    auto ctx=llama_init_from_model(model,cp);require(ctx,"Context initialization failed");
    std::cout<<"{\"type\":\"ready\",\"pid\":"<<getpid()<<",\"parameters\":"<<llama_model_n_params(model)
             <<",\"matrix_tiles\":"<<matrix->tiles<<",\"workers\":"<<matrix->workers<<",\"load_ns\":"<<elapsed_ns(begin)<<"}"<<std::endl;
    std::string line;
    while(std::getline(std::cin,line)) {
        if(line=="QUIT")break;
        std::istringstream in(line);std::string id,prompt_hex,extra;int limit=0;
        in>>id>>limit>>prompt_hex;
        require(id.size()==32 && std::all_of(id.begin(),id.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');}),"Invalid request ID");
        std::vector<llama_token> ids;int n=0;
        try {
            require(!(in>>extra) && limit>=1 && limit<=128,"Reply limit must be 1 to 128 tokens");
            auto prompt=unhex(prompt_hex);ids.resize(prompt.size()+16);
            n=llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),true,true);
            require(n>0 && n+limit<=1024,"Prompt and reply exceed the 1024-token context; start a new conversation");ids.resize(n);
        } catch(const std::exception &e) {
            std::cout<<"{\"type\":\"error\",\"id\":\""<<id<<"\",\"hex\":\""<<hex(e.what())<<"\"}"<<std::endl;continue;
        }
        cancelled=0;llama_memory_clear(llama_get_memory(ctx),true);
        const auto request_start=Clock::now();int emitted=0;bool eog=false;
        std::ofstream scores(id+".f32",std::ios::binary);
        std::cout<<"{\"type\":\"started\",\"id\":\""<<id<<"\",\"prompt_tokens\":"<<n<<"}"<<std::endl;
        for(int index=0;index<limit && !cancelled;++index) {
            std::memset(coverage[0],0,sizeof coverage[0]);
            std::vector<uint64_t> old_matrix(matrix->tiles);uint64_t old_rope[4];
            for(unsigned t=0;t<matrix->tiles;++t)old_matrix[t]=matrix->count(t);
            for(int t=0;t<4;++t)old_rope[t]=limb->completed(t);
            auto old_ops=matrix->operations,old_hits=matrix->hits,old_misses=matrix->misses;
            const auto eval_start=Clock::now();int result=llama_decode(ctx,llama_batch_get_one(ids.data(),n));
            if(cancelled)break;
            require(result==0,"Model decode failed; worker must restart");
            require(matrix->operations-old_ops==4ULL*((n+63)/64),"Missing requested matrix operations");
            for(int l=0;l<64;++l)for(int k=0;k<2;++k)
                require(coverage[0][l][k].calls && coverage[0][l][k].pairs==uint64_t(n)*(k?512:3072),"Missing Q/K rotations");
            float *logits=llama_get_logits_ith(ctx,-1);
            require(logits && std::all_of(logits,logits+nv,[](float f){return std::isfinite(f);}),"Nonfinite logits");
            scores.write(reinterpret_cast<char*>(logits),sizeof(float)*nv);scores.flush();require(scores.good(),"Cannot save scores");
            llama_token next=std::max_element(logits,logits+nv)-logits;eog=llama_vocab_is_eog(vocab,next);
            std::vector<char> piece(64);int count=eog?0:llama_token_to_piece(vocab,next,piece.data(),piece.size(),0,false);
            if(count<0){piece.resize(-int64_t(count));count=llama_token_to_piece(vocab,next,piece.data(),piece.size(),0,false);}
            require(count>=0,"Detokenization failed");
            std::cout<<"{\"type\":\"token\",\"id\":\""<<id<<"\",\"index\":"<<index<<",\"token\":"<<next
                     <<",\"eog\":"<<(eog?"true":"false")<<",\"hex\":\""<<hex(std::string(piece.data(),count))
                     <<"\",\"eval_ns\":"<<elapsed_ns(eval_start)<<",\"matrix_tiles\":[";
            for(unsigned t=0;t<matrix->tiles;++t)std::cout<<(t?",":"")<<matrix->count(t)-old_matrix[t];
            std::cout<<"],\"rope_tiles\":[";
            for(int t=0;t<4;++t)std::cout<<(t?",":"")<<limb->completed(t)-old_rope[t];
            std::cout<<"],\"cache_bytes\":"<<matrix->cache_bytes()<<",\"cache_hits\":"<<matrix->hits-old_hits
                     <<",\"cache_misses\":"<<matrix->misses-old_misses<<"}"<<std::endl;
            if(eog)break;++emitted;ids[0]=next;n=1;
        }
        std::cout<<"{\"type\":\"done\",\"id\":\""<<id<<"\",\"tokens\":"<<emitted<<",\"elapsed_ns\":"<<elapsed_ns(request_start)
                 <<",\"reason\":\""<<(cancelled?"cancelled":eog?"end":"limit")<<"\"}"<<std::endl;
        // Model, context allocation, fabrics, worker pool and packed cache stay alive.
    }
    matrix.reset();llama_free(ctx);llama_model_free(model);llama_backend_free();return 0;
}
int main(int argc,char **argv){try{return serve(argc,argv);}catch(const std::exception &e){std::fprintf(stderr,"RESIDENT_ERROR %s\n",e.what());return 1;}}
