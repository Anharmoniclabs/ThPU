#include "thpu_ltx.h"
#include "ggml-backend.h"
#include "ggml-graph.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "matrix_core.hpp"
#include "../fabric180/fabric180.hpp"

namespace thpu_ltx {
using Clock=std::chrono::steady_clock;
// Q5_K high-bit layout and AVX2 reduction follow the pinned GGML MIT source:
// ggml-quants.c:dequantize_row_q5_K and x86/quants.c:ggml_vec_dot_q5_K_q8_K.
// Integer products always come back from the existing ThPU QMUL engine.
struct VideoLane:thpu_matrix::Lane {
    float dot(ggml_type type,const uint8_t *row,const block_q8_K *activation,int columns,void *fabric,unsigned address,bool fault){
        if(type==GGML_TYPE_Q4_K)return Lane::dot(type,row,activation,columns,fabric,address,fault);
        thpu_matrix::check(type==GGML_TYPE_Q5_K,"Unsupported video quantization");
        float accum[8]{},minimum_total=0;int8_t coeff[256];
        for(int b=0;b<columns/256;++b){
            const auto &w=reinterpret_cast<const block_q5_K*>(row)[b];const auto &a=activation[b];
            for(int k=0;k<256;++k){auto low=w.qs[(k/64)*32+k%32];coeff[k]=(((k/32)%2)?low>>4:low&15)+((w.qh[k%32]>>(k/32)&1)*16);}
            multiply(fabric,address,coeff,a.qs,fault);
            int weighted[8]{},offset=0;
            for(int g=0;g<8;++g){
                const auto *s=w.scales;
                int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                int minimum=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
                offset+=minimum*(a.bsums[2*g]+a.bsums[2*g+1]);
                for(int lane=0;lane<8;++lane)weighted[lane]+=scale*sum(g*32+lane*4,4);
            }
            float d=a.d*ggml_fp16_to_fp32(w.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d);
            float dmin=-a.d*ggml_fp16_to_fp32(w.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin);
            minimum_total=std::fma(dmin,float(offset),minimum_total);
            for(int lane=0;lane<8;++lane)accum[lane]=std::fma(d,float(weighted[lane]),accum[lane]);
        }
        return ((accum[4]+accum[0])+(accum[6]+accum[2]))+((accum[5]+accum[1])+(accum[7]+accum[3]))+minimum_total;
    }
};
struct Engine {
    const unsigned profile = thpu_matrix::option("THPU_FABRIC",8,8,180);
    const unsigned owners = profile == 180 ? thpu180::compute_tiles : 8;
    const unsigned workers = thpu_matrix::option("THPU_WORKERS",3,1,4);
    std::unique_ptr<thpu_matrix::Pool> legacy;
    std::unique_ptr<thpu180::Fabric> controller;
    std::vector<VideoLane> lanes = std::vector<VideoLane>(owners);
    using Bank = std::unique_ptr<void, decltype(&thpu_fabric_destroy)>;
    std::vector<Bank> fabric;
    std::vector<uint64_t> start = std::vector<uint64_t>(owners);
    std::vector<block_q8_K> activations;
    std::ofstream log;
    uint64_t calls=0;
    bool audited=false;
    Engine() {
        thpu_matrix::check(profile == 8 || profile == 180,"THPU_FABRIC must be 8 or 180");
        for (unsigned i=0; i<owners/4; ++i) {
            Bank bank(thpu_fabric_create(), thpu_fabric_destroy);
            if (!bank) throw std::bad_alloc();
            fabric.push_back(std::move(bank));
        }
        if (profile == 180) controller = std::make_unique<thpu180::Fabric>(workers);
        else legacy = std::make_unique<thpu_matrix::Pool>(workers,owners);
    }
    uint64_t count(unsigned tile)const{return thpu_fabric_completed(fabric[tile/4].get(),tile%4);}
    void begin(const char *path){
        log.close();log.open(path);if(!log)throw std::runtime_error("Cannot open ThPU video work log");
        calls=0;audited=false;for(unsigned i=0;i<owners;++i)start[i]=count(i);
    }
    void audit(ggml_tensor *t){
        auto ctx=ggml_init({2*1024*1024,nullptr,true});
        auto alias=[&](ggml_tensor *s){auto a=ggml_new_tensor(ctx,s->type,4,s->ne);std::memcpy(a->nb,s->nb,sizeof a->nb);a->data=s->data;return a;};
        auto out=ggml_mul_mat(ctx,alias(t->src[0]),alias(t->src[1]));
        std::vector<float> expected(ggml_nelements(out));out->data=expected.data();
        auto graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,out);
        auto cpu=ggml_backend_cpu_init();ggml_backend_cpu_set_n_threads(cpu,3);
        auto begin=Clock::now();auto status=ggml_backend_graph_compute(cpu,graph);
        const float *actual=static_cast<const float*>(t->data);
        double error=0,norm=0,maximum=0;uint64_t different=0;
        for(size_t i=0;i<expected.size();++i){double d=double(actual[i])-expected[i];error+=d*d;norm+=double(expected[i])*expected[i];maximum=std::max(maximum,std::abs(d));different+=actual[i]!=expected[i];}
        double relative=norm?std::sqrt(error/norm):std::sqrt(error);
        log<<"{\"type\":\"audit\",\"values\":"<<expected.size()<<",\"different\":"<<different<<",\"relative_l2\":"<<relative<<",\"max_abs\":"<<maximum
           <<",\"native_ns\":"<<std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count()<<"}\n";log.flush();
        ggml_backend_free(cpu);ggml_free(ctx);
        if(status!=GGML_STATUS_SUCCESS || !std::isfinite(relative) || relative>1e-5)throw std::runtime_error("LTX ThPU matrix differs from native operator");
        audited=true;
    }
    void compute(ggml_tensor *t){
        auto begin=Clock::now();auto w=t->src[0],x=t->src[1];
        if(!w->data || !x->data || !t->data)throw std::runtime_error("Missing matrix buffers");
        const int columns=w->ne[0],rows=w->ne[1],tokens=x->ne[1]*x->ne[2]*x->ne[3];
        activations.resize(size_t(tokens)*columns/256);
        auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        for(int j=0;j<tokens;++j)quantize(static_cast<const float*>(x->data)+size_t(j)*columns,activations.data()+size_t(j)*columns/256,columns);
        std::vector<uint64_t> before(owners);for(unsigned i=0;i<owners;++i)before[i]=count(i);
        const char *fault_option=std::getenv("THPU_LTX_FAULT_TILE");int fault=fault_option?std::atoi(fault_option):-1;
        auto compute_rows = [&](unsigned tile){
            const int first=uint64_t(rows)*tile/owners,last=uint64_t(rows)*(tile+1)/owners;
            for(int token=0;token<tokens;++token)for(int row=first;row<last;++row){
                float value=lanes[tile].dot(w->type,static_cast<const uint8_t*>(w->data)+row*w->nb[1],activations.data()+size_t(token)*columns/256,
                    columns,fabric[tile/4].get(),tile%4,int(tile)==fault);
                if(!std::isfinite(value))throw std::runtime_error("Nonfinite tile return");
                static_cast<float*>(t->data)[size_t(token)*rows+row]=value;
            }
        };
        if (controller) controller->run(compute_rows);
        else legacy->run(compute_rows);
        const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
        uint64_t sum=0;++calls;
        log<<"{\"type\":\"matrix\",\"call\":"<<calls<<",\"weight\":\""<<w->name<<"\",\"quant\":\""<<ggml_type_name(w->type)<<"\",\"rows\":"<<rows<<",\"columns\":"<<columns<<",\"tokens\":"<<tokens
           <<",\"elapsed_ns\":"<<elapsed<<",\"profile\":"<<profile<<",\"workers\":"<<workers
           <<",\"packed_weight_buffer_bytes\":"<<ggml_nbytes(w)<<",\"packed_weight_bytes_copied\":0,\"quantized_activation_bytes_written\":"<<activations.size()*sizeof(block_q8_K)
           <<",\"output_bytes_written\":"<<uint64_t(tokens)*rows*sizeof(float);
        if (controller) {
            const auto &receipt=controller->last();
            log<<",\"command_id\":"<<receipt.command_id<<",\"groups\":[";
            for(size_t i=0;i<receipt.groups.size();++i) {
                const auto &g=receipt.groups[i];
                log<<(i?",":"")<<"{\"dispatch_id\":"<<g.dispatch_id<<",\"completion_id\":"<<g.completion_id
                   <<",\"dispatched\":"<<g.dispatched<<",\"completed\":"<<g.completed<<",\"published\":"<<g.published<<"}";
            }
            log<<"]";
        }
        log<<",\"tiles\":[";
        for(unsigned i=0;i<owners;++i){auto n=count(i)-before[i];sum+=n;log<<(i?",":"")<<n;}
        log<<"]}\n";log.flush();
        if(sum!=uint64_t(tokens)*rows*columns)throw std::runtime_error("Incomplete ThPU matrix work");
        if(!audited && fault<0)audit(t);
    }
};
Engine &engine(){static Engine value;return value;}
static void compute(ggml_tensor *dst,int ith,int,void*){
    if(ith)return;
    try{engine().compute(dst);}catch(const std::exception &error){std::fprintf(stderr,"THPU_LTX_FAILURE %s\n",error.what());std::abort();}
}
}

ggml_tensor *thpu_ltx_mul_mat(ggml_context *ctx,ggml_tensor *w,ggml_tensor *x){
    const char *option=std::getenv("THPU_LTX_ROUTE");
    bool enabled=!option || std::strcmp(option,"0");
    std::string name=w->name;
    bool selected=name.find("transformer_blocks.0.attn1.to_q.weight")!=std::string::npos;
    if(enabled && selected){
        if((w->type!=GGML_TYPE_Q4_K && w->type!=GGML_TYPE_Q5_K) || x->type!=GGML_TYPE_F32 || w->ne[0]%256 || w->ne[2]!=1 || w->ne[3]!=1 || !ggml_is_contiguous(w)){
            std::fprintf(stderr,"THPU_LTX_UNSUPPORTED weight=%s type=%s input=%s\n",w->name,ggml_type_name(w->type),ggml_type_name(x->type));
            throw std::runtime_error("Unsupported selected LTX projection");
        }
        if(!ggml_is_contiguous(x))x=ggml_cont(ctx,x);
        ggml_tensor *args[]{w,x};
        auto result=ggml_custom_4d(ctx,GGML_TYPE_F32,w->ne[1],x->ne[1],x->ne[2],x->ne[3],args,2,thpu_ltx::compute,1,nullptr);
        ggml_set_name(result,"ThPU LTX block 0 query");return result;
    }
    return ggml_mul_mat(ctx,w,x);
}
extern "C" void thpu_ltx_begin(const char *path){thpu_ltx::engine().begin(path);}
extern "C" uint64_t thpu_ltx_calls(){return thpu_ltx::engine().calls;}
extern "C" unsigned thpu_ltx_compute_tiles(){return thpu_ltx::engine().owners;}
extern "C" unsigned thpu_ltx_cpu_workers(){return thpu_ltx::engine().workers;}
extern "C" uint64_t thpu_ltx_qmuls(unsigned tile){return tile<thpu_ltx_compute_tiles()?thpu_ltx::engine().count(tile)-thpu_ltx::engine().start[tile]:0;}
