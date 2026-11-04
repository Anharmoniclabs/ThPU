// Packed Grok matrix routing. QMUL uses the existing four-address functional ISA.
// Q4_K unpacking follows the owner's ThPU_Grok_Tile_Growth_Experiments/packed trial.
// IQ2_XXS/Q2_K layouts follow the pinned GGML definitions (upstream MIT license).
#pragma once
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "fabric.h"
#include "../../fabric180/fabric180.hpp"
#include <condition_variable>
#include <functional>
#include <list>
#include <mutex>
#include <thread>

namespace thpu_matrix {
inline std::string weight_name(const ggml_tensor *tensor) {
    std::string name=tensor->name;
    if(name.rfind("ThPU#",0)==0) {
        name.erase(0,5);
        auto separator=name.rfind('#');
        if(separator!=std::string::npos) name.resize(separator);
    }
    return name;
}
inline void check(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
inline unsigned option(const char *name,unsigned fallback,unsigned lo,unsigned hi) {
    const char *s=std::getenv(name); if(!s) return fallback;
    char *end=nullptr; unsigned long value=std::strtoul(s,&end,10);
    check(end!=s && !*end && value>=lo && value<=hi,"Invalid ThPU matrix option");
    return unsigned(value);
}
inline bool use_fabric180() {
    const char *profile=std::getenv("THPU_FABRIC");
    return profile && std::string(profile)=="180";
}
inline unsigned configured_tiles(unsigned legacy_default) {
    return use_fabric180() ? thpu180::compute_tiles : option("THPU_MATRIX_TILES",legacy_default,4,8);
}
inline unsigned configured_workers(unsigned fallback) {
    return option(use_fabric180()?"THPU_WORKERS":"THPU_MATRIX_WORKERS",fallback,1,4);
}
class Pool {
    std::vector<std::thread> threads;
    std::mutex mutex; std::condition_variable wake,complete;
    std::function<void(unsigned)> job;
    unsigned generation=0,finished=0,tiles; bool stopping=false;
    std::exception_ptr error;
public:
    Pool(unsigned workers,unsigned ntiles):tiles(ntiles) {
        for(unsigned worker=0;worker<workers;++worker) threads.emplace_back([this,worker,workers] {
            unsigned seen=0;
            for(;;) {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock,[&]{return stopping || generation!=seen;});
                if(stopping) return;
                seen=generation; lock.unlock();
                try { for(unsigned tile=worker;tile<tiles;tile+=workers) job(tile); }
                catch(...) { std::lock_guard<std::mutex> guard(mutex); if(!error) error=std::current_exception(); }
                lock.lock(); ++finished; complete.notify_one();
            }
        });
    }
    ~Pool() {
        {std::lock_guard<std::mutex> guard(mutex); stopping=true;} wake.notify_all();
        for(auto &thread:threads) thread.join();
    }
    void run(std::function<void(unsigned)> fn) {
        std::unique_lock<std::mutex> lock(mutex);
        job=std::move(fn); finished=0; error=nullptr; ++generation; wake.notify_all();
        complete.wait(lock,[&]{return finished==threads.size();});
        if(error) std::rethrow_exception(error);
    }
};

struct Lane {
    tgpu_wire_inputs request[256]{};
    tgpu_wire_outputs returned[256]{};
    Lane() { for(auto &v:request) {v.valid=1;v.instruction=3u<<26;} }
    void multiply(void *fabric,unsigned address,const int8_t *coeff,const int8_t *input,bool fault) {
        for(int i=0;i<256;++i) {
            request[i].a=int16_t(int(coeff[i])*256);
            request[i].b=int16_t(int(input[i])*128);
        }
        check(!thpu_fabric_batch(fabric,address,request,returned,256),"Matrix QMUL batch failed");
        for(auto &v:returned) {
            check(v.out_valid && !v.saturation && !v.illegal,"Invalid matrix tile return");
            if(fault) v.result=0;
        }
    }
    int sum(int start,int count) const {
        int value=0; for(int i=start;i<start+count;++i) value+=returned[i].result; return value;
    }
    float dot(ggml_type type,const uint8_t *row,const block_q8_K *activation,int columns,
              void *fabric,unsigned address,bool fault) {
        // Match the pinned AVX2 GGML eight-lane FMA reduction order exactly.
        // The lane sums below consume the tile returns; they do not replace QMUL.
        float accum[8]{},minimum_accum[4]{}; int8_t coeff[256];
        for(int b=0;b<columns/256;++b) {
            const auto &a=activation[b];
            if(type==GGML_TYPE_Q4_K) {
                const auto &w=reinterpret_cast<const block_q4_K*>(row)[b];
                for(int k=0;k<256;++k) {
                    auto q=w.qs[(k/64)*32+k%32]; coeff[k]=((k/32)%2)?q>>4:q&15;
                }
                multiply(fabric,address,coeff,a.qs,fault);
                int weighted[8]{},minimum[8];
                for(int g=0;g<8;++g) {
                    const auto *s=w.scales;
                    int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                    minimum[g]=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
                    for(int lane=0;lane<8;++lane) weighted[lane]+=scale*sum(g*32+lane*4,4);
                }
                float d=a.d*ggml_fp16_to_fp32(w.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d);
                float dmin=-a.d*ggml_fp16_to_fp32(w.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin);
                for(int lane=0;lane<8;++lane) accum[lane]=std::fma(d,float(weighted[lane]),accum[lane]);
                for(int lane=0;lane<4;++lane) {
                    int offset=minimum[2*lane]*(a.bsums[4*lane]+a.bsums[4*lane+1])+
                               minimum[2*lane+1]*(a.bsums[4*lane+2]+a.bsums[4*lane+3]);
                    minimum_accum[lane]=std::fma(dmin,float(offset),minimum_accum[lane]);
                }
            } else if(type==GGML_TYPE_Q2_K) {
                const auto &w=reinterpret_cast<const block_q2_K*>(row)[b];
                for(int k=0;k<256;++k) coeff[k]=(w.qs[(k/128)*32+k%32]>>(2*((k%128)/32)))&3;
                multiply(fabric,address,coeff,a.qs,fault);
                float d=a.d*ggml_fp16_to_fp32(w.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.d);
                float dmin=-a.d*ggml_fp16_to_fp32(w.GGML_COMMON_AGGR_U.GGML_COMMON_AGGR_S.dmin);
                for(int lane=0;lane<8;++lane) {
                    int offset=(w.scales[2*lane]>>4)*a.bsums[2*lane]+(w.scales[2*lane+1]>>4)*a.bsums[2*lane+1];
                    int weighted=0;
                    for(int g=0;g<8;++g) weighted+=(w.scales[g*2+lane/4]&15)*sum(g*32+lane*4,4);
                    accum[lane]=std::fma(dmin,float(offset),accum[lane]);
                    accum[lane]=std::fma(d,float(weighted),accum[lane]);
                }
            } else {
                check(type==GGML_TYPE_IQ2_XXS,"Unsupported matrix quantization");
                const auto &w=reinterpret_cast<const block_iq2_xxs*>(row)[b];
                unsigned scales[8];
                for(int g=0;g<8;++g) {
                    uint32_t packed[2]; std::memcpy(packed,w.qs+4*g,8);
                    const auto *indices=reinterpret_cast<const uint8_t*>(packed);
                    scales[g]=2*(packed[1]>>28)+1;
                    for(int l=0;l<4;++l) {
                        const auto *grid=reinterpret_cast<const uint8_t*>(iq2xxs_grid+indices[l]);
                        uint8_t signs=ksigns_iq2xs[(packed[1]>>(7*l))&127];
                        for(int j=0;j<8;++j) coeff[g*32+l*8+j]=int(grid[j])*((signs&(1<<j))?-1:1);
                    }
                }
                multiply(fabric,address,coeff,a.qs,fault);
                float d=ggml_fp16_to_fp32(w.d)*a.d;
                for(int lane=0;lane<8;++lane) {
                    int weighted=0;for(int g=0;g<8;++g) weighted+=int(scales[g])*sum(g*32+lane*4,4);
                    accum[lane]=std::fma(d,float(weighted),accum[lane]);
                }
            }
        }
        float result=((accum[4]+accum[0])+(accum[6]+accum[2]))+
                     ((accum[5]+accum[1])+(accum[7]+accum[3]));
        if(type==GGML_TYPE_Q4_K) result+=(minimum_accum[0]+minimum_accum[2])+(minimum_accum[1]+minimum_accum[3]);
        return type==GGML_TYPE_IQ2_XXS ? 0.125f*result : result;
    }
};

class Backend {
    struct CacheEntry { std::string key; size_t bytes; std::shared_ptr<std::vector<uint8_t>> data; };
    std::list<CacheEntry> cache;
    size_t budget,used=0;
    std::vector<Lane> lanes;
    std::vector<void*> banks;
    std::unique_ptr<Pool> pool;
    std::unique_ptr<thpu180::Fabric> fabric;
    std::ofstream log;
    std::shared_ptr<std::vector<uint8_t>> weights(const std::string &key,const void *source,size_t bytes) {
        for(auto it=cache.begin();it!=cache.end();++it) if(it->key==key && it->bytes==bytes) {
            auto data=it->data; cache.splice(cache.begin(),cache,it); ++hits; return data;
        }
        check(bytes<=budget,"Matrix exceeds backend cache budget");
        while(used+bytes>budget) {used-=cache.back().bytes;cache.pop_back();++evictions;}
        auto data=std::make_shared<std::vector<uint8_t>>(bytes);
        std::memcpy(data->data(),source,bytes); used+=bytes; copied+=bytes; ++misses;
        cache.push_front({key,bytes,data}); return data;
    }
public:
    const unsigned tiles,workers,layers;
    const bool value_projection;
    uint64_t hits=0,misses=0,evictions=0,copied=0,operations=0;
    Backend(unsigned ntiles,unsigned nworkers,unsigned nlayers,bool v,size_t cache_bytes,const char *report):
        budget(cache_bytes),lanes(ntiles),log(report),
        tiles(ntiles),workers(nworkers),layers(nlayers),value_projection(v) {
        check((tiles==4 || tiles==8 || tiles==thpu180::compute_tiles) && workers>=1 && workers<=4 && layers<=64 && log.good(),"Invalid matrix backend configuration");
        if(tiles==thpu180::compute_tiles) fabric=std::make_unique<thpu180::Fabric>(workers);
        else pool=std::make_unique<Pool>(workers,tiles);
        for(unsigned i=0;i<tiles/4;++i) {auto f=thpu_fabric_create();check(f,"Matrix fabric unavailable");banks.push_back(f);}
        log<<"step\tweight\ttype\tinput_tokens\toutput_values\telapsed_ns\tcache_hits\tcache_misses\tcache_evictions\tcopy_bytes\tresident_cache_bytes";
        for(unsigned i=0;i<tiles;++i) log<<"\ttile"<<i;
        if(fabric) for(unsigned g=0;g<thpu180::group_count;++g)
            log<<"\tgroup"<<g<<"_commands_published";
        log<<'\n';
    }
    ~Backend() {for(auto f:banks) thpu_fabric_destroy(f);}
    uint64_t count(unsigned tile) const {return thpu_fabric_completed(banks[tile/4],tile%4);}
    size_t cache_bytes() const {return used;}
    void audit(ggml_tensor *t,int step) {
        auto cpu=ggml_backend_cpu_init(); ggml_backend_cpu_set_n_threads(cpu,3);
        auto context=ggml_init({4*1024*1024,nullptr,true});
        auto alias=[&](ggml_tensor *source) {
            auto copy=ggml_new_tensor(context,source->type,4,source->ne);
            std::memcpy(copy->nb,source->nb,sizeof copy->nb);copy->data=source->data;return copy;
        };
        auto w=alias(t->src[0]),a=alias(t->src[1]);
        auto result=t->op==GGML_OP_MUL_MAT_ID?ggml_mul_mat_id(context,w,a,alias(t->src[2])):ggml_mul_mat(context,w,a);
        std::memcpy(result->op_params,t->op_params,sizeof result->op_params);
        std::vector<float> reference(ggml_nelements(result));result->data=reference.data();
        auto graph=ggml_new_graph(context);ggml_build_forward_expand(graph,result);
        auto start=std::chrono::steady_clock::now();
        check(ggml_backend_graph_compute(cpu,graph)==GGML_STATUS_SUCCESS,"Live native operator audit failed");
        double square=0,norm=0,maximum=0;size_t different=0;
        const float *actual=static_cast<const float*>(t->data);
        for(size_t i=0;i<reference.size();++i) {
            double delta=double(actual[i])-reference[i];square+=delta*delta;norm+=double(reference[i])*reference[i];
            maximum=std::max(maximum,std::abs(delta));different+=actual[i]!=reference[i];
        }
        double relative=norm?std::sqrt(square/norm):std::sqrt(square);
        std::ofstream record("matrix-audit.jsonl",std::ios::app);
        record<<"{\"step\":"<<step<<",\"tensor\":\""<<weight_name(t->src[0])<<"\",\"values\":"<<reference.size()
              <<",\"relative_l2\":"<<relative<<",\"max_abs\":"<<maximum<<",\"different\":"<<different
              <<",\"native_ns\":"<<std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count()<<"}\n";
        std::fprintf(stderr,"MATRIX_AUDIT %s relative_l2=%.9g max_abs=%.9g\n",weight_name(t->src[0]).c_str(),relative,maximum);
        ggml_backend_free(cpu);ggml_free(context);
        check(std::isfinite(relative) && relative<1e-5,"Live matrix operator differs from native graph");
    }
    bool accepts(const ggml_tensor *t) const {
        if(!t || t->type!=GGML_TYPE_F32 || !t->src[0] || !t->src[1]) return false;
        auto w=t->src[0],a=t->src[1];
        const auto name=weight_name(w);
        if(a->type!=GGML_TYPE_F32 || a->nb[0]!=4 || !ggml_is_contiguous(w) || !ggml_is_contiguous(t) ||
           w->ne[0]%256 || w->ne[0]>32768 || w->ne[1]>32768 || w->ne[3]!=1 || a->ne[3]!=1) return false;
        if(t->op==GGML_OP_MUL_MAT)
            return value_projection && name=="blk.0.attn_v.weight" &&
                w->type==GGML_TYPE_Q4_K && w->ne[0]==6144 && w->ne[1]==1024 && w->ne[2]==1 && a->ne[2]==1;
        if(t->op!=GGML_OP_MUL_MAT_ID || !t->src[2] || t->src[2]->type!=GGML_TYPE_I32) return false;
        int layer=-1;char kind[16]{},tail=0;
        if(std::sscanf(name.c_str(),"blk.%d.ffn_%15[^.]%c",&layer,kind,&tail)!=3 || tail!='.' || layer<0 || unsigned(layer)>=layers) return false;
        if(std::strcmp(kind,"gate_exps") && std::strcmp(kind,"up_exps") && std::strcmp(kind,"down_exps")) return false;
        if(name!="blk."+std::to_string(layer)+".ffn_"+kind+".weight") return false;
        return (w->type==GGML_TYPE_IQ2_XXS || w->type==GGML_TYPE_Q2_K) && w->ne[2]==8 &&
            t->src[2]->ne[0]==2 && t->src[2]->ne[1]==a->ne[2] && (a->ne[1]==1 || a->ne[1]==2);
    }
    void compute(ggml_tensor *t,int step,int fault_tile=-1) {
        check(accepts(t),"Unsupported routed matrix tensor");
        auto begin=std::chrono::steady_clock::now();
        auto w=t->src[0],a=t->src[1];
        const bool expert=t->op==GGML_OP_MUL_MAT_ID;
        const int columns=w->ne[0],rows=w->ne[1],tokens=expert?a->ne[2]:a->ne[1];
        const int slots=expert?2:1,heads=expert?a->ne[1]:1;
        check(columns==a->ne[0] && tokens>0 && t->ne[0]==rows,"Matrix dimensions differ");
        std::vector<block_q8_K> activations(size_t(tokens)*heads*columns/256);
        auto quantize=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        for(int token=0;token<tokens;++token) for(int head=0;head<heads;++head) {
            const char *input=static_cast<const char*>(a->data)+(expert?token*a->nb[2]+head*a->nb[1]:token*a->nb[1]);
            quantize(reinterpret_cast<const float*>(input),activations.data()+(size_t(token)*heads+head)*columns/256,columns);
        }
        struct Work {int token,slot;};
        std::vector<std::vector<Work>> selected(expert?8:1);
        for(int token=0;token<tokens;++token) for(int slot=0;slot<slots;++slot) {
            int id=0;
            if(expert) std::memcpy(&id,static_cast<const char*>(t->src[2]->data)+token*t->src[2]->nb[1]+slot*t->src[2]->nb[0],4);
            check(id>=0 && id<int(selected.size()),"Expert index out of range");selected[id].push_back({token,slot});
        }
        uint64_t old_hits=hits,old_misses=misses,old_evictions=evictions,old_copied=copied;
        std::vector<uint64_t> before(tiles); for(unsigned tile=0;tile<tiles;++tile) before[tile]=count(tile);
        std::array<uint64_t,thpu180::group_count> published{};
        for(unsigned id=0;id<selected.size();++id) if(!selected[id].empty()) {
            auto packed=weights(weight_name(w)+"/"+std::to_string(id),static_cast<const char*>(w->data)+id*w->nb[2],size_t(rows)*w->nb[1]);
            auto work_rows=[&](unsigned tile) {
                const int first=int(uint64_t(rows)*tile/tiles),last=int(uint64_t(rows)*(tile+1)/tiles);
                for(const auto &work:selected[id]) {
                    auto input=activations.data()+(size_t(work.token)*heads+work.slot%heads)*columns/256;
                    char *output=static_cast<char*>(t->data)+(expert?work.token*t->nb[2]+work.slot*t->nb[1]:work.token*t->nb[1]);
                    for(int row=first;row<last;++row) {
                        float value=lanes[tile].dot(w->type,packed->data()+row*w->nb[1],input,columns,banks[tile/4],tile%4,int(tile)==fault_tile);
                        check(std::isfinite(value),"Nonfinite matrix result"); std::memcpy(output+row*4,&value,4);
                    }
                }
            };
            if(fabric) {
                fabric->run(work_rows);
                const auto &receipt=fabric->last();
                for(unsigned g=0;g<published.size();++g) published[g]+=receipt.groups[g].published;
            } else pool->run(work_rows);
        }
        ++operations;
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
        log<<step<<'\t'<<weight_name(w)<<'\t'<<ggml_type_name(w->type)<<'\t'<<tokens<<'\t'<<uint64_t(tokens)*slots*rows<<'\t'<<ns
           <<'\t'<<hits-old_hits<<'\t'<<misses-old_misses<<'\t'<<evictions-old_evictions<<'\t'<<copied-old_copied<<'\t'<<used;
        uint64_t total=0;
        for(unsigned tile=0;tile<tiles;++tile) {auto n=count(tile)-before[tile];log<<'\t'<<n;total+=n;}
        if(fabric) for(auto count:published) log<<'\t'<<count;
        log<<'\n';log.flush();
        check(total==uint64_t(tokens)*slots*rows*columns,"Incomplete routed matrix work");
        std::fprintf(stderr,"MATRIX step=%d weight=%s tokens=%d qmul=%llu ms=%.3f cache=%zu\n",step,w->name,tokens,(unsigned long long)total,ns/1e6,used);
        if(std::getenv("THPU_MATRIX_AUDIT")) audit(t,step);
        if(std::getenv("THPU_MATRIX_AUDIT_STOP") && operations==4) throw std::runtime_error("Deliberate stop after four live operator audits");
    }
};
}
