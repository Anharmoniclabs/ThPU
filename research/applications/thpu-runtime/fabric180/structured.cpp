#include "structured.h"
#include "fabric180.hpp"
#include "../compute/thpu_compute.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <limits>
#include <string>

#ifdef THPU_GREEN_AVX2
extern "C" void thpu_green_update_avx2(double*,const double*,size_t,double);
#endif

namespace {
thread_local std::string error;
using NativePlan=std::unique_ptr<thpu_toeplitz,decltype(&thpu_toeplitz_destroy)>;
#ifdef THPU_STRUCTURED_REAL_FFT
using RealPlan=std::unique_ptr<thpu_real_toeplitz,decltype(&thpu_real_toeplitz_destroy)>;
#endif
struct Scratch {
    NativePlan fft{nullptr,thpu_toeplitz_destroy};
#ifdef THPU_STRUCTURED_REAL_FFT
    RealPlan real_fft{nullptr,thpu_real_toeplitz_destroy};
#endif
    std::vector<double> input,output,lower,alpha,columns;
    std::vector<thpu_edge_edit> factored;
    uint64_t reused=0, avx2_elements=0;

};
}
struct thpu_structured {
    int n;
    std::unique_ptr<thpu180::Fabric> fabric;
    unsigned workers;
    std::vector<Scratch> scratch;
    std::vector<thpu_complex64> column,row;
    bool symmetric=true;
    bool use_real=false;
    std::mutex submission;
    thpu_structured(int size,const double* c,const double* r,int workers,bool real=false):
        n(size),workers(workers),scratch(workers),column(n),row(n),use_real(real){
        if (c[0]!=r[0]) throw std::invalid_argument("Toeplitz origin mismatch");
        for(int i=0;i<n;++i){
            if(!std::isfinite(c[i])||!std::isfinite(r[i]))throw std::invalid_argument("Nonfinite coefficient");
            column[i]={c[i],0};row[i]={r[i],0};symmetric=symmetric && c[i]==r[i];
        }
    }
    thpu_toeplitz_stats totals() const {
        thpu_toeplitz_stats sum{};
        for(const auto& s:scratch){
            thpu_toeplitz_stats stats{};
#ifdef THPU_STRUCTURED_REAL_FFT
            if(s.real_fft){
                if(thpu_real_toeplitz_get_stats(s.real_fft.get(),&stats))throw std::runtime_error("Real statistics unavailable");
            }else
#endif
            {
                if(!s.fft)continue;
                if(thpu_toeplitz_get_stats(s.fft.get(),&stats))throw std::runtime_error("Toeplitz statistics unavailable");
            }
            sum.apply_calls+=stats.apply_calls;
            sum.spectrum_preparations+=stats.spectrum_preparations;
            sum.fft_executions+=stats.fft_executions;
        }
        return sum;
    }
    double g(int a,int b)const{return column[std::abs(a-b)].re;}

    void apply_row(Scratch& s,const double *rhs,double *x,const thpu_edge_edit *e,int k){
#ifdef THPU_STRUCTURED_REAL_FFT
        if(use_real){
            if(!s.real_fft){
                s.real_fft.reset(thpu_real_toeplitz_prepare(n,column.data(),row.data(),0));
                if(!s.real_fft)throw std::runtime_error(thpu_compute_error());
            }
            if(thpu_real_toeplitz_apply(s.real_fft.get(),rhs,x,n))
                throw std::runtime_error(thpu_compute_error());
        }else
#endif
        {
        if(!s.fft){
            s.input.resize(2*n);s.output.resize(2*n);
            s.fft.reset(thpu_toeplitz_prepare(n,column.data(),row.data(),0));
            if(!s.fft) throw std::runtime_error(thpu_compute_error());
        }
        for(int i=0;i<n;++i)s.input[2*i]=rhs[i];
        if(thpu_toeplitz_apply(s.fft.get(),s.input.data(),s.output.data(),n))throw std::runtime_error(thpu_compute_error());
        for(int i=0;i<n;++i)x[i]=s.output[2*i];
        }
        // Cholesky of -(D^-1 + B^T G B); support downdates only.
        if(k)s.lower.resize(size_t(k)*k);
        s.alpha.resize(k);
        const bool same=k && int(s.factored.size())==k &&
            std::equal(s.factored.begin(),s.factored.end(),e,[](auto a,auto b){
                return a.a==b.a && a.b==b.b && a.delta==b.delta;
            });
        if(!same && k){
            // Invalidate before refactoring; a failed command can be retried.
            s.factored.clear();
            s.columns.clear();
            for(int i=0;i<k;++i){
                auto a=e[i];
                for(int j=0;j<=i;++j){
                    auto b=e[j];
                    double v=-(g(a.a,b.a)-g(a.a,b.b)-g(a.b,b.a)+g(a.b,b.b));
                    if(i==j)v-=1/a.delta;
                    for(int t=0;t<j;++t)v-=s.lower[i*k+t]*s.lower[j*k+t];
                    if(i==j && !(v>0))throw std::runtime_error("Green-Gram correction is not positive definite");
                    s.lower[i*k+j]=i==j?std::sqrt(v):v/s.lower[j*k+j];
                }
            }
            s.factored.assign(e,e+k);
        }else if(same)++s.reused;
        for(int i=0;i<k;++i){
            auto a=e[i];
            double v=x[a.b]-x[a.a];
            for(int j=0;j<i;++j)v-=s.lower[i*k+j]*s.alpha[j];
            s.alpha[i]=v/s.lower[i*k+i];
        }
        for(int i=k-1;i>=0;--i){
            for(int j=i+1;j<k;++j)s.alpha[i]-=s.lower[j*k+i]*s.alpha[j];
            s.alpha[i]/=s.lower[i*k+i];
        }
        // A one-off edit need not materialize an N-by-k table. On an
        // identical edit list, cache only a bounded hot set (1 MiB/worker).
        const bool cache_columns=same && size_t(n)*k<=131072;
        if(cache_columns && s.columns.empty()){
            std::vector<double> columns(size_t(n)*k);
            for(int j=0;j<k;++j)for(int i=0;i<n;++i)
                columns[size_t(j)*n+i]=g(i,e[j].a)-g(i,e[j].b);
            s.columns.swap(columns);
        }
        for(int j=0;j<k;++j){
            if(cache_columns){
                const double* column=s.columns.data()+size_t(j)*n;
#ifdef THPU_GREEN_AVX2
                if(__builtin_cpu_supports("avx2")){
                    thpu_green_update_avx2(x,column,n,s.alpha[j]);
                    s.avx2_elements+=n;
                    continue;
                }
#endif
                for(int i=0;i<n;++i)x[i]-=column[i]*s.alpha[j];
            }else{
                for(int i=0;i<n;++i)x[i]-=(g(i,e[j].a)-g(i,e[j].b))*s.alpha[j];
            }
        }
    }
};

extern "C" thpu_structured *thpu_structured_create(int n,const double *c,const double *r,int workers){
    try{
        if(!c||!r||n<1||n>65536||workers<1||workers>18)throw std::invalid_argument("Invalid structured plan");
        return new thpu_structured(n,c,r,workers);
    }catch(const std::exception& ex){error=ex.what();return nullptr;}
}
extern "C" thpu_structured *thpu_structured_create_real(int n,const double *c,const double *r,int workers){
    try{
        if(!c||!r||n<1||n>65536||workers<1||workers>18)throw std::invalid_argument("Invalid structured plan");
#ifdef THPU_STRUCTURED_REAL_FFT
        return new thpu_structured(n,c,r,workers,true);
#else
        throw std::runtime_error("Real FFT requires an opt-in build with THPU_STRUCTURED_REAL_FFT");
#endif
    }catch(const std::exception& ex){error=ex.what();return nullptr;}
}
extern "C" const char *thpu_structured_backend(const thpu_structured *p){
    return !p ? "invalid" : p->use_real ? "thpu_cpu_structured_rfft" : "thpu_cpu_structured_complex_fft";
}
extern "C" int thpu_structured_owned_array_bytes(thpu_structured *p,uint64_t *bytes){
    try{
        if(!p||!bytes)throw std::invalid_argument("Invalid memory query");
        std::lock_guard<std::mutex> guard(p->submission);
        *bytes=(p->column.capacity()+p->row.capacity())*sizeof(thpu_complex64);
        for(auto& s:p->scratch){
            thpu_toeplitz_stats stats{};
            if(s.fft && thpu_toeplitz_get_stats(s.fft.get(),&stats))throw std::runtime_error("Statistics failed");
#ifdef THPU_STRUCTURED_REAL_FFT
            if(s.real_fft && thpu_real_toeplitz_get_stats(s.real_fft.get(),&stats))throw std::runtime_error("Statistics failed");
#endif
            *bytes+=stats.scratch_bytes;
            *bytes+=(s.input.capacity()+s.output.capacity()+s.lower.capacity()+s.alpha.capacity()+s.columns.capacity())*sizeof(double);
            *bytes+=s.factored.capacity()*sizeof(thpu_edge_edit);
        }
        return 0;
    }catch(const std::exception& ex){error=ex.what();return -1;}
}
extern "C" void thpu_structured_destroy(thpu_structured *p){delete p;}
extern "C" const char *thpu_structured_error(){return error.c_str();}
extern "C" int thpu_structured_apply(thpu_structured *p,int batch,const double *rhs,double *out,
    const int *offsets,const thpu_edge_edit *edits,int count,thpu_structured_receipt *rec){
    if(rec)*rec={};
    try{
        if(!p||batch<1||!rhs||!out||rhs==out||!rec||count<0||(count&&(!edits||!offsets||!p->symmetric)))
            throw std::invalid_argument("Invalid batch, buffers or edited operator");
        const uint64_t elements=uint64_t(batch)*uint64_t(p->n);
        if(elements>std::numeric_limits<size_t>::max()/sizeof(double))
            throw std::invalid_argument("Structured buffer size overflow");
        const size_t bytes=size_t(elements)*sizeof(double);
        const uintptr_t src=reinterpret_cast<uintptr_t>(rhs),dst=reinterpret_cast<uintptr_t>(out);
        if((src<=dst && dst-src<bytes)||(dst<src && src-dst<bytes))
            throw std::invalid_argument("Structured input/output buffers overlap");
        if(offsets){
            if(offsets[0]||offsets[batch]!=count)throw std::invalid_argument("Invalid edge offsets");
            for(int i=0;i<batch;i++)if(offsets[i+1]<offsets[i]||offsets[i+1]>count||offsets[i+1]-offsets[i]>256)
                throw std::invalid_argument("Expected 0..256 edits per RHS");
        }
        for(int i=0;i<count;i++){auto e=edits[i];
            if(e.a<0||e.a>=p->n||e.b<0||e.b>=p->n||e.a==e.b||!std::isfinite(e.delta)||e.delta>=0)
                throw std::invalid_argument("Invalid downdate");
        }
        std::lock_guard<std::mutex> guard(p->submission);
        const auto before=p->totals();
        uint64_t previous_reuse=0, previous_avx=0;
        for(auto& scratch:p->scratch)previous_avx+=scratch.avx2_elements;
        for(auto& scratch:p->scratch)previous_reuse+=scratch.reused;
        auto apply_range=[&](Scratch& scratch,size_t first,size_t end){
            for(size_t i=first;i<end;i++){
                int j=offsets?offsets[i]:0,k=offsets?offsets[i+1]-j:0;
                p->apply_row(scratch,rhs+i*p->n,out+i*p->n,k?edits+j:nullptr,k);
            }
        };
        // Avoid constructing/waking a pool for short, lightly edited batches.
        // All callers use the same scheduling rule.
        if(p->workers==1 || batch==1 || (uint64_t(batch)*p->n<=16384 && count<=int64_t(batch)*5)){
            apply_range(p->scratch.front(),0,batch);
            rec->serial_applications=batch;
        }else{
            if(!p->fabric)p->fabric=std::make_unique<thpu180::Fabric>(p->workers);
            p->fabric->run([&](unsigned id){
                size_t first=size_t(batch)*id/thpu180::compute_tiles,end=size_t(batch)*(id+1)/thpu180::compute_tiles;
                apply_range(p->scratch[thpu180::Fabric::current_worker_index()],first,end);
                rec->rows_by_owner[id]=end-first;
            });
            rec->published_groups=p->fabric->last().published_groups;
            for(auto v:rec->rows_by_owner)rec->active_owners+=(v!=0);
        }
        for(auto& scratch:p->scratch)rec->factor_reuses+=scratch.reused;
        rec->factor_reuses-=previous_reuse;
        for(auto& scratch:p->scratch)rec->avx2_elements+=scratch.avx2_elements;
        rec->avx2_elements-=previous_avx;
        const auto after=p->totals();
        rec->applications=after.apply_calls-before.apply_calls;
        rec->preparations=after.spectrum_preparations-before.spectrum_preparations;
        rec->fft_executions=after.fft_executions-before.fft_executions;
        if(rec->applications!=uint64_t(batch))throw std::runtime_error("Incomplete structured batch");
        rec->corrected_edges=count;
        return 0;
    }catch(const std::exception& ex){if(rec)*rec={};error=ex.what();return -1;}
}
