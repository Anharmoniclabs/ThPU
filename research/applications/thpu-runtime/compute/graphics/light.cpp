// Horizontal edge-aware highlight diffusion. Every scanline solves the same
// shifted path-Laplacian problem in both modes. Native ThPU FFTW ABI from compute/.
#include "../../fabric180/structured.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr double mu = .12;
using Edge = thpu_edge_edit;

std::vector<Edge> barriers(const double* guide,int n){
    std::vector<int> candidates;
    for(int i=0;i<n-1;i++) if(std::abs(guide[i+1]-guide[i])>.075) candidates.push_back(i);
    auto order=[&](int i,int j){
        double a=std::abs(guide[i+1]-guide[i]),b=std::abs(guide[j+1]-guide[j]);
        return a==b ? i<j : a>b;
    };
    auto end=candidates.begin()+std::min<size_t>(4,candidates.size());
    std::partial_sort(candidates.begin(),end,candidates.end(),order);
    std::vector<Edge> edges{{0,n-1,-1.}}; // free boundary: remove artificial wrap
    for(auto p=candidates.begin();p!=end;++p) edges.push_back({*p,*p+1,-.875});
    return edges;
}

// Independently factor the actual tridiagonal matrix. Strict diagonal
// dominance from mu guarantees positive pivots.
void tridiagonal(int n,const std::vector<Edge>& e,const double* rhs,double* x){
    std::vector<double> w(n,1.),upper(n);
    for(size_t j=1;j<e.size();j++) w[e[j].a]+=e[j].delta;
    for(int i=0;i<n;i++){
        double left=i?w[i-1]:0,right=i+1<n?w[i]:0;
        double pivot=mu+left+right+(i?left*upper[i-1]:0);
        upper[i]=-right/pivot;
        x[i]=(rhs[i]+(i?left*x[i-1]:0))/pivot;
    }
    for(int i=n-2;i>=0;i--)x[i]-=upper[i]*x[i+1];
}


}

// Input/output arrays are contiguous, double precision; stats are edit count
// excluding seam, native Toeplitz calls, FFT executions and spectrum preparations.
extern "C" int thpu_graphics_light(int n,int h,const double* guide,const double* rhs,
                                  double* x,int use_green,uint64_t* stats){
    if(n<3||n>4096||h<1||h>4096||!guide||!rhs||!x||!stats)return -1;
    try{
        std::fill(stats,stats+4,0);
        if(!use_green){
            for(int row=0;row<h;row++){
                size_t off=size_t(n)*row;
                auto e=barriers(guide+off,n);stats[0]+=e.size()-1;
                tridiagonal(n,e,rhs+off,x+off);
            }
            return 0;
        }
        const double root=std::sqrt(mu*(mu+4)),r=2/(2+mu+root);
        std::vector<double> kernel(n);
        for(int d=0;d<n;d++)
            kernel[d]=(std::pow(r,d)+std::pow(r,n-d))/(root*(1-std::pow(r,n)));
        std::vector<Edge> edits;
        std::vector<int> offsets{0};
        for(int row=0;row<h;row++){
            auto e=barriers(guide+size_t(row)*n,n);
            edits.insert(edits.end(),e.begin(),e.end());
            offsets.push_back(int(edits.size()));
            stats[0]+=e.size()-1;
        }
        const char *configured=std::getenv("THPU_WORKERS");
        char *end=nullptr;
        long workers=configured?std::strtol(configured,&end,10):3;
        if(workers<1 || workers>18 || (configured && *end))return -1;
        using Plan=std::unique_ptr<thpu_structured,decltype(&thpu_structured_destroy)>;
        Plan plan(thpu_structured_create(n,kernel.data(),kernel.data(),int(workers)),thpu_structured_destroy);
        thpu_structured_receipt receipt{};
        if(!plan || thpu_structured_apply(plan.get(),h,rhs,x,offsets.data(),edits.data(),int(edits.size()),&receipt))
            return -3;
        stats[1]=receipt.applications;
        stats[2]=receipt.fft_executions;
        stats[3]=receipt.preparations;
        return 0;
    }catch(const std::exception&){return -2;}
}
