// Horizontal edge-aware highlight diffusion. Every scanline solves the same
// shifted path-Laplacian problem in both modes. Native ThPU FFTW ABI from compute/.
#include "../thpu_compute.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr double mu = .12;
constexpr int max_edges = 5; // four strongest contrast edges + periodic seam
struct Edge { int a,b; double delta; };
double diff(const double* v, Edge e){return v[e.a]-v[e.b];}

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

struct Structured{
    int n; std::vector<thpu_complex64> kernel;
    std::vector<double> input,output;
    std::unique_ptr<thpu_toeplitz,decltype(&thpu_toeplitz_destroy)> plan{nullptr,thpu_toeplitz_destroy};
    explicit Structured(int size):n(size),kernel(n),input(2*n),output(2*n){
        const double root=std::sqrt(mu*(mu+4)),r=2/(2+mu+root);
        for(int d=0;d<n;d++)
            kernel[d]={(std::pow(r,d)+std::pow(r,n-d))/(root*(1-std::pow(r,n))),0};
        plan.reset(thpu_toeplitz_prepare(n,kernel.data(),kernel.data(),0));
        if(!plan)throw std::runtime_error("Toeplitz preparation failed");
    }
    double g(int a,int b)const{return kernel[std::abs(a-b)].re;}
    void solve(const std::vector<Edge>& e,const double* rhs,double* x){
        for(int i=0;i<n;i++)input[2*i]=rhs[i];
        if(thpu_toeplitz_apply(plan.get(),input.data(),output.data(),n))
            throw std::runtime_error("Toeplitz apply failed");
        for(int i=0;i<n;i++)x[i]=output[2*i];
        // Woodbury / Green-Gram. All edits reduce edge weights, so negate
        // the small Schur complement and solve by Cholesky.
        double L[max_edges][max_edges]={},alpha[max_edges]={};
        for(size_t i=0;i<e.size();i++){
            auto a=e[i];
            for(size_t j=0;j<=i;j++){
                auto b=e[j];
                double s=-(g(a.a,b.a)-g(a.a,b.b)-g(a.b,b.a)+g(a.b,b.b));
                if(i==j)s-=1/a.delta;
                for(size_t k=0;k<j;k++)s-=L[i][k]*L[j][k];
                if(i==j && !(s>0))throw std::runtime_error("nonpositive correction pivot");
                L[i][j]=i==j?std::sqrt(s):s/L[j][j];
            }
            double v=-diff(x,a);
            for(size_t j=0;j<i;j++)v-=L[i][j]*alpha[j];
            alpha[i]=v/L[i][i];
        }
        for(int i=int(e.size())-1;i>=0;i--){
            for(size_t j=i+1;j<e.size();j++)alpha[i]-=L[j][i]*alpha[j];
            alpha[i]/=L[i][i];
        }
        for(size_t j=0;j<e.size();j++)for(int i=0;i<n;i++)
            x[i]-=(g(i,e[j].a)-g(i,e[j].b))*alpha[j];
    }
};
}

// Input/output arrays are contiguous, double precision; stats are edit count
// excluding seam, native Toeplitz calls, FFT executions and spectrum preparations.
extern "C" int thpu_graphics_light(int n,int h,const double* guide,const double* rhs,
                                  double* x,int use_green,uint64_t* stats){
    if(n<3||n>4096||h<1||h>4096||!guide||!rhs||!x||!stats)return -1;
    try{
        std::fill(stats,stats+4,0);
        std::unique_ptr<Structured> solver;
        if(use_green)solver=std::make_unique<Structured>(n);
        for(int row=0;row<h;row++){
            size_t off=size_t(n)*row;
            auto e=barriers(guide+off,n);stats[0]+=e.size()-1;
            if(solver)solver->solve(e,rhs+off,x+off);else tridiagonal(n,e,rhs+off,x+off);
        }
        if(solver){
            thpu_toeplitz_stats s{};
            if(thpu_toeplitz_get_stats(solver->plan.get(),&s))return -3;
            stats[1]=s.apply_calls;stats[2]=s.fft_executions;stats[3]=s.spectrum_preparations;
        }
        return 0;
    }catch(const std::exception&){return -2;}
}
