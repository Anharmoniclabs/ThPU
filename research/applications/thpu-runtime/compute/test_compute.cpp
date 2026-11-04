#include "thpu_compute.h"
#include <cmath>
#include <complex>
#include <iostream>
#include <random>
#include <vector>

int main() {
    std::mt19937_64 rng(492); std::normal_distribution<double> normal;
    for (size_t n: {1,7,16,31,128,512}) for (bool hermitian: {false,true}) {
        std::vector<thpu_complex64> c(n),r(n);
        std::vector<std::complex<double>> x(n), y(n), ref(n);
        for (size_t i=0;i<n;++i) {
            c[i]={normal(rng),normal(rng)};r[i]=hermitian?thpu_complex64{c[i].re,-c[i].im}:thpu_complex64{normal(rng),normal(rng)};
            x[i]={normal(rng),normal(rng)};
        }
        if (hermitian)c[0].im=0;r[0]=c[0];
        auto plan=thpu_toeplitz_prepare(n,c.data(),r.data(),0);if (!plan)return 1;
        for (int call=0;call<2;++call)
            if (thpu_toeplitz_apply(plan,reinterpret_cast<double *>(x.data()),reinterpret_cast<double *>(y.data()),n))return 2;
        double error=0,scale=0;
        for(size_t i=0;i<n;++i) {
            for(size_t j=0;j<n;++j) { const auto a=i>=j?c[i-j]:r[j-i];ref[i]+=std::complex<double>(a.re,a.im)*x[j]; }
            error=std::max(error,std::abs(y[i]-ref[i]));scale=std::max(scale,std::abs(ref[i]));
        }
        if(error>1e-11*std::max(1.,scale))return 3;
        thpu_toeplitz_stats stats{};thpu_toeplitz_get_stats(plan,&stats);
        if(stats.spectrum_preparations!=1 || stats.apply_calls!=2 || stats.fft_executions!=5)return 4;
        if(thpu_toeplitz_apply(plan,reinterpret_cast<double *>(x.data()),reinterpret_cast<double *>(y.data()),n+1)!=-1)return 5;
        thpu_toeplitz_destroy(plan);
        std::cout<<"N="<<n<<" hermitian="<<hermitian<<" max_abs="<<error<<"\n";
    }
    if(thpu_toeplitz_prepare(0,nullptr,nullptr,0))return 6;
    return 0;
}
