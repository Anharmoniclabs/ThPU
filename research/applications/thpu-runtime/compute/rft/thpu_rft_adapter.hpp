// Route the canonical engine's actual Gram coefficients into ThPU compute.
#pragma once
#include "thpu_compute.h"
#include <complex>
#include <memory>
#include <stdexcept>
#include <vector>
#ifndef THPU_RFT_MEASURE_PLANS
#define THPU_RFT_MEASURE_PLANS 0
#endif

namespace thpu::compute {
class CanonicalGram {
    size_t n_;
    std::unique_ptr<thpu_toeplitz, decltype(&thpu_toeplitz_destroy)> plan_{nullptr, thpu_toeplitz_destroy};
public:
    explicit CanonicalGram(size_t n): n_(n) {}
    void prepare(const std::vector<std::complex<double>>& embedding) {
        if (embedding.size()!=2*n_) throw std::invalid_argument("Canonical Gram embedding size");
        std::vector<thpu_complex64> c(n_), r(n_);
        for (size_t i=0;i<n_;++i) {
            c[i]={embedding[i].real(),embedding[i].imag()};
            const auto row=embedding[i ? 2*n_-i : 0]; r[i]={row.real(),row.imag()};
        }
        plan_.reset(thpu_toeplitz_prepare(n_,c.data(),r.data(),THPU_RFT_MEASURE_PLANS));
        if (!plan_) throw std::runtime_error(thpu_compute_error());
    }
    std::vector<std::complex<double>> apply(const std::vector<std::complex<double>>& x) {
        if (x.size()!=n_) throw std::invalid_argument("Canonical Gram input size");
        std::vector<std::complex<double>> y(n_);
        if (thpu_toeplitz_apply(plan_.get(),reinterpret_cast<const double *>(x.data()),reinterpret_cast<double *>(y.data()),n_))
            throw std::runtime_error(thpu_compute_error());
        return y;
    }
    thpu_toeplitz_stats stats() {
        thpu_toeplitz_stats value{}; thpu_toeplitz_get_stats(plan_.get(),&value); return value;
    }
};
}
