// WARP/fast-canonical circulant embedding with persistent native FFT storage.
#include "thpu_compute.h"
#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::mutex planner_mutex;
thread_local std::string last_error;
bool finite(thpu_complex64 x) { return std::isfinite(x.re) && std::isfinite(x.im); }
}

struct thpu_toeplitz {
    size_t n;
    fftw_complex *data = nullptr;
    fftw_plan forward = nullptr, inverse = nullptr;
    std::vector<thpu_complex64> spectrum;
    bool real_spectrum = false;
    double fault_scale = 1.0;
    uint64_t calls = 0;
    std::mutex work_mutex;

    thpu_toeplitz(size_t count, const thpu_complex64 *c, const thpu_complex64 *r, bool measure) : n(count), spectrum(2*n) {
        if (!n || n > 65536 || !c || !r || c[0].re != r[0].re || c[0].im != r[0].im)
            throw std::invalid_argument("Invalid Toeplitz size, coefficients or shared origin");
        bool hermitian = c[0].im == 0;
        if (const char *fault=std::getenv("THPU_TEST_GRAM_SCALE")) {
            fault_scale=std::stod(fault);
            if (!std::isfinite(fault_scale) || fault_scale<=0) throw std::invalid_argument("Invalid test fault scale");
        }
        for (size_t i=0; i<n; ++i) {
            if (!finite(c[i]) || !finite(r[i])) throw std::invalid_argument("Nonfinite Toeplitz coefficient");
            hermitian = hermitian && c[i].re == r[i].re && c[i].im == -r[i].im;
        }
        data = static_cast<fftw_complex *>(fftw_malloc(2*n*sizeof(fftw_complex)));
        if (!data) throw std::bad_alloc();
        {
            std::lock_guard<std::mutex> guard(planner_mutex);
            unsigned flags = measure ? FFTW_MEASURE : FFTW_ESTIMATE;
            forward = fftw_plan_dft_1d(int(2*n), data, data, FFTW_FORWARD, flags);
            inverse = fftw_plan_dft_1d(int(2*n), data, data, FFTW_BACKWARD, flags);
            if (!forward || !inverse) {
                if (forward) fftw_destroy_plan(forward);
                if (inverse) fftw_destroy_plan(inverse);
                fftw_free(data); data = nullptr;
                throw std::runtime_error("FFTW planning failed");
            }
        }
        for (size_t i=0; i<n; ++i) { data[i][0]=c[i].re; data[i][1]=c[i].im; }
        data[n][0]=data[n][1]=0;
        for (size_t i=1; i<n; ++i) { data[2*n-i][0]=r[i].re; data[2*n-i][1]=r[i].im; }
        fftw_execute(forward);
        real_spectrum = hermitian;
        for (size_t i=0; i<2*n; ++i) {
            spectrum[i] = {data[i][0], data[i][1]};
            // Use two real multiplies only when the calculated imaginary part
            // is EXACTLY zero. No threshold, weight projection or approximation.
            real_spectrum = real_spectrum && data[i][1] == 0.0;
        }
    }
    ~thpu_toeplitz() {
        std::lock_guard<std::mutex> guard(planner_mutex);
        if (forward) fftw_destroy_plan(forward);
        if (inverse) fftw_destroy_plan(inverse);
        if (data) fftw_free(data);
    }
};

extern "C" thpu_toeplitz *thpu_toeplitz_prepare(size_t n, const thpu_complex64 *c, const thpu_complex64 *r, int measure) {
    try {
        if (!n || n>65536) throw std::invalid_argument("Toeplitz size must be 1..65536");
        return new thpu_toeplitz(n,c,r,measure!=0);
    } catch (const std::exception &e) { last_error=e.what(); return nullptr; }
}
extern "C" int thpu_toeplitz_apply(thpu_toeplitz *p, const double *x, double *y, size_t n) {
    try {
        if (!p || !x || !y || n!=p->n) throw std::invalid_argument("Toeplitz apply size or pointer mismatch");
        std::lock_guard<std::mutex> guard(p->work_mutex);
        for (size_t i=0;i<n;++i) {
            if (!std::isfinite(x[2*i]) || !std::isfinite(x[2*i+1])) throw std::invalid_argument("Nonfinite Toeplitz input");
            p->data[i][0]=x[2*i]; p->data[i][1]=x[2*i+1];
        }
        std::memset(p->data+n,0,n*sizeof(fftw_complex));
        fftw_execute(p->forward);
        if (p->real_spectrum) {
            for (size_t i=0;i<2*n;++i) { p->data[i][0]*=p->spectrum[i].re; p->data[i][1]*=p->spectrum[i].re; }
        } else {
            for (size_t i=0;i<2*n;++i) {
                const auto s=p->spectrum[i]; const double re=p->data[i][0], im=p->data[i][1];
                p->data[i][0]=re*s.re-im*s.im; p->data[i][1]=re*s.im+im*s.re;
            }
        }
        fftw_execute(p->inverse);
        const double scale=p->fault_scale/(2*n);
        for (size_t i=0;i<n;++i) { y[2*i]=p->data[i][0]*scale; y[2*i+1]=p->data[i][1]*scale; }
        ++p->calls;
        return 0;
    } catch (const std::exception &e) { last_error=e.what(); return -1; }
}
extern "C" int thpu_toeplitz_get_stats(thpu_toeplitz *p, thpu_toeplitz_stats *out) {
    if (!p || !out) return -1;
    std::lock_guard<std::mutex> guard(p->work_mutex);
    *out={p->n,2*p->n,1,p->calls,1+2*p->calls,4*p->n*sizeof(thpu_complex64),uint64_t(p->real_spectrum)};
    return 0;
}
extern "C" void thpu_toeplitz_destroy(thpu_toeplitz *p) { delete p; }
extern "C" const char *thpu_compute_error() { return last_error.c_str(); }
extern "C" const char *thpu_compute_backend() { return "thpu_cpu_toeplitz_fftw"; }

// Real API is separate: existing complex callers (including RFTMW) are unchanged.
// Planner creation/destruction uses the SAME mutex as the complex backend.
struct thpu_real_toeplitz {
    size_t n;
    double *data = nullptr;
    fftw_plan forward = nullptr, inverse = nullptr;
    std::vector<thpu_complex64> spectrum;
    double fault_scale = 1.0;
    bool real_spectrum = false;
    uint64_t calls = 0;
    std::mutex work_mutex;

    thpu_real_toeplitz(size_t count, const thpu_complex64 *c,
                      const thpu_complex64 *r, bool measure) : n(count), spectrum(n+1) {
        if (!n || n>65536 || !c || !r || c[0].re!=r[0].re)
            throw std::invalid_argument("Invalid real Toeplitz plan");
        for (size_t i=0;i<n;++i)
            if (!finite(c[i]) || !finite(r[i]) || c[i].im!=0 || r[i].im!=0)
                throw std::invalid_argument("Real backend requires finite real coefficients");
        if (const char *fault=std::getenv("THPU_TEST_GRAM_SCALE")) {
            fault_scale=std::stod(fault);
            if (!std::isfinite(fault_scale) || fault_scale<=0)
                throw std::invalid_argument("Invalid test fault scale");
        }
        // In-place length-2N r2c requires 2N+2 real values of storage.
        data=static_cast<double *>(fftw_malloc((2*n+2)*sizeof(double)));
        if (!data) throw std::bad_alloc();
        {
            std::lock_guard<std::mutex> guard(planner_mutex);
            const unsigned flags=measure ? FFTW_MEASURE : FFTW_ESTIMATE;
            auto *freq=reinterpret_cast<fftw_complex *>(data);
            forward=fftw_plan_dft_r2c_1d(int(2*n),data,freq,flags);
            inverse=fftw_plan_dft_c2r_1d(int(2*n),freq,data,flags);
            if (!forward || !inverse) {
                if (forward) fftw_destroy_plan(forward);
                if (inverse) fftw_destroy_plan(inverse);
                fftw_free(data);data=nullptr;
                throw std::runtime_error("Real FFTW planning failed");
            }
        }
        std::fill(data,data+2*n+2,0.0);
        for (size_t i=0;i<n;++i) data[i]=c[i].re;
        for (size_t i=1;i<n;++i) data[2*n-i]=r[i].re;
        fftw_execute(forward);
        auto *freq=reinterpret_cast<fftw_complex *>(data);
        real_spectrum=true;
        for (size_t i=0;i<n+1;++i) {
            spectrum[i]={freq[i][0],freq[i][1]};
            real_spectrum=real_spectrum && freq[i][1]==0.0;
        }
    }
    ~thpu_real_toeplitz() {
        std::lock_guard<std::mutex> guard(planner_mutex);
        if (forward) fftw_destroy_plan(forward);
        if (inverse) fftw_destroy_plan(inverse);
        if (data) fftw_free(data);
    }
};
extern "C" thpu_real_toeplitz *thpu_real_toeplitz_prepare(size_t n,
    const thpu_complex64 *c,const thpu_complex64 *r,int measure) {
    try {
        if (!n || n>65536) throw std::invalid_argument("Toeplitz size must be 1..65536");
        return new thpu_real_toeplitz(n,c,r,measure!=0);
    } catch (const std::exception& e) {last_error=e.what();return nullptr;}
}
extern "C" int thpu_real_toeplitz_apply(thpu_real_toeplitz *p,const double *x,double *y,size_t n) {
    try {
        if (!p || !x || !y || n!=p->n)
            throw std::invalid_argument("Real Toeplitz apply size or pointer mismatch");
        std::lock_guard<std::mutex> guard(p->work_mutex);
        for (size_t i=0;i<n;++i) {
            if (!std::isfinite(x[i])) throw std::invalid_argument("Nonfinite Toeplitz input");
            p->data[i]=x[i];
        }
        std::fill(p->data+n,p->data+2*n,0.0);
        fftw_execute(p->forward);
        auto *freq=reinterpret_cast<fftw_complex *>(p->data);
        for (size_t i=0;i<n+1;++i) {
            const auto s=p->spectrum[i];
            const double re=freq[i][0],im=freq[i][1];
            if (p->real_spectrum) {freq[i][0]=re*s.re;freq[i][1]=im*s.re;}
            else {freq[i][0]=re*s.re-im*s.im;freq[i][1]=re*s.im+im*s.re;}
        }
        fftw_execute(p->inverse);
        const double scale=p->fault_scale/(2*n);
        for (size_t i=0;i<n;++i) y[i]=p->data[i]*scale;
        ++p->calls;
        return 0;
    } catch (const std::exception& e) {last_error=e.what();return -1;}
}
extern "C" int thpu_real_toeplitz_get_stats(thpu_real_toeplitz *p,thpu_toeplitz_stats *out) {
    if (!p || !out) return -1;
    std::lock_guard<std::mutex> guard(p->work_mutex);
    *out={p->n,2*p->n,1,p->calls,1+2*p->calls,
          (2*p->n+2)*sizeof(double)+p->spectrum.capacity()*sizeof(thpu_complex64),
          uint64_t(p->real_spectrum)};
    return 0;
}
extern "C" void thpu_real_toeplitz_destroy(thpu_real_toeplitz *p) {delete p;}
