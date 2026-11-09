// Native structured compute, CPU backend; no tile ISA instructions are implied.
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct { double re, im; } thpu_complex64;
typedef struct thpu_toeplitz thpu_toeplitz;
typedef struct {
    uint64_t n, fft_length, spectrum_preparations, apply_calls;
    uint64_t fft_executions, scratch_bytes, hermitian_real_spectrum;
} thpu_toeplitz_stats;

// T(i,j) = column[i-j] for i>=j, row[j-i] otherwise. Actual coefficients.
// measure_plan: 0 FFTW_ESTIMATE, 1 FFTW_MEASURE (setup cost paid once).
thpu_toeplitz *thpu_toeplitz_prepare(size_t n, const thpu_complex64 *column,
                                   const thpu_complex64 *row, int measure_plan);
// Interleaved re,im doubles; compatible with std::complex<double> storage.
int thpu_toeplitz_apply(thpu_toeplitz *, const double *input,
                       double *output, size_t n);
int thpu_toeplitz_get_stats(thpu_toeplitz *, thpu_toeplitz_stats *);
void thpu_toeplitz_destroy(thpu_toeplitz *);
// Opt-in real-input backend. Same Toeplitz operator, real arrays, half-spectrum.
// Coefficients must have exactly zero imaginary parts; no projection is done.
typedef struct thpu_real_toeplitz thpu_real_toeplitz;
thpu_real_toeplitz *thpu_real_toeplitz_prepare(size_t n, const thpu_complex64 *column,
                                            const thpu_complex64 *row, int measure_plan);
int thpu_real_toeplitz_apply(thpu_real_toeplitz *, const double *input,
                            double *output, size_t n);
int thpu_real_toeplitz_get_stats(thpu_real_toeplitz *, thpu_toeplitz_stats *);
void thpu_real_toeplitz_destroy(thpu_real_toeplitz *);
const char *thpu_compute_error(void);
const char *thpu_compute_backend(void);

#ifdef __cplusplus
}
#endif
