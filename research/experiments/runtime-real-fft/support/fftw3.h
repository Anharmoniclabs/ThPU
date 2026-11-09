#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef double fftw_complex[2];
typedef struct fftw_plan_s *fftw_plan;
void *fftw_malloc(size_t);
void fftw_free(void *);
fftw_plan fftw_plan_dft_1d(int,fftw_complex*,fftw_complex*,int,unsigned);
fftw_plan fftw_plan_dft_r2c_1d(int,double*,fftw_complex*,unsigned);
fftw_plan fftw_plan_dft_c2r_1d(int,fftw_complex*,double*,unsigned);
void fftw_execute(const fftw_plan);
void fftw_destroy_plan(fftw_plan);
#define FFTW_FORWARD (-1)
#define FFTW_BACKWARD (+1)
#define FFTW_MEASURE (0U)
#define FFTW_ESTIMATE (1U << 6)
#ifdef __cplusplus
}
#endif
