// Real FP64 bulk operations for C, C++ and assembly callers. Buffers are
// batch-major. Input/output must be disjoint. No application-specific types.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct thpu_structured thpu_structured;
typedef struct { int a,b; double delta; } thpu_edge_edit;
typedef struct {
    uint64_t active_owners, published_groups, applications, fft_executions;
    uint64_t preparations, corrected_edges, rows_by_owner[144];
    uint64_t serial_applications, factor_reuses, avx2_elements;
} thpu_structured_receipt;

// col,row describe the actual Toeplitz matrix G. With edge edits, G must
// be the symmetric positive definite inverse of the clean operator.
thpu_structured *thpu_structured_create(int n,const double *col,const double *row,int workers);
// Explicit opt-in: same equations, scheduling and correction logic; real FFT.
// Build with THPU_STRUCTURED_REAL_FFT and the updated compute library.
// Otherwise create_real returns NULL with an explanatory error.
// The legacy create() continues to select the complex implementation.
thpu_structured *thpu_structured_create_real(int n,const double *col,const double *row,int workers);
const char *thpu_structured_backend(const thpu_structured *);
// Tracked array capacities only: excludes opaque FFTW plans, allocator metadata,
// worker stacks, caller arrays and library/process residency.
int thpu_structured_owned_array_bytes(thpu_structured *, uint64_t *bytes);
void thpu_structured_destroy(thpu_structured *);
// Without edits returns G*rhs. With edits solves (G^-1 + B D B^T)x=rhs.
// offsets has batch+1 entries into edits, or is NULL when count==0.
// Only negative edge-weight updates preserving positive definiteness are
// supported. On error disregard output; the plan is reusable.
int thpu_structured_apply(thpu_structured *, int batch,const double *rhs,double *output,
                          const int *offsets,const thpu_edge_edit *edits,int count,
                          thpu_structured_receipt *);
const char *thpu_structured_error(void);
#ifdef __cplusplus
}
#endif
