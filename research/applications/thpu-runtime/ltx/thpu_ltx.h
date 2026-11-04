#ifndef THPU_LTX_H
#define THPU_LTX_H
#include "ggml.h"
#include <cstdint>
ggml_tensor *thpu_ltx_mul_mat(ggml_context *,ggml_tensor *,ggml_tensor *);
extern "C" void thpu_ltx_begin(const char *log_path);
extern "C" uint64_t thpu_ltx_calls();
extern "C" unsigned thpu_ltx_compute_tiles();
extern "C" unsigned thpu_ltx_cpu_workers();
extern "C" uint64_t thpu_ltx_qmuls(unsigned tile);
#endif
