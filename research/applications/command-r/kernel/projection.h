// AnharmonicLabs. One output element of y = W x.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Weights are already dequantized. The caller owns the tile and serializes its use.
// On success, publish the result and increment cumulative counters. A nonzero
// status invalidates the row. The tile may have advanced even on failure.
// "products" counts useful logical weight-activation terms; "instructions"
// counts every emulated tile instruction, including saturation retries.
int thpu_project_row(void *tile, const float *weights, const float *activation,
                     int width, float *dst, uint64_t *instructions, uint64_t *products);

#ifdef __cplusplus
}
#endif
