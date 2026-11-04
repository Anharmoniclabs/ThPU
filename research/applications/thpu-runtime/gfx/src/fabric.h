#ifndef THPU_GFX_FABRIC_H
#define THPU_GFX_FABRIC_H
#include "tgpu_host.h"
#ifdef __cplusplus
extern "C" {
#endif
void *thpu_fabric_create(void);
void thpu_fabric_destroy(void *fabric);
int thpu_fabric_batch(void *fabric, unsigned tile_id, const tgpu_wire_inputs *in,
                      tgpu_wire_outputs *out, uint32_t count);
uint64_t thpu_fabric_completed(void *fabric, unsigned tile_id);
#ifdef __cplusplus
}
#endif
#endif
