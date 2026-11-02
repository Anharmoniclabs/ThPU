// AnharmonicLabs TGPU host ABI v1. Public stable C layout for native RTL model.
// The compiled model is a Verilated tgpu_compute_tile, not a silicon GPU.
#ifndef ANHARMONICLABS_TGPU_HOST_H
#define ANHARMONICLABS_TGPU_HOST_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct tgpu_wire_inputs {
    uint32_t instruction;
    int16_t a, b, acc;
    int16_t north, south, east, west;
    int16_t wn, ws, we, ww;
    uint8_t valid;
    uint8_t reserved;
} tgpu_wire_inputs;
typedef struct tgpu_wire_outputs {
    int16_t result;
    uint8_t out_valid;
    uint8_t saturation;
    uint8_t illegal;
    uint8_t reserved[3];
    uint64_t cycle;
} tgpu_wire_outputs;
// NULL on failure. Each opaque handle owns independent RTL state.
void* tgpu_create(void);
int tgpu_reset(void* handle);
int tgpu_step(void* handle, const tgpu_wire_inputs* input, tgpu_wire_outputs* output);
// Execute sequential RTL clock edges with one C ABI call (reduces FFI overhead).
// Each input record still corresponds to exactly one rising edge.
int tgpu_step_batch(void* handle, const tgpu_wire_inputs* inputs,
                    tgpu_wire_outputs* outputs, uint32_t count);
void tgpu_destroy(void* handle);
const char* tgpu_abi_version(void);
#ifdef __cplusplus
}
#endif
#endif
