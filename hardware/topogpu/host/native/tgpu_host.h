// AnharmonicLabs TGPU host ABI v2. Stable C layout for native RTL model + program engine.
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
void* tgpu_create(void);
int tgpu_reset(void* handle);
int tgpu_step(void* handle, const tgpu_wire_inputs* input, tgpu_wire_outputs* output);
int tgpu_step_batch(void* handle, const tgpu_wire_inputs* inputs,
                    tgpu_wire_outputs* outputs, uint32_t count);
// Load and execute 1..256 instructions through the RTL fetch/decode/register-file path.
// Registers are signed Q1.15 words. status: 0=completed, 1=HALT, 2=illegal opcode, 3=invalid length.
int tgpu_run_program(void* handle, const uint32_t* instructions, uint32_t count,
                     const int16_t* initial_registers, int16_t* output_registers,
                     uint32_t max_steps, uint32_t* steps, uint8_t* status);
void tgpu_destroy(void* handle);
const char* tgpu_abi_version(void);\nconst char* tgpu_program_abi_version(void);
#ifdef __cplusplus
}
#endif
#endif
