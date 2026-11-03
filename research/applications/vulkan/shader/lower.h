#ifndef THPU_SHADER_LOWER_H
#define THPU_SHADER_LOWER_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// stage=0: vec2 position and RGB passthrough. stage=1: interpolated RGB x gains.
// On success returns 0 and writes the three gains (all ones for the vertex stage).
int thpu_lower_shader(const uint32_t *words, size_t count, int stage, float gain[3],
                      char *error, size_t error_size);
#ifdef __cplusplus
}
#endif
#endif
