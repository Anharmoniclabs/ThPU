#ifndef OTC_MATRIX_H
#define OTC_MATRIX_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
void *otc_matrix_create(void);
// Opt-in software fabric with 144 vertex owners and 36 command controllers.
void *otc_matrix_create_grouped(unsigned workers);
void otc_matrix_destroy(void *engine);
// OpenGL column-major matrix, tightly packed homogeneous xyzw vertices.
// 0 succeeds, nonzero aborts the draw. Output may alias the input exactly.
int otc_matrix_transform(void *engine, const float matrix[16], const float *vertices,
                         size_t count, float *out);
// Cumulative checked tile instruction and nontrivial scalar product counts.
uint64_t otc_matrix_qmuls(void *engine, unsigned tile);
uint64_t otc_matrix_products(void *engine);
uint64_t otc_matrix_publications(void *engine);
#ifdef __cplusplus
}
#endif
#endif
