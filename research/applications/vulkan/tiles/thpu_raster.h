// Restricted offscreen graphics path. Full positive viewport, single RGBA8 target,
// NDC XY in [-1,1], clip Z=0 and W=1, RGB and fragment gain in [0,1].
// Triangles use Vulkan pixel centers and the top-left rule in framebuffer space.
#ifndef THPU_RASTER_H
#define THPU_RASTER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { float x, y, r, g, b; } ThpuVertex;
typedef struct {
    uint64_t candidate_samples;
    uint64_t covered_samples;
    uint64_t edge_qmuls;
    uint64_t shade_qmuls;
    uint64_t mmio_completed;
} ThpuTileStats;
typedef struct { ThpuTileStats tile[4]; } ThpuRasterStats;

// Framebuffer row zero is the top row. Map order is top-left, top-right,
// bottom-left, bottom-right. All four tile IDs must form a permutation.
// Writes pixels and stats only on success. Return zero on success.
int thpu_draw_rgba8(uint8_t *rgba, uint32_t width, uint32_t height,
                   const ThpuVertex *vertices, uint32_t vertex_count,
                   const float rgb_gain[3], const uint8_t quadrant_tiles[4],
                   ThpuRasterStats *stats);
const char *thpu_raster_error(void);
#ifdef THPU_VK180
/* Functional CPU ICD only. One scheduler and 36 banks live with each VkDevice. */
typedef struct {
    ThpuTileStats tile[144];
    uint64_t dispatched[18], completed[18], published[18];
    uint64_t command, elapsed_ns, bin_entries, framebuffer_copy_bytes;
} ThpuRaster180Stats;
void *thpu_vk180_create(void);
void thpu_vk180_destroy(void *context);
int thpu_draw_rgba8_180(void *context, uint8_t *rgba, uint32_t width, uint32_t height,
                       const ThpuVertex *vertices, uint32_t vertex_count,
                       const float gain[3], ThpuRaster180Stats *stats);
#endif
#ifdef __cplusplus
}
#endif
#endif
