#pragma once
#include <stdint.h>

#if defined(_WIN32)
#define THPU_API __declspec(dllexport)
#else
#define THPU_API __attribute__((visibility("default")))
#endif

struct TileStats {
    uint64_t edge_qmuls, shade_qmuls, candidate_samples, covered_samples;
    uint64_t depth_rejects, color_writes, completed;
};
struct SceneStats {
    uint64_t input_triangles, raster_triangles, clipped_out, degenerate;
    TileStats tiles[4];
};
// ABI v2: compute endpoint e uses four-address bank e/4, local port e%4.
// In 144-bin mode owner i runs on endpoint i. Smaller controls spread owner
// i onto endpoint 8*i, letting the same worker pool process separate groups.
// Controller g dispatches eight descriptors and publishes one completion;
// an empty bin can retire a descriptor without executing any QMUL.
struct SceneGroupStats { uint64_t dispatched, completed, published; };
struct SceneStatsV2 {
    uint64_t input_triangles, raster_triangles, clipped_out, degenerate;
    // Index bytes count uint32_t records appended to bins, once each.
    // Framebuffer bytes count RGBA8 + float32 depth cleared or written after
    // depth pass. Neither field estimates cache-line or physical bus traffic.
    uint64_t bin_references, bin_index_bytes, framebuffer_write_bytes;
    TileStats tiles[144];
    uint64_t texture_samples[144];
    SceneGroupStats groups[18];
};
struct Texture2D {
    uint32_t width, height;
    const float *rgb; // top-down, packed linear RGB [0,1]
};
struct TextureSet {
    const float *corner_uv;     // six floats per triangle
    const int32_t *face_images; // -1 requests the original flat path
    const Texture2D *images;
    uint32_t count;
    uint64_t *samples_per_tile; // four counters for accepted, textured samples
};
extern "C" {
// Matrix is column-major; each input/output vertex is four binary32 values.
THPU_API int thpu_scene_project(const float *matrix, const float *xyzw, uint32_t vertices,
                                float *clip_xyzw, uint64_t *qmuls_four_tiles,
                                uint64_t *nontrivial_products);
THPU_API int thpu_scene_frame(const float *clip_xyzw, uint32_t vertices, const uint32_t *triangles,
                              const float *rgb, const float *light, uint32_t faces, uint32_t width,
                              uint32_t height, const uint8_t *background, int perturb_tile,
                              int reference, uint8_t *rgba, float *depth, SceneStats *stats);
THPU_API const char *thpu_scene_error();
THPU_API int thpu_scene_frame_textured(const float *clip_xyzw, uint32_t vertices,
                                       const uint32_t *triangles, const float *rgb, const float *light,
                                       uint32_t faces, uint32_t width, uint32_t height,
                                       const uint8_t *background, int perturb_tile, int reference,
                                       uint8_t *rgba, float *depth, SceneStats *stats,
                                       const TextureSet *textures);
// v2 ignores TextureSet.samples_per_tile: samples are returned in SceneStatsV2.
// owners: 4 (2x2), 8 (4x2), 144 (12x12). workers: 1..4. reference must be 0.
THPU_API int thpu_scene_frame_textured_v2(const float *clip_xyzw, uint32_t vertices,
                                         const uint32_t *triangles, const float *rgb,
                                         const float *light, uint32_t faces, uint32_t width,
                                         uint32_t height, const uint8_t *background,
                                         int perturb_tile, int reference, uint8_t *rgba,
                                         float *depth, SceneStatsV2 *stats, const TextureSet *textures,
                                         uint32_t stats_bytes, uint32_t owners, uint32_t workers);
}
