// Adapts gtransfer/tiles/thpu_raster.cpp's top-left edge rule and exact
// base-128 tile QMUL decomposition to a clipped, indexed 3D scene.
#include "scene.h"
#include "fabric.h"
#include "matrix.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr int Subpixel = 256;
thread_local char error_text[256]{};
using Clip = std::array<double, 6>; // homogeneous xyzw, then unprojected UV
struct Point {
    int x, y;
    double z, exact_x, exact_y, inv_w, u_over_w, v_over_w;
};
// Screen snapping sets the coverage rule. Depth gradients are evaluated
// from the unsnapped projected plane so nearly intersecting faces do not
// inherit a spurious subpixel depth offset.
struct DepthPlane {
    double x, y, z, dzdx, dzdy;
    double at(double px, double py) const { return z + (px - x) * dzdx + (py - y) * dzdy; }
};
struct TexturePlanes {
    DepthPlane inv_w{}, u_over_w{}, v_over_w{};
    const Texture2D *image{};
    const float *sample(int x, int y) const {
        const double px = x + 0.5, py = y + 0.5;
        const double scale = inv_w.at(px, py);
        if (scale <= 0 || !std::isfinite(scale))
            throw std::runtime_error("invalid perspective texture denominator");
        auto repeated = [](double a, uint32_t n) {
            return std::min(uint32_t((a - std::floor(a)) * n), n - 1);
        };
        const auto ix = repeated(u_over_w.at(px, py) / scale, image->width);
        const auto iy = image->height - 1 - repeated(v_over_w.at(px, py) / scale, image->height);
        return image->rgb + 3 * (size_t(iy) * image->width + ix);
    }
};
struct Edge {
    int x, y, dx, dy;
    bool inclusive;
};
Edge edge(Point a, Point b) {
    int dx = b.x - a.x, dy = b.y - a.y;
    return {a.x, a.y, dx, dy, dy < 0 || (dy == 0 && dx > 0)};
}
int64_t eval(const Edge &e, int x, int y) {
    return int64_t(e.dx) * (y - e.y) - int64_t(e.dy) * (x - e.x);
}
double distance(const Clip &p, int plane) {
    if (plane == 6)
        return p[3] - 1e-12;
    return p[3] + (plane % 2 ? -p[plane / 2] : p[plane / 2]);
}
struct Polygon {
    std::array<Clip, 16> p;
    int count;
};
void clip_polygon(Polygon &poly, int plane) {
    Polygon out{};
    Clip a = poly.p[poly.count - 1];
    double da = distance(a, plane);
    for (int i = 0; i < poly.count; i++) {
        const Clip &b = poly.p[i];
        const double db = distance(b, plane);
        if ((da < 0) != (db < 0)) {
            // Symmetric homogeneous intersection, including between mirrored edges.
            Clip hit{};
            for (size_t j = 0; j < hit.size(); j++)
                hit[j] = (da * b[j] - db * a[j]) / (da - db);
            out.p[out.count++] = hit;
        }
        if (db >= 0)
            out.p[out.count++] = b;
        a = b;
        da = db;
    }
    poly = out;
}
int16_t q15(float x) { return int16_t(std::clamp(std::lround(double(x) * 32768), 0L, 32767L)); }
tgpu_wire_inputs qmul(int a, int b) {
    tgpu_wire_inputs v{};
    v.instruction = 3u << 26;
    v.valid = 1;
    v.a = int16_t(a);
    v.b = int16_t(b);
    return v;
}
uint8_t unorm(int value) { return uint8_t((value * 255 + 16384) / 32768); }

struct Renderer {
    void *fabric;
    int w, h, perturb;
    bool reference;
    uint8_t *rgba;
    float *depth;
    SceneStats &stats;
    uint64_t *texture_counts;
    std::vector<tgpu_wire_inputs> in;
    std::vector<tgpu_wire_outputs> out;
    std::vector<size_t> hits;
    struct Term {
        int edge, shift, sign;
    };
    std::vector<Term> terms;

    void execute(int tile) {
        if (in.empty())
            return;
        out.resize(in.size());
        if (thpu_fabric_batch(fabric, tile, in.data(), out.data(), uint32_t(in.size())))
            throw std::runtime_error("ThPU rejected submitted batch");
        for (const auto &value : out) {
            if (!value.out_valid || value.illegal || value.saturation || value.result < 0)
                throw std::runtime_error("Invalid tile result");
        }
    }
    void shade(int tile) {
        if (reference) {
            out.resize(in.size());
            for (size_t i = 0; i < in.size(); i++)
                out[i].result = int16_t((int(in[i].a) * in[i].b + 16384) >> 15);
            return;
        }
        execute(tile);
        stats.tiles[tile].shade_qmuls += in.size();
    }
    void product(int a, int b, int sign, int which) {
        if ((a < 0) != (b < 0))
            sign = -sign;
        for (unsigned x = unsigned(std::abs(a)), i = 0; x; x >>= 7, i += 7) {
            if (!(x & 127))
                continue;
            for (unsigned y = unsigned(std::abs(b)), j = 0; y; y >>= 7, j += 7) {
                if (!(y & 127))
                    continue;
                in.push_back(qmul((x & 127) << 8, (y & 127) << 7));
                terms.push_back({which, int(i + j), sign});
            }
        }
    }
    Point project(const Clip &v) const {
        const double nx = std::clamp(v[0] / v[3], -1.0, 1.0);
        const double ny = std::clamp(v[1] / v[3], -1.0, 1.0);
        const double x = (nx + 1) * w * 0.5, y = (1 - ny) * h * 0.5;
        return {int(std::lround(x * Subpixel)),
                int(std::lround(y * Subpixel)),
                std::clamp((v[2] / v[3] + 1) * 0.5, 0.0, 1.0),
                x,
                y,
                1 / v[3],
                v[4] / v[3],
                v[5] / v[3]};
    }
    void row(int tile, int left, int right, int y, const DepthPlane &plane, const Edge (&e)[3],
             const int16_t (&rgb)[3], int light, const TexturePlanes &texture) {
        TileStats &t = stats.tiles[tile];
        int64_t weight[3]{};
        const int px = left * Subpixel + Subpixel / 2, py = y * Subpixel + Subpixel / 2;
        if (reference) {
            for (int j = 0; j < 3; j++)
                weight[j] = eval(e[j], px, py);
        } else {
            in.clear();
            terms.clear();
            for (int j = 0; j < 3; j++) {
                product(e[j].dx, py - e[j].y, 1, j);
                product(e[j].dy, px - e[j].x, -1, j);
            }
            execute(tile);
            t.edge_qmuls += in.size();
            for (size_t i = 0; i < terms.size(); i++)
                weight[terms[i].edge] += terms[i].sign * (int64_t(out[i].result) << terms[i].shift);
        }
        hits.clear();
        in.clear();
        t.candidate_samples += right - left;
        for (int x = left; x < right; x++) {
            bool inside = true;
            for (int j = 0; j < 3; j++)
                inside &= weight[j] > 0 || (weight[j] == 0 && e[j].inclusive);
            if (inside) {
                ++t.covered_samples;
                const float z = float(std::clamp(plane.z + (x + 0.5 - plane.x) * plane.dzdx +
                                                     (y + 0.5 - plane.y) * plane.dzdy,
                                                 0.0, 1.0));
                const size_t at = size_t(y) * w + x;
                if (z < depth[at]) {
                    depth[at] = z;
                    hits.push_back(at);
                    const float *sample = texture.image ? texture.sample(x, y) : nullptr;
                    for (int c = 0; c < 3; c++)
                        in.push_back(qmul(rgb[c], sample ? q15(sample[c]) : light));
                } else
                    ++t.depth_rejects;
            }
            // Exact recurrence, starting from the edge results returned by the addressed tile.
            for (int j = 0; j < 3; j++)
                weight[j] -= int64_t(e[j].dy) * Subpixel;
        }
        shade(tile);
        if (texture.image) {
            texture_counts[tile] += hits.size();
            for (size_t i = 0; i < in.size(); i++)
                in[i] = qmul(out[i].result, light);
            shade(tile);
        }
        t.color_writes += hits.size();
        for (size_t i = 0; i < hits.size(); i++) {
            uint8_t *dst = rgba + 4 * hits[i];
            for (int c = 0; c < 3; c++) {
                dst[c] = unorm(out[3 * i + c].result);
            }
            dst[3] = 255;
        }
    }
    void triangle(Point a, Point b, Point c, const int16_t (&rgb)[3], int light,
                  const Texture2D *image) {
        int64_t area = eval(edge(a, b), c.x, c.y);
        if (!area) {
            ++stats.degenerate;
            return;
        }
        if (area < 0) {
            std::swap(b, c);
        }
        const double bx = b.exact_x - a.exact_x, by = b.exact_y - a.exact_y;
        const double cx = c.exact_x - a.exact_x, cy = c.exact_y - a.exact_y;
        const double area_exact = bx * cy - by * cx;
        if (area_exact == 0.0) {
            ++stats.degenerate;
            return;
        }
        auto plane_of = [&](double av, double bv, double cv) {
            return DepthPlane{a.exact_x, a.exact_y, av, ((bv - av) * cy - (cv - av) * by) / area_exact,
                              (bx * (cv - av) - cx * (bv - av)) / area_exact};
        };
        const DepthPlane plane = plane_of(a.z, b.z, c.z);
        TexturePlanes texture{};
        if (image) {
            texture = {plane_of(a.inv_w, b.inv_w, c.inv_w), plane_of(a.u_over_w, b.u_over_w, c.u_over_w),
                       plane_of(a.v_over_w, b.v_over_w, c.v_over_w), image};
        }
        ++stats.raster_triangles;
        Edge e[3] = {edge(b, c), edge(c, a), edge(a, b)};
        const int xmin = std::min({a.x, b.x, c.x}) / Subpixel,
                  ymin = std::min({a.y, b.y, c.y}) / Subpixel;
        const int xmax = (std::max({a.x, b.x, c.x}) + Subpixel - 1) / Subpixel;
        const int ymax = (std::max({a.y, b.y, c.y}) + Subpixel - 1) / Subpixel;
        for (int tile = 0; tile < 4; tile++) {
            const int sx = (w + 1) / 2, sy = (h + 1) / 2;
            const int left = std::max(xmin, (tile & 1) ? sx : 0),
                      right = std::min(xmax, (tile & 1) ? w : sx);
            const int top = std::max(ymin, (tile & 2) ? sy : 0),
                      bottom = std::min(ymax, (tile & 2) ? h : sy);
            if (left >= right)
                continue;
            // Controlled fault modifies a real shading instruction's light operand.
            int gain = tile == perturb ? light / 2 : light;
            for (int y = top; y < bottom; y++)
                row(tile, left, right, y, plane, e, rgb, gain, texture);
        }
    }
};
} // namespace

extern "C" const char *thpu_scene_error() { return error_text; }
extern "C" int thpu_scene_project(const float *matrix, const float *xyzw, uint32_t n, float *clip_xyzw,
                                  uint64_t *counts, uint64_t *products) {
    if (!counts || !products || !matrix || (n && (!xyzw || !clip_xyzw)))
        return -1;
    std::unique_ptr<void, decltype(&otc_matrix_destroy)> engine(otc_matrix_create(), otc_matrix_destroy);
    if (!engine)
        return -2;
    const int status = otc_matrix_transform(engine.get(), matrix, xyzw, n, clip_xyzw);
    if (status)
        return status;
    for (unsigned t = 0; t < 4; t++)
        counts[t] = otc_matrix_qmuls(engine.get(), t);
    *products = otc_matrix_products(engine.get());
    return 0;
}
extern "C" int thpu_scene_frame(const float *v, uint32_t nv, const uint32_t *indices, const float *rgb,
                                const float *light, uint32_t nt, uint32_t w, uint32_t h,
                                const uint8_t *background, int perturb, int reference, uint8_t *rgba,
                                float *depth, SceneStats *stats) {
    return thpu_scene_frame_textured(v, nv, indices, rgb, light, nt, w, h, background, perturb,
                                     reference, rgba, depth, stats, nullptr);
}
extern "C" int thpu_scene_frame_textured(const float *v, uint32_t nv, const uint32_t *indices,
                                         const float *rgb, const float *light, uint32_t nt, uint32_t w,
                                         uint32_t h, const uint8_t *background, int perturb,
                                         int reference, uint8_t *rgba, float *depth, SceneStats *stats,
                                         const TextureSet *textures) {
    try {
        if ((!v && nv) || ((!indices || !rgb || !light) && nt) || !background || !rgba || !depth ||
            !stats || !w || !h || w > 4096 || h > 4096 || perturb < -1 || perturb > 3 ||
            (reference != 0 && reference != 1))
            throw std::invalid_argument("invalid dimensions, pointers or mode");
        for (size_t i = 0; i < size_t(nv) * 4; i++)
            if (!std::isfinite(v[i]))
                throw std::invalid_argument("invalid vertex");
        auto bounded = [](float x) { return std::isfinite(x) && x >= 0 && x <= 1; };
        if (textures) {
            if (!textures->samples_per_tile ||
                ((!textures->corner_uv || !textures->face_images) && nt) ||
                (textures->count && !textures->images) || textures->count > INT32_MAX)
                throw std::invalid_argument("invalid texture input");
            std::fill_n(textures->samples_per_tile, 4, 0);
            for (uint32_t i = 0; i < textures->count; i++) {
                const Texture2D &im = textures->images[i];
                if (!im.rgb || !im.width || !im.height || im.width > 16384 || im.height > 16384)
                    throw std::invalid_argument("invalid texture extent");
                for (size_t j = 0; j < size_t(im.width) * im.height * 3; j++)
                    if (!bounded(im.rgb[j]))
                        throw std::invalid_argument("texture RGB outside [0,1]");
            }
            for (size_t i = 0; i < nt; i++) {
                const int id = textures->face_images[i];
                if (id < -1 || id >= int(textures->count))
                    throw std::invalid_argument("invalid texture ID");
                for (size_t k = 0; k < 6; k++)
                    if (!std::isfinite(textures->corner_uv[6 * i + k]))
                        throw std::invalid_argument("nonfinite UV");
            }
        }
        for (size_t i = 0; i < size_t(nt) * 3; i++)
            if (indices[i] >= nv || !bounded(rgb[i]))
                throw std::invalid_argument("invalid index or color");
        for (size_t i = 0; i < nt; i++)
            if (!bounded(light[i]))
                throw std::invalid_argument("invalid face light");
        std::unique_ptr<void, decltype(&thpu_fabric_destroy)> fabric(
            reference ? nullptr : thpu_fabric_create(), thpu_fabric_destroy);
        if (!reference && !fabric)
            throw std::runtime_error("four-address fabric unavailable");
        for (size_t i = 0; i < size_t(w) * h; i++)
            std::memcpy(rgba + 4 * i, background, 4);
        std::fill(depth, depth + size_t(w) * h, std::numeric_limits<float>::infinity());
        *stats = {};
        stats->input_triangles = nt;
        Renderer r{fabric.get(),
                   int(w),
                   int(h),
                   perturb,
                   bool(reference),
                   rgba,
                   depth,
                   *stats,
                   textures ? textures->samples_per_tile : nullptr,
                   {},
                   {},
                   {},
                   {}};
        for (size_t i = 0; i < nt; i++) {
            Polygon poly{};
            poly.count = 3;
            int16_t color[3]{};
            const Texture2D *image = nullptr;
            if (textures && textures->face_images[i] >= 0)
                image = textures->images + textures->face_images[i];
            for (int j = 0; j < 3; j++) {
                const size_t ix = size_t(indices[3 * i + j]) * 4;
                std::copy_n(v + ix, 4, poly.p[j].begin());
                if (image) {
                    poly.p[j][4] = textures->corner_uv[6 * i + 2 * j];
                    poly.p[j][5] = textures->corner_uv[6 * i + 2 * j + 1];
                }
                color[j] = q15(rgb[3 * i + j]);
            }
            // Convex triangle clipped by seven planes has <=10 vertices.
            for (int j = 0; j < 7 && poly.count >= 3; j++)
                clip_polygon(poly, j);
            if (poly.count < 3) {
                ++stats->clipped_out;
                continue;
            }
            auto first = r.project(poly.p[0]);
            for (int k = 1; k + 1 < poly.count; k++)
                r.triangle(first, r.project(poly.p[k]), r.project(poly.p[k + 1]), color, q15(light[i]),
                           image);
        }
        if (!reference)
            for (int t = 0; t < 4; t++) {
                auto &s = stats->tiles[t];
                s.completed = thpu_fabric_completed(fabric.get(), t);
                if (s.completed != s.edge_qmuls + s.shade_qmuls)
                    throw std::runtime_error("instruction count mismatch");
            }
        *error_text = '\0';
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(error_text, sizeof(error_text), "%s", e.what());
        return -1;
    }
}
