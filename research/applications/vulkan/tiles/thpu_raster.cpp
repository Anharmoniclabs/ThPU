// Vulkan triangle coverage and bounded fragment multiplication on addressed ThPU tiles.
#include "thpu_raster.h"
#include "tgpu_host.h"
#include "fabric.h"
#ifdef THPU_VK180
#include "fabric180.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr int Subpixel = 256;
constexpr uint32_t Qmul = 0x03u << 26;
thread_local char last_error[240]{};

struct Point {
    int x, y;
    std::array<float, 3> color;
};
struct Rect { int left, right, top, bottom; };
struct Edge {
    int x, y, dx, dy;
    bool inclusive;
};
struct Term {
    size_t slot;
    unsigned shift;
    bool negative;
};

bool in_range(float v, float lo, float hi) {
    return std::isfinite(v) && lo <= v && v <= hi;
}
int to_screen(float v, int size) {
    return static_cast<int>(std::lround((double(v) + 1.0) * (size * (Subpixel / 2))));
}
Edge edge(const Point &a, const Point &b) {
    const int dx = b.x - a.x, dy = b.y - a.y;
    // Positive signed area in framebuffer coordinates traverses top edges rightwards.
    return {a.x, a.y, dx, dy, dy < 0 || (dy == 0 && dx > 0)};
}
int64_t area(const Point &a, const Point &b, const Point &c) {
    return int64_t(b.x - a.x) * (c.y - a.y) - int64_t(b.y - a.y) * (c.x - a.x);
}
int16_t to_q15(double unit) {
    return static_cast<int16_t>(std::clamp(std::lround(unit * 32768.0), 0L, 32767L));
}
uint8_t to_unorm8(int16_t q) {
    return static_cast<uint8_t>((static_cast<int>(q) * 255 + 16384) / 32768);
}
tgpu_wire_inputs qmul(int a, int b) {
    tgpu_wire_inputs in{};
    in.instruction = Qmul;
    in.valid = 1;
    in.a = static_cast<int16_t>(a);
    in.b = static_cast<int16_t>(b);
    return in;
}

class Raster {
public:
    Raster(void *fabric, uint8_t *pixels, int w, int h, const float *gain,
           const uint8_t *mapping, ThpuRasterStats &stats)
        : fabric_(fabric), pixels_(pixels), w_(w), h_(h), map_(mapping), stats_(stats) {
        for (int i = 0; i < 3; ++i) gain_[i] = to_q15(gain[i]);
    }

    void triangle(const ThpuVertex *v, const Rect *region=nullptr, unsigned local=0) {
        std::array<Point,3> p;
        for (int i=0; i<3; ++i)
            p[i] = {to_screen(v[i].x, w_), to_screen(v[i].y, h_), {v[i].r, v[i].g, v[i].b}};
        int64_t twice_area = area(p[0],p[1],p[2]);
        if (twice_area == 0) return;
        if (twice_area < 0) {
            std::swap(p[1], p[2]);
            twice_area = -twice_area;
        }
        std::array<Edge,3> e = {edge(p[1],p[2]), edge(p[2],p[0]), edge(p[0],p[1])};
        const int xmin = std::min({p[0].x, p[1].x, p[2].x}) / Subpixel;
        const int xmax = (std::max({p[0].x, p[1].x, p[2].x}) + Subpixel-1) / Subpixel;
        const int ymin = std::min({p[0].y, p[1].y, p[2].y}) / Subpixel;
        const int ymax = (std::max({p[0].y, p[1].y, p[2].y}) + Subpixel-1) / Subpixel;
        if (region) {
            const int left=std::max(xmin,region->left), right=std::min(xmax,region->right);
            if (left < right)
                for (int y=std::max(ymin,region->top); y<std::min(ymax,region->bottom); ++y)
                    draw_row(local,left,right,y,p,e,twice_area);
            return;
        }
        for (int quadrant=0; quadrant<4; ++quadrant) {
            const int split_x = (w_+1)/2, split_y = (h_+1)/2;
            const int left = std::max(xmin, (quadrant & 1) ? split_x : 0);
            const int right = std::min(xmax, (quadrant & 1) ? w_ : split_x);
            const int top = std::max(ymin, (quadrant & 2) ? split_y : 0);
            const int bottom = std::min(ymax, (quadrant & 2) ? h_ : split_y);
            if (right <= left) continue;
            for (int y=top; y<bottom; ++y)
                draw_row(map_[quadrant], left, right, y, p, e, twice_area);
        }
    }

private:
    // Exact signed integer products for the half-space edge tests. Base-128
    // digit multiplication fits Q15 exactly when the inputs are shifted by
    // 8 and 7. The host recombines these nonnegative partials at full width.
    void edge_product(int a, int b, bool subtract, size_t slot) {
        if (a == 0 || b == 0) return;
        const bool neg = ((a < 0) != (b < 0)) != subtract;
        for (unsigned x=std::abs(a), i=0; x; x >>= 7, i += 7) {
            const unsigned da = x & 127u;
            if (da == 0) continue;
            for (unsigned y=std::abs(b), j=0; y; y >>= 7, j += 7) {
                const unsigned db = y & 127u;
                if (db == 0) continue;
                in_.push_back(qmul(da << 8, db << 7));
                terms_.push_back({slot, i+j, neg});
            }
        }
    }
    void execute(unsigned id) {
        out_.resize(in_.size());
        if (in_.empty()) return;
        if (thpu_fabric_batch(fabric_, id, in_.data(), out_.data(), static_cast<uint32_t>(in_.size())))
            throw std::runtime_error("fabric rejected a tile batch");
        for (const auto &v : out_) {
            if (!v.out_valid || v.illegal || v.saturation || v.result < 0)
                throw std::runtime_error("invalid result returned from the tile");
        }
    }
    void draw_row(unsigned id, int left, int right, int y, const std::array<Point,3> &p,
                  const std::array<Edge,3> &e, int64_t twice_area) {
        auto &s = stats_.tile[id];
        const int py = y*Subpixel + Subpixel/2;
        const int count = right-left;
        s.candidate_samples += count;
        in_.clear(); terms_.clear();
        weights_.assign(size_t(count)*3, 0);
        for (int k=0; k<count; ++k) {
            const int px = (left+k)*Subpixel + Subpixel/2;
            for (size_t j=0; j<3; ++j) {
                const size_t slot = size_t(k)*3+j;
                edge_product(e[j].dx, py-e[j].y, false, slot);
                edge_product(e[j].dy, px-e[j].x, true, slot);
            }
        }
        execute(id);
        s.edge_qmuls += in_.size();
        for (size_t i=0; i<terms_.size(); ++i) {
            const auto &t = terms_[i];
            const int64_t x = int64_t(out_[i].result) << t.shift;
            weights_[t.slot] += t.negative ? -x : x;
        }
        in_.clear(); hits_.clear();
        for (int k=0; k<count; ++k) {
            const int64_t *b = &weights_[size_t(k)*3];
            bool inside = true;
            for (int j=0; j<3; ++j)
                if (b[j] < 0 || (b[j] == 0 && !e[j].inclusive)) inside = false;
            if (!inside) continue;
            hits_.push_back(left+k);
            for (int c=0; c<3; ++c) {
                const double interpolated = (double(b[0])*p[0].color[c] + double(b[1])*p[1].color[c] +
                                             double(b[2])*p[2].color[c]) / double(twice_area);
                in_.push_back(qmul(to_q15(interpolated),gain_[c]));
            }
        }
        execute(id);
        s.shade_qmuls += in_.size();
        s.covered_samples += hits_.size();
        for (size_t k=0; k<hits_.size(); ++k) {
            uint8_t *dst = pixels_ + 4*(size_t(y)*w_ + hits_[k]);
            for (size_t c=0; c<3; ++c) dst[c] = to_unorm8(out_[3*k+c].result);
            dst[3] = 255;
        }
    }

    void *fabric_;
    uint8_t *pixels_;
    int w_, h_;
    const uint8_t *map_;
    ThpuRasterStats &stats_;
    std::array<int16_t,3> gain_;
    std::vector<tgpu_wire_inputs> in_;
    std::vector<tgpu_wire_outputs> out_;
    std::vector<Term> terms_;
    std::vector<int64_t> weights_;
    std::vector<int> hits_;
};

void validate_draw(uint8_t *rgba, uint32_t width, uint32_t height, const ThpuVertex *vertices,
                   uint32_t vertex_count, const float *gain) {
    if (!rgba || !gain || (!vertices && vertex_count) ||
        !width || !height || width > 1024 || height > 1024 || vertex_count%3)
        throw std::invalid_argument("unsupported draw extent or triangle count");
    for (int c=0; c<3; ++c)
        if (!in_range(gain[c],0,1)) throw std::invalid_argument("fragment gain outside supported range");
    for (uint32_t i=0; i<vertex_count; ++i) {
        const auto &v = vertices[i];
        if (!in_range(v.x,-1,1) || !in_range(v.y,-1,1) || !in_range(v.r,0,1) ||
            !in_range(v.g,0,1) || !in_range(v.b,0,1))
            throw std::invalid_argument("vertex outside supported clip or colour range");
    }
}
}

extern "C" const char *thpu_raster_error() { return last_error; }

extern "C" int thpu_draw_rgba8(uint8_t *rgba, uint32_t width, uint32_t height, const ThpuVertex *vertices,
                              uint32_t vertex_count, const float gain[3], const uint8_t map[4],
                              ThpuRasterStats *stats) {
    last_error[0] = 0;
    try {
        validate_draw(rgba,width,height,vertices,vertex_count,gain);
        if (!map || !stats) throw std::invalid_argument("missing map or statistics");
        unsigned ids = 0;
        for (int i=0; i<4; ++i) {
            if (map[i] > 3 || (ids & (1u << map[i]))) throw std::invalid_argument("invalid tile map");
            ids |= 1u << map[i];
        }

        std::unique_ptr<void,decltype(&thpu_fabric_destroy)> fabric(thpu_fabric_create(),thpu_fabric_destroy);
        if (!fabric) throw std::runtime_error("could not create four-tile fabric");
        std::array<uint64_t,4> before;
        for (int i=0; i<4; ++i) before[i] = thpu_fabric_completed(fabric.get(),i);
        std::vector<uint8_t> staging(rgba, rgba + size_t(width)*height*4);
        ThpuRasterStats measured{};
        Raster r(fabric.get(), staging.data(), width, height, gain, map, measured);
        for (uint32_t i=0; i<vertex_count; i+=3) r.triangle(vertices+i);
        for (int i=0; i<4; ++i) {
            auto &s = measured.tile[i];
            s.mmio_completed = thpu_fabric_completed(fabric.get(),i) - before[i];
            if (s.mmio_completed != s.edge_qmuls + s.shade_qmuls)
                throw std::runtime_error("tile completion register differs from issued work");
        }
        std::memcpy(rgba, staging.data(), staging.size());
        *stats = measured;
        return 0;
    } catch (const std::exception &e) {
        std::snprintf(last_error,sizeof(last_error),"%s",e.what());
        return -1;
    }
}

#ifdef THPU_VK180
namespace {
struct FreeBank { void operator()(void *p) const { thpu_fabric_destroy(p); } };
struct VulkanFabric {
    thpu180::Fabric scheduler{3};
    std::array<std::unique_ptr<void,FreeBank>,36> banks;
    VulkanFabric() {
        for (auto &bank:banks) {
            bank.reset(thpu_fabric_create());
            if (!bank) throw std::runtime_error("cannot create Vulkan software ISA bank");
        }
    }
};
constexpr unsigned grid=12;
static_assert(grid*grid==thpu180::compute_tiles);
// Cell boundaries are floor(i*size/12). This inverse maps an integer pixel
// correctly even for odd extents and images smaller than the ownership grid.
unsigned cell(unsigned pixel,unsigned size) { return ((pixel+1)*grid-1)/size; }
}
extern "C" void *thpu_vk180_create() {
    try { return new VulkanFabric; }
    catch (const std::exception &e) {
        std::snprintf(last_error,sizeof(last_error),"%s",e.what());return nullptr;
    }
}
extern "C" void thpu_vk180_destroy(void *context) { delete static_cast<VulkanFabric*>(context); }
extern "C" int thpu_draw_rgba8_180(void *context, uint8_t *rgba, uint32_t width, uint32_t height,
                       const ThpuVertex *vertices, uint32_t vertex_count, const float gain[3],
                       ThpuRaster180Stats *stats) {
    last_error[0]=0;
    try {
        validate_draw(rgba,width,height,vertices,vertex_count,gain);
        if (!context || !stats) throw std::invalid_argument("missing 180 context or statistics");
        auto &fabric=*static_cast<VulkanFabric*>(context);
        ThpuRaster180Stats measured{};
        std::array<std::vector<uint32_t>,thpu180::compute_tiles> bins;
        for (uint32_t i=0;i<vertex_count;i+=3) {
            const auto *v=vertices+i;
            int x[3],y[3];
            for (unsigned k=0;k<3;++k) { x[k]=to_screen(v[k].x,width);y[k]=to_screen(v[k].y,height); }
            auto xx=std::minmax_element(x,x+3), yy=std::minmax_element(y,y+3);
            const unsigned left=*xx.first/Subpixel, right=(*xx.second+Subpixel-1)/Subpixel;
            const unsigned top=*yy.first/Subpixel, bottom=(*yy.second+Subpixel-1)/Subpixel;
            if (left>=right || top>=bottom) continue;
            for (unsigned by=cell(top,height);by<=cell(bottom-1,height);++by)
                for (unsigned bx=cell(left,width);bx<=cell(right-1,width);++bx) {
                    bins[by*grid+bx].push_back(i);
                    ++measured.bin_entries;
                }
        }
        std::vector<uint8_t> staging(rgba,rgba+size_t(width)*height*4);
        fabric.scheduler.run([&](unsigned owner){
            const unsigned bx=owner%grid,by=owner/grid,local=owner%4;
            const Rect region{int(bx*width/grid),int((bx+1)*width/grid),
                              int(by*height/grid),int((by+1)*height/grid)};
            auto bank=fabric.banks[owner/4].get();
            const auto before=thpu_fabric_completed(bank,local);
            ThpuRasterStats local_stats{};
            Raster raster(bank,staging.data(),width,height,gain,nullptr,local_stats);
            for (uint32_t i:bins[owner]) raster.triangle(vertices+i,&region,local);
            auto &s=measured.tile[owner];
            s=local_stats.tile[local];s.mmio_completed=thpu_fabric_completed(bank,local)-before;
            if (s.mmio_completed!=s.edge_qmuls+s.shade_qmuls)
                throw std::runtime_error("180 owner completion mismatch");
        });
        const auto receipt=fabric.scheduler.last();
        measured.command=receipt.command_id;measured.elapsed_ns=receipt.elapsed_ns;
        for (unsigned g=0;g<thpu180::group_count;++g) {
            measured.dispatched[g]=receipt.groups[g].dispatched;
            measured.completed[g]=receipt.groups[g].completed;
            measured.published[g]=receipt.groups[g].published;
        }
        std::memcpy(rgba,staging.data(),staging.size());
        measured.framebuffer_copy_bytes=2u*staging.size();
        *stats=measured;return 0;
    } catch(const std::exception &e) {
        std::snprintf(last_error,sizeof(last_error),"%s",e.what());return -1;
    }
}
#endif
