// Process-local postprocess for Mesa's Linux drisw GLX XImage transport.
// X11 and Mesa own windowing and scene rasterization. The submitted pixel
// buffer below is produced by the existing four-address tile instruction ABI.
#include <X11/Xlib.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include "fabric.h"

namespace {
using Put = decltype(&XPutImage);
using ShmPut = Bool (*)(Display*,Drawable,GC,XImage*,int,int,int,int,unsigned,unsigned,Bool);
constexpr int pixels_per_batch = 128;
constexpr int gains_bgr[3] = {26624, 20480, 28672}; // B 13/16, G 5/8, R 7/8
using Inputs = std::array<tgpu_wire_inputs, pixels_per_batch*3>;
using Outputs = std::array<tgpu_wire_outputs, pixels_per_batch*3>;

template<class T> T require_symbol(const char* name) {
    auto proc = reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
    if (!proc) { std::fprintf(stderr, "ThPU X11 unresolved: %s\n", name); std::abort(); }
    return proc;
}
bool mesa_call(void* address) {
    Dl_info info{};
    if (!dladdr(address, &info) || !info.dli_fname) return false;
    const char* base = std::strrchr(info.dli_fname, '/');
    base = base ? base+1 : info.dli_fname;
    return std::strncmp(base, "libGLX_mesa.so", 14) == 0;
}
struct Engine {
    void* fabric = thpu_fabric_create();
    std::mutex lock;
    uint64_t uploads=0, pixels=0, unsupported=0, errors=0;
    bool tile_mode() const {
        const char* mode=std::getenv("THPU_PRESENT_MODE");
        return mode && std::strcmp(mode,"tile")==0;
    }
    void report() const {
        const char* path=std::getenv("THPU_PRESENT_REPORT");
        if (!path || !*path) return;
        if (FILE* f=std::fopen(path,"w")) {
            std::fprintf(f,"{\"path\":\"Mesa drisw GLX to XImage\",\"mode\":\"%s\","
                "\"uploads\":%llu,\"pixels\":%llu,\"unsupported_uploads\":%llu,"
                "\"errors\":%llu,\"qmuls\":[",tile_mode()?"tile":"scalar",
                (unsigned long long)uploads,(unsigned long long)pixels,
                (unsigned long long)unsupported,(unsigned long long)errors);
            for(unsigned i=0;i<4;++i)
                std::fprintf(f,"%s%llu",i?",":"",(unsigned long long)thpu_fabric_completed(fabric,i));
            std::fputs("]}\n",f); std::fclose(f);
        }
    }
    ~Engine() { report(); thpu_fabric_destroy(fabric); }
};
Engine& engine() { static Engine e; return e; }

bool supported(Display* dpy,const XImage* im,int sx,int sy,unsigned w,unsigned h) {
    if (!im || !im->data || im->format!=ZPixmap || im->bits_per_pixel!=32 ||
        im->depth!=24 || im->byte_order!=LSBFirst || im->xoffset!=0 || !w || !h ||
        sx<0 || sy<0 || im->bytes_per_line<=0 || im->height<0 || im->width<0 ||
        uint64_t(sx)+w > unsigned(im->width) || uint64_t(sy)+h > unsigned(im->height) ||
        (uint64_t(sx)+w)*4 > unsigned(im->bytes_per_line) ||
        size_t(w)*h > 64ULL*1024*1024) return false;
    // Mesa can create a ZPixmap with NULL Visual, leaving the masks zero.
    auto* v=DefaultVisual(dpy,DefaultScreen(dpy));
    auto red=im->red_mask, green=im->green_mask, blue=im->blue_mask;
    if (!red && !green && !blue) { red=v->red_mask; green=v->green_mask; blue=v->blue_mask; }
    return red==0xff0000 && green==0x00ff00 && blue==0x0000ff;
}

void grade(Engine& e,const uint8_t* src,uint8_t* dst,int count,unsigned tile,bool tiled,
           Inputs& ins,Outputs& outs) {
    std::memcpy(dst,src,4*count); // XRGB high byte is padding, retained verbatim.
    if (!tiled) {
        for (int x=0;x<count;++x) for (int c=0;c<3;++c)
            dst[x*4+c]=uint8_t((src[x*4+c]*gains_bgr[c]+16384)>>15);
        return;
    }
    for (int x=0;x<count;++x) for (int c=0;c<3;++c)
        ins[x*3+c].a=src[x*4+c];
    if (thpu_fabric_batch(e.fabric,tile,ins.data(),outs.data(),count*3)) {
        ++e.errors; throw 1;
    }
    for (int x=0;x<count;++x) for (int c=0;c<3;++c) {
        const auto& result=outs[x*3+c];
        if(!result.out_valid || result.illegal || result.saturation){ ++e.errors; throw 1; }
        dst[x*4+c]=uint8_t(result.result);
    }
}

// Only replace uploads made directly by the GLX Mesa library. An unsupported
// format returns false and is counted. The QA requires zero such fallbacks.
bool present(Display* dpy,Drawable draw,GC gc,XImage* im,int sx,int sy,int dx,int dy,
             unsigned w,unsigned h,void* caller, int& send_status) {
    if (!mesa_call(caller)) return false;
    auto& e=engine();
    std::lock_guard<std::mutex> hold(e.lock);
    if (!supported(dpy,im,sx,sy,w,h)) { ++e.unsupported; e.report(); return false; }
    try {
        bool tiled=e.tile_mode();
        std::vector<uint8_t> rgba(size_t(w)*h*4);
        Inputs ins{}; Outputs outs{};
        const unsigned half_x=(w+1)/2, half_y=(h+1)/2;
        for(size_t i=0;i<ins.size();++i) {
            ins[i].valid=1; ins[i].instruction=3u<<26; ins[i].b=gains_bgr[i%3];
        }
        for(unsigned y=0;y<h;++y) {
            const uint8_t* row=(const uint8_t*)im->data+
                (size_t(sy)+y)*size_t(im->bytes_per_line)+size_t(sx)*4;
            for(unsigned x=0;x<w;) {
                const unsigned end=x<half_x ? half_x : w;
                const auto count=std::min<unsigned>(pixels_per_batch,end-x);
                const unsigned tile=(y>=half_y ? 2u:0u)+(x>=half_x);
                grade(e,row+x*4,rgba.data()+(size_t(y)*w+x)*4,count,tile,tiled,ins,outs);
                x+=count;
            }
        }
        auto copy=*im;
        copy.data=reinterpret_cast<char*>(rgba.data());
        copy.width=int(w); copy.height=int(h); copy.bytes_per_line=int(w*4);
        static Put next=require_symbol<Put>("XPutImage");
        send_status=next(dpy,draw,gc,&copy,0,0,dx,dy,w,h);
        ++e.uploads; e.pixels+=uint64_t(w)*h;
        if(e.uploads==1 || e.uploads%20==0) e.report();
        return true;
    } catch(...) {
        e.report();
        // Never substitute original pixels after a failed pixel computation.
        std::fputs("ThPU X11 pixel transfer failed\n",stderr); std::abort();
    }
}
}

extern "C" int XPutImage(Display* d,Drawable draw,GC gc,XImage* im,int sx,int sy,int x,int y,
                         unsigned w,unsigned h) {
    int status=0;
    if(present(d,draw,gc,im,sx,sy,x,y,w,h,__builtin_return_address(0),status)) return status;
    static Put next=require_symbol<Put>("XPutImage");
    return next(d,draw,gc,im,sx,sy,x,y,w,h);
}
extern "C" Bool XShmPutImage(Display* d,Drawable draw,GC gc,XImage* im,int sx,int sy,int x,int y,
                             unsigned w,unsigned h,Bool notify) {
    int ignored=0;
    // XPutImage consumes the graded private buffer synchronously. Mesa's drisw
    // requests no completion event. Preserve other clients' notification API.
    if(!notify && present(d,draw,gc,im,sx,sy,x,y,w,h,__builtin_return_address(0),ignored)) return True;
    static ShmPut next=require_symbol<ShmPut>("XShmPutImage");
    return next(d,draw,gc,im,sx,sy,x,y,w,h,notify);
}
