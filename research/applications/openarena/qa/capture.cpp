// Frame capture for the stock Ubuntu ioquake3 renderer ABI v8 (source 7d711f8).
// Observe the game clock and view at RenderScene. The original scene and all
// return values are forwarded. Read pixels immediately before presentation.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using VoidFn = void (*)();
using GetAPI = void *(*)(int, void *);
using SceneFn = void (*)(const void *);
GetAPI original_api;
SceneFn original_scene;
std::array<VoidFn, 30> export_table;
// Public prefix of refdef_t from renderercommon/tr_types.h. Only read this prefix.
struct View {
    int x, y, width, height;
    float fov[2], origin[3], axes[9];
    int server_time, flags;
};
View view{};
bool has_world = false;
unsigned world_count = 0, swap_count = 0, captured = 0;

[[noreturn]] void fail(const std::string &why) {
    std::fprintf(stderr, "THPU frame capture: %s\n", why.c_str());
    std::fflush(stderr); std::_Exit(74);
}
template<class F> F next(const char *name) {
    void *sym = dlsym(RTLD_NEXT, name);
    if (!sym) fail(std::string("missing stock symbol ") + name);
    return reinterpret_cast<F>(sym);
}
void on_scene(const void *data) {
    View v;
    std::memcpy(&v, data, sizeof v);
    if (!(v.flags & 1) && v.width > 0 && v.height > 0) {
        view = v; has_world = true;
    }
    original_scene(data);
}
void *on_api(int version, void *imports) {
    void *original = original_api(version, imports);
    if (!original) return original;
    if (version != 8) fail("unexpected ioquake3 refexport_t version");
    // Pinned Linux source has 30 function pointers and slot 15 is RenderScene.
    // Return a local copy so the game's module exports are never overwritten.
    std::memcpy(export_table.data(), original, sizeof(export_table));
    original_scene = reinterpret_cast<SceneFn>(export_table[15]);
    if (!original_scene) fail("missing RenderScene");
    export_table[15] = reinterpret_cast<VoidFn>(on_scene);
    return export_table.data();
}
uint64_t camera_hash() {
    const auto *p = reinterpret_cast<const unsigned char *>(&view);
    uint64_t h = 14695981039346656037ull;
    for (size_t i=0; i<sizeof view; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}
unsigned setting(const char *k, unsigned fallback, unsigned hi) {
    const char *s = std::getenv(k);
    if (!s) return fallback;
    char *end;
    auto n = std::strtoul(s, &end, 10);
    if (s==end || *end || n>hi) fail(std::string("invalid ") + k);
    return static_cast<unsigned>(n);
}
void capture(void *window, const fs::path &dir) {
    using Proc = void *(*)(const char *);
    static const auto get = next<Proc>("SDL_GL_GetProcAddress");
    static const auto geti = reinterpret_cast<void(*)(unsigned,int*)>(get("glGetIntegerv"));
    static const auto seti = reinterpret_cast<void(*)(unsigned,int)>(get("glPixelStorei"));
    static const auto readbuf = reinterpret_cast<void(*)(unsigned)>(get("glReadBuffer"));
    static const auto read = reinterpret_cast<void(*)(int,int,int,int,unsigned,unsigned,void*)>(get("glReadPixels"));
    static const auto size = next<void(*)(void*,int*,int*)>("SDL_GL_GetDrawableSize");
    if (!geti || !seti || !readbuf || !read) fail("missing OpenGL readback functions");
    int w=0,h=0,read_buffer=0,draw_buffer=0;
    size(window,&w,&h);
    if (w<=0 || h<=0 || w>4096 || h>4096) fail("wrong drawable dimensions");
    geti(0x0C02,&read_buffer); geti(0x0C01,&draw_buffer);
    constexpr unsigned keys[]={0x0D05,0x0D02,0x0D03,0x0D04};
    int old[4]={};
    for (int i=0;i<4;i++) { geti(keys[i],&old[i]); seti(keys[i],i==0 ? 1 : 0); }
    readbuf(draw_buffer);
    std::vector<unsigned char> pixels(static_cast<size_t>(w)*h*4);
    read(0,0,w,h,0x1908,0x1401,pixels.data());
    readbuf(read_buffer);
    for (int i=0;i<4;i++) seti(keys[i],old[i]);
    std::ostringstream n; n << std::setfill('0') << std::setw(4) << captured << ".rgba";
    std::ofstream file(dir/n.str(),std::ios::binary);
    for (int y=h-1;y>=0;--y)
        file.write(reinterpret_cast<char*>(pixels.data()+static_cast<size_t>(y)*w*4),size_t(w)*4);
    file.close();
    if (!file) fail("could not save pixels");
    std::ofstream frames(dir/"frames.jsonl",std::ios::app);
    frames<<"{\"frame\":"<<captured<<",\"world_frame\":"<<world_count<<",\"swap\":"<<swap_count
          <<",\"server_ms\":"<<view.server_time<<",\"camera\":\""<<std::hex<<camera_hash()<<std::dec
          <<"\",\"width\":"<<w<<",\"height\":"<<h<<",\"file\":\""<<n.str()<<"\"}\n";
    frames.close(); if(!frames) fail("could not save capture manifest");
    ++captured;
}
} // namespace
extern "C" int otc_capture_world_active() { return has_world; }
extern "C" void *SDL_LoadFunction(void *handle, const char *name) {
    static const auto real = next<void*(*)(void*,const char*)>("SDL_LoadFunction");
    void *fn = real(handle,name);
    if (!fn || std::strcmp(name,"GetRefAPI") || !std::getenv("THPU_CAPTURE_DIR")) return fn;
    original_api = reinterpret_cast<GetAPI>(fn);
    return reinterpret_cast<void*>(on_api);
}
extern "C" void SDL_GL_SwapWindow(void *window) {
    static const auto real = next<void(*)(void*)>("SDL_GL_SwapWindow");
    static const auto stats = reinterpret_cast<void(*)()>(dlsym(RTLD_DEFAULT,"otc_gl_frame"));
    static const unsigned skip=setting("THPU_CAPTURE_SKIP",0,500000),count=setting("THPU_CAPTURE_FRAMES",12,10000);
    const char *dir=std::getenv("THPU_CAPTURE_DIR");
    bool last=false;
    const char *report=std::getenv("THPU_GL_REPORT");
    auto snapshot = [&](const char *name) {
        if (!report || !stats) return;
        std::error_code error;
        fs::copy_file(report,fs::path(dir)/name,fs::copy_options::overwrite_existing,error);
        if(error) fail("Cannot snapshot driver counters: "+error.message());
    };
    if(dir && has_world){
        ++world_count;
        if(world_count>skip && captured<count){
            // The on-disk counters reflect the preceding completed swap until
            // otc_gl_frame flushes counters for the current one below.
            if (captured==0) snapshot("before_stats.json");
            capture(window,dir);last=captured==count;
        }
    }
    if(stats) stats();
    if(last) snapshot("final_stats.json");
    real(window);
    if(last){
        auto done=fs::path(dir)/"capture.done";
        std::ofstream file(done); file<<captured<<"\n"; file.close();
        if(!file) fail("could not save completion marker");
    }
    has_world=false;
    ++swap_count;
}
