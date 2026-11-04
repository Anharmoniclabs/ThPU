// Legacy OpenGL fixed-function draw adapter. The rest of OpenGL remains with
// the selected Mesa driver. Linux, a single render thread, client arrays.
#include "matrix.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using Enum=unsigned;
using Size=int;
using Byte=unsigned char;
using Proc=void(*)();
namespace {
constexpr Enum TRIANGLES=4, UNSIGNED_BYTE=0x1401, UNSIGNED_SHORT=0x1403,
    UNSIGNED_INT=0x1405, FLOAT=0x1406, MODELVIEW=0x1700;
constexpr Enum MODELVIEW_MATRIX=0x0ba6, PROJECTION_MATRIX=0x0ba7, MATRIX_MODE=0x0ba0,
    VERTEX_ARRAY=0x8074, VERTEX_ARRAY_SIZE=0x807a, VERTEX_ARRAY_TYPE=0x807b,
    VERTEX_ARRAY_STRIDE=0x807c, VERTEX_ARRAY_POINTER=0x808e, ARRAY_BUFFER_BINDING=0x8894,
    ELEMENT_ARRAY_BUFFER_BINDING=0x8895, VERTEX_ARRAY_BUFFER_BINDING=0x8896,
    CURRENT_PROGRAM=0x8b8d, LIGHTING=0x0b50, CLIP_PLANE0=0x3000,
    MAX_CLIP_PLANES=0x0d32, ACTIVE_TEXTURE=0x84e0, MAX_TEXTURE_UNITS=0x84e2,
    TEXTURE0=0x84c0, TEXTURE_GEN_S=0x0c60, EXTENSIONS=0x1f03,
    ARRAY_ELEMENT_LOCK_COUNT_EXT=0x81a9;
constexpr unsigned MAX_VERTICES=1u<<18, MAX_INDICES=1u<<20;
[[noreturn]] void fatal(const char *s) {
    std::fprintf(stderr,"THPU_GL_ERROR %s\n",s); std::fflush(stderr); std::abort();
}
template<class F> F symbol(const char *name) {
    static void *gl=dlopen("libGL.so.1",RTLD_NOW|RTLD_LOCAL);
    auto p=gl?dlsym(gl,name):nullptr;
    if (!p) fatal(name);
    return reinterpret_cast<F>(p);
}
using DrawElements=void(*)(Enum,Size,Enum,const void*);
using DrawRange=void(*)(Enum,unsigned,unsigned,Size,Enum,const void*);
struct GL {
    void(*i)(Enum,int*)=symbol<decltype(i)>("glGetIntegerv");
    void(*f)(Enum,float*)=symbol<decltype(f)>("glGetFloatv");
    void(*p)(Enum,void**)=symbol<decltype(p)>("glGetPointerv");
    Byte(*enabled)(Enum)=symbol<decltype(enabled)>("glIsEnabled");
    const Byte*(*str)(Enum)=symbol<decltype(str)>("glGetString");
    void(*active)(Enum)=symbol<decltype(active)>("glActiveTexture");
    void(*mode)(Enum)=symbol<decltype(mode)>("glMatrixMode");
    void(*load)(const float*)=symbol<decltype(load)>("glLoadMatrixf");
    void(*identity)()=symbol<decltype(identity)>("glLoadIdentity");
    void(*vp)(int,Enum,int,const void*)=symbol<decltype(vp)>("glVertexPointer");
    DrawElements elements=symbol<DrawElements>("glDrawElements");
    DrawRange range=symbol<DrawRange>("glDrawRangeElements");
    int get(Enum what) const {int v=0; i(what,&v); return v;}
};
GL &api(){static GL gl;return gl;}
struct Counters {
    uint64_t frames=0, calls=0, eligible=0, offloaded=0, unique=0, indexed=0, native=0,
             skip_shape=0, skip_state=0, skip_ortho=0, skip_window=0, perturb_draws=0;
    uint64_t checked_components=0;
    uint64_t draw_hash=1469598103934665603ULL;
};
long integer_env(const char *k,long d){const char *s=std::getenv(k);if(!s||!*s)return d;
    char *end=nullptr;long n=std::strtol(s,&end,10);if(*end||n<0)fatal(k);return n;}
struct State {
    enum Mode { Native, Tile, HostTransfer } mode;
    bool perturb, check, grouped;
    unsigned workers;
    long first,stop;
    Counters c;
    void *engine=nullptr;
    State(){
        const char *m=std::getenv("THPU_GL_MODE");
        mode=!m||!std::strcmp(m,"native")?Native:!std::strcmp(m,"tile")?Tile:HostTransfer;
        if(mode==HostTransfer && std::strcmp(m,"host-transfer"))fatal("unknown THPU_GL_MODE");
        perturb=integer_env("THPU_VERTEX_PERTURB",0)!=0;
        check=integer_env("THPU_GL_CHECK",0)!=0;
        grouped=mode==Tile && std::getenv("THPU_FABRIC") && !std::strcmp(std::getenv("THPU_FABRIC"),"180");
        const auto configured=grouped ? integer_env("THPU_WORKERS",3) : 1;
        if(configured<1 || configured>4) fatal("THPU_WORKERS must be 1..4");
        workers=static_cast<unsigned>(configured);
        if(perturb && mode!=Tile)fatal("perturbation requires tile mode");
        first=integer_env("THPU_GL_FIRST_FRAME",0);stop=integer_env("THPU_GL_END_FRAME",std::numeric_limits<long>::max());
        if(first>=stop)fatal("bad GL frame window");
    }
    ~State(){write();otc_matrix_destroy(engine);}
    void write(){
        const char* path=std::getenv("THPU_GL_REPORT"); if(!path||!*path) return;
        std::string tmp=std::string(path)+".tmp."+std::to_string(getpid());
        FILE *f=std::fopen(tmp.c_str(),"w");if(!f)return;
        std::fprintf(f,"{\n \"mode\":\"%s\", \"perturbation\":%s,\n",mode==Tile?"tile":mode==Native?"native":"host-transfer",perturb?"true":"false");
        auto field=[&](const char* name,uint64_t v){std::fprintf(f," \"%s\":%llu,\n",name,(unsigned long long)v);};
        field("completed_swaps",c.frames);field("draw_elements_calls",c.calls);field("eligible_draws",c.eligible);
        field("transformed_draws",c.offloaded);field("transformed_vertices",c.unique);field("transformed_indices",c.indexed);
        field("original_draws",c.native);field("skipped_shape",c.skip_shape);field("skipped_state",c.skip_state);
        field("skipped_orthographic",c.skip_ortho);field("skipped_frame_window",c.skip_window);field("perturbed_draws",c.perturb_draws);
        field("nontrivial_products",otc_matrix_products(engine));field("native_checked_components",c.checked_components);
        field("group_publications",otc_matrix_publications(engine));
        std::fprintf(f," \"submitted_vertex_hash\":\"%016llx\",\n \"qmuls_by_tile\":[",(unsigned long long)c.draw_hash);
        for(unsigned i=0;i<(grouped?144u:4u);++i) std::fprintf(f,"%s%llu",i?",":"",(unsigned long long)otc_matrix_qmuls(engine,i));
        std::fprintf(f,"],\n \"grouped_fabric\":%s, \"workers\":%u\n}\n",grouped?"true":"false",workers);
        if(!std::fclose(f))std::rename(tmp.c_str(),path);
    }
};
State &state(){static State s;return s;}
uint32_t index_at(const void *idx,Enum type,unsigned pos){
    const auto *p=static_cast<const Byte*>(idx);
    if(type==UNSIGNED_BYTE)return p[pos];
    if(type==UNSIGNED_SHORT){uint16_t v;std::memcpy(&v,p+pos*2,2);return v;}
    uint32_t v;std::memcpy(&v,p+pos*4,4);return v;
}
bool requires_object_space(GL &g) {
    if(g.enabled(LIGHTING)||g.get(CURRENT_PROGRAM))return true;
    const int planes=g.get(MAX_CLIP_PLANES);
    for(int k=0;k<planes;++k)if(g.enabled(CLIP_PLANE0+k))return true;
    // Test coordinate generation on every fixed-function texture unit. The
    // vertex transform substitution would otherwise change object-linear texgen.
    int saved=g.get(ACTIVE_TEXTURE),units=g.get(MAX_TEXTURE_UNITS); bool gen=false;
    for(int u=0;u<units && !gen;++u){
        g.active(TEXTURE0+u);
        for(unsigned c=0;c<4;++c)if(g.enabled(TEXTURE_GEN_S+c)){gen=true;break;}}
    g.active(saved);
    return gen;
}
struct PositionArray {
    int size=0,stride=0;
    void *addr=nullptr;
};
bool position_array(GL &g,PositionArray &v) {
    if (!g.enabled(VERTEX_ARRAY)||g.get(VERTEX_ARRAY_TYPE)!=int(FLOAT)||
        g.get(ARRAY_BUFFER_BINDING)||g.get(ELEMENT_ARRAY_BUFFER_BINDING)||g.get(VERTEX_ARRAY_BUFFER_BINDING))return false;
    v.size=g.get(VERTEX_ARRAY_SIZE); v.stride=g.get(VERTEX_ARRAY_STRIDE);g.p(VERTEX_ARRAY_POINTER,&v.addr);
    if(!v.addr||v.size<2||v.size>4||v.stride<0)return false;
    const char *ext=reinterpret_cast<const char*>(g.str(EXTENSIONS));
    if(ext&&std::strstr(ext,"GL_EXT_compiled_vertex_array")&&g.get(ARRAY_ELEMENT_LOCK_COUNT_EXT))return false;
    return true;
}
template<class Draw> void dispatch(Enum kind,Size n,Enum type,const void* indices,Draw draw) {
    auto &s=state(); auto &g=api(); ++s.c.calls;
    auto pass=[&]{++s.c.native;draw();};
    if(s.c.frames<uint64_t(s.first) || s.c.frames>=uint64_t(s.stop)){++s.c.skip_window;pass();return;}
    if(kind!=TRIANGLES||n<=0||unsigned(n)>MAX_INDICES||!indices||
       (type!=UNSIGNED_BYTE&&type!=UNSIGNED_SHORT&&type!=UNSIGNED_INT)){++s.c.skip_shape;pass();return;}
    float pm[16];g.f(PROJECTION_MATRIX,pm);
    if(pm[15]!=0.0f || pm[11]==0.0f){++s.c.skip_ortho;pass();return;}
    PositionArray v;
    if(!position_array(g,v)||requires_object_space(g)){++s.c.skip_state;pass();return;}
    ++s.c.eligible;
    if(s.mode==State::Native){ pass();return; }
    unsigned max=0;
    for(int j=0;j<n;++j)max=std::max(max,index_at(indices,type,j));
    if(max>=MAX_VERTICES){++s.c.skip_shape;pass();return;}
    // Preserve original indices so colors, UVs and all other arrays still use
    // the game's own indices. Transform each referenced position only once.
    std::vector<int> seen(max+1,-1);std::vector<unsigned> used;
    std::vector<float> compact;compact.reserve((std::min<unsigned>(n,max+1))*4);
    const size_t stride=v.stride?size_t(v.stride):size_t(v.size)*sizeof(float);
    for(int j=0;j<n;++j){
        unsigned ix=index_at(indices,type,j);
        if(seen[ix]>=0)continue;
        seen[ix]=int(used.size());used.push_back(ix);
        float xyz[4]={0,0,0,1};
        std::memcpy(xyz,static_cast<Byte*>(v.addr)+stride*ix,size_t(v.size)*sizeof(float));
        compact.insert(compact.end(),xyz,xyz+4);
    }
    float mv[16];g.f(MODELVIEW_MATRIX,mv);
    auto native_transform=[&](std::vector<float> &positions) {
        for(size_t j=0;j<used.size();++j){
            auto *p=&positions[4*j]; float original[4]; std::memcpy(original,p,sizeof(original));
            for(unsigned r=0;r<4;++r){
                p[r]=mv[r]*original[0];
                for(unsigned k=1;k<4;++k)p[r]+=mv[r+4*k]*original[k];
            }
        }
    };
    if(s.mode==State::Tile){
        // Optional independent arithmetic check. The submitted positions
        // always come from compact, which the emulated tile overwrites below.
        std::vector<float> reference;
        if(s.check) {reference=compact; native_transform(reference);}
        if(!s.engine) s.engine=s.grouped?otc_matrix_create_grouped(s.workers):otc_matrix_create();
        if(!s.engine||otc_matrix_transform(s.engine,mv,compact.data(),used.size(),compact.data()))
            fatal("ThPU matrix execution failed");
        if(s.check) {
            if(compact!=reference)fatal("tile coordinates disagree with native reference");
            s.c.checked_components+=compact.size();
        }
    } else native_transform(compact);
    std::vector<float> eye((max+1)*4);
    for(size_t j=0;j<used.size();++j){float *p=&compact[4*j];if(s.perturb)p[0]+=0.15f*std::fabs(p[2]);
        std::memcpy(&eye[4*used[j]],p,16);
        // Hash the exact XYZW bytes submitted by this replacement.
        for(unsigned k=0;k<4;++k){uint32_t x;std::memcpy(&x,p+k,4);s.c.draw_hash=(s.c.draw_hash^x)*1099511628211ULL;}}
    ++s.c.offloaded;s.c.unique+=used.size();s.c.indexed+=n;if(s.perturb)++s.c.perturb_draws;
    const int mode=g.get(MATRIX_MODE);
    if(mode!=int(MODELVIEW))g.mode(MODELVIEW);
    g.identity();g.vp(4,FLOAT,0,eye.data());
    draw();
    g.vp(v.size,FLOAT,v.stride,v.addr);g.load(mv);
    if(mode!=int(MODELVIEW))g.mode(mode);
}
}
extern "C" void glDrawElements(Enum mode,Size count,Enum type,const void *indices){
    dispatch(mode,count,type,indices,[&]{api().elements(mode,count,type,indices);});
}
extern "C" void glDrawRangeElements(Enum mode,unsigned start,unsigned end,Size count,Enum type,const void *indices){
    dispatch(mode,count,type,indices,[&]{api().range(mode,start,end,count,type,indices);});
}
extern "C" void otc_gl_frame(){auto &s=state();++s.c.frames;s.write();}
namespace {
void *replacement(const char *name){
    if(!name)return nullptr;
    if(!std::strcmp(name,"glDrawElements"))return reinterpret_cast<void*>(&glDrawElements);
    if(!std::strcmp(name,"glDrawRangeElements")||!std::strcmp(name,"glDrawRangeElementsEXT"))
        return reinterpret_cast<void*>(&glDrawRangeElements);
    return nullptr;
}
}
extern "C" void *SDL_GL_GetProcAddress(const char *name){
    if(void *p=replacement(name))return p;
    using F=void*(*)(const char*);
    static auto next=reinterpret_cast<F>(dlsym(RTLD_NEXT,"SDL_GL_GetProcAddress"));
    return next?next(name):nullptr;
}
extern "C" Proc glXGetProcAddressARB(const Byte *name){
    if(auto p=replacement(reinterpret_cast<const char*>(name)))return reinterpret_cast<Proc>(p);
    using F=Proc(*)(const Byte*);static F next=symbol<F>("glXGetProcAddressARB");return next(name);
}
extern "C" Proc glXGetProcAddress(const Byte *name){
    if(auto p=replacement(reinterpret_cast<const char*>(name)))return reinterpret_cast<Proc>(p);
    using F=Proc(*)(const Byte*);static F next=symbol<F>("glXGetProcAddress");return next(name);
}
