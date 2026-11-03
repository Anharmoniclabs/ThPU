// OpenGL compatibility bridge for the unmodified Red Eclipse executable.
// Shader matrices are reconstructed by four CPU-hosted functional ThPU tiles,
// then the returned values are passed to Mesa's real glUniformMatrix4fv.
#include "matrix.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <string>

using GLenum = unsigned int;
using GLuint = unsigned int;
using GLint = int;
using GLsizei = int;
using GLboolean = unsigned char;
using GLsizeiptr = long;

namespace {
using GetProc = void*(*)(const char*);
using Uniform4 = void(*)(GLint,GLsizei,GLboolean,const float*);
using DrawElements = void(*)(GLenum,GLsizei,GLenum,const void*);
using DrawRange = void(*)(GLenum,GLuint,GLuint,GLsizei,GLenum,const void*);
using DrawArrays = void(*)(GLenum,GLint,GLsizei);
using DrawElementsInstanced = void(*)(GLenum,GLsizei,GLenum,const void*,GLsizei);
using DrawArraysInstanced = void(*)(GLenum,GLint,GLsizei,GLsizei);
using BufferData = void(*)(GLenum,GLsizeiptr,const void*,GLenum);
using CompileShader = void(*)(GLuint);
using LinkProgram = void(*)(GLuint);

GetProc real_get_proc = nullptr;
Uniform4 real_uniform4 = nullptr;
DrawElements real_draw_elements = nullptr;
DrawRange real_draw_range = nullptr;
DrawArrays real_draw_arrays = nullptr;
DrawElementsInstanced real_draw_elements_instanced = nullptr;
DrawArraysInstanced real_draw_arrays_instanced = nullptr;
BufferData real_buffer_data = nullptr;
CompileShader real_compile_shader = nullptr;
LinkProgram real_link_program = nullptr;

std::mutex guard;
void *engine = nullptr;
std::atomic<uint64_t> matrices{0}, values{0}, failures{0}, mismatches{0};
std::atomic<uint64_t> numeric_mismatches{0}, signed_zero_mismatches{0};
std::atomic<uint64_t> draw_elements{0}, draw_range{0}, draw_arrays{0};
std::atomic<uint64_t> draw_elements_instanced{0}, draw_arrays_instanced{0};
std::atomic<uint64_t> buffer_uploads{0}, buffer_bytes{0}, shader_compiles{0}, program_links{0};
std::atomic<uint64_t> swaps{0};
double max_abs_error = 0;

const char *mode() {
    const char *value = std::getenv("THPU_RE_MODE");
    return value && *value ? value : "tile";
}

template<class T> T next_symbol(const char *name) {
    return reinterpret_cast<T>(dlsym(RTLD_NEXT,name));
}

void report() {
    const char *path = std::getenv("THPU_RE_REPORT");
    if(!path || !*path) return;
    std::lock_guard<std::mutex> lock(guard);
    std::ofstream out(path,std::ios::trunc);
    if(!out) return;
    uint64_t q[4]{};
    if(engine) for(unsigned i=0;i<4;++i) q[i]=otc_matrix_qmuls(engine,i);
    out << "{\n"
        << "  \"mode\": \"" << mode() << "\",\n"
        << "  \"matrix_uniform_calls\": " << matrices.load() << ",\n"
        << "  \"matrix_values\": " << values.load() << ",\n"
        << "  \"transform_failures\": " << failures.load() << ",\n"
        << "  \"bit_mismatches\": " << mismatches.load() << ",\n"
        << "  \"numeric_mismatches\": " << numeric_mismatches.load() << ",\n"
        << "  \"signed_zero_mismatches\": " << signed_zero_mismatches.load() << ",\n"
        << "  \"max_abs_error\": " << max_abs_error << ",\n"
        << "  \"tile_qmuls\": [" << q[0] << ", " << q[1] << ", " << q[2] << ", " << q[3] << "],\n"
        << "  \"nontrivial_products\": " << (engine?otc_matrix_products(engine):0) << ",\n"
        << "  \"draw_elements\": " << draw_elements.load() << ",\n"
        << "  \"draw_range_elements\": " << draw_range.load() << ",\n"
        << "  \"draw_arrays\": " << draw_arrays.load() << ",\n"
        << "  \"draw_elements_instanced\": " << draw_elements_instanced.load() << ",\n"
        << "  \"draw_arrays_instanced\": " << draw_arrays_instanced.load() << ",\n"
        << "  \"buffer_uploads\": " << buffer_uploads.load() << ",\n"
        << "  \"buffer_bytes\": " << buffer_bytes.load() << ",\n"
        << "  \"shader_compiles\": " << shader_compiles.load() << ",\n"
        << "  \"program_links\": " << program_links.load() << ",\n"
        << "  \"swaps\": " << swaps.load() << "\n}\n";
}

struct Lifetime {
    Lifetime() { engine=otc_matrix_create(); }
    ~Lifetime() { report(); if(engine) otc_matrix_destroy(engine); engine=nullptr; }
} lifetime;

void remember(void *proc,const char *name) {
    if(!std::strcmp(name,"glUniformMatrix4fv")) real_uniform4=reinterpret_cast<Uniform4>(proc);
    else if(!std::strcmp(name,"glDrawElements")) real_draw_elements=reinterpret_cast<DrawElements>(proc);
    else if(!std::strcmp(name,"glDrawRangeElements")) real_draw_range=reinterpret_cast<DrawRange>(proc);
    else if(!std::strcmp(name,"glDrawArrays")) real_draw_arrays=reinterpret_cast<DrawArrays>(proc);
    else if(!std::strcmp(name,"glDrawElementsInstanced")) real_draw_elements_instanced=reinterpret_cast<DrawElementsInstanced>(proc);
    else if(!std::strcmp(name,"glDrawArraysInstanced")) real_draw_arrays_instanced=reinterpret_cast<DrawArraysInstanced>(proc);
    else if(!std::strcmp(name,"glBufferData")) real_buffer_data=reinterpret_cast<BufferData>(proc);
    else if(!std::strcmp(name,"glCompileShader")) real_compile_shader=reinterpret_cast<CompileShader>(proc);
    else if(!std::strcmp(name,"glLinkProgram")) real_link_program=reinterpret_cast<LinkProgram>(proc);
}
}

extern "C" void glUniformMatrix4fv(GLint location,GLsizei count,GLboolean transpose,const float *input) {
    if(!real_uniform4) real_uniform4=next_symbol<Uniform4>("glUniformMatrix4fv");
    if(input && count>0) { ++matrices; values+=uint64_t(count)*16; }
    if(!real_uniform4 || !input || count<=0 || !engine || !std::strcmp(mode(),"native")) {
        if(real_uniform4) real_uniform4(location,count,transpose,input);
        return;
    }
    static const float basis[16]={1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    float *output=new float[size_t(count)*16];
    bool ok=true;
    {
        std::lock_guard<std::mutex> lock(guard);
        for(GLsizei n=0;n<count;++n) {
            int rc=otc_matrix_transform(engine,input+size_t(n)*16,basis,4,output+size_t(n)*16);
            if(rc) { ok=false; ++failures; break; }
            for(unsigned i=0;i<16;++i) {
                const float a=input[size_t(n)*16+i], b=output[size_t(n)*16+i];
                if(std::memcmp(&a,&b,sizeof(float))) {
                    ++mismatches;
                    if(a==b) ++signed_zero_mismatches;
                    else ++numeric_mismatches;
                }
                max_abs_error=std::max(max_abs_error,double(std::fabs(a-b)));
            }
        }
    }
    if(!ok) std::memcpy(output,input,size_t(count)*16*sizeof(float));
    if(!std::strcmp(mode(),"perturb") && count>0) output[12]+=0.035f;
    real_uniform4(location,count,transpose,output);
    delete[] output;
}

extern "C" void glDrawElements(GLenum a,GLsizei b,GLenum c,const void *d) {
    if(!real_draw_elements) real_draw_elements=next_symbol<DrawElements>("glDrawElements");
    ++draw_elements; real_draw_elements(a,b,c,d);
}
extern "C" void glDrawRangeElements(GLenum a,GLuint b,GLuint c,GLsizei d,GLenum e,const void *f) {
    if(!real_draw_range) real_draw_range=next_symbol<DrawRange>("glDrawRangeElements");
    ++draw_range; real_draw_range(a,b,c,d,e,f);
}
extern "C" void glDrawArrays(GLenum a,GLint b,GLsizei c) {
    if(!real_draw_arrays) real_draw_arrays=next_symbol<DrawArrays>("glDrawArrays");
    ++draw_arrays; real_draw_arrays(a,b,c);
}
extern "C" void glDrawElementsInstanced(GLenum a,GLsizei b,GLenum c,const void *d,GLsizei e) {
    if(!real_draw_elements_instanced) real_draw_elements_instanced=next_symbol<DrawElementsInstanced>("glDrawElementsInstanced");
    ++draw_elements_instanced; real_draw_elements_instanced(a,b,c,d,e);
}
extern "C" void glDrawArraysInstanced(GLenum a,GLint b,GLsizei c,GLsizei d) {
    if(!real_draw_arrays_instanced) real_draw_arrays_instanced=next_symbol<DrawArraysInstanced>("glDrawArraysInstanced");
    ++draw_arrays_instanced; real_draw_arrays_instanced(a,b,c,d);
}
extern "C" void glBufferData(GLenum a,GLsizeiptr b,const void *c,GLenum d) {
    if(!real_buffer_data) real_buffer_data=next_symbol<BufferData>("glBufferData");
    ++buffer_uploads; if(b>0) buffer_bytes+=uint64_t(b); real_buffer_data(a,b,c,d);
}
extern "C" void glCompileShader(GLuint a) {
    if(!real_compile_shader) real_compile_shader=next_symbol<CompileShader>("glCompileShader");
    ++shader_compiles; real_compile_shader(a);
}
extern "C" void glLinkProgram(GLuint a) {
    if(!real_link_program) real_link_program=next_symbol<LinkProgram>("glLinkProgram");
    ++program_links; real_link_program(a);
}

extern "C" void *SDL_GL_GetProcAddress(const char *name) {
    if(!real_get_proc) real_get_proc=next_symbol<GetProc>("SDL_GL_GetProcAddress");
    void *real=real_get_proc?real_get_proc(name):nullptr;
    remember(real,name);
    if(!std::strcmp(name,"glUniformMatrix4fv")) return reinterpret_cast<void*>(&glUniformMatrix4fv);
    if(!std::strcmp(name,"glDrawElements")) return reinterpret_cast<void*>(&glDrawElements);
    if(!std::strcmp(name,"glDrawRangeElements")) return reinterpret_cast<void*>(&glDrawRangeElements);
    if(!std::strcmp(name,"glDrawArrays")) return reinterpret_cast<void*>(&glDrawArrays);
    if(!std::strcmp(name,"glDrawElementsInstanced")) return reinterpret_cast<void*>(&glDrawElementsInstanced);
    if(!std::strcmp(name,"glDrawArraysInstanced")) return reinterpret_cast<void*>(&glDrawArraysInstanced);
    if(!std::strcmp(name,"glBufferData")) return reinterpret_cast<void*>(&glBufferData);
    if(!std::strcmp(name,"glCompileShader")) return reinterpret_cast<void*>(&glCompileShader);
    if(!std::strcmp(name,"glLinkProgram")) return reinterpret_cast<void*>(&glLinkProgram);
    return real;
}

extern "C" void SDL_GL_SwapWindow(void *window) {
    using Swap=void(*)(void*);
    static Swap real=next_symbol<Swap>("SDL_GL_SwapWindow");
    ++swaps;
    if((swaps.load()&63)==0) report();
    real(window);
}

extern "C" std::time_t time(std::time_t *result) {
    using Time=std::time_t(*)(std::time_t*);
    static Time real=next_symbol<Time>("time");
    const char *fixed=std::getenv("THPU_RE_FIXED_TIME");
    std::time_t value=fixed&&*fixed ? std::time_t(std::strtoll(fixed,nullptr,10)) : real(nullptr);
    if(result) *result=value;
    return value;
}

