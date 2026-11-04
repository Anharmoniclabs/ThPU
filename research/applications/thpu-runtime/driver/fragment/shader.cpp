// Lower one real llvmpipe fragment instruction family to the ThPU functional ISA.
#include "llvm20.h"
#include "fabric.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace {
std::atomic<uint64_t> ir_sites{0}, calls[4]{}, completions[4]{};
bool perturb() {
    static const bool active=[]{
        const char* v=std::getenv("THPU_FS_PERTURB");
        return v && std::strcmp(v,"1")==0;
    }();
    return active;
}
struct ThreadFabric {
    void* handle = thpu_fabric_create();
    uint64_t lanes[4]{}, issued[4]{}, previous[4]{};
    unsigned pending = 0;

    void flush() {
        for (unsigned i=0;i<4;++i) {
            const uint64_t total=thpu_fabric_completed(handle,i);
            const uint64_t retired=total-previous[i];
            if (retired!=issued[i]) std::abort();
            calls[i].fetch_add(lanes[i], std::memory_order_relaxed);
            completions[i].fetch_add(retired, std::memory_order_relaxed);
            lanes[i]=issued[i]=0;
            previous[i]=total;
        }
        pending=0;
    }
    ~ThreadFabric() { flush(); thpu_fabric_destroy(handle); }
};
thread_local ThreadFabric fabric;

__attribute__((destructor)) void report() {
    const char* path=std::getenv("THPU_FS_REPORT");
    if (!path || !ir_sites.load()) return; // Ignore X11 capture helper processes.
    if (FILE* f=std::fopen(path,"w")) {
        std::fprintf(f,"{\"lowered_fragment_ir_sites\":%llu,\"perturb\":%s,\"lane_calls\":[",
                     (unsigned long long)ir_sites.load(),perturb()?"true":"false");
        for (unsigned t=0;t<4;++t)
            std::fprintf(f,"%s%llu",t?",":"",(unsigned long long)calls[t].load());
        std::fputs("],\"tile_qmuls\":[",f);
        for (unsigned t=0;t<4;++t)
            std::fprintf(f,"%s%llu",t?",":"",(unsigned long long)completions[t].load());
        std::fputs("]}\n",f); std::fclose(f);
    }
}

bool uniform_255(Ref value, unsigned width) {
    if (!LLVMIsAConstant(value)) return false;
    for (unsigned i=0;i<width;++i) {
        Ref lane=LLVMGetAggregateElement(value,i);
        int lossy=0;
        if (!lane || !LLVMIsAConstantFP(lane) || LLVMConstRealGetDouble(lane,&lossy)!=255.0)
            return false;
    }
    return true;
}
}

extern "C" float thpu_fs_mul255(float value,unsigned lane) {
    const unsigned tile=lane%4;
    if (++fabric.pending==4096) fabric.flush();
    ++fabric.lanes[tile];

    uint32_t bits;
    std::memcpy(&bits,&value,sizeof(bits));
    unsigned digits=bits&0x7fffffu;
    const unsigned field=(bits>>23)&255;
    if (field==255) return value+value; // Preserve infinity / quiet NaN.
    if (field) digits|=0x800000;
    if (!digits) return value;          // Preserve signed zero.
    const int exponent=field ? int(field)-150 : -149;
    const int gain=perturb() ? 239 : 255;

    // Split the binary32 significand into 7-bit limbs. For each nonzero limb
    // d, QMUL(d<<8,gain<<7) returns d*gain exactly (maximum 127*255=32385).
    // The <=32-bit integer result fits exactly in double before final rounding.
    tgpu_wire_inputs in[4]{};
    tgpu_wire_outputs out[4];
    unsigned shifts[4], count=0;
    for (unsigned shift=0;digits;digits>>=7,shift+=7) {
        if (!(digits&127)) continue;
        in[count].valid=1; in[count].instruction=3u<<26;
        in[count].a=int16_t((digits&127)<<8); in[count].b=int16_t(gain<<7);
        shifts[count++]=shift;
    }
    if (thpu_fabric_batch(fabric.handle,tile,in,out,count)) std::abort();
    uint64_t product=0;
    for (unsigned i=0;i<count;++i) {
        if (!out[i].out_valid || out[i].illegal || out[i].saturation || out[i].result<0)
            std::abort();
        product+=uint64_t(out[i].result)<<shifts[i];
    }
    fabric.issued[tile]+=count;
    const float magnitude=static_cast<float>(std::ldexp(double(product),exponent));
    return bits>>31 ? -magnitude : magnitude;
}

extern "C" Ref LLVMBuildFMul(Ref builder,Ref a,Ref b,const char* name) {
    using BuildFMul=Ref(*)(Ref,Ref,Ref,const char*);
    static const auto ordinary=reinterpret_cast<BuildFMul>(dlvsym(RTLD_NEXT,"LLVMBuildFMul","LLVM_20.1"));
    if (!ordinary) std::abort();
    // Compiled shaders contain an experiment-specific external symbol. Only
    // rewrite if the process explicitly disables the persistent shader cache.
    static const bool enabled=[]{
        const char* v=std::getenv("MESA_SHADER_CACHE_DISABLE");
        return v && std::strcmp(v,"true")==0;
    }();
    if (!enabled) return ordinary(builder,a,b,name);
    Ref fn=LLVMGetBasicBlockParent(LLVMGetInsertBlock(builder));
    size_t size=0;
    const char* label=LLVMGetValueName2(fn,&size);
    Ref vector=LLVMTypeOf(a);
    if (!label || size<11 || std::strncmp(label,"fs_variant_",11)!=0 || LLVMGetTypeKind(vector)!=13)
        return ordinary(builder,a,b,name);

    const unsigned width=LLVMGetVectorSize(vector);
    Ref f32=LLVMGetElementType(vector);
    if (LLVMGetTypeKind(f32)!=2 || !width || width>32) return ordinary(builder,a,b,name);
    Ref value;
    if (uniform_255(b,width)) value=a;
    else if (uniform_255(a,width)) value=b;
    else return ordinary(builder,a,b,name);

    static const bool registered=[]{
        LLVMAddSymbol("thpu_fs_mul255",reinterpret_cast<void*>(&thpu_fs_mul255));
        return true;
    }();
    (void)registered;
    Ref module=LLVMGetGlobalParent(fn);
    Ref i32=LLVMInt32TypeInContext(LLVMGetModuleContext(module));
    Ref params[]={f32,i32};
    Ref signature=LLVMFunctionType(f32,params,2,0);
    Ref target=LLVMGetNamedFunction(module,"thpu_fs_mul255");
    if (!target) target=LLVMAddFunction(module,"thpu_fs_mul255",signature);

    Ref result=LLVMGetUndef(vector),ones[32];
    for (unsigned lane=0;lane<width;++lane) {
        Ref index=LLVMConstInt(i32,lane,0);
        Ref args[]={LLVMBuildExtractElement(builder,value,index,""),index};
        Ref product=LLVMBuildCall2(builder,signature,target,args,2,"thpu_gain");
        result=LLVMBuildInsertElement(builder,result,product,index,"");
        ones[lane]=LLVMConstReal(f32,1.0);
    }
    ++ir_sites;
    // Preserve FMul instruction kind so the caller may set LLVM math flags.
    return ordinary(builder,result,LLVMConstVector(ones,width),name);
}
