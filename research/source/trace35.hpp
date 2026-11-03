#pragma once
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
// Sample head zero in block zero at every position. The p argument is the actual RoPE position.
static inline void capture_row(const char *name, int head, int p, const char *side, const void *data, int dim) {
    if (head || (strcmp(name,"Qcur-0") && strcmp(name,"Kcur-0"))) return;
    const char *step = getenv("TRACE_STEP");
    if (!step) return;
    std::string path = std::string(name)+"_"+step+"_"+std::to_string(p)+"_"+side+".f32";
    FILE *f=fopen(path.c_str(),"wb");
    if (!f || fwrite(data,4,dim,f)!=size_t(dim) || fclose(f)) abort();
}
