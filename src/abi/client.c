#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
// Linux x86-64 ABI for the six library operations used below.
static void *library(char *path){
    void *lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);
    if(!lib){fprintf(stderr,"%s\n",dlerror());exit(2);}return lib;
}
static void *symbol(void *lib,const char *name){
    void *p=dlsym(lib,name);if(!p){fprintf(stderr,"%s\n",dlerror());exit(2);}return p;
}
#define CHECK(call) do{int rc=(call);if(rc){fprintf(stderr,"%s: status %d\n",#call,rc);return 3;}}while(0)
int main(int argc,char **argv){
    if(argc!=6)return 2;
    int n=atoi(argv[3]);if(n<=0 || n>10000000)return 2;
    size_t bytes=(size_t)n*sizeof(float);
    float *x=malloc(bytes),*y=malloc(bytes); if(!x||!y)return 2;
    FILE *file=fopen(argv[4],"rb");
    if(!file||fread(x,1,bytes,file)!=bytes||fread(y,1,bytes,file)!=bytes)return 2;
    fclose(file);
    void *rt=library(argv[1]),*bl=library(argv[2]),*dx=NULL,*dy=NULL,*handle=NULL;
    int (*alloc)(void**,size_t)=symbol(rt,"cudaMalloc");
    int (*copy)(void*,const void*,size_t,int)=symbol(rt,"cudaMemcpy");
    int (*release)(void*)=symbol(rt,"cudaFree");
    int (*create)(void**)=symbol(bl,"cublasCreate_v2");
    int (*destroy)(void*)=symbol(bl,"cublasDestroy_v2");
    int (*axpy)(void*,int,const float*,const float*,int,float*,int)=symbol(bl,"cublasSaxpy_v2");
    float alpha=0.375f;
    CHECK(create(&handle));CHECK(alloc(&dx,bytes));CHECK(alloc(&dy,bytes));
    CHECK(copy(dx,x,bytes,1));CHECK(copy(dy,y,bytes,1));
    CHECK(axpy(handle,n,&alpha,dx,1,dy,1));
    CHECK(copy(y,dy,bytes,2));CHECK(release(dx));CHECK(release(dy));CHECK(destroy(handle));
    file=fopen(argv[5],"wb");if(!file||fwrite(y,1,bytes,file)!=bytes)return 2;
    fclose(file);free(x);free(y);return 0;
}
