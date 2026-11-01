#include <stdlib.h>
#include <string.h>
extern void warp_axpy(int,const float*,const float*,float*);
int cudaMalloc(void **p,size_t n){*p=malloc(n);return *p?0:2;}
int cudaFree(void *p){free(p);return 0;}
int cudaMemcpy(void *d,const void *s,size_t n,int kind){
    if(kind!=1&&kind!=2)return 1;
    memcpy(d,s,n);return 0;
}
int cublasCreate_v2(void **h){*h=malloc(1);return *h?0:3;}
int cublasDestroy_v2(void *h){free(h);return 0;}
int cublasSaxpy_v2(void *h,int n,const float *a,const float *x,int ix,float *y,int iy){
    if(!h||!a||!x||!y||n<0||ix!=1||iy!=1)return 7;
    warp_axpy(n,a,x,y);return 0;
}
