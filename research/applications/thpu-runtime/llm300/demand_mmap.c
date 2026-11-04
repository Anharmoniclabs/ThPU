/* Process-local GGUF demand paging. Preserve mapping semantics and skip only eager-read hints. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

struct mapping { uintptr_t begin; size_t length; };
static struct mapping ranges[128];
static unsigned count;
static pthread_mutex_t mutex=PTHREAD_MUTEX_INITIALIZER;
static int is_gguf(int fd) {
    if(fd<0) return 0;
    char name[64],path[4096];
    snprintf(name,sizeof name,"/proc/self/fd/%d",fd);
    ssize_t size=readlink(name,path,sizeof path-1);
    if(size<5) return 0;
    path[size]=0;
    return !strcmp(path+size-5,".gguf");
}
static void record(void *address,size_t length,int gguf) {
    if(!gguf || address==MAP_FAILED) return;
    pthread_mutex_lock(&mutex);
    if(count<128) ranges[count++]=(struct mapping){(uintptr_t)address,length};
    pthread_mutex_unlock(&mutex);
    if(getenv("THPU_DEMAND_TRACE")) fprintf(stderr,"THPU_DEMAND_MAP bytes=%zu\n",length);
}
static int in_gguf(void *address,size_t length) {
    uintptr_t begin=(uintptr_t)address; int found=0;
    pthread_mutex_lock(&mutex);
    for(unsigned i=0;i<count;i++)
        if(begin>=ranges[i].begin && begin-ranges[i].begin<=ranges[i].length &&
           length<=ranges[i].length-(begin-ranges[i].begin)) { found=1; break; }
    pthread_mutex_unlock(&mutex);
    return found;
}
void *mmap(void *address,size_t length,int protection,int flags,int fd,off_t offset) {
    void *(*next)(void *,size_t,int,int,int,off_t)=dlsym(RTLD_NEXT,"mmap");
    if(!next) { errno=ENOSYS; return MAP_FAILED; }
    int gguf=is_gguf(fd);
    void *result=next(address,length,protection,gguf?flags&~MAP_POPULATE:flags,fd,offset);
    record(result,length,gguf); return result;
}
void *mmap64(void *address,size_t length,int protection,int flags,int fd,off64_t offset) {
    void *(*next)(void *,size_t,int,int,int,off64_t)=dlsym(RTLD_NEXT,"mmap64");
    if(!next) { errno=ENOSYS; return MAP_FAILED; }
    int gguf=is_gguf(fd);
    void *result=next(address,length,protection,gguf?flags&~MAP_POPULATE:flags,fd,offset);
    record(result,length,gguf); return result;
}
int posix_madvise(void *address,size_t length,int advice) {
    if(advice==POSIX_MADV_WILLNEED && in_gguf(address,length)) return 0;
    int (*next)(void *,size_t,int)=dlsym(RTLD_NEXT,"posix_madvise");
    return next?next(address,length,advice):ENOSYS;
}
int madvise(void *address,size_t length,int advice) {
    if(advice==MADV_WILLNEED && in_gguf(address,length)) return 0;
    int (*next)(void *,size_t,int)=dlsym(RTLD_NEXT,"madvise");
    if(!next) { errno=ENOSYS; return -1; }
    return next(address,length,advice);
}
int munmap(void *address,size_t length) {
    int (*next)(void *,size_t)=dlsym(RTLD_NEXT,"munmap");
    if(!next) { errno=ENOSYS; return -1; }
    int result=next(address,length);
    if(result) return result;
    uintptr_t begin=(uintptr_t)address,end=begin+length;
    pthread_mutex_lock(&mutex);
    for(unsigned i=0;i<count;) {
        uintptr_t lo=ranges[i].begin,hi=lo+ranges[i].length;
        if(end<=lo || begin>=hi) { i++; continue; }
        if(begin<=lo && end>=hi) { ranges[i]=ranges[--count]; continue; }
        if(begin<=lo) ranges[i]=(struct mapping){end,hi-end};
        else if(end>=hi) ranges[i].length=begin-lo;
        else {
            ranges[i].length=begin-lo;
            if(count<128) ranges[count++]=(struct mapping){end,hi-end};
        }
        i++;
    }
    pthread_mutex_unlock(&mutex);
    return result;
}
