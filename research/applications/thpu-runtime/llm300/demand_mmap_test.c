#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
int main(void) {
    char name[]="/tmp/thpu-demand-XXXXXX.gguf";
    int fd=mkstemps(name,5); assert(fd>=0);
    const size_t length=4*1024*1024;
    assert(!ftruncate(fd,length));
    assert(pwrite(fd,"thpu",4,0)==4 && pwrite(fd,"Z",1,length-1)==1);
    for(int variant=0;variant<2;variant++) {
        char *p=variant?mmap64(NULL,length,PROT_READ,MAP_PRIVATE|MAP_POPULATE,fd,0):
                        mmap(NULL,length,PROT_READ,MAP_PRIVATE|MAP_POPULATE,fd,0);
        assert(p!=MAP_FAILED && !memcmp(p,"thpu",4) && p[length-1]=='Z');
        assert(!posix_madvise(p,length,POSIX_MADV_WILLNEED));
        assert(!madvise(p,length,MADV_NORMAL));
        assert(madvise(p,length,999)==-1 && errno==EINVAL);
        assert(!munmap(p,length));
        assert(posix_madvise(p,length,POSIX_MADV_WILLNEED)!=0);
    }
    close(fd); assert(!unlink(name));
    puts("Demand paging: mmap/mmap64 bytes preserved; other advice/errors and unmap preserved");
}
