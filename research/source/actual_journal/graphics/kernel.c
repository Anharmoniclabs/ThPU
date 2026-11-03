/* Specialization of the checked 64x64 OpenCL Green filter.
 * Every arm applies 0.5*(0.5 I + L)^(-1) to exactly the same image. */
#include <errno.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Stable FFTW3 double complex interface. The runtime library suffices. */
typedef double fftw_complex[2];
typedef struct fftw_plan_s *fftw_plan;
extern fftw_plan fftw_plan_dft_2d(int, int, fftw_complex *, fftw_complex *, int, unsigned);
extern void fftw_execute(const fftw_plan);
extern void fftw_destroy_plan(fftw_plan);

enum { SIDE=64, N=SIDE*SIDE, FFT_ESTIMATE=64 };
static double multiplier(int y, int x) {
    const double pi = acos(-1.0);
    double a = sin(pi*y/SIDE), b = sin(pi*x/SIDE);
    return 0.5 / (0.5 + 4.0*(a*a + b*b));
}
static unsigned char pixel(double value) {
    return (unsigned char)fmin(255.0,fmax(0.0,nearbyint(value)));
}
static long virtual_kib(void) {
    FILE *f = fopen("/proc/self/status", "r");
    char line[256];
    long result = -1;
    if (!f) return result;
    while (fgets(line,sizeof(line),f))
        if (sscanf(line,"VmSize: %ld",&result)==1) break;
    fclose(f);
    return result;
}

int thpu_filter_gray(const unsigned char *src, unsigned char *dst, size_t width, size_t height) {
    const char *mode = getenv("THPU_GREEN_MODE");
    if (!mode) mode="fft";
    if (!src || !dst || width!=SIDE || height!=SIDE ||
        (strcmp(mode,"fft") && strcmp(mode,"dense") && strcmp(mode,"streamed"))) return -2;
    int fft=!strcmp(mode,"fft"), dense=!strcmp(mode,"dense");
    fprintf(stderr,"THPU_GREEN_EXEC mode=%s start_vm_kib=%ld\n",mode,virtual_kib());
    fftw_complex *z = calloc(N,sizeof(*z));
    double *matrix=NULL;
    fftw_plan forward=NULL, inverse=NULL;
    int rc=-1;
    if (!z) goto done;
    inverse=fftw_plan_dft_2d(SIDE,SIDE,z,z,+1,FFT_ESTIMATE);
    if (!inverse) goto done;
    if (fft) {
        forward=fftw_plan_dft_2d(SIDE,SIDE,z,z,-1,FFT_ESTIMATE);
        if (!forward) goto done;
        for (int i=0;i<N;++i) z[i][0]=src[i];
        fftw_execute(forward);
    }
    for (int i=0;i<N;++i) {
        double a=multiplier(i/SIDE,i%SIDE);
        if (fft) { z[i][0]*=a; z[i][1]*=a; }
        else { z[i][0]=a; z[i][1]=0.0; }
    }
    fftw_execute(inverse);
    if (fft) {
        for (int i=0;i<N;++i) dst[i]=pixel(z[i][0]/N);
    } else {
        for (int i=0;i<N;++i) z[i][0]/=N;
        if (dense) {
            matrix=malloc((size_t)N*N*sizeof(*matrix));
            if (!matrix) {
                fprintf(stderr,"THPU_GREEN_ALLOC_DENIED bytes=%zu errno=%d\n",(size_t)N*N*sizeof(*matrix),errno);
                goto done;
            }
        }
        for (int i=0;i<N;++i) {
            double sum=0.0;
            for (int j=0;j<N;++j) {
                int dy=(i/SIDE-j/SIDE+SIDE)%SIDE, dx=(i%SIDE-j%SIDE+SIDE)%SIDE;
                double w=z[dy*SIDE+dx][0];
                if (dense) matrix[(size_t)i*N+j]=w;
                else sum+=w*src[j];
            }
            if (!dense) dst[i]=pixel(sum);
        }
        if (dense) for (int i=0;i<N;++i) {
            double sum=0.0;
            for (int j=0;j<N;++j) sum+=matrix[(size_t)i*N+j]*src[j];
            dst[i]=pixel(sum);
        }
    }
    rc=0;
done:
    if (forward) fftw_destroy_plan(forward);
    if (inverse) fftw_destroy_plan(inverse);
    free(matrix); free(z);
    fprintf(stderr,"THPU_GREEN_EXEC mode=%s status=%d\n",mode,rc);
    return rc;
}
