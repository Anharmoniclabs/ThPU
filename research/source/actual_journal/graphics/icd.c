/* Experimental, process-scoped OpenCL ICD for the stock FFmpeg program_opencl path.
   Supports one compiled-in program and CL_R/CL_UNORM_INT8 images. No generic compiler. */
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_1_APIS
#include <CL/cl_icd.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include "green_source.h"

extern int thpu_filter_gray(const unsigned char *, unsigned char *, size_t, size_t);
static const cl_icd_dispatch table;
struct _cl_platform_id { const cl_icd_dispatch *dispatch; };
struct _cl_device_id { const cl_icd_dispatch *dispatch; };
static struct _cl_platform_id platform = {&table};
static struct _cl_device_id device = {&table};

/* This synchronous probe supports one device/context, queue type and completed
   event state. Immutable singleton handles stay valid for the process lifetime. */
struct _cl_context { const cl_icd_dispatch *dispatch; };
struct _cl_command_queue { const cl_icd_dispatch *dispatch; };
struct _cl_event { const cl_icd_dispatch *dispatch; };
static struct _cl_context context = {&table};
static struct _cl_command_queue queue = {&table};
static struct _cl_event complete = {&table};
struct _cl_mem {
    const cl_icd_dispatch *dispatch;
    atomic_int refs;
    size_t width, height;
    unsigned char bytes[];
};
struct _cl_program { const cl_icd_dispatch *dispatch; atomic_int refs; int known, built; };
struct _cl_kernel {
    const cl_icd_dispatch *dispatch;
    atomic_int refs;
    cl_mem src, dst;
    cl_uint index;
    int has_index;
};

static cl_int info(size_t size, const void *value, size_t cap, void *out, size_t *length) {
    if (length) *length = size;
    if (out && cap < size) return CL_INVALID_VALUE;
    if (out && size) memcpy(out, value, size);
    return CL_SUCCESS;
}
#define INFO(value) info(sizeof(value), &(value), cap, out, length)
#define TEXT(text) info(strlen(text)+1, (text), cap, out, length)
static void status(cl_int *code, cl_int value) { if (code) *code = value; }

cl_int clIcdGetPlatformIDsKHR(cl_uint entries, cl_platform_id *out, cl_uint *count) {
    if ((!entries && out) || (!count && !out)) return CL_INVALID_VALUE;
    if (count) *count = 1;
    if (out) *out = &platform;
    return CL_SUCCESS;
}
cl_int clGetPlatformInfo(cl_platform_id p, cl_platform_info key, size_t cap, void *out, size_t *length) {
    if (p != &platform) return CL_INVALID_PLATFORM;
    switch (key) {
    case CL_PLATFORM_NAME: return TEXT("AnharmonicLabs ThPU journal");
    case CL_PLATFORM_VENDOR: return TEXT("AnharmonicLabs");
    case CL_PLATFORM_VERSION: return TEXT("OpenCL 1.2 experimental one-kernel adapter");
    case CL_PLATFORM_PROFILE: return TEXT("EMBEDDED_PROFILE");
    case CL_PLATFORM_EXTENSIONS: return TEXT("cl_khr_icd");
    case CL_PLATFORM_ICD_SUFFIX_KHR: return TEXT("THPU");
    default: return CL_INVALID_VALUE;
    }
}
static cl_int devices(cl_platform_id p, cl_device_type type, cl_uint entries,
                      cl_device_id *out, cl_uint *count) {
    if (p != &platform) return CL_INVALID_PLATFORM;
    if ((!entries && out) || (!count && !out)) return CL_INVALID_VALUE;
    if (!(type & (CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_DEFAULT))) {
        if (count) *count = 0;
        return CL_DEVICE_NOT_FOUND;
    }
    if (out) *out = &device;
    if (count) *count = 1;
    return CL_SUCCESS;
}
static cl_int device_info(cl_device_id d, cl_device_info key, size_t cap, void *out, size_t *length) {
    if (d != &device) return CL_INVALID_DEVICE;
    const cl_device_type cpu = CL_DEVICE_TYPE_CPU;
    const cl_platform_id platform_id = &platform;
    const size_t max_side = 64;
    const cl_bool yes = CL_TRUE;
    switch (key) {
    case CL_DEVICE_TYPE: return INFO(cpu);
    case CL_DEVICE_NAME: return TEXT("ThPU Green CPU (one program)");
    case CL_DEVICE_VENDOR: return TEXT("AnharmonicLabs");
    case CL_DEVICE_PROFILE: return TEXT("EMBEDDED_PROFILE");
    case CL_DEVICE_VERSION: return TEXT("OpenCL 1.2 experimental subset");
    case CL_DRIVER_VERSION: return TEXT("0.1");
    case CL_DEVICE_EXTENSIONS: return TEXT("");
    case CL_DEVICE_AVAILABLE: case CL_DEVICE_IMAGE_SUPPORT: return INFO(yes);
    case CL_DEVICE_PLATFORM: return INFO(platform_id);
    case CL_DEVICE_IMAGE2D_MAX_WIDTH: case CL_DEVICE_IMAGE2D_MAX_HEIGHT: return INFO(max_side);
    default: return CL_INVALID_VALUE;
    }
}
static cl_context create_context(const cl_context_properties *props, cl_uint n,
        const cl_device_id *devices_in, void (*notify)(const char *, const void *, size_t, void *),
        void *user, cl_int *error) {
    (void)notify; (void)user;
    if (props && (props[0] != CL_CONTEXT_PLATFORM || props[1] != (intptr_t)&platform || props[2])) {
        status(error, CL_INVALID_PROPERTY); return NULL;
    }
    if (n != 1 || !devices_in || devices_in[0] != &device) { status(error, CL_INVALID_DEVICE); return NULL; }
    status(error, CL_SUCCESS); return &context;
}
static cl_int context_info(cl_context c, cl_context_info key, size_t cap, void *out, size_t *length) {
    if (c != &context) return CL_INVALID_CONTEXT;
    const cl_context_properties props[] = {CL_CONTEXT_PLATFORM, (intptr_t)&platform, 0};
    const cl_device_id d = &device;
    const cl_uint count = 1;
    switch (key) {
    case CL_CONTEXT_PROPERTIES: return INFO(props);
    case CL_CONTEXT_DEVICES: return INFO(d);
    case CL_CONTEXT_NUM_DEVICES: return INFO(count);
    default: return CL_INVALID_VALUE;
    }
}
static cl_int context_ok(cl_context c) { return c == &context ? CL_SUCCESS : CL_INVALID_CONTEXT; }
static cl_command_queue create_queue(cl_context c, cl_device_id d, cl_command_queue_properties flags,
                                      cl_int *error) {
    if (c != &context || d != &device || flags) { status(error, CL_INVALID_VALUE); return NULL; }
    status(error, CL_SUCCESS); return &queue;
}
static cl_int queue_ok(cl_command_queue q) { return q == &queue ? CL_SUCCESS : CL_INVALID_COMMAND_QUEUE; }
static cl_int formats(cl_context c, cl_mem_flags flags, cl_mem_object_type type, cl_uint n,
                      cl_image_format *out, cl_uint *count) {
    if (c != &context) return CL_INVALID_CONTEXT;
    if (type != CL_MEM_OBJECT_IMAGE2D || flags != CL_MEM_READ_WRITE) return CL_INVALID_VALUE;
    if ((!n && out) || (!count && !out)) return CL_INVALID_VALUE;
    if (count) *count = 1;
    if (out) *out = (cl_image_format){CL_R, CL_UNORM_INT8};
    return CL_SUCCESS;
}
static cl_mem create_image(cl_context c, cl_mem_flags flags, const cl_image_format *fmt,
                           const cl_image_desc *desc, void *ptr, cl_int *error) {
    if (c != &context || flags != CL_MEM_READ_WRITE || ptr || !fmt || !desc ||
        fmt->image_channel_order != CL_R || fmt->image_channel_data_type != CL_UNORM_INT8 ||
        desc->image_type != CL_MEM_OBJECT_IMAGE2D || desc->image_width != 64 || desc->image_height != 64 ||
        desc->image_row_pitch || desc->image_slice_pitch || desc->buffer) {
        status(error, CL_INVALID_IMAGE_FORMAT_DESCRIPTOR); return NULL;
    }
    cl_mem m = calloc(1, sizeof(*m) + desc->image_width * desc->image_height);
    if (!m) { status(error, CL_OUT_OF_HOST_MEMORY); return NULL; }
    m->dispatch = &table; atomic_init(&m->refs, 1); m->width = desc->image_width; m->height = desc->image_height;
    status(error, CL_SUCCESS); return m;
}
static cl_mem no_buffer(cl_context c, cl_mem_flags f, size_t size, void *p, cl_int *error) {
    (void)c; (void)f; (void)size; (void)p; status(error, CL_INVALID_OPERATION); return NULL;
}
static cl_int retain_mem(cl_mem m) {
    if (!m) return CL_INVALID_MEM_OBJECT;
    atomic_fetch_add(&m->refs, 1); return CL_SUCCESS;
}
static cl_int release_mem(cl_mem m) {
    if (!m) return CL_INVALID_MEM_OBJECT;
    if (atomic_fetch_sub(&m->refs, 1) == 1) free(m);
    return CL_SUCCESS;
}
static cl_int mem_info(cl_mem m, cl_mem_info key, size_t cap, void *out, size_t *length) {
    if (!m) return CL_INVALID_MEM_OBJECT;
    const cl_mem_object_type type = CL_MEM_OBJECT_IMAGE2D;
    return key == CL_MEM_TYPE ? INFO(type) : CL_INVALID_VALUE;
}
static cl_int image_info(cl_mem m, cl_image_info key, size_t cap, void *out, size_t *length) {
    if (!m) return CL_INVALID_MEM_OBJECT;
    if (key == CL_IMAGE_WIDTH) return INFO(m->width);
    if (key == CL_IMAGE_HEIGHT) return INFO(m->height);
    return CL_INVALID_VALUE;
}
static cl_int wait_events(cl_uint n, const cl_event *events) {
    if (!n || !events) return CL_INVALID_VALUE;
    for (cl_uint i=0; i<n; ++i) if (events[i] != &complete) return CL_INVALID_EVENT;
    return CL_SUCCESS;
}
static cl_int event_ok(cl_event e) { return e == &complete ? CL_SUCCESS : CL_INVALID_EVENT; }
static cl_int transfer(cl_command_queue q, cl_mem m, const size_t *origin, const size_t *region,
                       size_t pitch, size_t slice, void *ptr, int read, cl_uint n,
                       const cl_event *events, cl_event *event) {
    if (q != &queue || !m || !ptr || !origin || !region || slice || origin[2] || region[2] != 1)
        return CL_INVALID_VALUE;
    if ((n || events) && wait_events(n, events)) return CL_INVALID_EVENT_WAIT_LIST;
    if (origin[0] >= m->width || origin[1] >= m->height || !region[0] || !region[1] ||
        region[0] > m->width-origin[0] || region[1] > m->height-origin[1]) return CL_INVALID_VALUE;
    if (!pitch) pitch = region[0];
    if (pitch < region[0]) return CL_INVALID_VALUE;
    for (size_t row=0; row<region[1]; ++row) {
        unsigned char *image_row = m->bytes + (origin[1]+row)*m->width + origin[0];
        unsigned char *host_row = (unsigned char *)ptr + row*pitch;
        if (read) memcpy(host_row, image_row, region[0]);
        else memcpy(image_row, host_row, region[0]);
    }
    if (event) *event = &complete;
    return CL_SUCCESS;
}
static cl_int write_image(cl_command_queue q, cl_mem m, cl_bool blocking, const size_t *origin,
    const size_t *region, size_t pitch, size_t slice, const void *ptr, cl_uint n,
    const cl_event *events, cl_event *event) {
    (void)blocking; return transfer(q, m, origin, region, pitch, slice, (void *)ptr, 0, n, events, event);
}
static cl_int read_image(cl_command_queue q, cl_mem m, cl_bool blocking, const size_t *origin,
    const size_t *region, size_t pitch, size_t slice, void *ptr, cl_uint n,
    const cl_event *events, cl_event *event) {
    (void)blocking; return transfer(q, m, origin, region, pitch, slice, ptr, 1, n, events, event);
}

static int matches_source(const char *s, size_t n) {
    /* FFmpeg inserts a diagnostic #line marker before reading the user's file. */
    if (n >= 9 && !memcmp(s, "#line 1 \"", 9)) {
        const char *end = memchr(s, '\n', n);
        if (!end || end <= s + 9 || end[-1] != '"') return 0;
        size_t prefix = (size_t)(end+1-s); s += prefix; n -= prefix;
    }
    return n == sizeof(green_source) && !memcmp(s, green_source, n);
}
static cl_program create_program(cl_context c, cl_uint count, const char **sources,
                                  const size_t *lengths, cl_int *error) {
    if (c != &context || count != 1 || !sources || !sources[0]) { status(error, CL_INVALID_VALUE); return NULL; }
    cl_program p = calloc(1, sizeof(*p));
    if (!p) { status(error, CL_OUT_OF_HOST_MEMORY); return NULL; }
    p->dispatch = &table; atomic_init(&p->refs, 1);
    size_t len = lengths && lengths[0] ? lengths[0] : strlen(sources[0]);
    p->known = matches_source(sources[0], len);
    status(error, CL_SUCCESS); return p;
}
static cl_int build_program(cl_program p, cl_uint n, const cl_device_id *list, const char *options,
                            void (*notify)(cl_program, void *), void *user) {
    if (!p) return CL_INVALID_PROGRAM;
    if ((n && (n != 1 || !list || list[0] != &device)) || (!n && list)) return CL_INVALID_DEVICE;
    if (options && options[0]) return CL_INVALID_BUILD_OPTIONS;
    p->built = p->known;
    if (notify) notify(p, user);
    return p->built ? CL_SUCCESS : CL_BUILD_PROGRAM_FAILURE;
}
static cl_int build_info(cl_program p, cl_device_id d, cl_program_build_info key,
                          size_t cap, void *out, size_t *length) {
    if (!p || d != &device) return CL_INVALID_VALUE;
    cl_build_status result = p->built ? CL_BUILD_SUCCESS : CL_BUILD_ERROR;
    if (key == CL_PROGRAM_BUILD_STATUS) return INFO(result);
    if (key == CL_PROGRAM_BUILD_LOG)
        return TEXT(p->known ? "" : "ThPU rejects unknown source. Only the embedded Green kernel is implemented.");
    return CL_INVALID_VALUE;
}
static cl_int release_program(cl_program p) {
    if (!p) return CL_INVALID_PROGRAM;
    if (atomic_fetch_sub(&p->refs,1)==1) free(p);
    return CL_SUCCESS;
}
static cl_kernel create_kernel(cl_program p, const char *name, cl_int *error) {
    if (!p || !p->built) { status(error, CL_INVALID_PROGRAM_EXECUTABLE); return NULL; }
    if (!name || strcmp(name, "thpu_green")) { status(error, CL_INVALID_KERNEL_NAME); return NULL; }
    cl_kernel k = calloc(1, sizeof(*k));
    if (!k) { status(error, CL_OUT_OF_HOST_MEMORY); return NULL; }
    k->dispatch = &table; atomic_init(&k->refs, 1); status(error, CL_SUCCESS); return k;
}
static cl_int release_kernel(cl_kernel k) {
    if (!k) return CL_INVALID_KERNEL;
    if (atomic_fetch_sub(&k->refs,1)==1) free(k);
    return CL_SUCCESS;
}
static cl_int set_arg(cl_kernel k, cl_uint i, size_t size, const void *ptr) {
    if (!k) return CL_INVALID_KERNEL;
    if (!ptr) return CL_INVALID_ARG_VALUE;
    if (i == 1) {
        if (size != sizeof(k->index)) return CL_INVALID_ARG_SIZE;
        memcpy(&k->index, ptr, size); k->has_index = 1;
    } else if (i == 0 || i == 2) {
        if (size != sizeof(cl_mem)) return CL_INVALID_ARG_SIZE;
        memcpy(i == 0 ? &k->dst : &k->src, ptr, size);
    } else return CL_INVALID_ARG_INDEX;
    return CL_SUCCESS;
}
static void trace(cl_kernel k, const size_t *work, int result) {
    const char *path = getenv("THPU_ICD_TRACE");
    FILE *f = path ? fopen(path, "a") : NULL;
    if (!f) return;
    fprintf(f, "{\"api\":\"clEnqueueNDRangeKernel\",\"kernel\":\"thpu_green\","
               "\"index\":%u,\"global\":[%zu,%zu],\"status\":%d}\n", k->index, work[0], work[1], result);
    fclose(f);
}
static cl_int dispatch(cl_command_queue q, cl_kernel k, cl_uint dim, const size_t *offset,
                       const size_t *work, const size_t *local, cl_uint n,
                       const cl_event *events, cl_event *event) {
    if (q != &queue || !k || !work || local || offset || dim != 2) return CL_INVALID_VALUE;
    if ((n || events) && wait_events(n, events)) return CL_INVALID_EVENT_WAIT_LIST;
    if (!k->src || !k->dst || !k->has_index) return CL_INVALID_KERNEL_ARGS;
    if (k->src == k->dst || work[0] != k->src->width || work[1] != k->src->height ||
        work[0] != k->dst->width || work[1] != k->dst->height) return CL_INVALID_WORK_GROUP_SIZE;
    int err = thpu_filter_gray(k->src->bytes, k->dst->bytes, work[0], work[1]);
    cl_int result = err == 0 ? CL_SUCCESS : err == -1 ? CL_OUT_OF_HOST_MEMORY : CL_INVALID_VALUE;
    trace(k, work, result);
    if (result == CL_SUCCESS && event) *event = &complete;
    return result;
}

void *clGetExtensionFunctionAddress(const char *name) {
    if (name && !strcmp(name, "clIcdGetPlatformIDsKHR")) return (void *)clIcdGetPlatformIDsKHR;
    if (name && !strcmp(name, "clGetPlatformInfo")) return (void *)clGetPlatformInfo;
    return NULL;
}
static void *extension(cl_platform_id p, const char *name) {
    return p == &platform ? clGetExtensionFunctionAddress(name) : NULL;
}
static const cl_icd_dispatch table = {
    .clGetPlatformIDs = clIcdGetPlatformIDsKHR, .clGetPlatformInfo = clGetPlatformInfo,
    .clGetDeviceIDs = devices, .clGetDeviceInfo = device_info,
    .clCreateContext = create_context, .clGetContextInfo = context_info,
    .clRetainContext = context_ok, .clReleaseContext = context_ok,
    .clCreateCommandQueue = create_queue, .clRetainCommandQueue = queue_ok,
    .clReleaseCommandQueue = queue_ok, .clFlush = queue_ok, .clFinish = queue_ok,
    .clGetSupportedImageFormats = formats, .clCreateImage = create_image,
    .clCreateBuffer = no_buffer,
    .clRetainMemObject = retain_mem, .clReleaseMemObject = release_mem,
    .clGetMemObjectInfo = mem_info, .clGetImageInfo = image_info,
    .clEnqueueWriteImage = write_image, .clEnqueueReadImage = read_image,
    .clRetainEvent = event_ok, .clReleaseEvent = event_ok, .clWaitForEvents = wait_events,
    .clCreateProgramWithSource = create_program, .clBuildProgram = build_program,
    .clGetProgramBuildInfo = build_info, .clReleaseProgram = release_program,
    .clCreateKernel = create_kernel, .clReleaseKernel = release_kernel,
    .clSetKernelArg = set_arg, .clEnqueueNDRangeKernel = dispatch,
    .clGetExtensionFunctionAddress = clGetExtensionFunctionAddress,
    .clGetExtensionFunctionAddressForPlatform = extension,
};
