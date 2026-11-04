// C ABI used only with the pinned and hash-checked TinyStories 260K assets.
#include <stdint.h>
// Upstream uses narrow paths. Its pinned assets can be extracted anywhere
// by the Windows user, including directories with non-ASCII names.
#ifdef _WIN32
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <io.h>
static wchar_t* wide_path(const char* path) {
    int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (!n) return NULL;
    wchar_t *result = malloc((size_t)n*sizeof(*result));
    if (!result) return NULL;
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, result, n)) {
        free(result); return NULL;
    }
    return result;
}
static FILE* tiny_fopen(const char *name, const char *mode) {
    wchar_t *path = wide_path(name), *access = wide_path(mode);
    FILE *f = (path && access) ? _wfopen(path,access) : NULL;
    free(path); free(access); return f;
}
static int tiny_open_fd(const char *name, int flags) {
    wchar_t *path = wide_path(name);
    int fd = path ? _wopen(path, flags | _O_BINARY) : -1;
    free(path); return fd;
}
#define fopen tiny_fopen
#define open tiny_open_fd
#endif
#define TESTING
#define THPU_DENSE
#include "../vendor/run.c"

#if defined(_WIN32)
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
extern void* dense_create(int, int, int);
extern void dense_destroy(void*);
extern void dense_activate(void*);
extern uint64_t dense_count(void*, unsigned);
typedef struct { Transformer t; Tokenizer tok; void *dense; int next_pos; } Engine;

API void* tiny_open(char *weights, char *tokenizer, int mode, int bits, int attention) {
    if (!weights || !tokenizer || mode < 0 || mode > 4 || (bits != 8 && bits != 14)) return NULL;
    Engine *e = calloc(1,sizeof(Engine));
    if (!e) return NULL;
    e->dense = dense_create(mode, bits, attention);
    if (!e->dense) { free(e); return NULL; }
    build_transformer(&e->t,weights);
    build_tokenizer(&e->tok, tokenizer, e->t.config.vocab_size);
    return e;
}
API void tiny_close(void *handle) {
    Engine *e = handle;
    if (e) { free_tokenizer(&e->tok); free_transformer(&e->t); dense_destroy(e->dense); free(e); }
}
API int tiny_encode(void *handle, char *prompt, int *out, size_t capacity) {
    Engine *e = handle;
    if (!e || !prompt || !out || capacity < strlen(prompt)+3) return -1;
    int count=0;
    encode(&e->tok,prompt,1,0,out,&count);
    return count;
}
API const char* tiny_piece(void *handle, int previous, int token) {
    Engine *e = handle;
    if (!e || token < 0 || token >= e->tok.vocab_size) return NULL;
    return decode(&e->tok,previous,token);
}
API const float* tiny_step(void *handle, int token) {
    Engine *e = handle;
    if (!e || token < 0 || token >= e->tok.vocab_size || e->next_pos >= e->t.config.seq_len)
        return NULL;
    dense_activate(e->dense);
    float *result = forward(&e->t,token,e->next_pos++);
    dense_activate(NULL);
    return result;
}
API uint64_t tiny_counter(void *handle, unsigned id) {
    return handle ? dense_count(((Engine*)handle)->dense,id) : 0;
}
