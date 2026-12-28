/* A CUDA driver for machines without one. Device memory is host memory and work runs
 * as soon as it is queued. It exists to exercise the real binding, reload and serving
 * paths end to end; it says nothing about how kernels behave on a GPU.
 *
 * Graph capture is real enough to test replay checking: while a stream captures,
 * launches are recorded instead of run. Plugins built against this driver launch
 * through cuLaunchKernel, with a "function" that is a host function pointer.
 *
 * Every allocation is logged to stderr when FAKE_CUDA_LOG is set. */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int CUresult;
typedef void (*host_kernel)(void **params);

enum { OK = 0, INVALID_VALUE = 1, OUT_OF_MEMORY = 2, NOT_INITIALIZED = 3, NOT_FOUND = 500 };
enum { MAX_PARAMS = 8, MAX_NODES = 4096 };

struct node { host_kernel fn; uint64_t params[MAX_PARAMS]; };
struct graph { int len; struct node nodes[MAX_NODES]; };

static int initialized, context, stream, module_tag;
static struct graph *capturing;

static void run(const struct node *n) {
  void *params[MAX_PARAMS];
  for (int i = 0; i < MAX_PARAMS; i++) params[i] = (void *)&n->params[i];
  n->fn(params);
}

CUresult cuInit(unsigned flags) { initialized = 1; return flags ? INVALID_VALUE : OK; }
CUresult cuDeviceGet(int *dev, int ordinal) {
  if (!initialized) return NOT_INITIALIZED;
  if (ordinal < 0 || ordinal > 7) return INVALID_VALUE;
  *dev = ordinal;
  return OK;
}
CUresult cuDevicePrimaryCtxRetain(void **ctx, int dev) { (void)dev; *ctx = &context; return OK; }
CUresult cuCtxCreate_v2(void **ctx, unsigned flags, int dev) { (void)flags; (void)dev; *ctx = &context; return OK; }
CUresult cuCtxSetCurrent(void *ctx) { return ctx == &context ? OK : INVALID_VALUE; }

CUresult cuMemAlloc_v2(uint64_t *ptr, size_t bytes) {
  void *p = NULL;
  if (bytes == 0) return INVALID_VALUE;
  if (posix_memalign(&p, 256, bytes)) return OUT_OF_MEMORY;
  if (getenv("FAKE_CUDA_LOG")) fprintf(stderr, "fake_cuda: alloc %zu\n", bytes);
  *ptr = (uint64_t)(uintptr_t)p;
  return OK;
}
CUresult cuMemcpyHtoDAsync_v2(uint64_t dst, const void *src, size_t n, void *s) {
  if (s != &stream || capturing) return INVALID_VALUE;
  memcpy((void *)(uintptr_t)dst, src, n);
  return OK;
}
CUresult cuMemcpyDtoH_v2(void *dst, uint64_t src, size_t n) { memcpy(dst, (void *)(uintptr_t)src, n); return OK; }
CUresult cuMemsetD8_v2(uint64_t dst, unsigned char v, size_t n) { memset((void *)(uintptr_t)dst, v, n); return OK; }

/* The only module is an image that starts with FAKE. Its one function, "store", writes
 * its second parameter to the address in its first. */
static void store(void **params) { *(uint64_t *)*(void **)params[0] = *(uint64_t *)params[1]; }
CUresult cuModuleLoadData(void **mod, const void *image) {
  if (memcmp(image, "FAKE", 4)) return INVALID_VALUE;
  *mod = &module_tag;
  return OK;
}
CUresult cuModuleGetFunction(void **fn, void *mod, const char *name) {
  (void)mod;
  if (strcmp(name, "store")) return NOT_FOUND;
  *fn = (void *)(uintptr_t)store;
  return OK;
}
CUresult cuModuleUnload(void *mod) { return mod ? OK : INVALID_VALUE; }

CUresult cuLaunchKernel(void *fn, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                        unsigned shared, void *s, void **params, void **extra) {
  (void)shared;
  if (s != &stream || extra || !gx || !gy || !gz || !bx || !by || !bz) return INVALID_VALUE;
  struct node n = {.fn = (host_kernel)(uintptr_t)fn};
  /* Fake kernels take at most two 8-byte parameters. */
  for (int i = 0; i < 2; i++) memcpy(&n.params[i], params[i], 8);
  if (!capturing) { run(&n); return OK; }
  if (capturing->len == MAX_NODES) return OUT_OF_MEMORY;
  capturing->nodes[capturing->len++] = n;
  return OK;
}

CUresult cuStreamCreate(void **s, unsigned flags) { (void)flags; *s = &stream; return OK; }
CUresult cuStreamSynchronize(void *s) { return s == &stream && !capturing ? OK : INVALID_VALUE; }
CUresult cuStreamBeginCapture_v2(void *s, int mode) {
  if (s != &stream || capturing || mode < 0 || mode > 2) return INVALID_VALUE;
  capturing = calloc(1, sizeof *capturing);
  return capturing ? OK : OUT_OF_MEMORY;
}
CUresult cuStreamEndCapture(void *s, void **graph) {
  if (s != &stream || !capturing) return INVALID_VALUE;
  *graph = capturing;
  capturing = NULL;
  return OK;
}
CUresult cuGraphInstantiateWithFlags(void **exec, void *graph, unsigned long long flags) {
  if (flags) return INVALID_VALUE;
  struct graph *copy = malloc(sizeof *copy);
  if (!copy) return OUT_OF_MEMORY;
  memcpy(copy, graph, sizeof *copy);
  *exec = copy;
  return OK;
}
CUresult cuGraphLaunch(void *exec, void *s) {
  if (s != &stream || capturing) return INVALID_VALUE;
  const struct graph *g = exec;
  for (int i = 0; i < g->len; i++) run(&g->nodes[i]);
  return OK;
}
CUresult cuGraphDestroy(void *graph) { free(graph); return OK; }
CUresult cuGraphExecDestroy(void *exec) { free(exec); return OK; }
