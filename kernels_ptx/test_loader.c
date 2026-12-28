/* test_loader.c: the hot loader against a stub driver, no GPU needed.
 *   cc -std=c11 -shared -fPIC -DSTUB test_loader.c -o build/libstub_cuda.so
 *   cc -std=c11 test_loader.c ptx_loader.c -o build/test_loader -ldl && build/test_loader build/libstub_cuda.so
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef STUB
/* Device memory is host memory; kernels do nothing. A module is the image it was loaded from: it must start with an ELF
 * magic. `events` records what the loader did, in order. */
char events[256];
int last_overlap, last_param;
static void note(char c) { size_t n = strlen(events); if (n + 1 < sizeof events) events[n] = c; }
int cuModuleLoadData(void **m, const void *image) { if (memcmp(image, "\177ELF", 4)) return 200; note('L'); *m = malloc(1); return 0; }
int cuModuleUnload(void *m) { note('U'); free(m); return 0; }
int cuModuleGetFunction(void **f, void *m, const char *name) { if (!strcmp(name, "missing")) return 500; *f = m; return 0; }
int cuStreamSynchronize(void *s) { (void)s; note('S'); return 0; }
int cuLaunchKernelEx(const void *cfg, void *f, void **params, void **extra) {
  const struct { unsigned g[3], b[3], sm; void *s; const int *attrs; unsigned n; } *c = cfg;
  if (!f || extra || !c->g[0] || !c->b[0]) return 1;
  last_overlap = c->n == 1 && c->attrs[0] == 6 && c->attrs[2] == 1;
  last_param = *(const int *)params[0];
  note('K');
  return 0;
}
int cuTensorMapEncodeTiled(void *out, int type, unsigned rank, void *base, const uint64_t *dim, const uint64_t *stride, const unsigned *box,
                           const unsigned *step, int inter, int swizzle, int l2, int oob) {
  (void)base; (void)step; (void)inter; (void)l2; (void)oob;
  if ((uintptr_t)out % 64 || rank != 2 || swizzle != 3 || box[0] != 128 || stride[0] != (type == 14 ? dim[0] / 2 : dim[0])) return 1;
  memset(out, type, 128);
  return 0;
}
int cuInit(unsigned f) { return (int)f; }
int cuDeviceGet(int *d, int i) { *d = i; return 0; }
int cuDeviceGetCount(int *n) { *n = 2; return 0; }
int cuDevicePrimaryCtxRetain(void **c, int d) { *c = (void *)(uintptr_t)(d + 1); return 0; }
int cuCtxSetCurrent(void *c) { return !c; }
int cuCtxEnablePeerAccess(void *c, unsigned f) { return !c || f; }
int cuStreamCreate(void **s, unsigned f) { *s = malloc(1); return (int)f; }
int cuMemAlloc_v2(uint64_t *p, size_t n) { *p = (uint64_t)(uintptr_t)calloc(1, n); return *p ? 0 : 2; }
int cuMemFree_v2(uint64_t p) { free((void *)(uintptr_t)p); return 0; }
int cuMemsetD8_v2(uint64_t p, unsigned char v, size_t n) { (void)p; (void)v; (void)n; return 0; }
int cuMemcpyHtoD_v2(uint64_t d, const void *s, size_t n) { memcpy((void *)(uintptr_t)d, s, n); return 0; }
int cuMemcpyDtoH_v2(void *d, uint64_t s, size_t n) { memcpy(d, (void *)(uintptr_t)s, n); return 0; }
#else
#include <dlfcn.h>
#include "ptx_loader.h"

static void put(const char *path, const char *text) {
  char tmp[300];
  snprintf(tmp, sizeof tmp, "%s.tmp", path);
  FILE *f = fopen(tmp, "wb");
  if (!f || fputs(text, f) < 0 || fclose(f) || rename(tmp, path)) { perror(path); exit(1); }
}
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "test_loader:%d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char **argv) {
  CHECK(argc == 2);
  PtxKernel k;
  const char *path = "build/test_loader.cubin";
  CHECK(ptx_load(&k, path, "f") == -1); /* before ptx_open */
  CHECK(ptx_open("/no/such/lib.so") == -1);
  CHECK(ptx_open(argv[1]) == 0);
  void *stub = dlopen(argv[1], RTLD_NOW);
  CHECK(stub);
  char *events = dlsym(stub, "events");
  int *overlap = dlsym(stub, "last_overlap"), *param = dlsym(stub, "last_param"), swapped = 9;

  put(path, "\177ELF one");
  CHECK(ptx_load(&k, path, "missing") == 500 && !strcmp(events, "LU")); /* no leak when the entry is absent */
  memset(events, 0, 256);
  CHECK(ptx_load(&k, path, "f") == 0 && k.generation == 1 && k.function);
  CHECK(ptx_reload(&k, 1, &swapped) == 0 && swapped == 0 && !strcmp(events, "L")); /* unchanged: only a stat */

  int v = 41;
  void *params[] = {&v};
  const uint32_t grid[3] = {4, 1, 1}, block[3] = {128, 1, 1};
  CHECK(ptx_launch(&k, 1, grid, block, params, 0) == 0 && *param == 41 && !*overlap);
  CHECK(ptx_launch(&k, 1, grid, block, params, 1) == 0 && *overlap);

  memset(events, 0, 256);
  put(path, "\177ELF two!");
  CHECK(ptx_reload(&k, 1, &swapped) == 0 && swapped == 1 && k.generation == 2);
  CHECK(!strcmp(events, "LSU")); /* new module in, stream drained, old module out */

  const PtxKernel good = k;
  put(path, "not a cubin");
  CHECK(ptx_reload(&k, 1, &swapped) == 200 && !swapped && k.function == good.function && k.generation == 2);
  CHECK(ptx_reload(&k, 1, &swapped) == 0 && !swapped); /* the same bad file is not tried again */
  put(path, "\177ELF three");
  CHECK(ptx_reload(&k, 1, &swapped) == 0 && swapped == 1 && k.generation == 3);

  _Alignas(128) char map[128];
  CHECK(ptx_tensor_map(map, 4096, 512, 5120, 128, 1) == 0 && ptx_tensor_map(map, 4096, 512, 5120, 16, 0) == 0);
  CHECK(ptx_unload(&k) == 0 && !k.function && ptx_unload(&k) == 0);
  remove(path);
  puts("test_loader: ok");
  return 0;
}
#endif
